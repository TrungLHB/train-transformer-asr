"""Small Conformer-CTC acoustic model for the STT from-scratch recipe.

80-dim log-mel (16 kHz, 25 ms window, 10 ms hop) -> 2x Conv2d stride-2 subsampling (4x in
time) -> torchaudio Conformer encoder -> linear over 256 SentencePiece ids + CTC blank.

Nothing here touches the GPU except forward(); CUDA_VISIBLE_DEVICES is pinned in train_stt.py
before torch is imported, so this module can never see the RTX 5070.
"""
import math

import torch
import torch.nn as nn


def conv_out_len(n):
    """Length after the two stride-2 / kernel-3 / padding-1 convs."""
    n = (n + 2 * 1 - 3) // 2 + 1
    n = (n + 2 * 1 - 3) // 2 + 1
    return n


class ConvSubsampling(nn.Module):
    """(B, 1, T, n_mels) -> (B, T/4, d_model), the usual two 3x3 stride-2 convs."""

    def __init__(self, n_mels=80, d_model=256):
        super().__init__()
        self.conv1 = nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.act = nn.ReLU(inplace=True)
        freq_out = conv_out_len(n_mels)
        self.freq_out = freq_out
        self.proj = nn.Linear(d_model * freq_out, d_model)

    def forward(self, x):
        # x: (B, T, n_mels)
        x = x.unsqueeze(1)                      # (B, 1, T, F)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))             # (B, d, T/4, F/4)
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        return self.proj(x)


class ConformerCTC(nn.Module):
    def __init__(self, vocab_size=256, n_mels=80, d_model=256, num_heads=4,
                 ffn_dim=1024, num_layers=14, kernel_size=31, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size          # blank is index vocab_size
        self.subsample = ConvSubsampling(n_mels, d_model)
        try:
            from torchaudio.models import Conformer
        except Exception as exc:              # pragma: no cover
            raise SystemExit(f"torchaudio.models.Conformer unavailable: {exc}")
        self.encoder = Conformer(
            input_dim=d_model,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=kernel_size,
            dropout=dropout,
        )
        self.blank = vocab_size
        self.out = nn.Linear(d_model, vocab_size + 1)

    def forward(self, mel, mel_lens):
        x = self.subsample(mel)
        enc, _ = self.encoder(x, mel_lens)
        return self.out(enc)      # logits; callers apply log_softmax in fp32 (CTC-safe)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def greedy_ctc_decode(log_probs, blank):
    """Greedy argmax + collapse repeats + drop blanks. Returns a list of id lists."""
    best = log_probs.argmax(dim=-1)
    out = []
    for row in best:
        ids = []
        prev = -1
        for tok in row.tolist():
            if tok != prev and tok != blank:
                ids.append(tok)
            prev = tok
        out.append(ids)
    return out
