"""Transcribe audio with the from-scratch Conformer-CTC STT model (23.3M params, LibriSpeech train-clean-100 only).

    py transcribe.py speech.wav [more.flac ...]

Loads model.safetensors + config.json + stt_sp256.model from the folder next to this script. Audio of any sample rate is
converted to 16 kHz mono. English, read speech, no language model, greedy CTC decoding, output is lowercase without
punctuation. Also importable: `from transcribe import load, transcribe`.
"""
import os, sys, json
import numpy as np
import torch
import torchaudio
import soundfile as sf
import sentencepiece as spm
from safetensors.torch import load_file
from stt_model import ConformerCTC, greedy_ctc_decode

H = os.path.dirname(os.path.abspath(__file__))
SR, HOP, N_FFT, N_MELS = 16000, 160, 400, 80


def load(device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = json.load(open(os.path.join(H, "config.json")))
    model = ConformerCTC(vocab_size=cfg["vocab_size"], n_mels=cfg["n_mels"], d_model=cfg["d_model"], num_heads=cfg["num_heads"],
                         ffn_dim=cfg["ffn_dim"], num_layers=cfg["num_layers"], kernel_size=cfg["kernel_size"], dropout=0.0)
    model.load_state_dict(load_file(os.path.join(H, "model.safetensors")))
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=os.path.join(H, "stt_sp256.model"))
    mel_tf = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP,
                                                  f_min=0.0, f_max=8000.0, n_mels=N_MELS, power=2.0, center=True).to(device)
    return model, sp, mel_tf, device


def _norm_mel(mel, lens):
    """Per-utterance mean/variance normalisation per mel bin, exactly as in training. `lens` is the post-subsampling
    length (a quirk of the training code: statistics come from roughly the first quarter of the frames)."""
    mask = (torch.arange(mel.size(1), device=mel.device)[None, :] < lens[:, None]).to(mel.dtype).unsqueeze(-1)
    n = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu = (mel * mask).sum(dim=1, keepdim=True) / n
    var = (((mel - mu) ** 2) * mask).sum(dim=1, keepdim=True) / n
    return (mel - mu) / var.clamp(min=1e-10).sqrt().clamp(min=1e-5)


def read_audio(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = torch.from_numpy(np.ascontiguousarray(wav))
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


@torch.no_grad()
def transcribe_batch(wavs, model, sp, mel_tf, device):
    lens = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    pad = torch.zeros(len(wavs), int(lens.max()))
    for k, w in enumerate(wavs):
        pad[k, : w.numel()] = w
    lens, pad = lens.to(device), pad.to(device)
    mel = torch.log(mel_tf(pad).clamp(min=1e-5)).transpose(1, 2)
    m = torch.div(lens, HOP, rounding_mode="floor") + 1
    m = torch.div(m + 1, 2, rounding_mode="floor")
    out_lens = torch.div(m + 1, 2, rounding_mode="floor")
    logp = model(_norm_mel(mel, out_lens), out_lens).float().log_softmax(-1).cpu()
    return [sp.decode(ids) for ids in greedy_ctc_decode(logp, model.blank)]


def transcribe(paths, bundle=None):
    model, sp, mel_tf, device = bundle or load()
    return [transcribe_batch([read_audio(p)], model, sp, mel_tf, device)[0] for p in paths]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    b = load()
    for p, t in zip(sys.argv[1:], transcribe(sys.argv[1:], b)):
        print(f"{os.path.basename(p)}: {t}")
