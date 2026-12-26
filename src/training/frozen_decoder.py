"""Fit an attention decoder to frozen Welsh Conformer states."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import wandb
from src.models.character_decoder import Transformer, PARAMS as DECODER
from src.training.welsh_ctc import OUTPUT, PARAMS as TRAIN, asr, inference, recipe, spm

DIR = OUTPUT / "decoders"
CHECKPOINT = OUTPUT / "runs" / TRAIN["run_name"] / "latest.pt"
PARAMS = dict(seed=42, dev_size=320, epochs=20, lr=0.001, warmup=200,
              **DECODER, batch=64,
              beam=16, nbest=8, weights=[0.1, 0.25, 0.5, 0.75, 0.9])
sp = spm.SentencePieceProcessor(model_file=str(OUTPUT / "welsh_char.model"))
BLANK = sp.get_piece_size()
BOS, EOS, PAD = BLANK + 1, BLANK + 2, BLANK + 3


@torch.no_grad()
def cache_encoder(splits=("train", "dev", "test"), start=0, stop=None):
    torch.set_num_threads(1)
    model = recipe.build_model(argparse.Namespace(**TRAIN), BLANK, "cpu")
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model"])
    model.eval()
    mel = recipe.torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80)
    root = asr.find_dataset_root(asr.DEFAULT_DATA_DIR)
    for split in splits:
        rows = asr.read_rows(root, split)
        if split == "dev":
            rows = random.Random(PARAMS["seed"]).sample(rows, PARAMS["dev_size"])
        rows.sort(key=lambda r: recipe.sf.info(r["path"]).duration)
        for i in list(range(0, len(rows), 16))[start:stop]:
            path = DIR / f"{split}-{i:05}.pt"
            if path.exists() and path.stat().st_mtime > CHECKPOINT.stat().st_mtime:
                continue
            batch = rows[i:i+16]
            audio = [asr.load_audio(r["path"]) for r in batch]
            lengths = recipe.mel_lens_from(torch.tensor([len(w) for w in audio]))
            padded = nn.utils.rnn.pad_sequence(audio, batch_first=True)
            x = mel(padded).clamp_min(1e-5).log().transpose(1, 2)
            x = model.subsample(inference._norm_mel(x, lengths))
            states, _ = model.encoder(x, lengths)
            data = dict(states=states.half(), lengths=lengths,
                        files=[Path(r["path"]).name for r in batch],
                        refs=[r["sentence"].lower() for r in batch])
            if split != "train":
                data["logp"] = model.out(states).log_softmax(-1)
            tmp = path.with_suffix(".partial")
            torch.save(data, tmp)
            tmp.replace(path)
            if i % 800 == 0:
                print(split, i, flush=True)
        print(split, "complete", len(rows), flush=True)


def batches(split):
    for path in sorted(DIR.glob(f"{split}-*.pt")):
        yield torch.load(path, map_location="cpu", weights_only=True)


def teacher_batch(group, device):
    lengths = torch.cat([b["lengths"] for b in group])
    states = nn.utils.rnn.pad_sequence([s for b in group for s in b["states"]], batch_first=True)
    seqs = [torch.tensor([BOS, *sp.encode(ref), EOS]) for b in group for ref in b["refs"]]
    tokens = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=PAD)
    return states.to(device).float(), lengths.to(device), tokens.to(device)


def loss(model, batch):
    states, lengths, tokens = batch
    logits = model(states, lengths, tokens[:, :-1])
    return F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], ignore_index=PAD)


def train(run, device):
    p = PARAMS
    train_data = list(batches("train"))
    dev = [teacher_batch([b], device) for b in batches("dev")]
    assert sum(len(b["refs"]) for b in train_data) == 8044
    assert sum(len(b[0]) for b in dev) == p["dev_size"]
    model = Transformer(BLANK).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], betas=(0.9, 0.98))
    count = p["batch"] // 16
    groups = [train_data[i:i+count] for i in range(0, len(train_data), count)]
    best = math.inf
    step = 0
    for epoch in range(1, p["epochs"]+1):
        model.train()
        random.shuffle(groups)
        total = 0.0
        for group in groups:
            step += 1
            lr = p["lr"] * min(step/p["warmup"], math.sqrt(p["warmup"]/step))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            cost = loss(model, teacher_batch(group, device))
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            total += cost.item()
        model.eval()
        with torch.no_grad():
            val = sum(loss(model, b).item() for b in dev) / len(dev)
        print(epoch, total/len(groups), val, flush=True)
        run.log(dict(epoch=epoch, train_loss=total/len(groups), dev_loss=val, lr=lr))
        if val < best:
            best = val
            torch.save(dict(model=model.state_dict(), epoch=epoch, config=p), DIR / "attention.pt")


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    torch.manual_seed(PARAMS["seed"])
    random.seed(PARAMS["seed"])
    torch.set_num_threads(1)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    with wandb.init(project="welsh-asr", name="frozen-conformer-transformer",
                    mode="online", config=PARAMS) as run:
        train(run, "cuda")
