"""CTC prefix beam search and two-pass CTC/attention rescoring."""
import json
import math
import numpy as np
import torch
import wandb
from torch.nn import functional as F
from scripts.evaluate_bangor import normalize
from rapidfuzz.distance import Levenshtein
from src.training.frozen_decoder import BLANK, BOS, EOS, PAD, DIR, PARAMS, Transformer, batches, sp


def prefix_beam(logp):
    # Track paths ending in blank and nonblank separately for repeated characters.
    empty = (-math.inf, -math.inf)
    beams = {(): (0., -math.inf)}
    for frame in logp:
        active = np.flatnonzero(frame >= frame.max()-7).tolist()
        scores = frame.tolist()
        new = {}
        for prefix, (blank, char) in beams.items():
            total = np.logaddexp(blank, char)
            new[prefix] = (total + scores[BLANK], new.get(prefix, empty)[1])
            for idx in active:
                if idx == BLANK:
                    continue
                prev = total
                if prefix and idx == prefix[-1]:
                    b, c = new[prefix]
                    new[prefix] = (b, np.logaddexp(c, char + scores[idx]))
                    prev = blank
                if prev == -math.inf:
                    continue
                key = prefix + (idx,)
                b, c = new.get(key, empty)
                new[key] = (b, np.logaddexp(c, prev + scores[idx]))
        best = sorted(new, key=lambda k: np.logaddexp(*new[k]), reverse=True)
        beams = {k: new[k] for k in best[:PARAMS["beam"]]}
    return list(beams)[:PARAMS["nbest"]]


def greedy(logp):
    return [i for i in logp.argmax(-1).unique_consecutive().tolist() if i != BLANK]


def rescore(model, batch, attention):
    # Score the union of CTC and attention proposals under both models.
    proposals, indices = [], []
    for i, frames in enumerate(batch["logp"]):
        beam = prefix_beam(frames.numpy())
        seqs = list(dict.fromkeys(beam + [tuple(greedy(frames)), tuple(attention[i])]))
        proposals.extend(seqs)
        indices.extend([i]*len(seqs))
    idx = torch.tensor(indices)
    seqs = [torch.tensor([BOS, *s, EOS]) for s in proposals]
    tokens = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=PAD)
    lengths = torch.tensor([len(s) for s in proposals])
    logp = batch["logp"][idx]
    ctc = -F.ctc_loss(logp.transpose(0, 1), tokens[:, 1:].contiguous(),
                      torch.full_like(lengths, logp.size(1)), lengths, blank=BLANK, reduction="none")
    logits = model(batch["states"][idx].float(), batch["lengths"][idx], tokens[:, :-1])
    att = -F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], ignore_index=PAD, reduction="none").sum(1)
    for i in range(len(attention)):
        choices = (idx == i).nonzero().flatten().tolist()
        assert torch.isfinite(ctc[choices]).any()
        row = dict(file=batch["files"][i], reference=batch["refs"][i],
                   greedy=sp.decode(greedy(batch["logp"][i])), transformer=sp.decode(attention[i]),
                   beam=sp.decode(list(proposals[choices[0]])))
        for w in PARAMS["weights"]:
            score = w * ctc + (1-w) * att
            best = max(choices, key=lambda j: score[j].item())
            row[str(w)] = sp.decode(list(proposals[best]))
        yield row


def metrics(rows, name):
    result = {}
    for prefix, fn in [("", str), ("normalized_", normalize)]:
        pairs = [(fn(r["reference"]), fn(r[name])) for r in rows]
        for metric, units in [("wer", str.split), ("cer", str)]:
            errors = sum(Levenshtein.distance(units(a), units(b)) for a,b in pairs)
            result[prefix+metric] = errors / sum(len(units(a)) for a,b in pairs)
    return result


@torch.inference_mode()
def decode(model, split):
    rows = []
    for b in batches(split):
        attention = model.generate(b["states"].float(), b["lengths"])
        rows.extend(rescore(model, b, attention))
        if len(rows) % 400 == 0:
            print(split, len(rows), flush=True)
    return rows


def main():
    torch.set_num_threads(1)
    saved = torch.load(DIR / "attention.pt", map_location="cpu", weights_only=True)
    model = Transformer(BLANK).eval()
    model.load_state_dict(saved["model"])
    with wandb.init(project="welsh-asr", name="welsh-transformer-hybrid", mode="online",
                    config={**PARAMS, "selected_epoch": saved["epoch"]}) as run:
        dev = decode(model, "dev")
        assert len(dev) == PARAMS["dev_size"]
        grid = {str(w): metrics(dev, str(w))["wer"] for w in PARAMS["weights"]}
        weight = min(grid, key=grid.get)
        print("dev WER", grid, "selected CTC weight", weight, flush=True)
        run.log({"ctc_weight": float(weight), "dev_wer": grid[weight]})
        test = decode(model, "test")
        assert len(test) == 5417
        with (DIR / "predictions.jsonl").open("w") as out:
            for r in test:
                r["hybrid"] = r[weight]
                for w in PARAMS["weights"]:
                    del r[str(w)]
                print(json.dumps(r, ensure_ascii=False), file=out)
        scores = {name: metrics(test, name) for name in ("greedy", "beam", "transformer", "hybrid")}
        print(scores)
        run.log({f"{k}/{m}": v for k, d in scores.items() for m,v in d.items()})
        (DIR / "results.json").write_text(json.dumps(dict(epoch=saved["epoch"], dev=grid,
            ctc_weight=float(weight), test=scores), indent=2))


if __name__ == "__main__":
    main()
