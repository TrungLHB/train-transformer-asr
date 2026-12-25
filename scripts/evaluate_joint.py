"""Two-pass decoding of the end-to-end Welsh joint model. No training."""
import json
import random

import numpy as np
import torch
import wandb
from torch.nn import functional as F
from scripts.evaluate_bangor import DIR as BANGOR
from pyctcdecode import build_ctcdecoder
from scripts.compare_welsh_decoders import metrics
from src.training.conformer import ROOT, dataset, encode, new_model, recipe
from src.training.frozen_decoder import sp, BLANK, BOS, EOS, PAD

SOURCE = ROOT / "joint"
OUT = SOURCE / "decoding"
PARAMS = dict(beam_width=32, nbest=20, dev_size=320, seed=1234,
              ctc_weights=[0.1, 0.25, 0.5, 0.75, 0.9])
METHODS = ["ctc", "attention", "beam", "hybrid", "bangor", "hybrid_bangor"]


def build_beams():
    labels = [sp.id_to_piece(i).replace("▁", " ") for i in range(BLANK)] + [""]
    keep = [i for i,c in enumerate(labels) if c.isalpha() or c in (" ", "'", "-", "")]
    blanks = [i for i in range(len(labels)) if i not in keep[:-1]]
    attrs = json.loads((BANGOR / "attrs.json").read_text())
    attrs["lm_score_boundary"] = attrs.pop("score_boundary")
    plain = build_ctcdecoder(labels)
    lm = build_ctcdecoder([labels[i] for i in keep], kenlm_model_path=str(BANGOR / "lm.bin"),
        unigrams=(BANGOR / "unigrams.txt").read_text().splitlines(), **attrs)
    return plain, lm, keep, blanks


def candidates(logp, decoders):
    plain, lm, keep, blanks = decoders
    reduced = logp[:, keep].copy()
    reduced[:, -1] = np.logaddexp.reduce(logp[:, blanks], axis=1)
    for decoder, frames in [(plain, logp), (lm, reduced)]:
        beams = decoder.decode_beams(frames, beam_width=PARAMS["beam_width"], prune_history=False)
        # Last two fields are acoustic log score and combined log score.
        yield [(b[0], float(b[-2]), float(b[-1]-b[-2])) for b in beams[:PARAMS["nbest"]]]


def attention_scores(model, state, length, texts):
    seqs = [torch.tensor([BOS, *sp.encode(t), EOS]) for t in texts]
    tokens = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=PAD)
    logits = model.attention(state.expand(len(texts), -1, -1), length.expand(len(texts)), tokens[:, :-1])
    scores = -F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], ignore_index=PAD, reduction="none")
    return dict(zip(texts, scores.sum(1).tolist()))


def rescore(row, states, length, logp, model, decoders, weights):
    beam, lm = candidates(logp, decoders)
    texts = list(dict.fromkeys(t for t, _, _ in beam + lm))
    scores = attention_scores(model, states, length, texts)
    row.update(beam=beam[0][0], bangor=lm[0][0])
    for method, options in [("hybrid", beam), ("hybrid_bangor", lm)]:
        for w in weights[method]:
            def score(option):
                text, acoustic, extra = option
                return w*acoustic + (1-w)*scores[text] + extra
            row[f"{method}_{w}"] = max(options, key=score)[0]
    return row


@torch.inference_mode()
def decode(split, model, mel, decoders, weights, run):
    rows, data, durations = dataset(split)
    original = [json.loads(line) for line in (SOURCE / f"{split}.jsonl").read_text().splitlines()]
    order = sorted(range(len(rows)), key=durations.__getitem__)
    assert len(order) == len(original)
    chosen = set(range(len(order)))
    if split == "dev":
        chosen = set(random.Random(PARAMS["seed"]).sample(range(len(order)), PARAMS["dev_size"]))
    results = []
    with (OUT / f"{split}.jsonl").open("w") as out:
        for start in range(0, len(order), 16):
            ids = order[start:start+16]
            if not chosen.intersection(ids):
                continue
            wav, sizes, _, _ = recipe.collate([data[i] for i in ids])
            states, lengths = encode(model, mel, wav, sizes)
            logp = model.out(states).log_softmax(-1)
            greedy = recipe.greedy_ctc_decode(logp, BLANK)
            for j, i in enumerate(ids):
                if i not in chosen:
                    continue
                # Preserve the original GPU greedy baselines and their batch padding.
                row = original[start+j]
                assert row["reference"] == rows[i]["sentence"].lower()
                row["ctc_cpu"] = sp.decode(greedy[j])
                row["file"] = str(rows[i]["path"]).split("/")[-1]
                rescore(row, states[j], lengths[j], logp[j].numpy(), model, decoders, weights)
                if split == "test":
                    for method, values in weights.items():
                        row[method] = row.pop(f"{method}_{values[0]}")
                print(json.dumps(row, ensure_ascii=False), file=out)
                results.append(row)
                if len(results) == 1 or len(results) % 100 == 0:
                    out.flush()
                    print(split, len(results), row, flush=True)
                    run.log({split+"/recordings": len(results)})
    assert len(results) == len(chosen)
    return results


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    saved = torch.load(SOURCE / "latest.pt", map_location="cpu", weights_only=True)
    assert saved["epoch"] == 40 and saved["config"]["ctc_weight"] == 0.5
    model = new_model("cpu", BLANK).eval()
    model.load_state_dict(saved["model"])
    del saved
    mel = recipe.torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80)
    decoders = build_beams()
    with wandb.init(project="welsh-asr", name="joint-six-decoders", mode="online",
                    job_type="evaluation", config={**PARAMS, "epoch":40,
                    "kenlm":json.loads((BANGOR / "attrs.json").read_text())}) as run:
        weights = {k: PARAMS["ctc_weights"] for k in ("hybrid", "hybrid_bangor")}
        dev = decode("dev", model, mel, decoders, weights, run)
        grid = {}
        for method, values in weights.items():
            grid[method] = {w: metrics(dev, f"{method}_{w}")["wer"] for w in values}
            best = min(values, key=grid[method].get)
            weights[method] = [best]
            run.log({method+"/ctc_weight":best, method+"/dev_wer":grid[method][best]})
        print("validation", grid, weights, flush=True)
        (OUT / "validation.json").write_text(json.dumps(grid, indent=2))
        test = decode("test", model, mel, decoders, weights, run)
        scores = {name: metrics(test, name) for name in METHODS + ["ctc_cpu"]}
        print(scores)
        (OUT / "results.json").write_text(json.dumps(scores, indent=2))
        run.log({f"{name}/{metric}":v for name,d in scores.items() for metric,v in d.items()})


if __name__ == "__main__":
    main()
