"""Compare Welsh CTC decoding on identical cached Conformer emissions."""
import argparse
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import torch
import wandb
from rapidfuzz.distance import Levenshtein
from src.training.welsh_ctc import OUTPUT, PARAMS as TRAIN, asr, inference, recipe, spm

DIR = OUTPUT.parent / "bangor"
sys.path.insert(0, str(DIR / "packages"))
PARAMS = {"beam_width": 32, "split": "test", "batch_size": 16}


@torch.inference_mode()
def emissions(rows, tokenizer, checkpoint):
    model = recipe.build_model(argparse.Namespace(**TRAIN), tokenizer.get_piece_size(), "cpu")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    model.eval()
    mel = recipe.torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80)
    cache = DIR / f"{PARAMS['split']}-{checkpoint.stat().st_mtime_ns}-{PARAMS['batch_size']}"
    cache.mkdir(exist_ok=True)
    for start in range(0, len(rows), PARAMS["batch_size"]):
        batch = rows[start:start + PARAMS["batch_size"]]
        path = cache / f"{start}.npy"
        if not path.exists():
            waves = [asr.load_audio(row["path"]) for row in batch]
            lengths = recipe.mel_lens_from(torch.tensor([len(w) for w in waves]))
            padded = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)
            features = mel(padded).clamp_min(1e-5).log().transpose(1, 2)
            # Match the original evaluation, including duration-sorted padding.
            logits = model(inference._norm_mel(features, lengths), lengths)
            tmp = path.with_suffix(f".{os.getpid()}.npy")
            np.save(tmp, logits.log_softmax(-1).numpy())
            tmp.replace(path)
        yield batch, np.load(path)


def normalize(text):
    return " ".join("".join(c for c in text if c.isalpha() or c in " '-").split())


def decode(item):
    row, scores = item
    ids = inference.greedy_ctc_decode(torch.from_numpy(scores[None]), sp.get_piece_size())[0]
    result = dict(file=Path(row["path"]).name, reference=row["sentence"].lower(), greedy=sp.decode(ids))
    # Fold punctuation into blank for both beams. Keep apostrophes and hyphens.
    reduced = scores[:, keep].copy()
    reduced[:, -1] = np.logaddexp.reduce(scores[:, blank_columns], axis=1)
    for name, decoder in decoders.items():
        result[name] = decoder.decode(reduced, beam_width=PARAMS["beam_width"])
    return result


def metrics(results):
    scores = {}
    for name in ("greedy", "beam", "bangor"):
        for prefix, transform in [("", str), ("normalized_", normalize)]:
            pairs = [(transform(r["reference"]), transform(r[name])) for r in results]
            for metric, units in [("wer", str.split), ("cer", str)]:
                errors = sum(Levenshtein.distance(units(a), units(b)) for a,b in pairs)
                scores[f"{name}/{prefix}{metric}"] = errors / sum(len(units(a)) for a,b in pairs)
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    sp = spm.SentencePieceProcessor(model_file=str(OUTPUT / "welsh_char.model"))
    rows = asr.read_rows(asr.find_dataset_root(asr.DEFAULT_DATA_DIR), PARAMS["split"])
    rows.sort(key=lambda row: recipe.sf.info(row["path"]).duration)
    checkpoint = OUTPUT / "runs" / TRAIN["run_name"] / "latest.pt"
    if "cache" in sys.argv:
        for i, _ in enumerate(emissions(rows, sp, checkpoint)):
            if i % 25 == 0:
                print(i, flush=True)
        sys.exit()

    from pyctcdecode import build_ctcdecoder
    labels = [sp.id_to_piece(i).replace("▁", " ") for i in range(sp.get_piece_size())] + [""]
    keep = [i for i,c in enumerate(labels) if c.isalpha() or c in (" ", "'", "-", "")]
    blank_columns = [i for i in range(len(labels)) if i not in keep[:-1]]
    alphabet = [labels[i] for i in keep]
    attrs = json.loads((DIR / "attrs.json").read_text())
    attrs["lm_score_boundary"] = attrs.pop("score_boundary")
    decoders = {
        "beam": build_ctcdecoder(alphabet),
        "bangor": build_ctcdecoder(alphabet, kenlm_model_path=str(DIR / "lm.bin"),
            unigrams=(DIR / "unigrams.txt").read_text().splitlines(), **attrs),
    }
    results = []
    with multiprocessing.get_context("fork").Pool(2) as pool, wandb.init(
        project="welsh-asr", name="welsh-char-bangor-5gram", mode="online",
        config={**PARAMS, **attrs}, job_type="evaluation"
    ) as run, (DIR / "predictions.jsonl").open("w") as out:
        for i, (batch, logits) in enumerate(emissions(rows, sp, checkpoint)):
            for r in pool.map(decode, zip(batch, logits)):
                results.append(r)
                print(json.dumps(r, ensure_ascii=False), file=out)
            out.flush()
            if i % 25 == 0:
                print(len(results), metrics(results), flush=True)
        scores = metrics(results)
        print(len(results), scores)
        (DIR / "results.json").write_text(json.dumps(scores, indent=2))
        run.log(scores)
