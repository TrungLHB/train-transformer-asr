"""Published Conformer recipe on Welsh Common Voice, random initialization."""
import argparse
from functools import partial
import json
import re
from pathlib import Path

import torch
import wandb
import sentencepiece as spm
import reproduce_conformer as reproduction
import train_asr_model_from_scracth as asr

recipe = reproduction.recipe
inference = reproduction.inference
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "experiments/welsh-conformer-char"

PARAMS = {
    "sets": ["train"], "epochs": 40,
    "batch_seconds": 180.0, "max_batch": 48, "workers": 2,
    "layers": 14, "d_model": 256, "heads": 4, "ffn": 1024,
    "peak_lr": 3e-4, "warmup": 300, "min_lr": 1e-5,
    "log_every": 50, "ckpt_every": 1000, "eval_utts": 300,
    "resume": False, "smoke": False, "run_name": "welsh-40epochs",
    "stop_after_epoch": 40,
}
SPEC_AUGMENT = dict(freq_masks=1, freq_width=12, time_masks=1, time_frac=0.025)


class WelshAudioDataset(torch.utils.data.Dataset):
    """Keep SoundFile decoding/resampling on CPU in DataLoader workers."""
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, ids = self.items[index]
        return asr.load_audio(path), torch.tensor(ids, dtype=torch.long)


def character_tokenizer(train_rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    corpus = OUTPUT / "tokenizer-corpus.txt"
    tokenizer_path = OUTPUT / "welsh_char.model"
    if not tokenizer_path.exists():
        corpus.write_text("\n".join(row["sentence"].lower() for row in train_rows) + "\n")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(OUTPUT / "welsh_char"),
            model_type="char", character_coverage=1.0, hard_vocab_limit=False,
            unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1,
            num_threads=4, shuffle_input_sentence=False,
        )
    return tokenizer_path


def main():
    torch.set_num_threads(4)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU required")
    root = asr.find_dataset_root(asr.DEFAULT_DATA_DIR)
    rows = {split: asr.read_rows(root, split) for split in ("train", "dev", "test")}
    tokenizer_path = character_tokenizer(rows["train"])
    recipe.LOGS = str(OUTPUT / "logs")
    Path(recipe.LOGS).mkdir(exist_ok=True)
    recipe.LOG = str(OUTPUT / "logs/train.log")
    recipe.RUNS = str(OUTPUT / "runs")
    recipe.PAUSE_FLAG = str(OUTPUT / "pause.flag")
    recipe.SPM_MODEL = str(tokenizer_path)
    recipe.DUR_CACHE = str(OUTPUT / "logs/durations.json")
    recipe.parse_args = lambda: argparse.Namespace(**PARAMS)
    recipe.AudioDataset = WelshAudioDataset
    recipe.spec_augment = partial(recipe.spec_augment, **SPEC_AUGMENT)

    def build_manifest(splits, tokenizer):
        items = []
        for split in splits:
            # Upstream expects two dev partitions; Welsh has a single dev split.
            actual = "dev" if split in ("dev-clean", "dev-other") else split
            items.extend((row["path"], tokenizer.encode(row["sentence"].lower()))
                         for row in rows[actual])
            recipe.log(f"manifest {actual}: {len(rows[actual])} utterances")
        return items
    recipe.build_manifest = build_manifest
    train_items = build_manifest(["train"], spm.SentencePieceProcessor(model_file=str(tokenizer_path)))
    train_durs = recipe.load_durations(train_items)
    scores = {}

    def evaluate(*args, **kwargs):
        if args[8] == "dev-other":
            return scores["dev"]
        model, mel_tf, items, durs, tokenizer, device, blank, max_utts, tag = args[:9]
        model.eval()
        scores["train"] = sample_wer(model, mel_tf, train_items, train_durs, tokenizer, device, max_utts)
        scores["dev"] = sample_wer(model, mel_tf, items, durs, tokenizer, device, max_utts)
        model.train()
        return scores["dev"]

    def sample_wer(model, mel_tf, items, durs, tokenizer, device, max_utts):
        # Upstream evaluation reads raw audio without resampling. Use the same
        # CPU 16-kHz loader as training and the published inference preprocessing.
        import random
        indices = list(range(len(items)))
        if len(indices) > max_utts:
            indices = random.Random(1234).sample(indices, max_utts)
        indices.sort(key=lambda i: durs[i])
        pairs = []
        for start in range(0, len(indices), 16):
            selected = [items[i] for i in indices[start:start + 16]]
            hyps = inference.transcribe_batch(
                [asr.load_audio(path) for path, _ in selected], model, tokenizer, mel_tf, device
            )
            pairs.extend((tokenizer.decode(ids), hyp) for (_, ids), hyp in zip(selected, hyps))
        return recipe.word_wer(pairs)
    recipe.evaluate = evaluate
    with wandb.init(
        project="welsh-asr", name="conformer-char-from-scratch-40epochs",
        job_type="conformer-training", mode="online",
        config={**PARAMS, "specaugment": SPEC_AUGMENT, "precision": "bf16", "sample_rate": 16000,
                "dataset": "Common Voice 27 Welsh", "tokenizer": "train-only characters",
                "normalization": "published first-quarter-frame statistics"},
    ) as run:
        original_log = recipe.log
        def log(message):
            original_log(message)
            match = re.search(r"step (\d+) loss ([\d.]+) lr ([\deE.+-]+)", message)
            if match:
                step, loss, lr = match.groups()
                run.log({"train/step": int(step), "train/loss": float(loss), "train/lr": float(lr)})
            match = re.search(r"EVAL epoch (\d+) step (\d+): dev-clean WER ([\d.]+)", message)
            if match:
                epoch, step, score = match.groups()
                original_log(f"Epoch {epoch} train WER {scores['train']:.4f} dev WER {scores['dev']:.4f}")
                run.log({"epoch": int(epoch), "train/step": int(step),
                         "train/wer": scores["train"], "dev/wer": scores["dev"]})
        recipe.log = log
        recipe.main()
        saved = torch.load(OUTPUT / "runs" / PARAMS["run_name"] / "latest.pt",
                           map_location="cpu", weights_only=False)
        tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        model = recipe.build_model(argparse.Namespace(**PARAMS), tokenizer.get_piece_size(), "cpu")
        model.load_state_dict(saved["model"])
        model.eval()
        mel = recipe.torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=400, win_length=400, hop_length=160,
            f_min=0, f_max=8000, n_mels=80, power=2, center=True,
        )
        results = {}
        for split in ("dev", "test"):
            pairs = []
            selected = sorted(rows[split], key=lambda row: recipe.sf.info(row["path"]).duration)
            for start in range(0, len(selected), 16):
                group = selected[start:start + 16]
                hyps = inference.transcribe_batch(
                    [asr.load_audio(row["path"]) for row in group], model, tokenizer, mel, "cpu"
                )
                pairs.extend((row["sentence"].lower(), hyp) for row, hyp in zip(group, hyps))
            results[split] = {"wer": recipe.word_wer(pairs), "utterances": len(pairs)}
            run.log({f"full/{split}_wer": results[split]["wer"]})
            run.summary[f"full/{split}_wer"] = results[split]["wer"]
            print(split, results[split], flush=True)
        (OUTPUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
