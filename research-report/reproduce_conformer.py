"""Published LibriSpeech Conformer recipe with local paths and W&B logging."""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
import wandb
from train_asr_model_from_scracth import load_env_file

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "external/stt-from-scratch"))
import train_stt as recipe
import transcribe as inference
import sentencepiece as spm

# Preserve published optimization, batching, normalization quirk and tokenizer.
PARAMS = {
    "sets": ["train-clean-100"], "epochs": 40,
    "batch_seconds": 180.0, "max_batch": 48, "workers": 2,
    "layers": 14, "d_model": 256, "heads": 4, "ffn": 1024,
    "peak_lr": 5e-4, "warmup": 3000, "min_lr": 1e-5,
    "log_every": 50, "ckpt_every": 1000, "eval_utts": 300,
    "resume": True, "smoke": False, "run_name": "conformer-librispeech100",
    "stop_after_epoch": 10,  # Preserve the 40-epoch schedule; stop at epoch 10.
}


def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Published BF16 recipe unavailable; choose precision explicitly.")
    recipe.DATA = str(ROOT / "data/LibriSpeech")
    recipe.CODE = str(ROOT / "external/stt-from-scratch")
    recipe.LOGS = str(ROOT / "experiments/conformer-reproduction/logs")
    recipe.RUNS = str(ROOT / "experiments/conformer-reproduction/runs")
    recipe.LOG = str(Path(recipe.LOGS) / "train.log")
    recipe.PAUSE_FLAG = str(ROOT / "experiments/conformer-reproduction/pause.flag")
    recipe.SPM_MODEL = str(Path(recipe.CODE) / "stt_sp256.model")
    recipe.DUR_CACHE = str(Path(recipe.LOGS) / "durations.json")
    recipe.parse_args = lambda: argparse.Namespace(**PARAMS)
    for split in PARAMS["sets"] + ["dev-clean", "dev-other", "test-clean", "test-other"]:
        if not (ROOT / "data" / f".{split}.complete").exists():
            raise RuntimeError(f"Dataset not ready: {split}")
    load_env_file()
    with wandb.init(project="librispeech-reproduction", name="conformer-ctc-through-epoch10",
                    mode="online", config={**PARAMS, "precision": "bf16",
                    "upstream_commit": "74abd882d57060b1a0cb338096c778787aa2ad6f",
                    "gpu": torch.cuda.get_device_name(0)}) as run:
        original_log = recipe.log
        def log(message):
            original_log(message)
            match = re.search(r"step (\d+) loss ([\d.]+) lr ([\deE.+-]+)", message)
            if match:
                step, loss, lr = match.groups()
                run.log({"train/step": int(step), "train/loss": float(loss),
                         "train/lr": float(lr)})
            match = re.search(r"EVAL epoch (\d+) step (\d+): dev-clean WER ([\d.]+) \| dev-other WER ([\d.]+)", message)
            if match:
                epoch, step, clean, other = match.groups()
                run.log({"epoch": int(epoch), "train/step": int(step),
                         "dev/clean_wer": float(clean), "dev/other_wer": float(other)})
        recipe.log = log
        recipe.main()
        # Full-set scoring of the final checkpoint, matching published inference.
        # CPU evaluation avoids the earlier ROCm inference compiler failure.
        saved = torch.load(
            Path(recipe.RUNS) / PARAMS["run_name"] / "latest.pt",
            map_location="cpu", weights_only=False,
        )
        tokenizer = spm.SentencePieceProcessor(model_file=recipe.SPM_MODEL)
        model = recipe.build_model(argparse.Namespace(**PARAMS), tokenizer.get_piece_size(), "cpu")
        model.load_state_dict(saved["model"])
        model.eval()
        mel = recipe.torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=400, win_length=400, hop_length=160,
            f_min=0, f_max=8000, n_mels=80, power=2, center=True,
        )
        results = {}
        for split in ["dev-clean", "dev-other", "test-clean", "test-other"]:
            folder = Path(recipe.DATA) / split
            transcripts = recipe.read_transcripts(str(folder))
            files = sorted(folder.glob("*/*/*.flac"))
            # Match their evaluation's length ordering and 16-utterance batches.
            files.sort(key=lambda path: recipe.sf.info(path).frames)
            pairs = []
            for start in range(0, len(files), 16):
                group = files[start:start + 16]
                waves = [inference.read_audio(path) for path in group]
                predictions = inference.transcribe_batch(waves, model, tokenizer, mel, "cpu")
                pairs.extend((transcripts[path.stem], hyp) for path, hyp in zip(group, predictions))
            results[split] = {"wer": recipe.word_wer(pairs), "utterances": len(pairs)}
            run.log({f"full/{split}_wer": results[split]["wer"]})
            run.summary[f"full/{split}_wer"] = results[split]["wer"]
            print(split, results[split], flush=True)
        (ROOT / "experiments/conformer-reproduction/results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
