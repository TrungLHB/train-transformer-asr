"""CPU CTC evaluation of the completed English ROCm checkpoint."""

import json
import torch
import wandb
from jiwer import wer
from src.training import common_voice as asr

PARAMS = {
    "checkpoint": asr.SCRIPT_DIR / "experiments/english-rocm/ctc_only.pt",
    "samples": 100,
    "batch_size": 4,
    "threads": 4,
}


@torch.inference_mode()
def main():
    torch.set_num_threads(PARAMS["threads"])
    checkpoint = torch.load(PARAMS["checkpoint"], map_location="cpu", weights_only=False)
    config = checkpoint["params"]
    model = asr.SharedEncoderASR(
        len(checkpoint["vocab"]), config["d_model"], config["layers"], config["heads"]
    ).eval()
    model.load_state_dict(checkpoint["model"])
    model.symbols = checkpoint["symbols"]
    root = asr.find_dataset_root(asr.SCRIPT_DIR / "cv_data_en")
    rows = asr.read_rows(root, "test")[:PARAMS["samples"]]
    loader = asr.DataLoader(
        asr.CommonVoice(rows, checkpoint["vocab"]),
        batch_size=PARAMS["batch_size"], collate_fn=asr.collate,
    )
    references, predictions = [], []
    with wandb.init(
        project="english-asr", name="rocm-ctc-cpu-evaluation", job_type="evaluation",
        mode="online", config={k: str(v) if k == "checkpoint" else v for k, v in PARAMS.items()},
    ) as run:
        for batch in loader:
            memory, mask = model.encode(batch["features"], batch["feature_lengths"])
            predictions.extend(model.ctc_decode(model.ctc_head(memory), mask))
            references.extend(batch["texts"])
            print(f"Decoded {len(predictions)}/{len(rows)}", flush=True)
        metrics = {"eval/ctc_wer": wer(references, predictions), "eval/samples": len(references)}
        run.log(metrics)
        run.summary.update(metrics)
        examples = list(zip(references, predictions))
        run.log({"eval/examples": wandb.Table(columns=["reference", "prediction"], data=examples)})
        output = asr.SCRIPT_DIR / "experiments/english-rocm/cpu-evaluation.json"
        output.write_text(json.dumps({"metrics": metrics, "examples": examples}, indent=2))
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
