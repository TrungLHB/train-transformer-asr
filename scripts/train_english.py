"""Same architecture and experiments, trained from scratch on English."""

import torch
from src.training import common_voice as asr

PARAMS = {
    "data_dir": asr.SCRIPT_DIR / "cv_data_en",
    "output_dir": asr.SCRIPT_DIR / "experiments/english",
    "wandb_project": "english-asr",
    "wandb_mode": "online",
    "epochs": 1,
    "checkpoint_every": 50_000,
    "batch_size": 4,
    "eval_samples": 100,
    "device": "cpu",
}

if __name__ == "__main__":
    torch.set_num_threads(4)
    asr.experiment_ctc_only(PARAMS)
    asr.experiment_attention_only(PARAMS)
    asr.experiment_joint_training(PARAMS)
