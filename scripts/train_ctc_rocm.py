"""Repeat the English CTC epoch on AMD, with the CPU run's architecture."""

import time
import torch
from src.training import common_voice as asr
from scripts.train_english import PARAMS as ENGLISH_PARAMS

PARAMS = {
    **ENGLISH_PARAMS,
    "device": "cuda",  # ROCm uses PyTorch's cuda device API.
    "num_workers": 2,
    "prefetch_factor": 2,
    "persistent_workers": True,
    "pin_memory": True,
    "output_dir": asr.SCRIPT_DIR / "experiments/english-rocm",
}

if __name__ == "__main__":
    torch.set_num_threads(4)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("A working ROCm GPU environment is required.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    started = time.perf_counter()
    asr.experiment_ctc_only(PARAMS)
    print(f"Total training and evaluation seconds: {time.perf_counter() - started:.1f}")
