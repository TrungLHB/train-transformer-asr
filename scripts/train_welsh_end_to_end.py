"""Train Welsh attention and joint models from scratch."""
import torch
from src.training.conformer import PARAMS, fit

if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    fit("attention", PARAMS["attention_ctc_weight"])
    fit("joint", PARAMS["joint_ctc_weight"])
