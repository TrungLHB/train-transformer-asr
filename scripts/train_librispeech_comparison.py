"""English counterpart of the three Welsh character experiments."""
from functools import partial
import torch
from src.data.librispeech import OUT, dataset, english_tokenizer
from src.training.conformer import PARAMS, fit

if __name__ == "__main__":
    PARAMS.update(epochs=40, peak_lr=3e-4, warmup=300, batch_seconds=180., max_batch=48)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tokenizer = english_tokenizer()
    options = dict(root=OUT, tokenizer=tokenizer, get_data=partial(dataset, tokenizer=tokenizer),
                   corpus="librispeech-100", max_tokens=1024,
                   splits=("test-clean","test-other","dev-clean","dev-other"))
    fit("ctc", 1., **options)
    fit("attention", 0., **options)
    fit("joint", 0.5, **options)
