"""English counterpart of the three Welsh character experiments."""
from functools import lru_cache, partial
from pathlib import Path
import sentencepiece as spm
import torch
from train_welsh_end_to_end import PARAMS, fit, recipe, WelshAudioDataset

BASE = Path(__file__).resolve().parent
DATA = BASE / "data/LibriSpeech"
OUT = BASE / "experiments/librispeech-char-100"
PARAMS.update(epochs=40, peak_lr=3e-4, warmup=300, batch_seconds=180., max_batch=48)


@lru_cache
def transcripts(split):
    rows = []
    for book in sorted((DATA / split).glob("*/*/*.trans.txt")):
        for line in book.read_text().splitlines():
            key, text = line.split(maxsplit=1)
            rows.append(dict(path=str(book.parent / (key+".flac")), sentence=text.lower()))
    assert len(rows) == {"train-clean-100":28539, "dev-clean":2703, "dev-other":2864,
                         "test-clean":2620, "test-other":2939}[split]
    return rows


def english_tokenizer():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "english.model").exists():
        spm.SentencePieceTrainer.train(
            sentence_iterator=(r["sentence"] for r in transcripts("train-clean-100")),
            model_prefix=str(OUT / "english"), model_type="char", character_coverage=1.,
            hard_vocab_limit=False, bos_id=-1, eos_id=-1, pad_id=-1, unk_id=0)
    return spm.SentencePieceProcessor(model_file=str(OUT / "english.model"))


def dataset(split, tokenizer):
    rows = transcripts({"train":"train-clean-100","dev":"dev-clean"}.get(split, split))
    items = [(r["path"], tokenizer.encode(r["sentence"])) for r in rows]
    durations = [recipe.sf.info(path).duration for path, _ in items]
    print(split, len(rows), sum(durations)/3600, "hours", flush=True)
    return rows, WelshAudioDataset(items), durations


if __name__ == "__main__":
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
