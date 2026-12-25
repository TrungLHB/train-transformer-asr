"""Read the five OpenSLR splits and train a character tokenizer on training text."""
from functools import lru_cache
from pathlib import Path
import sentencepiece as spm
import soundfile as sf
from src.data.audio import AudioDataset

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data/LibriSpeech"
OUT = BASE / "experiments/librispeech-char-100"


@lru_cache
def transcripts(split):
    rows = []
    for book in sorted((DATA / split).glob("*/*/*.trans.txt")):
        for line in book.read_text().splitlines():
            key, text = line.split(maxsplit=1)
            rows.append(dict(path=str(book.parent / (key+".flac")), sentence=text.lower()))
    expected = {"train-clean-100": 28539, "dev-clean": 2703, "dev-other": 2864,
                "test-clean": 2620, "test-other": 2939}[split]
    if len(rows) != expected:
        raise ValueError(f"{DATA / split} has {len(rows)} transcripts, expected {expected}. "
                         "Run python -m scripts.prepare_librispeech first.")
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
    durations = [sf.info(path).duration for path, _ in items]
    print(split, len(rows), sum(durations)/3600, "hours", flush=True)
    return rows, AudioDataset(items), durations
