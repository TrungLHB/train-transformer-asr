"""Download official LibriSpeech splits for the Conformer reproduction."""
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
SPLITS = ["dev-clean", "dev-other", "test-clean", "test-other", "train-clean-100"]

if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for split in SPLITS:
        marker = ROOT / f".{split}.complete"
        if marker.exists():
            print("Already extracted:", split, flush=True)
            continue
        archive = ROOT / f"{split}.tar.gz"
        print("Downloading:", split, flush=True)
        urllib.request.urlretrieve(
            f"https://www.openslr.org/resources/12/{split}.tar.gz", archive
        )
        print("Extracting:", split, flush=True)
        with tarfile.open(archive) as source:
            source.extractall(ROOT, filter="data")
        marker.touch()
        archive.unlink()
        print("Ready:", split, flush=True)
