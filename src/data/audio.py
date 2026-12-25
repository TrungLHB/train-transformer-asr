"""Decode mono audio on CPU for both Common Voice and LibriSpeech."""
import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 16_000


def load_audio(path: str) -> torch.Tensor:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples.T.copy())
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)(audio)
    return audio.squeeze(0)


class AudioDataset(torch.utils.data.Dataset):
    """Keep SoundFile decoding/resampling on CPU in DataLoader workers."""
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, ids = self.items[index]
        return load_audio(path), torch.tensor(ids, dtype=torch.long)
