#!/usr/bin/env python3
"""Train and compare CTC and attention decoding with one shared encoder.

The encoder, CTC head, and attention decoder are all randomly initialized.
The two losses train the same encoder, making the decoding comparison much
more controlled than comparing separately pretrained Whisper and Wav2Vec2.
"""

from __future__ import annotations

import csv
import os
import random
import tarfile
from pathlib import Path

import wandb
import soundfile as sf
import torch
import torchaudio
from jiwer import wer
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, RandomSampler


SCRIPT_DIR = Path(__file__).resolve().parent


def load_env_file() -> None:
    """Load simple KEY=VALUE settings from the project .env, if present."""
    env_file = SCRIPT_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env_file()
DEFAULT_ARCHIVE = SCRIPT_DIR / "1789493382724-cv-corpus-27.0-2026-09-11-cy.tar.gz"
DEFAULT_DATA_DIR = SCRIPT_DIR / "cv_data"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "shared_encoder_asr.pt"
SAMPLE_RATE = 16_000
PAD, BOS, EOS, UNK = 0, 1, 2, 3



def extract_archive(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if member.issym() or member.islnk() or (target != destination and destination not in target.parents):
                raise ValueError(f"Unsafe archive member: {member.name}")
        archive.extractall(destination)


def find_dataset_root(data_dir: Path) -> Path:
    for train_tsv in sorted(data_dir.rglob("train.tsv")):
        if (train_tsv.parent / "test.tsv").exists():
            return train_tsv.parent
    raise FileNotFoundError(f"No Common Voice train.tsv/test.tsv found below {data_dir}")


def prepare_dataset(archive: Path, data_dir: Path) -> Path:
    if not list(data_dir.rglob("train.tsv")):
        if not archive.exists():
            raise FileNotFoundError(f"Dataset archive does not exist: {archive}")
        print(f"Extracting {archive} to {data_dir}")
        extract_archive(archive, data_dir)
    return find_dataset_root(data_dir)


def read_rows(root: Path, split: str) -> list[dict[str, str]]:
    rows = []
    with (root / f"{split}.tsv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            path = root / "clips" / row["path"]
            sentence = row.get("sentence", "").strip()
            if path.exists() and sentence:
                rows.append({"path": str(path), "sentence": sentence})
    if not rows:
        raise ValueError(f"No usable rows in {root / (split + '.tsv')}")
    return rows


def make_vocab(rows: list[dict[str, str]]) -> tuple[dict[str, int], list[str]]:
    chars = sorted({char for row in rows for char in row["sentence"]})
    symbols = ["<pad>", "<bos>", "<eos>", "<unk>"] + chars
    return {symbol: index for index, symbol in enumerate(symbols)}, symbols


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(char, UNK) for char in text]


def load_audio(path: str) -> Tensor:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples.T.copy())
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)(audio)
    return audio.squeeze(0)


class CommonVoice(Dataset):
    def __init__(self, rows: list[dict[str, str]], vocab: dict[str, int], raw_audio: bool = False):
        self.rows = rows
        self.vocab = vocab
        self.raw_audio = raw_audio
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=80
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        audio = load_audio(row["path"])
        # With GPU preprocessing, workers return waveforms rather than features.
        features = audio if self.raw_audio else torch.log(self.mel(audio).clamp_min(1e-5)).transpose(0, 1)
        tokens = torch.tensor(encode(row["sentence"], self.vocab), dtype=torch.long)
        return {
            "features": features,
            "tokens": tokens,
            "text": row["sentence"],
        }


def collate(batch: list[dict[str, object]]) -> dict[str, object]:
    features = [item["features"] for item in batch]
    tokens = [item["tokens"] for item in batch]
    feature_lengths = torch.tensor([item.shape[0] for item in features], dtype=torch.long)
    ctc_lengths = torch.tensor([item.numel() for item in tokens], dtype=torch.long)
    padded_features = pad_sequence(features, batch_first=True)
    decoder_inputs = pad_sequence(
        [torch.cat((torch.tensor([BOS]), item)) for item in tokens],
        batch_first=True,
        padding_value=PAD,
    )
    decoder_targets = pad_sequence(
        [torch.cat((item, torch.tensor([EOS]))) for item in tokens],
        batch_first=True,
        padding_value=PAD,
    )
    return {
        "features": padded_features,
        "feature_lengths": feature_lengths,
        "ctc_targets": torch.cat(tokens),
        "ctc_lengths": ctc_lengths,
        "decoder_inputs": decoder_inputs,
        "decoder_targets": decoder_targets,
        "texts": [item["text"] for item in batch],
    }


_mel_transforms = {}


def prepare_features(batch: dict, device: torch.device, non_blocking: bool):
    features = batch["features"].to(device, non_blocking=non_blocking)
    if features.ndim == 3:
        return features, batch["feature_lengths"].to(device, non_blocking=non_blocking)
    # Waveform lengths remain on CPU for slicing; never pad before spectrograms.
    key = str(device)
    if key not in _mel_transforms:
        _mel_transforms[key] = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=80
        ).to(device)
    with torch.no_grad():
        clips = [
            _mel_transforms[key](wave[:length]).clamp_min(1e-5).log().T
            for wave, length in zip(features, batch["feature_lengths"].tolist())
        ]
    lengths = torch.tensor([clip.shape[0] for clip in clips], device=device)
    return pad_sequence(clips, batch_first=True), lengths


class SharedEncoderASR(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, layers: int = 4, heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.subsample = nn.Sequential(
            nn.Conv1d(80, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, heads, 4 * d_model, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, layers)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model, heads, 4 * d_model, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, layers)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.position = nn.Embedding(2048, d_model)
        self.ctc_head = nn.Linear(d_model, vocab_size)
        self.attention_head = nn.Linear(d_model, vocab_size)

    @staticmethod
    def lengths_after_subsample(lengths: Tensor) -> Tensor:
        return (lengths + 3) // 4

    def encode(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        memory = self.subsample(features.transpose(1, 2)).transpose(1, 2)
        encoded_lengths = self.lengths_after_subsample(lengths).clamp(max=memory.shape[1])
        positions = torch.arange(memory.shape[1], device=memory.device)
        memory = memory + self.position(positions).unsqueeze(0)
        padding_mask = positions.unsqueeze(0) >= encoded_lengths.unsqueeze(1)
        return self.encoder(memory, src_key_padding_mask=padding_mask), padding_mask

    def forward(self, features: Tensor, lengths: Tensor, decoder_inputs: Tensor) -> tuple[Tensor, Tensor]:
        memory, padding_mask = self.encode(features, lengths)
        ctc_logits = self.ctc_head(memory)
        positions = torch.arange(decoder_inputs.shape[1], device=features.device)
        target = self.embedding(decoder_inputs) + self.position(positions).unsqueeze(0)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            decoder_inputs.shape[1], device=features.device
        )
        decoder_padding = decoder_inputs.eq(PAD)
        decoded = self.decoder(
            target, memory, tgt_mask=causal_mask, tgt_key_padding_mask=decoder_padding,
            memory_key_padding_mask=padding_mask,
        )
        return ctc_logits, self.attention_head(decoded)

    @torch.inference_mode()
    def decode(self, features: Tensor, lengths: Tensor, max_tokens: int = 128) -> tuple[list[str], list[str]]:
        memory, padding_mask = self.encode(features, lengths)
        ctc_text = self.ctc_decode(self.ctc_head(memory), padding_mask)
        batch_size = features.shape[0]
        output = torch.full((batch_size, 1), BOS, dtype=torch.long, device=features.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=features.device)
        for _ in range(max_tokens):
            positions = torch.arange(output.shape[1], device=features.device)
            target = self.embedding(output) + self.position(positions).unsqueeze(0)
            mask = nn.Transformer.generate_square_subsequent_mask(output.shape[1], device=features.device)
            decoded = self.decoder(target, memory, tgt_mask=mask, memory_key_padding_mask=padding_mask)
            next_token = self.attention_head(decoded[:, -1]).argmax(-1)
            next_token = torch.where(finished, torch.full_like(next_token, EOS), next_token)
            output = torch.cat((output, next_token[:, None]), dim=1)
            finished |= next_token.eq(EOS)
            if finished.all():
                break
        return ctc_text, self.ids_to_text(output[:, 1:])

    def ctc_decode(self, logits: Tensor, padding_mask: Tensor) -> list[str]:
        ids = logits.argmax(-1)
        results = []
        for row, mask in zip(ids, padding_mask):
            previous = -1
            output = []
            for token in row[~mask].tolist():
                if token != previous and token != PAD:
                    output.append(token)
                previous = token
            results.append(output)
        return self.ids_to_text(results)

    def ids_to_text(self, ids: Tensor | list[list[int]]) -> list[str]:
        if isinstance(ids, Tensor):
            ids = ids.tolist()
        return ["".join(self.symbols[token] for token in row if token >= 4) for row in ids]


def evaluate(model: SharedEncoderASR, loader: DataLoader, device: torch.device, symbols: list[str], run, trained_heads: tuple[str, ...]) -> None:
    model.symbols = symbols
    references, ctc_predictions, attention_predictions = [], [], []
    model.eval()
    for batch in loader:
        features = batch["features"].to(device, non_blocking=loader.pin_memory)
        lengths = batch["feature_lengths"].to(device, non_blocking=loader.pin_memory)
        ctc, attention = model.decode(features, lengths)
        references.extend(batch["texts"])
        ctc_predictions.extend(ctc)
        attention_predictions.extend(attention)
    # Only report heads trained in this experiment.
    metrics = {"eval/samples": len(references)}
    if "ctc" in trained_heads:
        metrics["eval/ctc_wer"] = wer(references, ctc_predictions)
    if "attention" in trained_heads:
        metrics["eval/attention_wer"] = wer(references, attention_predictions)
    run.log(metrics)
    run.summary.update(metrics)
    print(metrics)
    run.log({"eval/examples": wandb.Table(
        columns=["reference", "ctc", "attention"],
        data=list(zip(references, ctc_predictions, attention_predictions))[:10],
    )})
    for reference, ctc, attention in list(zip(references, ctc_predictions, attention_predictions))[:10]:
        print(f"REF: {reference}\nCTC: {ctc}\nATTENTION: {attention}\n")


def prepare_loaders(params: dict) -> tuple:
    """Use the same seed, vocabulary and data split in each experiment."""
    random.seed(params["seed"])
    torch.manual_seed(params["seed"])

    root = prepare_dataset(params["data_archive"], params["data_dir"])
    train_rows, test_rows = read_rows(root, "train"), read_rows(root, "test")[: params["eval_samples"]]
    vocab, symbols = make_vocab(train_rows)
    loader_options = {
        "num_workers": params.get("num_workers", 0),
        "pin_memory": params.get("pin_memory", False),
    }
    if loader_options["num_workers"] > 0:
        # Workers start after GPU initialization: never fork a ROCm process.
        loader_options.update(
            multiprocessing_context="spawn",
            prefetch_factor=params.get("prefetch_factor", 2),
            persistent_workers=params.get("persistent_workers", False),
        )
    # Separate worker seeds from sampling so persistent worker reuse cannot
    # change the shuffle sequence across epochs. Sampling uses the global RNG.
    train_generator = torch.Generator().manual_seed(params["seed"])
    test_generator = torch.Generator().manual_seed(params["seed"] + 1)
    train_dataset = CommonVoice(train_rows, vocab, raw_audio=params.get("gpu_log_mel", False))
    train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], sampler=RandomSampler(train_dataset), collate_fn=collate, generator=train_generator, **loader_options)
    test_loader = DataLoader(CommonVoice(test_rows, vocab), batch_size=params["batch_size"], shuffle=False, collate_fn=collate, generator=test_generator, **loader_options)

    return train_loader, test_loader, vocab, symbols


def training_batches(loader: DataLoader):
    """Repeat the training data until the experiment reaches its step budget."""
    while True:
        yield from loader


def update_parameters(loss: Tensor, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def save_checkpoint(
    name: str, model: nn.Module, vocab: dict, symbols: list[str], params: dict,
    optimizer=None, step: int = 0,
) -> None:
    output = params["output_dir"] / f"{name}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.tmp")
    torch.save({
        "model": model.state_dict(), "vocab": vocab, "symbols": symbols,
        "params": params, "step": step,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
    }, temporary)
    temporary.replace(output)
    print(f"Saved checkpoint to {output}")


def experiment_ctc_only(overrides: dict | None = None) -> None:
    """Train ctc only from random initialization."""
    params = {
        "data_archive": DEFAULT_ARCHIVE,
        "data_dir": DEFAULT_DATA_DIR,
        "output_dir": SCRIPT_DIR / "experiments",
        "max_steps": 2011,  # One epoch: 8,044 training examples / batch size 4.
        "batch_size": 4,
        "num_workers": 0,
        "prefetch_factor": 2,  # Used only with workers.
        "persistent_workers": False,
        "pin_memory": False,
        "eval_samples": 100,
        "learning_rate": 3e-4,
        "d_model": 256,
        "layers": 4,
        "heads": 4,
        "seed": 42,
        "wandb_project": "welsh-asr",
        "wandb_mode": "online",
        "device": "cpu",  # Change to "cuda" in a GPU cluster Condor job.
    }
    params["ctc_weight"] = 1.0
    params.update(overrides or {})
    with wandb.init(
        project=params["wandb_project"],
        name="ctc_only",
        job_type="ctc_only",
        mode=params["wandb_mode"],
        config={key: str(value) if isinstance(value, Path) else value
                for key, value in params.items()},
    ) as run:
        print("\nExperiment: ctc_only")
        train_loader, test_loader, vocab, symbols = prepare_loaders(params)
        if params.get("epochs"):
            params["max_steps"] = params["epochs"] * len(train_loader)
            run.config.update({"max_steps": params["max_steps"]}, allow_val_change=True)
        device = torch.device(params["device"])
        model = SharedEncoderASR(
            len(vocab), params["d_model"], params["layers"], params["heads"]
        ).to(device)
        model.symbols = symbols
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
        ctc_loss = nn.CTCLoss(blank=PAD, zero_infinity=True)
        batches = training_batches(train_loader)
        model.train()
        for step in range(1, params["max_steps"] + 1):
            batch = next(batches)
            features, lengths = prepare_features(batch, device, train_loader.pin_memory)
            ctc_targets, ctc_lengths = batch["ctc_targets"].to(device, non_blocking=train_loader.pin_memory), batch["ctc_lengths"].to(device, non_blocking=train_loader.pin_memory)
            memory, padding_mask = model.encode(features, lengths)
            ctc_logits = model.ctc_head(memory)
            encoded_lengths = model.lengths_after_subsample(lengths).clamp(max=ctc_logits.shape[1])
            ctc_value = ctc_loss(ctc_logits.log_softmax(-1).transpose(0, 1), ctc_targets, encoded_lengths, ctc_lengths)
            loss = ctc_value
            update_parameters(loss, model, optimizer)
            if params.get("checkpoint_every") and step % params["checkpoint_every"] == 0:
                save_checkpoint(f"ctc_only_step_{step}", model, vocab, symbols, params, optimizer, step)
            run.log({"train/loss": loss.item(), "train/step": step, "train/ctc_loss": ctc_value.item()}, step=step)
            if step == 1 or step % 10 == 0:
                print(f"step {step}/{params['max_steps']} loss={loss.item():.4f}")

        save_checkpoint("ctc_only", model, vocab, symbols, params, optimizer, step)
        evaluation_device = torch.device(params.get("eval_device", params["device"]))
        model.to(evaluation_device)
        evaluate(model, test_loader, evaluation_device, symbols, run, ("ctc",))



def experiment_attention_only(overrides: dict | None = None) -> None:
    """Train attention only from random initialization."""
    params = {
        "data_archive": DEFAULT_ARCHIVE,
        "data_dir": DEFAULT_DATA_DIR,
        "output_dir": SCRIPT_DIR / "experiments",
        "max_steps": 2011,  # One epoch: 8,044 training examples / batch size 4.
        "batch_size": 4,
        "num_workers": 0,
        "prefetch_factor": 2,  # Used only with workers.
        "persistent_workers": False,
        "pin_memory": False,
        "eval_samples": 100,
        "learning_rate": 3e-4,
        "d_model": 256,
        "layers": 4,
        "heads": 4,
        "seed": 42,
        "wandb_project": "welsh-asr",
        "wandb_mode": "online",
        "device": "cpu",  # Change to "cuda" in a GPU cluster Condor job.
    }
    params["ctc_weight"] = 0.0
    params.update(overrides or {})
    with wandb.init(
        project=params["wandb_project"],
        name="attention_only",
        job_type="attention_only",
        mode=params["wandb_mode"],
        config={key: str(value) if isinstance(value, Path) else value
                for key, value in params.items()},
    ) as run:
        print("\nExperiment: attention_only")
        train_loader, test_loader, vocab, symbols = prepare_loaders(params)
        if params.get("epochs"):
            params["max_steps"] = params["epochs"] * len(train_loader)
            run.config.update({"max_steps": params["max_steps"]}, allow_val_change=True)
        device = torch.device(params["device"])
        model = SharedEncoderASR(
            len(vocab), params["d_model"], params["layers"], params["heads"]
        ).to(device)
        model.symbols = symbols
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
        attention_loss = nn.CrossEntropyLoss(ignore_index=PAD)
        batches = training_batches(train_loader)
        model.train()
        for step in range(1, params["max_steps"] + 1):
            batch = next(batches)
            features, lengths = prepare_features(batch, device, train_loader.pin_memory)
            decoder_inputs, decoder_targets = batch["decoder_inputs"].to(device, non_blocking=train_loader.pin_memory), batch["decoder_targets"].to(device, non_blocking=train_loader.pin_memory)
            ctc_logits, attention_logits = model(features, lengths, decoder_inputs)
            attention_value = attention_loss(attention_logits.reshape(-1, len(vocab)), decoder_targets.reshape(-1))
            loss = attention_value
            update_parameters(loss, model, optimizer)
            if params.get("checkpoint_every") and step % params["checkpoint_every"] == 0:
                save_checkpoint(f"attention_only_step_{step}", model, vocab, symbols, params, optimizer, step)
            run.log({"train/loss": loss.item(), "train/step": step, "train/attention_loss": attention_value.item()}, step=step)
            if step == 1 or step % 10 == 0:
                print(f"step {step}/{params['max_steps']} loss={loss.item():.4f}")

        save_checkpoint("attention_only", model, vocab, symbols, params, optimizer, step)
        evaluation_device = torch.device(params.get("eval_device", params["device"]))
        model.to(evaluation_device)
        evaluate(model, test_loader, evaluation_device, symbols, run, ("attention",))



def experiment_joint_training(overrides: dict | None = None) -> None:
    """Train joint training from random initialization."""
    params = {
        "data_archive": DEFAULT_ARCHIVE,
        "data_dir": DEFAULT_DATA_DIR,
        "output_dir": SCRIPT_DIR / "experiments",
        "max_steps": 2011,  # One epoch: 8,044 training examples / batch size 4.
        "batch_size": 4,
        "num_workers": 0,
        "prefetch_factor": 2,  # Used only with workers.
        "persistent_workers": False,
        "pin_memory": False,
        "eval_samples": 100,
        "learning_rate": 3e-4,
        "d_model": 256,
        "layers": 4,
        "heads": 4,
        "seed": 42,
        "wandb_project": "welsh-asr",
        "wandb_mode": "online",
        "device": "cpu",  # Change to "cuda" in a GPU cluster Condor job.
    }
    params["ctc_weight"] = 0.5
    params.update(overrides or {})
    with wandb.init(
        project=params["wandb_project"],
        name="joint_training",
        job_type="joint_training",
        mode=params["wandb_mode"],
        config={key: str(value) if isinstance(value, Path) else value
                for key, value in params.items()},
    ) as run:
        print("\nExperiment: joint_training")
        train_loader, test_loader, vocab, symbols = prepare_loaders(params)
        if params.get("epochs"):
            params["max_steps"] = params["epochs"] * len(train_loader)
            run.config.update({"max_steps": params["max_steps"]}, allow_val_change=True)
        device = torch.device(params["device"])
        model = SharedEncoderASR(
            len(vocab), params["d_model"], params["layers"], params["heads"]
        ).to(device)
        model.symbols = symbols
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
        ctc_loss = nn.CTCLoss(blank=PAD, zero_infinity=True)
        attention_loss = nn.CrossEntropyLoss(ignore_index=PAD)
        batches = training_batches(train_loader)
        model.train()
        for step in range(1, params["max_steps"] + 1):
            batch = next(batches)
            features, lengths = prepare_features(batch, device, train_loader.pin_memory)
            ctc_targets, ctc_lengths = batch["ctc_targets"].to(device, non_blocking=train_loader.pin_memory), batch["ctc_lengths"].to(device, non_blocking=train_loader.pin_memory)
            decoder_inputs, decoder_targets = batch["decoder_inputs"].to(device, non_blocking=train_loader.pin_memory), batch["decoder_targets"].to(device, non_blocking=train_loader.pin_memory)
            ctc_logits, attention_logits = model(features, lengths, decoder_inputs)
            encoded_lengths = model.lengths_after_subsample(lengths).clamp(max=ctc_logits.shape[1])
            ctc_value = ctc_loss(ctc_logits.log_softmax(-1).transpose(0, 1), ctc_targets, encoded_lengths, ctc_lengths)
            attention_value = attention_loss(attention_logits.reshape(-1, len(vocab)), decoder_targets.reshape(-1))
            weight = params["ctc_weight"]
            loss = weight * ctc_value + (1 - weight) * attention_value
            update_parameters(loss, model, optimizer)
            if params.get("checkpoint_every") and step % params["checkpoint_every"] == 0:
                save_checkpoint(f"joint_training_step_{step}", model, vocab, symbols, params, optimizer, step)
            run.log({"train/loss": loss.item(), "train/step": step, "train/ctc_loss": ctc_value.item(), "train/attention_loss": attention_value.item()}, step=step)
            if step == 1 or step % 10 == 0:
                print(f"step {step}/{params['max_steps']} loss={loss.item():.4f} ctc={ctc_value.item():.4f} attention={attention_value.item():.4f}")

        save_checkpoint("joint_training", model, vocab, symbols, params, optimizer, step)
        evaluation_device = torch.device(params.get("eval_device", params["device"]))
        model.to(evaluation_device)
        evaluate(model, test_loader, evaluation_device, symbols, run, ("ctc", "attention"))



if __name__ == "__main__":
    # Choose runs here. Edit each function\'s params dictionary above.
    experiment_ctc_only()
    experiment_attention_only()
    experiment_joint_training()
