"""Compare encoder training signals using the Welsh character CTC recipe."""
import argparse
import copy
import json
import math
import random
from functools import lru_cache

import torch
import wandb
from torch.nn import functional as F
from rapidfuzz.distance import Levenshtein

from src.data.audio import AudioDataset
from src.training.welsh_ctc import (
    OUTPUT, PARAMS as TRAIN, SPEC_AUGMENT, asr, recipe, spm, character_tokenizer,
)
from src.models.character_decoder import PARAMS as DECODER, Transformer

PARAMS = {**TRAIN, "seed": 0, "attention_ctc_weight": 0., "joint_ctc_weight": 0.5}
ROOT = OUTPUT / "end-to-end"


def new_model(device, blank, weight=0.5, max_tokens=256):
    # The same seed and construction order reproduce the CTC encoder initialization.
    torch.manual_seed(PARAMS["seed"])
    random.seed(PARAMS["seed"])
    model = recipe.build_model(argparse.Namespace(**PARAMS), blank, device)
    if weight < 1:
        model.attention = Transformer(blank, max_tokens).to(device)
    return model


def encode(model, mel, wav, sizes, rng=None):
    x = mel(wav).clamp_min(1e-5).log().transpose(1, 2)
    lengths = recipe.mel_lens_from(sizes)
    x = recipe.norm_mel(x, lengths)
    if rng is not None:
        x = recipe.spec_augment(x, rng, **SPEC_AUGMENT)
    return model.encoder(model.subsample(x), lengths)


def training_loss(model, mel, batch, weight, rng):
    BLANK = model.blank
    BOS, EOS, PAD = BLANK+1, BLANK+2, BLANK+3
    wav, sizes, targets, counts = batch
    seqs = [F.pad(t, (1, 1)) for t in targets.split(counts.tolist())]
    for seq in seqs:
        seq[0], seq[-1] = BOS, EOS
    tokens = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=PAD)
    device = model.out.weight.device
    tokens = tokens.to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        states, lengths = encode(model, mel, wav.to(device), sizes.to(device), rng)
        if weight < 1:
            logits = model.attention(states, lengths, tokens[:, :-1])
        if weight:
            ctc_logits = model.out(states)
    stats = {}
    attention = 0.
    if weight < 1:
        attention = F.cross_entropy(logits.float().transpose(1, 2), tokens[:, 1:], ignore_index=PAD)
        stats["train/attention_loss"] = attention.detach()
    if weight == 0:
        return attention, stats
    ctc = F.ctc_loss(ctc_logits.float().log_softmax(-1).transpose(0, 1), targets.to(device),
                     lengths, counts.to(device), blank=BLANK, zero_infinity=True)
    stats["train/ctc_loss"] = ctc.detach()
    return (1-weight)*attention + weight*ctc, stats


@lru_cache
def welsh_tokenizer():
    path = OUTPUT / "welsh_char.model"
    if not path.exists():
        root = asr.find_dataset_root(asr.DEFAULT_DATA_DIR)
        path = character_tokenizer(asr.read_rows(root, "train"))
    return spm.SentencePieceProcessor(model_file=str(path))


def dataset(split):
    sp = welsh_tokenizer()
    rows = asr.read_rows(asr.find_dataset_root(asr.DEFAULT_DATA_DIR), split)
    items = [(r["path"], sp.encode(r["sentence"].lower())) for r in rows]
    durations = [recipe.sf.info(path).duration for path, _ in items]
    return rows, AudioDataset(items), durations


def loader(data, groups):
    return torch.utils.data.DataLoader(data, batch_sampler=groups, collate_fn=recipe.collate,
        num_workers=PARAMS["workers"], pin_memory=True, multiprocessing_context="spawn")


@torch.no_grad()
def evaluate(model, mel, split_data, weight, path=None, *, tokenizer):
    model.eval()
    if weight < 1:
        decoder = copy.deepcopy(model.attention).cpu()
    rows, data, durations = split_data
    indices = list(range(len(rows)))
    if path is None:
        indices = random.Random(1234).sample(indices, PARAMS["eval_utts"])
    indices.sort(key=durations.__getitem__)
    groups = [indices[i:i+16] for i in range(0, len(indices), 16)]
    results = []
    for ids, (wav, sizes, _, _) in zip(groups, loader(data, groups)):
        states, lengths = encode(model, mel, wav.cuda(), sizes.cuda())
        if weight < 1:
            attention = decoder.generate(states.cpu(), lengths.cpu())
        if weight:
            ctc = recipe.greedy_ctc_decode(model.out(states), model.blank)
        for j, i in enumerate(ids):
            entry = dict(reference=rows[i]["sentence"].lower())
            if weight < 1:
                entry["attention"] = tokenizer.decode(attention[j])
            if weight:
                entry["ctc"] = tokenizer.decode(ctc[j])
            results.append(entry)
    if path:
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in results))
    scores = {}
    for name in results[0].keys() - {"reference"}:
        pairs = [(r["reference"], r[name]) for r in results]
        scores[name+"_wer"] = recipe.word_wer(pairs)
        scores[name+"_cer"] = sum(Levenshtein.distance(a,b) for a,b in pairs)/sum(len(a) for a,b in pairs)
    return scores


def fit(name, weight, *, root=ROOT, tokenizer=None, get_data=dataset, corpus="welsh",
        splits=("dev","test"), max_tokens=256):
    if tokenizer is None:
        tokenizer = welsh_tokenizer()
    p = PARAMS
    folder = root / name
    primary = "ctc_wer" if weight == 1 else "attention_wer"
    folder.mkdir(parents=True, exist_ok=True)
    config = {**p, "run_name": name, "ctc_weight": weight, "specaugment": SPEC_AUGMENT,
              "decoder": {k: DECODER[k] for k in ("width","layers","heads","dropout")}}
    if corpus != "welsh":
        config.update(corpus=corpus, max_tokens=max_tokens, vocabulary=tokenizer.get_piece_size())
    with wandb.init(project="welsh-asr", name=corpus+"-scratch-"+name, mode="online",
                    config=config, job_type="end-to-end") as run:
        _, data, durations = get_data("train")
        dev = get_data("dev")
        model = new_model("cuda", tokenizer.get_piece_size(), weight, max_tokens)
        mel = recipe.torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=p["peak_lr"], betas=(.9,.98),
                                      eps=1e-9, weight_decay=.01)
        schedule = math.ceil(sum(durations)/p["batch_seconds"])*p["epochs"]
        rng = random.Random(0)
        best, step = math.inf, 0
        first_epoch = 1
        if (folder / "latest.pt").exists():
            saved = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
            assert saved["config"] == config
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            step = saved["step"]
            first_epoch = saved["epoch"] + 1
            print("Resuming after step", step, flush=True)
            scores = evaluate(model, mel, dev, weight, tokenizer=tokenizer)
            print(name, saved["epoch"], scores, flush=True)
            run.log({"epoch": saved["epoch"], "step": step, **{"dev/"+k:v for k,v in scores.items()}})
            best = scores[primary]
            if not (folder / "best.pt").exists():
                torch.save(saved, folder / "best.pt")
            if "augmentation_rng" in saved:
                rng.setstate(saved["augmentation_rng"])
            else:
                rng.seed(step)
            del saved
        for epoch in range(first_epoch, p["epochs"]+1):
            model.train()
            groups = recipe.make_batches(durations, p["batch_seconds"], p["max_batch"], seed=999+epoch)
            print(name, epoch, len(groups), "batches", flush=True)
            for batch in loader(data, groups):
                lr = recipe.lr_at(step, p["peak_lr"], p["warmup"], schedule, p["min_lr"])
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                cost, stats = training_loss(model, mel, batch, weight, rng)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                step += 1
                if step in (1,10) or step % p["log_every"] == 0:
                    print(step, cost.item(), lr, flush=True)
                    run.log({**stats, "train/loss": cost.item(), "train/lr": lr, "step": step})
            saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                         epoch=epoch, step=step, config=config, augmentation_rng=rng.getstate())
            torch.save(saved, folder / "latest.tmp")
            (folder / "latest.tmp").replace(folder / "latest.pt")
            scores = evaluate(model, mel, dev, weight, tokenizer=tokenizer)
            print(name, epoch, scores, flush=True)
            run.log({"epoch":epoch, **{"dev/"+k:v for k,v in scores.items()}})
            if scores[primary] < best:
                best = scores[primary]
                torch.save(saved, folder / "best.pt")
        for split in splits:
            scores = evaluate(model, mel, get_data(split), weight, folder / (split+".jsonl"), tokenizer=tokenizer)
            print(name, split, scores, flush=True)
            run.log({"full/"+split+"_"+k:v for k,v in scores.items()})
            (folder / (split+".json")).write_text(json.dumps(scores, indent=2))
