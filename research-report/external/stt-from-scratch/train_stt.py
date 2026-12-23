"""Train the small Conformer-CTC STT model from scratch on LibriSpeech (C: SSD copy only).

Run (real):   py -3.12 train_stt.py --sets train-clean-100 train-clean-360 --epochs 40
Smoke test:   py -3.12 train_stt.py --smoke
Resume:       py -3.12 train_stt.py --sets ... --epochs 40 --resume
Pause:        create C:\\Users\\stavi\\Projects\\stt-scratch\\pause_stt.flag (saves at the end of the step and exits)

GPU 0 (RTX 4060) only. CUDA_VISIBLE_DEVICES is set BEFORE torch is imported and the device name is
asserted, so this file can never touch the RTX 5070 (GPU 1, LM 4 / Stavion's gaming card).
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'          # MUST be before torch
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')

import argparse
import glob
import json
import math
import random
import sys
import time

# stdout is cp1252 when the run is launched detached: stray U+2047 etc. would crash log().
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import sentencepiece as spm
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from stt_model import ConformerCTC, count_params, conv_out_len, greedy_ctc_decode

ROOT = r"C:\Users\stavi\Projects\stt-scratch"
DATA = os.path.join(ROOT, "data", "LibriSpeech")
CODE = os.path.join(ROOT, "code")
LOGS = os.path.join(ROOT, "logs")
RUNS = os.path.join(ROOT, "runs")
LOG = os.path.join(LOGS, "train_stt.log")
PAUSE_FLAG = os.path.join(ROOT, "pause_stt.flag")
SPM_MODEL = os.path.join(CODE, "stt_sp256.model")
DUR_CACHE = os.path.join(LOGS, "durations.json")

SAMPLE_RATE = 16000
HOP = 160
N_MELS = 80
N_FFT = 400           # 25 ms
VOCAB_PIECES = 256


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=["train-clean-100"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-seconds", type=float, default=180.0)
    p.add_argument("--max-batch", type=int, default=48)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--layers", type=int, default=14)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn", type=int, default=1024)
    p.add_argument("--peak-lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=3000)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--eval-utts", type=int, default=300)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--run-name", default="stt_v1")
    return p.parse_args()


def read_transcripts(root):
    trans = {}
    for tf in glob.glob(os.path.join(root, "*", "*", "*.trans.txt")):
        with open(tf, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 1)
                if len(parts) < 2:
                    continue
                trans[parts[0]] = parts[1].lower()
    return trans


def build_manifest(sets, sp):
    """[(flac_path, [token ids])] over the given LibriSpeech subsets (C: SSD copy)."""
    items = []
    for s in sets:
        root = os.path.join(DATA, s)
        if not os.path.isdir(root):
            raise SystemExit(f"missing data folder {root}")
        trans = read_transcripts(root)
        files = sorted(glob.glob(os.path.join(root, "*", "*", "*.flac")))
        kept = 0
        for f in files:
            uid = os.path.basename(f)[:-5]
            text = trans.get(uid)
            if not text:
                continue
            ids = sp.encode(text)
            if not ids:
                continue
            items.append((f, ids))
            kept += 1
        log(f"manifest {s}: {kept}/{len(files)} utterances")
    return items


def load_durations(items):
    cache = {}
    if os.path.exists(DUR_CACHE):
        try:
            with open(DUR_CACHE, "r", encoding="utf-8") as fh:
                cache = json.load(fh)
        except Exception:
            cache = {}
    durs = []
    missing = 0
    for path, _ in items:
        d = cache.get(path)
        if d is None:
            info = sf.info(path)
            d = info.frames / float(info.samplerate)
            cache[path] = d
            missing += 1
        durs.append(float(d))
    if missing:
        with open(DUR_CACHE, "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
        log(f"durations: {missing} new files measured, cache now {len(cache)}")
    return durs


def make_batches(durs, batch_seconds, max_bs, seed):
    """Length-bucketed batches: sort by duration, fill to batch_seconds, then shuffle."""
    idx = list(range(len(durs)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    idx.sort(key=lambda i: durs[i], reverse=True)
    batches, cur, tot = [], [], 0.0
    for i in idx:
        d = durs[i]
        if cur and (tot + d > batch_seconds or len(cur) >= max_bs):
            batches.append(cur)
            cur, tot = [], 0.0
        cur.append(i)
        tot += d
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


class AudioDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, ids = self.items[idx]
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return torch.from_numpy(wav), torch.tensor(ids, dtype=torch.long)


def collate(batch):
    wavs, tgts = zip(*batch)
    lens = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    padded = torch.zeros(len(wavs), int(lens.max()))
    for i, w in enumerate(wavs):
        padded[i, : w.numel()] = w
    tgt_lens = torch.tensor([t.numel() for t in tgts], dtype=torch.long)
    return padded, lens, torch.cat(list(tgts)), tgt_lens


def sub_len(n):
    """Length after the model's 4x subsampling."""
    return conv_out_len(n)


def spec_augment(mel, rng, freq_masks=2, freq_width=27, time_masks=2, time_frac=0.05):
    b, t, fd = mel.shape
    for i in range(b):
        for _ in range(freq_masks):
            w = rng.randint(0, freq_width)
            f0 = rng.randint(0, max(0, fd - w))
            mel[i, :, f0:f0 + w] = 0.0
        for _ in range(time_masks):
            w = rng.randint(0, max(1, int(t * time_frac)))
            t0 = rng.randint(0, max(0, t - w))
            mel[i, t0:t0 + w, :] = 0.0
    return mel


def lr_at(step, peak, warmup, total, min_lr):
    if step < warmup:
        return peak * float(step + 1) / float(warmup)
    frac = (step - warmup) / float(max(1, total - warmup))
    frac = min(1.0, frac)
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * frac))


def edit_distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def word_wer(pairs):
    errs = tot = 0
    for ref, hyp in pairs:
        rw, hw = ref.split(), hyp.split()
        tot += len(rw)
        errs += edit_distance(rw, hw)
    return errs / float(max(1, tot))


def build_model(args, vocab_pieces, device):
    model = ConformerCTC(
        vocab_size=vocab_pieces,
        n_mels=N_MELS,
        d_model=args.d_model,
        num_heads=args.heads,
        ffn_dim=args.ffn,
        num_layers=args.layers,
        kernel_size=31,
        dropout=0.1,
    ).to(device)
    return model


def norm_mel(mel, lens=None):
    """Per-utterance mean/variance normalisation over time, per mel bin (mel is (B,T,F) log-mel).

    lens = valid frame counts, so the zero-padded tail does not pollute the statistics.
    """
    if lens is None:
        mu = mel.mean(dim=1, keepdim=True)
        var = mel.var(dim=1, unbiased=False, keepdim=True)
    else:
        mask = (torch.arange(mel.size(1), device=mel.device)[None, :]
                < lens[:, None]).to(mel.dtype).unsqueeze(-1)
        n = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (mel * mask).sum(dim=1, keepdim=True) / n
        var = (((mel - mu) ** 2) * mask).sum(dim=1, keepdim=True) / n
    sd = var.clamp(min=1e-10).sqrt().clamp(min=1e-5)
    return (mel - mu) / sd


def mel_lens_from(lens):
    m = torch.div(lens, HOP, rounding_mode="floor") + 1      # frames (center=True)
    m = torch.div(m + 1, 2, rounding_mode="floor")            # conv 1
    m = torch.div(m + 1, 2, rounding_mode="floor")            # conv 2
    return m


@torch.no_grad()
def evaluate(model, mel_tf, items, durs, sp, device, blank, max_utts, tag, log_examples=True):
    model.eval()
    rng = random.Random(1234)
    idx = list(range(len(items)))
    if len(idx) > max_utts:
        idx = rng.sample(idx, max_utts)
    idx.sort(key=lambda i: durs[i])
    pairs = []
    shown = 0
    for start in range(0, len(idx), 16):
        chunk = idx[start:start + 16]
        wavs, tgts = [], []
        for i in chunk:
            path, ids = items[i]
            wav, sr = sf.read(path, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wavs.append(torch.from_numpy(wav))
            tgts.append(ids)
        lens = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
        pad = torch.zeros(len(wavs), int(lens.max()))
        for k, w in enumerate(wavs):
            pad[k, : w.numel()] = w
        wav_g = pad.to(device)
        lens_g = lens.to(device)
        mel = mel_tf(wav_g)                                   # (B, F, T)
        mel = torch.log(mel.clamp(min=1e-5)).transpose(1, 2)   # (B, T, F)
        out_lens = mel_lens_from(lens_g)
        mel = norm_mel(mel, out_lens)
        logp = model(mel, out_lens)
        hyps = greedy_ctc_decode(logp.float().cpu(), blank)
        for ids, hyp_ids in zip(tgts, hyps):
            ref = sp.decode(list(ids))
            hyp = sp.decode(list(hyp_ids))
            pairs.append((ref, hyp))
            if log_examples and shown < 3:
                log(f"  [{tag}] ref: {ref}")
                log(f"  [{tag}] hyp: {hyp}")
                shown += 1
    wer = word_wer(pairs)
    model.train()
    return wer


def save_ckpt(path, model, opt, scaler, step, epoch, best_wer, args):
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(),
        "optim": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "epoch": epoch,
        "best_wer": best_wer,
        "args": {k: v for k, v in vars(args).items()},
    }, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    os.makedirs(LOGS, exist_ok=True)
    if not os.path.exists(SPM_MODEL):
        raise SystemExit(f"missing tokenizer {SPM_MODEL}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    dev_name = torch.cuda.get_device_name(0)
    if "RTX 4060" not in dev_name and not torch.version.hip:
        raise SystemExit(f"refusing to run: device 0 is {dev_name}, expected RTX 4060")
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    random.seed(0)

    sp = spm.SentencePieceProcessor(model_file=SPM_MODEL)
    vocab_pieces = sp.get_piece_size()
    blank = vocab_pieces
    sets = ["train-clean-100"] if args.smoke else list(args.sets)

    items = build_manifest(sets, sp)
    durs = load_durations(items)
    audio_h = sum(durs) / 3600.0

    dev_items = build_manifest(["dev-clean"], sp)
    dev_durs = load_durations(dev_items)
    devo_items = build_manifest(["dev-other"], sp)
    devo_durs = load_durations(devo_items)

    model = build_model(args, vocab_pieces, device)
    n_params = count_params(model)
    log(f"=== start smoke={args.smoke} sets={sets} utts={len(items)} audio={audio_h:.1f} h "
        f"params={n_params/1e6:.2f}M device={dev_name} layers={args.layers} d_model={args.d_model}")

    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP,
        f_min=0.0, f_max=8000.0, n_mels=N_MELS, power=2.0, center=True,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.peak_lr, betas=(0.9, 0.98),
                            eps=1e-9, weight_decay=0.01)
    # bf16 autocast (the RTX 4060 supports it) and no loss scaling: a DISABLED GradScaler
    # keeps the checkpoint code (state_dict / scale / unscale_ / step) working unchanged.
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        autocast = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        autocast = lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)

    ckpt_dir = os.path.join(RUNS, "stt_smoke" if args.smoke else args.run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    latest = os.path.join(ckpt_dir, "latest.pt")
    best = os.path.join(ckpt_dir, "best.pt")

    est_steps_per_epoch = max(1, int(math.ceil(sum(durs) / args.batch_seconds)))
    total_steps = 200 if args.smoke else est_steps_per_epoch * args.epochs

    step = 0
    start_epoch = 0
    best_wer = 99.0
    if args.resume and os.path.exists(latest):
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        if ck.get("scaler") is not None:
            try:
                scaler.load_state_dict(ck["scaler"])
            except Exception:
                pass
        step = int(ck.get("step", 0))
        start_epoch = int(ck.get("epoch", 0))
        best_wer = float(ck.get("best_wer", 99.0))
        log(f"resumed from {latest}: step {step}, epoch {start_epoch}, best dev-clean WER {best_wer:.4f}")

    if os.path.exists(PAUSE_FLAG):
        log("pause flag present at start: not training")
        return 0

    loss_window = []
    step_t0 = time.time()
    loss_at = {}
    it = 0                # every batch attempted (guard window is measured in iterations)
    skipped = 0           # batches skipped because the loss was not finite
    nf_marks = []         # iteration numbers of the skipped batches, last 1000 only
    model.train()
    rng = random.Random(0)
    epoch = start_epoch

    while epoch < args.epochs:
        batches = make_batches(durs, args.batch_seconds, args.max_batch, seed=1000 + epoch)
        n_steps_epoch = len(batches)
        # A mid-epoch checkpoint must not replay already completed batches.
        completed_before_epoch = sum(
            len(make_batches(durs, args.batch_seconds, args.max_batch, seed=1000 + e))
            for e in range(epoch)
        )
        resume_batch = max(0, step - completed_before_epoch)
        log(f"epoch {epoch + 1}/{args.epochs}: {n_steps_epoch} steps, {audio_h:.1f} h audio")
        loader = torch.utils.data.DataLoader(
            AudioDataset(items), batch_sampler=batches[resume_batch:], collate_fn=collate,
            num_workers=args.workers, pin_memory=True,
            multiprocessing_context="spawn" if args.workers else None,
        )
        for wav, lens, tgt, tgt_lens in loader:
            if os.path.exists(PAUSE_FLAG):
                save_ckpt(latest, model, opt, scaler, step, epoch, best_wer, args)
                log(f"pause flag found: saved latest.pt at step {step} and exiting")
                return 0

            lr = lr_at(step, args.peak_lr, args.warmup, total_steps, args.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr

            wav = wav.to(device, non_blocking=True)
            lens = lens.to(device)
            tgt = tgt.to(device)
            tgt_lens = tgt_lens.to(device)

            mel = mel_tf(wav)                                   # (B, F, T)
            mel = torch.log(mel.clamp(min=1e-5)).transpose(1, 2)
            out_lens = mel_lens_from(lens).clamp(max=mel.size(1))
            mel = norm_mel(mel, out_lens)                       # per-utt mean/var, per mel bin
            mel = spec_augment(mel, rng)

            opt.zero_grad(set_to_none=True)
            with autocast():
                logits = model(mel, out_lens)
            logp = torch.log_softmax(logits.float(), dim=-1).transpose(0, 1)   # (T, B, V+1)
            loss = F.ctc_loss(logp, tgt, out_lens, tgt_lens, blank=blank,
                              reduction="mean", zero_infinity=True)

            # non-finite guard: never let a bad batch poison the weights
            it += 1
            lv = float(loss.detach())
            if not math.isfinite(lv):
                opt.zero_grad(set_to_none=True)
                skipped += 1
                nf_marks.append(it)
                while nf_marks and it - nf_marks[0] > 1000:
                    nf_marks.pop(0)
                log(f"NONFINITE iteration {it}: loss {lv}, optimizer step skipped "
                    f"({len(nf_marks)} in last 1000, {skipped} total)")
                if len(nf_marks) > 20:
                    msg = (f"ABORT: {len(nf_marks)} non-finite losses within "
                           f"1000 iterations (last at iteration {it}, step {step}): run diverging")
                    log(msg)
                    raise SystemExit(msg)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()

            loss_window.append(lv)
            step += 1
            if step in (1, 10, 50, 200):
                loss_at[step] = lv
                log(f"step {step} loss {lv:.4f} lr {lr:.3g} (marker)")

            if step % args.log_every == 0:
                dt = time.time() - step_t0
                sps = args.log_every / max(1e-6, dt)
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                log(f"step {step} loss {lv:.4f} lr {lr:.3g} {sps:.3f} steps/s "
                    f"({args.log_every} in {dt:.1f}s, peak_vram {peak_gb:.2f} GB)")
                loss_window = []
                step_t0 = time.time()

            if step % args.ckpt_every == 0:
                save_ckpt(latest, model, opt, scaler, step, epoch, best_wer, args)
                log(f"checkpoint latest.pt at step {step}")

            if args.smoke and step >= 200:
                break

        if args.smoke and step >= 200:
            break

        # end of epoch: save + confirm + dev WER
        save_ckpt(latest, model, opt, scaler, step, epoch, best_wer, args)
        ev_utts = 100 if args.smoke else args.eval_utts
        w_c = evaluate(model, mel_tf, dev_items, dev_durs, sp, device, blank, ev_utts, "dev-clean")
        w_o = evaluate(model, mel_tf, devo_items, devo_durs, sp, device, blank, ev_utts, "dev-other")
        log(f"EVAL epoch {epoch + 1} step {step}: dev-clean WER {w_c:.4f} | dev-other WER {w_o:.4f}")
        if w_c < best_wer:
            best_wer = w_c
            save_ckpt(best, model, opt, scaler, step, epoch, best_wer, args)
            log(f"new best dev-clean WER {w_c:.4f} -> best.pt")
        epoch += 1
        save_ckpt(latest, model, opt, scaler, step, epoch, best_wer, args)
        if getattr(args, "stop_after_epoch", None) is not None and epoch >= args.stop_after_epoch:
            log(f"Requested stop after epoch {epoch}; checkpoint can continue to {args.epochs} epochs")
            break

    if args.smoke:
        ev = 100
        log("smoke: one WER eval on 100 dev-clean utterances")
        w_c = evaluate(model, mel_tf, dev_items, dev_durs, sp, device, blank, ev, "smoke-dev-clean")
        log(f"SMOKE RESULT step {step}: dev-clean WER(100 utts) {w_c:.4f}")
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        peak_res = torch.cuda.max_memory_reserved() / 1e9
        log(f"SMOKE SUMMARY: device={dev_name} params={n_params/1e6:.2f}M "
            f"loss@10={loss_at.get(10, -1):.4f} loss@200={loss_at.get(200, -1):.4f} "
            f"peak_vram_alloc={peak_gb:.2f} GB peak_vram_reserved={peak_res:.2f} GB")
        log(f"SMOKE: steps_per_epoch(train-clean-100, batch {args.batch_seconds:.0f}s)={est_steps_per_epoch}")
    log(f"DONE at step {step} (epoch {epoch}), {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
