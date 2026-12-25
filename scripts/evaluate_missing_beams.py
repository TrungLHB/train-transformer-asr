"""Evaluate attention beam search and joint beam search with Bangor KenLM."""
import json
import math
import sys
import numpy as np
import torch
import wandb
from scripts.evaluate_bangor import DIR as BANGOR, normalize
sys.path.insert(0, str(BANGOR / "packages"))
import kenlm
from scripts.compare_welsh_decoders import metrics
from scripts.evaluate_joint_beam import PARAMS, extend
from src.training.conformer import ROOT, dataset, encode, new_model, recipe
from src.training.frozen_decoder import sp, BLANK, BOS, EOS, PAD

OUT = ROOT / "missing-beams"
SETTINGS = dict(beam=8, prebeam=16, alpha=0.5, beta=1.5, joint_ctc_weight=0.1)


def language_score(model, prefix):
    text = normalize(sp.decode(list(prefix)))
    if not text:
        return 0.
    # KenLM reports base-10 log probability, while the neural models use natural logs.
    return SETTINGS["alpha"] * model.score(text, bos=True, eos=True) * math.log(10) + SETTINGS["beta"] * len(text.split())


@torch.inference_mode()
def decode(model, state, length, logp, ctc_weight, lm):
    frames = logp[:int(length)].numpy().astype(np.float64)
    blank = np.cumsum(frames[:, BLANK])
    char = np.full(len(frames), -np.inf)
    active = [((), 0., blank, char)]
    finished = []
    memory = state.unsqueeze(0)
    cache = {(): 0.}
    for _ in range(min(PARAMS["max_tokens"], len(frames))):
        tokens = torch.tensor([[BOS, *b[0]] for b in active])
        logits = model.attention(memory.expand(len(active), -1, -1), length.expand(len(active)), tokens)[:, -1]
        logits[:, [BLANK, BOS, PAD]] = -torch.inf
        probs = logits.log_softmax(-1)
        next_beams = []
        for i, (prefix, att, pb, pc) in enumerate(active):
            lm_score = cache[prefix] if lm else 0.
            exact = np.logaddexp(pb[-1], pc[-1]) if ctc_weight else 0.
            finished.append((ctc_weight*exact + (1-ctc_weight)*(att+probs[i, EOS].item()) + lm_score, prefix))
            values, ids = probs[i, :BLANK].topk(SETTINGS["prebeam"])
            ids = ids.numpy()
            if ctc_weight:
                bs, cs, ps = extend(frames, pb, pc, prefix[-1] if prefix else None, ids)
            for j, tok in enumerate(ids):
                new_prefix = prefix+(int(tok),)
                a = att+values[j].item()
                if lm and new_prefix not in cache:
                    cache[new_prefix] = language_score(lm, new_prefix)
                ctc = ps[j] if ctc_weight else 0.
                score = ctc_weight*ctc + (1-ctc_weight)*a + (cache[new_prefix] if lm else 0.)
                next_beams.append((score, (new_prefix, a, bs[:,j] if ctc_weight else pb, cs[:,j] if ctc_weight else pc)))
        next_beams.sort(key=lambda x:x[0], reverse=True)
        active = [item for _, item in next_beams[:SETTINGS["beam"]]]
        if not active:
            break
    return sp.decode(list(max(finished, key=lambda x:x[0])[1]))


def evaluate(name, checkpoint, weight, use_lm):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    model = new_model("cpu", BLANK).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    mel = recipe.torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80)
    lm = kenlm.Model(str(BANGOR / "lm.bin")) if use_lm else None
    rows, data, durations = dataset("test")
    order = sorted(range(len(rows)), key=durations.__getitem__)
    path = folder / "test.jsonl"
    existing = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    with wandb.init(project="welsh-asr", name=name, mode="online", config={**SETTINGS, "ctc_weight":weight, "kenlm":use_lm}, job_type="evaluation") as run:
        with path.open("a") as out, torch.inference_mode():
            for start in range(0, len(order), 16):
                ids = order[start:start+16]
                if start+len(ids) <= len(existing):
                    continue
                wav, sizes, _, _ = recipe.collate([data[i] for i in ids])
                states, lengths = encode(model, mel, wav, sizes)
                logp = model.out(states).log_softmax(-1)
                for j, idx in enumerate(ids):
                    if start+j < len(existing):
                        continue
                    entry = dict(reference=rows[idx]["sentence"].lower(), prediction=decode(model, states[j], lengths[j], logp[j], weight, lm))
                    print(json.dumps(entry, ensure_ascii=False), file=out, flush=True)
                    existing.append(entry)
                    if len(existing) % 25 == 0:
                        print(name, len(existing), flush=True)
                        run.log({"test/utterances":len(existing)})
        scores = metrics(existing, "prediction")
        (folder/"results.json").write_text(json.dumps(scores, indent=2))
        run.log({"test/"+k:v for k,v in scores.items()})
        print(name, scores, flush=True)
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    attention = ROOT / "attention/latest.pt"
    joint = ROOT / "joint/latest.pt"
    evaluate("attention-beam", attention, 0., False)
    evaluate("attention-beam-kenlm", attention, 0., True)
    evaluate("joint-beam-kenlm", joint, SETTINGS["joint_ctc_weight"], True)
    from scripts import plot_welsh_results
