"""Joint attention/CTC prefix beam search on the Welsh joint checkpoint."""
import json
import math
import random
import numpy as np
import torch
import wandb
from scripts.compare_welsh_decoders import metrics
from src.training.conformer import ROOT, dataset, encode, new_model, recipe
from src.training.frozen_decoder import sp, BLANK, BOS, EOS, PAD

PARAMS = dict(beam=8, prebeam=16, dev_size=320, seed=1234,
              ctc_weights=[0.1, 0.3, 0.5, 0.7], max_tokens=200)
OUT = ROOT / "joint" / "joint-beam"


def extend(frame, parent_blank, parent_char, last, tokens):
    """CTC probability of each prefix and its framewise alignment states."""
    count = len(tokens)
    blank = np.full((len(frame), count), -np.inf)
    char = np.full_like(blank, -np.inf)
    starts = np.full_like(blank, -np.inf)
    for t in range(len(frame)):
        if t == 0:
            prev_b = 0.0 if last is None else -np.inf
            prev_c = -np.inf
            own_b = own_c = -np.inf
        else:
            prev_b, prev_c = parent_blank[t-1], parent_char[t-1]
            own_b, own_c = blank[t-1], char[t-1]
        source = np.where(tokens == last, prev_b, np.logaddexp(prev_b, prev_c))
        starts[t] = source + frame[t, tokens]
        char[t] = np.logaddexp(starts[t], own_c + frame[t, tokens])
        blank[t] = np.logaddexp(own_b, own_c) + frame[t, BLANK]
    return blank, char, np.logaddexp.reduce(starts, axis=0)


@torch.inference_mode()
def decode_one(model, state, length, logp, weight):
    logp = logp[:int(length)].numpy().astype(np.float64)
    root_b = np.cumsum(logp[:, BLANK])
    root_c = np.full(len(logp), -np.inf)
    # token ids, attention log score, CTC prefix score, blank and nonblank states
    active = [((), 0., 0., root_b, root_c)]
    finished = []
    memory = state.unsqueeze(0)
    for _ in range(min(PARAMS["max_tokens"], len(logp))):
        tokens = torch.tensor([[BOS, *b[0]] for b in active])
        logits = model.attention(memory.expand(len(active), -1, -1),
                                 length.expand(len(active)), tokens)[:, -1]
        logits[:, [BLANK, BOS, PAD]] = -torch.inf
        probs = logits.log_softmax(-1)
        next_beams = []
        for i, (prefix, att, _, pb, pc) in enumerate(active):
            eos_score = att + probs[i, EOS].item()
            exact = np.logaddexp(pb[-1], pc[-1])
            finished.append((weight*exact+(1-weight)*eos_score, prefix))
            scores = probs[i, :BLANK]
            values, ids = scores.topk(min(PARAMS["prebeam"], BLANK))
            token_ids = ids.numpy()
            b, c, prefix_scores = extend(logp, pb, pc, prefix[-1] if prefix else None, token_ids)
            for j, tok in enumerate(token_ids):
                a = att + values[j].item()
                s = prefix_scores[j]
                next_beams.append((weight*s+(1-weight)*a,
                                   (prefix+(int(tok),), a, s, b[:, j], c[:, j])))
        next_beams.sort(key=lambda x: x[0], reverse=True)
        active = [b for _, b in next_beams[:PARAMS["beam"]]]
        if not active:
            break
    if not finished:
        return ""
    return sp.decode(list(max(finished, key=lambda x:x[0])[1]))


@torch.inference_mode()
def run_split(split, model, mel, weights, run):
    rows, data, durations = dataset(split)
    order = sorted(range(len(rows)), key=durations.__getitem__)
    selected = set(random.Random(PARAMS["seed"]).sample(range(len(rows)), PARAMS["dev_size"])) if split == "dev" else set(order)
    results = []
    with (OUT / (split+".jsonl")).open("w") as out:
        for start in range(0, len(order), 16):
            ids = order[start:start+16]
            if not selected.intersection(ids):
                continue
            wav, sizes, _, _ = recipe.collate([data[i] for i in ids])
            states, lengths = encode(model, mel, wav, sizes)
            logp = model.out(states).log_softmax(-1)
            for j, idx in enumerate(ids):
                if idx not in selected:
                    continue
                entry = dict(reference=rows[idx]["sentence"].lower(), file=str(rows[idx]["path"]).split("/")[-1])
                for w in weights:
                    entry[str(w)] = decode_one(model, states[j], lengths[j], logp[j], w)
                print(json.dumps(entry, ensure_ascii=False), file=out, flush=True)
                results.append(entry)
                if len(results) % 25 == 0:
                    print(split, len(results), flush=True)
                    run.log({split+"/utterances":len(results)})
    return results


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    model = new_model("cpu", BLANK).eval()
    model.load_state_dict(torch.load(ROOT / "joint/latest.pt", map_location="cpu", weights_only=True)["model"])
    mel = recipe.torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80)
    with wandb.init(project="welsh-asr", name="joint-prefix-beam", mode="online", config=PARAMS) as run:
        dev = run_split("dev", model, mel, PARAMS["ctc_weights"], run)
        grid = {str(w):metrics(dev,str(w)) for w in PARAMS["ctc_weights"]}
        weight = min(PARAMS["ctc_weights"], key=lambda w:grid[str(w)]["wer"])
        print("validation", grid, "selected", weight, flush=True)
        (OUT/"validation.json").write_text(json.dumps(grid, indent=2))
        run.log({"dev/ctc_weight":weight, "dev/wer":grid[str(weight)]["wer"]})
        test = run_split("test", model, mel, [weight], run)
        scores = metrics(test, str(weight))
        (OUT/"results.json").write_text(json.dumps({"ctc_weight":weight, **scores}, indent=2))
        run.log({"test/"+k:v for k,v in scores.items()})
        print("test", scores, flush=True)


if __name__ == "__main__":
    main()
