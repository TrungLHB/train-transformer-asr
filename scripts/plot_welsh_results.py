"""Plot Welsh beam-search results with and without KenLM."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("experiments")

def read(path):
    return json.loads((root / path).read_text())

ctc = read("bangor/results.json")
joint = read("welsh-conformer-char/end-to-end/joint/decoding/results.json")
def missing(name):
    path = root / "welsh-conformer-char/end-to-end/missing-beams" / name / "results.json"
    if path.exists():
        scores = json.loads(path.read_text())
        return scores["wer"], scores["cer"]
    return None

rows = [
    ("CTC only", (ctc["beam/wer"], ctc["beam/cer"]), (ctc["bangor/wer"], ctc["bangor/cer"])),
    ("Transformer only", missing("attention-beam"), missing("attention-beam-kenlm")),
    ("Joint training", (joint["hybrid"]["wer"], joint["hybrid"]["cer"]),
     (joint["hybrid_bangor"]["wer"], joint["hybrid_bangor"]["cer"])),
]
y = np.arange(len(rows))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
for ax, metric, title in zip(axes, (0, 1), ("Word error rate", "Character error rate")):
    for offset, index, color, label in [(-.18, 1, "#3975a8", "Without KenLM"),
                                        (.18, 2, "#d8782a", "With Bangor KenLM")]:
        for i, row in enumerate(rows):
            values = row[index]
            if values is None:
                ax.text(2, i+offset, "Incomplete", va="center", color="#6a737d", fontsize=9)
            else:
                value = values[metric]*100
                ax.barh(i+offset, value, height=.28, color=color)
                ax.text(value+1, i+offset, f"{value:.2f}%", va="center", fontsize=10)
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
    ax.set_xlim(0, 120)
    ax.set_xlabel("Error rate (%)  ·  lower is better")
    ax.set_yticks(y, [row[0] for row in rows])
    ax.xaxis.grid(True, color="#e2e8ee")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes[0].invert_yaxis()
handles = [plt.Rectangle((0,0),1,1,color=c) for c in ("#3975a8", "#d8782a")]
fig.legend(handles, ["Without KenLM", "With Bangor KenLM"], loc="upper right", ncol=2, frameon=False)
fig.suptitle("Welsh speech recognition", x=.05, ha="left", fontsize=17, fontweight="bold")
fig.text(.05, .025, "5,417 test recordings · Single models use beam search. Joint training uses two-pass rescoring with 10% CTC and 90% Transformer.", fontsize=9)
fig.subplots_adjust(left=.16, right=.97, top=.79, bottom=.19, wspace=.15)
folder = root / "charts"
folder.mkdir(exist_ok=True)
fig.savefig(folder / "welsh-decoding.png", dpi=180, facecolor="white")
fig.savefig(folder / "welsh-decoding.svg", facecolor="white")
