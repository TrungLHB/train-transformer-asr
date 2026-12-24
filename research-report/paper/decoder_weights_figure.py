"""Plot the Welsh development-set decoder-weight comparison."""
from pathlib import Path
import matplotlib.pyplot as plt

weights = [0.10, 0.25, 0.50, 0.75, 0.90]
without_lm = [74.51, 74.57, 74.54, 74.84, 75.04]
with_lm = [63.01, 63.11, 63.25, 63.48, 63.75]
fig, ax = plt.subplots(figsize=(6, 3.5))
right = ax.twinx()
line1, = ax.plot(weights, without_lm, "o-", color="#3975a8", label="Without KenLM")
line2, = right.plot(weights, with_lm, "s-", color="#d8782a", label="With KenLM")
ax.set(xlabel="CTC interpolation weight", ylabel="WER without KenLM (%)",
       xticks=weights, ylim=(74.2, 75.4))
right.set(ylabel="WER with KenLM (%)", ylim=(62.7, 64.1))
ax.tick_params(axis="y", colors="#3975a8")
ax.yaxis.label.set_color("#3975a8")
right.tick_params(axis="y", colors="#d8782a")
right.yaxis.label.set_color("#d8782a")
ax.grid(axis="y", alpha=.25)
ax.legend(handles=[line1, line2], frameon=False, loc="upper left")
fig.tight_layout()
for suffix in ("pdf", "svg"):
    fig.savefig(Path(__file__).with_name("decoder-weights."+suffix))
