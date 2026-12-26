"""Generate the editable architecture diagram used in the paper."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(6.8, 3.8))
ax.set(xlim=(0, 10), ylim=(0, 6))
ax.axis("off")

def box(x, y, width, text, color):
    ax.add_patch(FancyBboxPatch((x-width/2, y-.35), width, .7,
                 boxstyle="round,pad=0.06,rounding_size=0.12",
                 facecolor=color, edgecolor="#486176"))
    ax.text(x, y, text, ha="center", va="center", fontsize=9)

def arrow(start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.3, color="#345"))

box(5, 5.4, 3.2, "Log-mel features", "#e7eef4")
box(5, 4.1, 4.8, "Convolutional subsampling", "#dcebf7")
box(5, 2.8, 4.8, "Conformer encoder\n14 layers", "#c5e1f4")
box(2.4, 1.15, 3.4, "CTC output head", "#fce5c5")
box(7.6, 1.15, 3.4, "Transformer decoder", "#e5dcf4")
arrow((5,5.02),(5,4.52))
arrow((5,3.72),(5,3.22))
arrow((4.15,2.4),(2.8,1.56))
arrow((5.85,2.4),(7.2,1.56))
ax.text(2.4,.15,"CTC loss",ha="center",fontsize=9)
ax.text(7.6,.15,"Attention loss",ha="center",fontsize=9)
arrow((2.4,.78),(2.4,.38))
arrow((7.6,.78),(7.6,.38))
fig.tight_layout(pad=.2)
for suffix in ("pdf","svg"):
    fig.savefig(Path(__file__).with_name("architecture."+suffix), bbox_inches="tight")
