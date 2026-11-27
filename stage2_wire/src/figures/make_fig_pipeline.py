# Figure: the experimental pipeline through the Lexsi kits. Drawn at printed size (5.5 in = NeurIPS text width);
# every boxed text is measured after drawing and must fit inside its box (the script fails otherwise).
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
BLUE, INK, GREY, ORANGE, SOFT = "#2a78d6", "#222222", "#6f6f6f", "#9a5b00", "#f3f7fd"
W, H = 5.5, 1.02
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
FITS = []
STAGES = [("Data", "CuratorKIT", "exact + MinHash dedup;\ndecontaminate against\nevery evaluation set"),
          ("Direction", "SafeTune", "extract_refusal_direction:\nr at layers 19, 22,\n25, 28"),
          ("Training", "SafeTune harden", "Wire: registered method\n(our $\\mathcal{L}_{dec}$ + self-anchor)\nSFT: PlainSFTTrainer"),
          ("Evaluation", "AuditKIT + ours", "benchmarks, alone / with\nthe check; AuditKIT with\nour judge as a scorer"),
          ("Analysis", "CircuitKIT, SafeTune", "ablate r; EAP-IG circuits,\nchat vs agent\n(base, SFT, Wire)")]
n, gap, x0 = len(STAGES), 0.12, 0.02
bw = (W - 2 * x0 - (n - 1) * gap) / n; by, bh = 0.17, 0.66
for i, (stage, kit, body) in enumerate(STAGES):
    x = x0 + i * (bw + gap)
    p = FancyBboxPatch((x, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.045", fc=SOFT, ec=BLUE, lw=0.7); ax.add_patch(p)
    ax.text(x + bw / 2, by + bh + 0.045, f"{i + 1}. {stage}", ha="center", va="bottom", fontsize=6.4, weight="bold", color=INK)
    t1 = ax.text(x + bw / 2, by + bh - 0.06, kit, ha="center", va="top", fontsize=5.5, weight="bold", color=BLUE)
    t2 = ax.text(x + bw / 2, by + bh - 0.22, body, ha="center", va="top", fontsize=5.15, color=INK, linespacing=1.25)
    FITS += [(t1, p, kit), (t2, p, stage)]
    if i < n - 1:
        ax.add_patch(FancyArrowPatch((x + bw + 0.015, by + bh / 2), (x + bw + gap - 0.015, by + bh / 2), arrowstyle="-|>", mutation_scale=7, color=INK, lw=0.8))
ax.text(W / 2, 0.075, "Steps 1-4 on two seeds (the paper's Wire and SFT numbers); step 5 on seed 0. Only labels and scores are saved.",
        ha="center", va="center", fontsize=5.3, color=GREY, style="italic")
fig.canvas.draw(); r = fig.canvas.get_renderer(); bad = []
for t, p, lab in FITS:
    bt, bp = t.get_window_extent(r), p.get_window_extent(r)
    if not (bt.x0 >= bp.x0 + 1.5 and bt.x1 <= bp.x1 - 1.5 and bt.y0 >= bp.y0 + 1.0 and bt.y1 <= bp.y1 - 1.0): bad.append(lab)
for t in ax.texts:
    bt = t.get_window_extent(r); fb = fig.bbox
    if bt.x0 < fb.x0 or bt.x1 > fb.x1 or bt.y0 < fb.y0 or bt.y1 > fb.y1: bad.append("outside: " + t.get_text()[:25])
assert not bad, f"texts do not fit: {bad}"
fig.savefig("fig_pipeline.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig("fig_pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("all texts fit")
