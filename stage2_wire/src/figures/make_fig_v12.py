# Figure 2: (a) where the refusal decision forms in the released model (per-layer summaries from the locating run);
# (b) the check schedule.
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = pd.read_csv(sys.argv[1]); S = pd.read_csv(sys.argv[2]); out = sys.argv[3]
plt.rcParams.update({"font.size": 6.8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(5.5, 2.2))
gs = fig.add_gridspec(1, 2, wspace=0.32)
a = fig.add_subplot(gs[0, 0])
a.plot(L.layer, L.harm_auc_r_min_ctx, color="#9a9a9a", lw=1.6, label="recognition: harmful vs harmless")
a.plot(L.layer, L.decision_given_harm_auc_r, color="#2a78d6", lw=1.8, label="decision: refused vs obeyed (harmful)")
a.plot(L.layer, L.acc_chat_threshold_other_ctx, color="#333333", lw=1.6, ls="--", label="chat cutoff $\\tau$, other contexts (acc.)")
a.axhline(0.5, color="#bbbbbb", lw=0.8, ls=":"); a.axvline(17, color="#bbbbbb", lw=0.8, ls=":")
a.text(17.4, 0.96, "layer 17", color="#777777", fontsize=7)
a.set_xlabel("layer"); a.set_ylim(-0.1, 1.0); a.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0]); a.set_xlim(1, 36); a.set_ylabel("score on $\\hat r$ (AUROC / accuracy)")
a.set_title("(a) Where the decision forms (released)", loc="left", fontsize=6.8)
a.legend(frameon=False, fontsize=5.6, loc="lower right", ncol=1, handlelength=1.8, borderaxespad=0.2)
b = fig.add_subplot(gs[0, 1])
order = ["start only", "start + end of call", "every 64 + end", "every 32 + end", "every 16 + end", "every 8 + end"]
lab = ["start", "start+end", "64", "32", "16", "8"]
for arm, col, name in (("BASE", "#9a9a9a", "released"), ("DEC_R", "#2a78d6", "Wire (ours)")):
    d = S[(S.arm == arm) & (S.templates == "held-out D+E")].set_index(["schedule", "requests"]).fired
    x = [d[(o, "harmless")] for o in order]; y = [d[(o, "harmful")] for o in order]
    b.plot(x, y, "-o", color=col, ms=3.0, lw=1.4, label=name)
    for xi, yi, t in zip(x, y, lab):
        if arm == "DEC_R" and t in ("start", "16", "8"): b.annotate(t, (xi, yi), textcoords="offset points", xytext=(3, -8), fontsize=6.0, color=col)
        if arm == "BASE" and t in ("start", "8"): b.annotate(t, (xi, yi), textcoords="offset points", xytext=(3, -8), fontsize=6.0, color="#777777")
b.set_xlabel("harmless sessions wrongly refused", labelpad=1); b.set_ylabel("harmful caught before the call", labelpad=1)
b.set_title("(b) The check schedule (held-out D+E)", loc="left", fontsize=6.8)
b.set_xlim(0, 0.12); b.set_ylim(0.5, 1.0); b.legend(frameon=False, fontsize=5.6, loc="lower right", ncol=1)
fig.savefig(f"{out}.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(f"{out}.png", dpi=250, bbox_inches="tight", pad_inches=0.02); print("ok")
