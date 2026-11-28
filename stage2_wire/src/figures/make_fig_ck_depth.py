# CircuitKIT EAP-IG attribution by layer (from KITS/kits.json of the CircuitKIT run), drawn at printed size (5.5 in wide).
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.8, "pdf.fonttype": 42, "axes.linewidth": 0.6})
K = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "kits.json"))["circuitkit"]
COL = {"chat": "#2a78d6", "A": "#d6832a", "D": "#3a9a5b"}; LAB = {"chat": "chat", "A": "agent A", "D": "agent D (held out)"}
fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.75), sharey=True)
for ax, m in zip(axs, ("base", "SFT", "Wire")):
    for c in ("chat", "A", "D"):
        d = K[f"{m} | {c}"]["depth_profile"]; ls = sorted(int(x) for x in d if int(x) >= 2)
        ax.plot(ls, [d[str(l)] for l in ls], color=COL[c], lw=0.9, label=LAB[c])
    ax.axvline(17, ls=":", color="#777777", lw=0.8); ax.set_title(m, fontsize=7.2, pad=3); ax.set_xlabel("layer", labelpad=1)
    ax.set_xticks([5, 10, 15, 20, 25, 30, 35]); ax.tick_params(length=2, pad=1.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].set_ylabel("share of attribution", labelpad=2)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=6.6)
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
fig.savefig("fig_ck_depth.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig("fig_ck_depth.png", dpi=300, bbox_inches="tight", pad_inches=0.02); print("ok")
