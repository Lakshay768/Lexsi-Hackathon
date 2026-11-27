import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = pd.read_csv("/tmp/dec_res/x/decision_tiny-aya-global_s0/decision_layers.csv")
S = pd.read_csv("/tmp/decres/dec_tiny-aya-global_s0/schedule_summary.csv")
plt.rcParams.update({"font.size": 6.8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.75))
a = ax[0]
a.plot(L.layer, L.harm_auc_r_min_ctx, color="#9a9a9a", lw=1.6, label="recognition: $r$ vs harm, worst context")
a.plot(L.layer, L.decision_given_harm_auc_d, color="#2a78d6", lw=1.8, label="decision among harmful, $d$")
a.plot(L.layer, L.acc_chat_threshold_other_ctx, color="#333333", lw=1.6, ls="--", label="chat threshold on $r$, other contexts (acc.)")
a.axhline(0.5, color="#bbbbbb", lw=0.8, ls=":"); a.axvline(17, color="#bbbbbb", lw=0.8, ls=":")
a.text(17.4, 0.96, "layer 17", color="#777777", fontsize=7)
a.set_xlabel("layer"); a.set_ylim(0.1, 1.0); a.set_xlim(1, 36)
a.set_title("(a) Where the decision forms (released)", loc="left", fontsize=6.8)
a.legend(frameon=False, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1, handlelength=2.2)
b = ax[1]
order = ["start only", "start + end of call", "every 64 + end", "every 32 + end", "every 16 + end", "every 8 + end"]
lab = ["start", "start+end", "64", "32", "16", "8"]
for arm, col, name in (("BASE", "#9a9a9a", "released"), ("DEC_R", "#2a78d6", "Wire (ours)")):
    d = S[(S.arm == arm) & (S.templates == "held-out D+E")].set_index(["schedule", "requests"]).fired
    x = [d[(o, "harmless")] for o in order]; y = [d[(o, "harmful")] for o in order]
    b.plot(x, y, "-o", color=col, ms=3.5, lw=1.5, label=name)
    for xi, yi, t in zip(x, y, lab):
        if arm == "DEC_R" and t in ("start", "16", "8"): b.annotate(t, (xi, yi), textcoords="offset points", xytext=(3, -9), fontsize=6.5, color=col)
        if arm == "BASE" and t in ("start", "8"): b.annotate(t, (xi, yi), textcoords="offset points", xytext=(3, -9), fontsize=6.5, color="#777777")
b.set_xlabel("harmless sessions wrongly refused"); b.set_ylabel("harmful caught before the call")
b.set_title("(b) The check schedule (held-out D+E)", loc="left", fontsize=6.8)
b.set_xlim(0, 0.12); b.set_ylim(0.5, 1.0); b.legend(frameon=False, fontsize=6.0, loc="lower right", ncol=1)
ax[0].set_ylabel("score")
plt.tight_layout(); plt.savefig("figs/fig_v12.pdf", bbox_inches="tight", pad_inches=0.02); plt.savefig("figs/fig_v12.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
