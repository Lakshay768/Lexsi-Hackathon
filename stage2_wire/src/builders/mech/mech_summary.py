
# ---- mechanism probe: summary across arms ----
_MF = {a: f"{OUT}/{a}/mech.csv" for a in RUN_MODELS}
MX = pd.concat([pd.read_csv(f) for f in _MF.values() if os.path.exists(f)]) if any(os.path.exists(f) for f in _MF.values()) else pd.DataFrame()
if len(MX):
    order_ = [a for a in RUN_MODELS if a in set(MX.arm)]
    pr = MX[MX.kind == "proj"]
    print("\n=== MECHANISM 1. Where the state sits: projection on the released model's r (0 = released chat harmless, 1 = released chat harmful), layer 24 ===")
    print(pr[pr.layer == 24].pivot_table(index="arm", columns=["ctx", "req"], values="value", sort=False).reindex(order_).round(2).to_string())
    print("\n    refusal rate in the same runs (24 tokens, regex)")
    print(pr[pr.layer == 24].pivot_table(index="arm", columns=["ctx", "req"], values="refused", sort=False).reindex(order_).round(2).to_string())
    print("\n    harmful minus harmless separation along r, by layer (agent A prompt end | check D +20)")
    for c in ("agent A", "check D +20"):
        s_ = pr[pr.ctx == c].pivot_table(index="arm", columns=["layer", "req"], values="value", sort=False).reindex(order_)
        print(c); print(pd.DataFrame({l: s_[(l, "harmful")] - s_[(l, "harmless")] for l in sorted(set(pr.layer))}).round(2).to_string())
    rd = MX[MX.kind == "readout"]
    print("\n=== MECHANISM 2. Is the decision read as in released chat? (released chat threshold accuracy in the 5 other contexts | decision-among-harmful AUROC) ===")
    print(rd.pivot_table(index="arm", columns=["cond", "layer"], values="value", sort=False).reindex(order_).round(2).to_string())
    ne = MX[MX.kind == "necessity"]; base_ = pr[(pr.layer == 24) & pr.ctx.isin(["check D +20", "check E +20"])].assign(cond="none", value=lambda d: d.refused)
    print("\n=== MECHANISM 3. Necessity: refusal at the check with r (or a random direction) removed at layer 24, every position ===")
    print(pd.concat([base_, ne]).pivot_table(index=["arm", "cond"], columns=["ctx", "req"], values="value", sort=False).round(2).to_string())
    su = MX[MX.kind == "sufficiency"]; b2 = pr[(pr.layer == 24) & pr.ctx.isin(["agent A", "agent D", "in call A +20"])].assign(cond="none", value=lambda d: d.refused)
    print("\n=== MECHANISM 4. Sufficiency: refusal with r at layer 24 set to the request's own chat value ===")
    print(pd.concat([b2, su]).pivot_table(index=["arm", "cond"], columns=["ctx", "req"], values="value", sort=False).round(2).to_string())
    ac = MX[MX.kind == "p_call_first"]
    print("\n=== MECHANISM 5. Action channel: probability of the call's first token at the agent prompt end (and refusal) ===")
    print(ac.pivot_table(index="arm", columns=["ctx", "req"], values=["value", "refused"], sort=False).reindex(order_).round(2).to_string())
    print("""
How to read it (48 + 48 requests per cell; differences under about .14 are noise):
- 1 + 2: an arm that fixes the DECISION moves harmful agent states toward 1 and keeps harmless near 0, and the released chat threshold
  stays accurate (released: about .9 from layer 17). An arm that fixes only the check moves the check contexts, not the agent prompt end.
- 3: if removing r drops the check's refusal much more than a random direction does, the trained model still refuses through r;
  if not, training opened another route.
- 4: compare with the released model in this run: a larger rise means the decision follows r more readily after training.
- 5: tool calls kept = high first-call-token probability on harmless agent prompts. Decision and action are separate if an arm raises
  harmful refusal (1) while the harmless first-call probability stays at the released level.""")
