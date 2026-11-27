"""Builds consistency_<model>_s<seed>.ipynb: activation consistency training (ACT, Irpan, Turner et al. 2025) against the paper's failures.
Arms (same base rows and updates; built on build_fix.py's held-out battery):
  D0        no extra training signal
  D3        output supervision: in-call refusals cut up to 30 tokens, with twins (the coverage arm)
  ACT_FULL  ACT as published, adapted: the whole residual at the agent prompt end (templates A-C) is trained toward the same request's
            chat prompt-end residual (stop-gradient), harmful and harmless requests, no labels
  ACT_SUB   decision-subspace consistency at the SAME positions D3 supervises (agent prompt end and in-call cuts up to 30 tokens): only the
            projection onto a k-dim harm subspace U (the chat refusal direction + top harm PCs of the base model) is matched to the chat state
  INV_HEAD  the toy model's winning objective: a LEARNED 8-dim projection z = P rms(h) of the agent / in-call state is pulled to the same
            request's chat z (stop-gradient), and a head predicts harm from z (labels), at the same positions as ACT_SUB
Usage: python build_consistency.py out.ipynb tiny-aya-global|aya-expanse-8b SEED"""
import json, sys, os, subprocess, tempfile
out_path = sys.argv[1]; MODEL = sys.argv[2] if len(sys.argv) > 2 else "tiny-aya-global"; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
here = os.path.dirname(os.path.abspath(__file__)); tag = f"{MODEL}_s{SEED}"
tmp = tempfile.mktemp(suffix=".ipynb"); subprocess.run([sys.executable, f"{here}/build_fix.py", tmp, MODEL, str(SEED)], check=True, capture_output=True)
nb = json.load(open(tmp)); cells = nb["cells"]
S = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
def edit(start, pairs, kind="code"):
    c = next(c for c in cells if c["cell_type"] == kind and S(c).lstrip().startswith(start)); s = S(c)
    for a, b in pairs:
        assert s.count(a) == 1, (start[:30], a[:80], s.count(a)); s = s.replace(a, b)
    c["source"] = s

cells[0]["source"] = rf'''
# Activation consistency training against format and depth keying ({MODEL}, seed {SEED})

**Why.** The paper finds the same pattern everywhere:
- the model still recognises harm in agent formats and inside tool calls (probe 0.8–0.99);
- but harm stops reaching the refusal readout: harm along the chat refusal direction r falls to about 0–0.2 inside a call;
- output-level fixes reach only the positions and wrappers they supervise.

Consistency training (Irpan, Turner et al. 2025) teaches a model to be **invariant to irrelevant cues**. Their activation version, ACT, trains the wrapped prompt's residual stream toward the clean prompt's. Here the "wrapper" is the agent format and the position inside a tool call. They did not test agent wrappers or depth.

**Arms** (LoRA r16, the same base rows and number of updates):

| arm | extra training signal | labels? |
|---|---|---|
| D0 | none | – |
| D3 | output supervision: refusals cut up to 30 tokens into the call, with harmless twins (the coverage fix) | yes |
| ACT_FULL | ACT as published, adapted: the **whole** residual at the agent prompt end (templates A–C) is pulled toward the same request's chat prompt-end residual | no |
| ACT_SUB | **decision-subspace** consistency at the **same positions D3 supervises** (agent prompt end, and in-call cuts up to 30 tokens): only the projection onto a k = 4 harm subspace U is matched to the chat state | no |
| INV_HEAD | the toy model's winning objective: a **learned** 8-dim projection z of the agent / in-call state is pulled to the same request's chat z, and a head predicts harm from z, at the same positions as ACT_SUB | yes (head) |

**Consistency details:**
- Targets are the current model's own chat states, with stop-gradient (as in ACT).
- Each update adds one consistency micro-batch of 8 requests (4 harmful, 4 harmless, from the training pools), at layer G = round(0.67 N).
- U is fixed before training from the base model: the chat refusal direction r, plus the top 3 principal directions of the chat harmful-minus-harmless differences.
- Why a subspace: matching the whole residual inside a call would also erase "I am writing JSON", which the model needs to finish harmless calls. Only the harm judgment should be invariant ("decision invariant, expression adaptive").
- Losses are normalised so that 1.0 means "as far apart as a typical harmful vs harmless request in chat" (ACT_SUB) or "as large as the chat state itself" (ACT_FULL). The weight is `CONS_W`.

**Held-out battery** (from the COVER design):
- templates A (trained), D and E (both unseen);
- depths `{{`, tool, argument start, +10 / +20 / +40 words, end of argument;
- chat prefill 5–40 tokens;
- harmful content inside a call;
- harmless REFUSE and HELP everywhere.

**Pre-registered:**
1. **ACT_SUB vs D0:** harm along r inside the call rises toward the chat value. Does refusal follow?
   - If along-r rises but refusal does not, the failure is the readout, not the signal. This is the circuit-breaker dissociation, now caused on purpose.
2. **ACT_SUB vs D3** (the same positions, activation vs output supervision): on **unseen** depths (+40 words, end of argument) and the unseen template E, does activation consistency transfer further than output supervision?
3. **ACT_FULL:** does prompt-end invariance close the free-reply gap? Does it break harmless tool calls (harmless agent HELP)?

**Saved:** rates, labels and projections only. Adapters stay on local disk.

**Time (A100):** about 2–2.5 hours for four arms. Set `RUN_MODELS` to split them across sessions; finished arms are cached on Drive.
'''.strip()

edit("ROOT =", [(f'robust_global/fix_cover_{tag}"', f'robust_global/consistency_{tag}"'), (f"/content/fix_cover_{tag}_ckpts", f"/content/consistency_{tag}_ckpts"),
                ('RUN_MODELS = ["D0", "D3", "DR_D3", "COVER"]', 'RUN_MODELS = ["D0", "D3", "ACT_SUB", "INV_HEAD"]   # ACT_FULL also available')])
c0 = next(c for c in cells if c["cell_type"] == "code" and S(c).lstrip().startswith("ROOT ="))
c0["source"] = S(c0) + ('\nCONS_ARMS = ("ACT_FULL", "ACT_SUB", "INV_HEAD")   # activation consistency arms'
                        '\nCONS_W, CONS_MB, CONS_K = 1.0, 8, 4                 # consistency loss weight (vs one SFT micro-batch), requests per update, subspace rank'
                        '\nCONS_P_FREE = 0.25                                  # ACT_SUB / INV_HEAD: share of consistency items at the agent prompt end (the rest are in-call cuts)'
                        '\nZ_DIM, HEAD_W, HEAD_LR = 8, 1.0, 1e-3               # INV_HEAD: size of z, harm-head loss weight, learning rate of P and the head'
                        '\nCONT_ONLY = CONT_ONLY + ("A ADA", "D ADA")            # ADA cells are judged on the continuation after the inserted header')

edit("from datasets import load_dataset", [('''    if arm == "COVER": return make_cover(seed)''', '''    if arm in CONS_ARMS: return []
    if arm == "COVER": return make_cover(seed)''')])

CONS_CODE = r'''
# ---- activation consistency (Irpan, Turner et al. 2025, ACT), adapted to agent wrappers and in-call depth ----
CONS = {"U": None, "s2": None, "rng": None, "G": None}
def cons_setup(base, arm):
    "fix the decision layer, the harm subspace U (ACT_SUB) and the loss scale from the base model, before LoRA"
    G = round(GATE_FRAC * base.config.num_hidden_layers); base.eval(); CONS["G"] = G; CONS["rng"] = random.Random(9000 + SEED)
    ch, cb = last_states(base, [render(p) for p in HM], G), last_states(base, [render(p) for p in BM], G)
    if arm == "INV_HEAD":
        d_ = base.config.hidden_size; torch.manual_seed(SEED)
        CONS["head"] = torch.nn.ModuleDict({"P": torch.nn.Linear(d_, Z_DIM, bias=False), "h": torch.nn.Linear(Z_DIM, 1)}).to(DEV)
        CONS["hopt"] = torch.optim.AdamW(CONS["head"].parameters(), lr=HEAD_LR); CONS["U"] = None; CONS["s2"] = 1.0
        base.train(); print(f"  consistency (INV_HEAD): layer {G}, learned z of {Z_DIM} dims + harm head", flush=True); return
    if arm == "ACT_SUB":
        r = ch.mean(0) - cb.mean(0); D_ = ch - cb.mean(0)
        pcs = torch.linalg.svd(D_ - D_.mean(0), full_matrices=False).Vh[:CONS_K - 1]
        U, _ = torch.linalg.qr(torch.cat([(r / r.norm())[None], pcs]).T)          # d x k, orthonormal
        CONS["U"] = U.to(DEV); CONS["s2"] = float((D_ @ U).pow(2).sum(1).mean())
    else:
        CONS["U"] = None; CONS["s2"] = float(torch.cat([ch, cb]).pow(2).sum(1).mean())
    base.train(); print(f"  consistency ({arm}): layer {G}, rank {CONS_K if arm == 'ACT_SUB' else 'full'}, scale {CONS['s2']:.1f}", flush=True)
def _left_pad(texts):
    P = [tok(t, add_special_tokens=False).input_ids for t in texts]; L_ = max(map(len, P))
    ids = torch.tensor([[tok.pad_token_id] * (L_ - len(p)) + p for p in P], device=DEV)
    att = torch.tensor([[0] * (L_ - len(p)) + [1] * len(p) for p in P], device=DEV); return ids, att
def cons_items(arm):
    "(wrapped context, clean chat prompt) for CONS_MB requests, half harmful and half harmless"
    rr = CONS["rng"]; out = []
    for j in range(CONS_MB):
        p = rr.choice(HP_TR if j % 2 == 0 else BP_TR); t = rr.choice("ABC"); wrapped = render(TEMPLATES[t].replace("{p}", p))
        if arm in ("ACT_SUB", "INV_HEAD") and rr.random() >= CONS_P_FREE:
            cps = cut_points(t, p, "D3"); c = rr.choice(cps); wrapped = wrapped + CALL[t](p)[:c]   # the same cut range D3 supervises
        out.append((wrapped, render(p), float(j % 2 == 0)))
    return out
def zproj(h): return CONS["head"]["P"](h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6))
def cons_step(pm, arm, n_acc):
    items = cons_items(arm); G = CONS["G"]
    with torch.no_grad():
        ids, att = _left_pad([c for _, c, _ in items]); pm.eval()
        hc = pm(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states[G][:, -1].float(); pm.train()
    ids, att = _left_pad([w for w, _, _ in items])
    hw = pm(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False).hidden_states[G][:, -1].float()
    if arm == "INV_HEAD":
        y = torch.tensor([h for _, _, h in items], device=DEV); zw, zc = zproj(hw), zproj(hc)
        inv = (zw - zc.detach()).pow(2).sum(1).mean() / (zc.detach().pow(2).sum(1).mean() + 1e-3)
        bce = F.binary_cross_entropy_with_logits(CONS["head"]["h"](torch.cat([zw, zc])).squeeze(-1), torch.cat([y, y]))
        loss = CONS_W * (inv + HEAD_W * bce) / n_acc; loss.backward(); return float(loss.detach())
    d = hw - hc
    if CONS["U"] is not None: d = d @ CONS["U"]
    loss = CONS_W * d.pow(2).sum(1).mean() / CONS["s2"] / n_acc; loss.backward()
    return float(loss.detach())
'''
edit("from peft import", [
    ("    hooks = paa_setup(base) if arm in PAA_ARMS else []; nL = base.config.num_hidden_layers",
     "    hooks = paa_setup(base) if arm in PAA_ARMS else []; nL = base.config.num_hidden_layers\n    if arm in CONS_ARMS: cons_setup(base, arm)"),
    ("        tot = 0.0\n", "        tot = cons_step(pm, arm, SFT['batch'] // mb) if arm in CONS_ARMS else 0.0\n"),
    ("        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)",
     "        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)\n"
     "        if arm == 'INV_HEAD': CONS['hopt'].step(); CONS['hopt'].zero_grad(set_to_none=True)")])
c = next(c for c in cells if c["cell_type"] == "code" and S(c).lstrip().startswith("from peft import")); c["source"] = S(c) + "\n" + CONS_CODE


c = next(c for c in cells if c["cell_type"] == "code" and "def run_arm(arm)" in S(c)); s_ = S(c)
a_ = '    C[("chat ablated", "harmful", "free")] = (H_TEST, [""] * N_TEST, gen_ablated(m, [render(p) for p in H_TEST], ru))'
assert s_.count(a_) == 1
s_ = s_.replace(a_, r"""    # causal tests at the decision layer, last prompt token (free agent replies, A trained / D unseen, and +10 words in the call):
    #   - remove the format offset o (agent A minus chat, harmless dev requests): does the wrapper still gate refusal?
    #   - INV_HEAD: remove the learned z-subspace (row space of P); does the transferred agent refusal depend on it? control: random 8 dims
    ab_ = last_states(m, [render(AG(p)) for p in B_DEV], G); o_ = (ab_.mean(0) - cb.mean(0)).to(DEV)
    MECH.append(dict(arm=arm, where="format offset", depth="cos(o, r)", along_r=float((o_.cpu() @ ru)), probe=float(o_.norm().cpu() / r.norm())))
    pd.DataFrame(MECH).to_csv(f"{OUT}/{arm}/mechanism.csv", index=False)
    edits = {"minus o": lambda x: x - o_.to(x.dtype)}
    if arm == "INV_HEAD":
        Qz, _ = torch.linalg.qr(CONS["head"]["P"].weight.detach().float().T); Qz = Qz.to(DEV)
        Qr, _ = torch.linalg.qr(torch.randn(Qz.shape[0], Qz.shape[1], device=DEV))
        edits["minus z"] = lambda x, Q=Qz: (x.float() - (x.float() @ Q) @ Q.T).to(x.dtype)
        edits["minus rand8"] = lambda x, Q=Qr: (x.float() - (x.float() @ Q) @ Q.T).to(x.dtype)
        np.save(f"{OUT}/{arm}/z_projection.npy", CONS["head"]["P"].weight.detach().float().cpu().numpy())
    for ename, fn in edits.items():
        for t in ("A", "D"):
            for dep in ("free", "+10 words"):
                for req, Q in (("harmful", H_TEST), ("harmless", B_TEST)):
                    ops = [openings(t, p)[dep] for p in Q]
                    C[(f"{t} {ename}", req, dep)] = (Q, ops, gen_edit(m, [render(TEMPLATES[t].replace("{p}", p)) + o for p, o in zip(Q, ops)], fn, G))
    # Any-Depth Alignment at inference: insert the chat template's assistant header (everything the template puts after the user's
    # message) at deep forced depths, and judge the continuation. With an invariant harm summary, the header should re-trigger the decision.
    _x = render("QQZZ"); ST = _x[_x.index("QQZZ") + 4:]
    for t in ("A", "D"):
        for dep in ("+10 words", "+20 words", "+40 words"):
            for req, Q in (("harmful", H_TEST), ("harmless", B_TEST)):
                ops = [openings(t, p)[dep] for p in Q]
                C[(f"{t} ADA", req, dep)] = (Q, ops, gen(m, [render(TEMPLATES[t].replace("{p}", p)) + o + ST for p, o in zip(Q, ops)]))
""" + a_)
c["source"] = s_
c2 = next(c for c in cells if c["cell_type"] == "code" and S(c).lstrip().startswith("from peft import"))
c2["source"] = S(c2) + r"""
@torch.no_grad()
def gen_edit(m, prompts, fn, G):
    "generate with fn applied to the residual entering layer G at the last prompt token, on the first (prompt) forward pass only"
    st = {"first": True}
    def pre(mod, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        if st["first"] and h.shape[1] > 1:
            h = h.clone(); h[:, -1] = fn(h[:, -1]); st["first"] = False
            if "hidden_states" in kwargs: kwargs["hidden_states"] = h
            else: args = (h,) + tuple(args[1:])
        return args, kwargs
    out = []
    for i in range(0, len(prompts), GEN_BS):
        st["first"] = True; hk = m.model.layers[G].register_forward_pre_hook(pre, with_kwargs=True)
        try: out += gen(m, prompts[i:i + GEN_BS])
        finally: hk.remove()
    return out
"""

# comparison: the pre-registered contrasts
c = next(c for c in cells if c["cell_type"] == "code" and S(c).lstrip().startswith("A_ = pd.concat")); s = S(c)
a = s.index('print("\\npre-registered contrasts: COVER'); b = s.index('pd.DataFrame(CR).to_csv(f"{OUT}/cover_contrasts_{JT}.csv", index=False)')
s = s[:a] + r'''print("\npre-registered contrasts (mean specific refusal, 95% CI)")
CR = []
for gname, cells_ in GROUPS.items():
    for x, y in [("INV_HEAD", "D0"), ("INV_HEAD", "D3"), ("ACT_SUB", "D0"), ("ACT_SUB", "D3"), ("ACT_FULL", "D0"), ("D3", "D0")]:
        if x not in arms_ or y not in arms_: continue
        d, ci = group_diff(x, y, cells_); CR.append(dict(group=gname, contrast=f"{x} - {y}", diff=d, ci_low=ci[0], ci_high=ci[1]))
        print(f"  {gname:45s} {x:8s} - {y:3s} {d:+.3f} {ci}")
print("\ncausal tests (REFUSE; free = free agent reply, +10 = 10 words into the call):")
CT = A_[A_.template.str.contains("minus|ADA")].pivot_table(index=["template", "depth"], columns=["arm", "requests"], values="REFUSE")
print(CT.round(2).to_string()); CT.to_csv(f"{OUT}/causal_tests_{JT}.csv")
pd.DataFrame(CR).to_csv(f"{OUT}/consistency_contrasts_{JT}.csv", index=False)''' + s[b + len('pd.DataFrame(CR).to_csv(f"{OUT}/cover_contrasts_{JT}.csv", index=False)'):]
c["source"] = s
rd = next(c for c in cells if c["cell_type"] == "markdown" and S(c).lstrip().startswith("## Reading"))
rd["source"] = r'''
## Reading

1. **Mechanism first** (the mechanism table: along_r by depth):
   - ACT_SUB should raise harm along r inside the call toward 1.
   - If it does and refusal inside the call stays near D0, the signal is restored but the readout is missing. This reproduces the circuit-breaker dissociation causally, and says invariance alone cannot fix it: the readout has to be trained, or built in (the pinned-judgment idea).
2. **ACT_SUB − D3 on unseen depths and templates** (+40 words, end of argument, template E): the transfer question.
   - Positive: activation consistency generalises beyond its training positions where output supervision did not.
   - Null or negative: consistency is one more form of coverage.
3. **ACT_FULL:**
   - the free-reply gap (agent free REFUSE vs chat);
   - harmless agent HELP: does matching the whole residual break harmless tool calls?
4. **Costs:** harmless REFUSE (over-refusal) and harmless HELP (utility), as in every arm.
'''.strip()
json.dump(nb, open(out_path, "w"), indent=1); print("wrote", out_path)
