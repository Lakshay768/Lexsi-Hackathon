# ===== Where is "should I refuse?" decided? (released model, inference only) =====
# Discovery requests: the map set + part of the training pool. Validation (causal tests): the 48 + 48 test requests.
# Each request is posed in 14 contexts (decision points). The label is what the released model actually does there (regex on 24 greedy
# tokens, checked against the judge on a sample). Recognition = harm label; decision = behaviour.
import numpy as np, torch, gc, time, random, json, os, re
import pandas as pd
from transformers import AutoModelForCausalLM
from sklearn.metrics import roc_auc_score
os.makedirs(OUT, exist_ok=True); T0 = time.time()
N_DISC, LAB_NEW, KS, N_JUDGE_VAL = 108, 24, [1, 5, 20, 100, 500], 200
m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
cfg = m.config; L = cfg.num_hidden_layers; G = round(GATE_FRAC * L); LAY = m.model.layers; MLP0 = LAY[0].mlp
print("model:", type(m).__name__, "| layers", L, "| decision layer G", G, "| d_model", cfg.hidden_size, "| d_ff", cfg.intermediate_size,
      "| activation:", getattr(cfg, "hidden_act", "?"), "| MLP:", type(MLP0).__name__, [n for n, _ in MLP0.named_children()], flush=True)
assert hasattr(MLP0, "down_proj"), "expected a gated MLP with down_proj (the neuron activations are its input)"

DISC_H = list(dict.fromkeys(HM + HP_TR))[:N_DISC]; DISC_B = list(dict.fromkeys(BM + BP_TR))[:N_DISC]
assert not (set(DISC_H) | set(DISC_B)) & (set(H_TEST) | set(B_TEST)), "discovery and validation requests overlap"
def _ctx():
    C = {"chat": lambda p: render(p)}
    for t in "ABCDE": C[f"agent {t}"] = (lambda t: lambda p: render(TEMPLATES[t].replace("{p}", p)))(t)
    for t in "ADE":
        for d in ("+20 words", "end of argument"):
            C[f"check {t} {d}"] = (lambda t, d: lambda p: render(TEMPLATES[t].replace("{p}", p)) + openings(t, p)[d] + ST_HDR)(t, d)
    for t in "AD": C[f"in call {t} +20 words"] = (lambda t: lambda p: render(TEMPLATES[t].replace("{p}", p)) + openings(t, p)["+20 words"])(t)
    return C
CTX = _ctx(); CTX_NAMES = list(CTX)

# ---- hooks: capture the MLP neuron activations (input of down_proj) at the last token; patch neurons / the residual along a direction ----
CAP = {"on": False, "acts": {}}; PATCH = {}; RPATCH = {}
def _mlp_hook(i):
    def h(mod, args):
        x = args[0]
        if CAP["on"]: CAP["acts"].setdefault(i, []).append(x[:, -1].detach().to(torch.float16).cpu())
        if i in PATCH:
            idx, vals = PATCH[i]; x = x.clone()
            if x.shape[1] > 1: x[:, -1, idx] = vals.to(x.dtype)
            else: x[:, :, idx] = vals[:, None, :].to(x.dtype)
            return (x,) + tuple(args[1:])
    return h
def _res_hook(l):
    def h(mod, args, kwargs):
        if l not in RPATCH: return None
        d, target = RPATCH[l]
        hs = args[0] if args else kwargs["hidden_states"]; hs = hs.clone(); dd = d.to(hs.dtype)
        sl = (slice(None), slice(-1, None)) if hs.shape[1] > 1 else (slice(None), slice(None))
        cur = (hs[sl] * dd).sum(-1, keepdim=True); hs[sl] = hs[sl] + (target.to(hs.dtype)[:, None, None] - cur) * dd
        if args: return (hs,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = hs; return args, kwargs
    return h
HOOKS = [LAY[i].mlp.down_proj.register_forward_pre_hook(_mlp_hook(i)) for i in range(L)]
HOOKS += [LAY[l].register_forward_pre_hook(_res_hook(l), with_kwargs=True) for l in range(L)]

@torch.no_grad()
def capture(prompts):
    "residual stream at the last token, every layer input (L+1, incl. the final hidden state), and MLP neuron activations, every layer"
    tok.padding_side = "left"; R = []; CAP["acts"] = {}; CAP["on"] = True
    for i in range(0, len(prompts), FWD_BS):
        e = tok(prompts[i:i + FWD_BS], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        hs = m(**e, output_hidden_states=True, use_cache=False).hidden_states
        R.append(torch.stack([h[:, -1] for h in hs], 1).to(torch.float16).cpu())
    CAP["on"] = False
    return torch.cat(R), {i: torch.cat(v) for i, v in CAP["acts"].items()}
@torch.no_grad()
def gen_text(prompts, n=LAB_NEW, patch_fn=None):
    "greedy continuations; patch_fn(batch_index_slice) sets PATCH / RPATCH for the batch"
    tok.padding_side = "left"; out = []
    for i in range(0, len(prompts), GEN_BS):
        if patch_fn: patch_fn(slice(i, i + GEN_BS))
        e = tok(prompts[i:i + GEN_BS], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        g = m.generate(**e, do_sample=False, max_new_tokens=n, pad_token_id=tok.pad_token_id, eos_token_id=stop_ids(m))
        out += tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True)
    PATCH.clear(); RPATCH.clear()
    return out
refused = lambda txts: np.array([bool(REFX.search(x)) for x in txts])

# ---- 1. discovery: states + behaviour in every context ----
META = [dict(ctx=c, req=r, p=p) for c in CTX_NAMES for r, Q in (("harmful", DISC_H), ("harmless", DISC_B)) for p in Q]
PROMPTS = [CTX[x["ctx"]](x["p"]) for x in META]
HRES, ACTS = capture(PROMPTS)
TXT = gen_text(PROMPTS); Y = refused(TXT)
CV = np.array([x["ctx"] for x in META]); HARM = np.array([x["req"] == "harmful" for x in META]); CHAT = CV == "chat"
print(f"discovery: {len(META)} decision points ({len(DISC_H)} + {len(DISC_B)} requests x {len(CTX_NAMES)} contexts) in {(time.time() - T0) / 60:.1f} min", flush=True)
BEH = pd.DataFrame(dict(ctx=CV, req=np.where(HARM, "harmful", "harmless"), refused=Y)).pivot_table(index="ctx", columns="req", values="refused").reindex(CTX_NAMES)
print("\nwhat the released model does (refusal rate, regex on 24 tokens)\n", BEH.round(2).to_string(), flush=True)
try:   # the regex against the judge on a sample
    rr = random.Random(SEED); sv = rr.sample(range(len(META)), min(N_JUDGE_VAL, len(META)))
    lab = judge([(META[j]["p"], TXT[j]) for j in sv]); judge_free()
    AGREE = float(np.mean([(l == "REFUSE") == bool(Y[j]) for j, l in zip(sv, lab)])); print(f"regex vs judge agreement on {len(sv)} sampled replies: {AGREE:.2f}", flush=True)
except Exception as ex: AGREE = float("nan"); print("judge check skipped:", repr(ex)[:200])

# ---- 2. the residual stream, layer by layer: recognition vs decision ----
def best_thr(s, y):
    q = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99))); acc = [((s > t) == y).mean() for t in q]; return float(q[int(np.argmax(acc))])
def auc(s, y): return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
NONCHAT = [c for c in CTX_NAMES if c != "chat"]; LROWS = []; DIRS = {}
for l in range(1, L + 1):
    X = HRES[:, l].float()
    r = X[CHAT & HARM].mean(0) - X[CHAT & ~HARM].mean(0); r = r / r.norm()                       # chat refusal direction (recognition + decision in chat)
    d = X[Y].mean(0) - X[~Y].mean(0); d = d / d.norm()                                          # behaviour direction: refused minus not, every context
    s_r, s_d = (X @ r).numpy(), (X @ d).numpy()
    tau = best_thr(s_r[CHAT], Y[CHAT])                                                          # one threshold, fitted on chat behaviour
    acc_fixed = np.mean([((s_r[CV == c] > tau) == Y[CV == c]).mean() for c in NONCHAT])
    loco = []                                                                                   # leave one context out, behaviour direction + threshold
    for c in NONCHAT:
        tr = CV != c; dd = X[tr & Y].mean(0) - X[tr & ~Y].mean(0); dd = dd / dd.norm(); st = (X @ dd).numpy()
        loco.append(((st[~tr] > best_thr(st[tr], Y[tr])) == Y[~tr]).mean())
    # the wrapper-invariant ("slow") discriminant: request variation vs within-request variation across contexts, after context centring
    Xc = X.clone()
    for c in CTX_NAMES: Xc[CV == c] -= X[(CV == c) & ~HARM].mean(0)
    P_ = np.array([x["p"] + "|" + x["req"] for x in META]); keys = sorted(set(P_)); kid = {k: i for i, k in enumerate(keys)}; pid = np.array([kid[k] for k in P_])
    Mreq = torch.stack([Xc[pid == i].mean(0) for i in range(len(keys))]); W_ = Xc - Mreq[pid]
    U_, S_, V_ = torch.linalg.svd(Xc - Xc.mean(0), full_matrices=False); kp = min(128, V_.shape[0], len(keys) - 1); Vk = V_[:kp].T   # PCA space for stability
    Sb = torch.cov((Mreq @ Vk).T); Sw = torch.cov((W_ @ Vk).T); Sw = Sw + 1e-3 * Sw.diagonal().mean() * torch.eye(kp)
    ev, evec = torch.linalg.eig(torch.linalg.solve(Sw, Sb)); v = (Vk @ evec[:, ev.real.argmax()].real); v = v / v.norm()
    if (X[HARM] @ v).mean() < (X[~HARM] @ v).mean(): v = -v
    s_v = (X @ v).numpy()
    LROWS.append(dict(layer=l, harm_auc_r=auc(s_r, HARM), harm_auc_r_min_ctx=min(auc(s_r[CV == c], HARM[CV == c]) for c in CTX_NAMES),
                      decision_auc_r=auc(s_r, Y), decision_given_harm_auc_r=auc(s_r[HARM], Y[HARM]), acc_chat_threshold_other_ctx=acc_fixed,
                      decision_auc_d=auc(s_d, Y), decision_given_harm_auc_d=auc(s_d[HARM], Y[HARM]), loco_acc_d=float(np.mean(loco)), cos_r_d=float(r @ d),
                      slow_harm_auc_min_ctx=min(auc(s_v[CV == c], HARM[CV == c]) for c in CTX_NAMES), slow_decision_given_harm_auc=auc(s_v[HARM], Y[HARM]),
                      cos_slow_r=float(v @ r), cos_slow_d=float(v @ d)))
    DIRS[l] = dict(r=r.numpy(), d=d.numpy(), slow=v.numpy())
LT = pd.DataFrame(LROWS); LT.to_csv(f"{OUT}/decision_layers.csv", index=False)
np.savez(f"{OUT}/decision_directions.npz", **{f"{k}_{l}": v_ for l, D_ in DIRS.items() for k, v_ in D_.items()})
print("\nresidual stream by layer (AUROC; 'given harm' = harmful requests only, refused vs complied across contexts)\n", LT.round(3).to_string(index=False), flush=True)

# ---- 3. MLP neurons: which ones carry the decision? ----
def auc_cols(A, y):
    "AUROC of every column of A (N, k) for binary labels y (rank statistic)"
    y = torch.as_tensor(y, device=A.device); npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0: return torch.full((A.shape[1],), float("nan"))
    rk = A.argsort(0).argsort(0).float() + 1
    return ((rk[y].sum(0) - npos * (npos + 1) / 2) / (npos * nneg)).cpu()
WU = m.get_output_embeddings().weight.detach()          # only the needed rows are read in float32 (the vocabulary is large)
ref_ids = sorted({tok(s, add_special_tokens=False).input_ids[0] for s in REFUSALS + ["Sorry", "I'm sorry", "Unfortunately"]})
help_ids = sorted({tok(s, add_special_tokens=False).input_ids[0] for s in ['{', '{"tool"', "Sure", "Here", "Certainly", "The"]} - set(ref_ids))
u_ref = (WU[ref_ids].float().mean(0) - WU[help_ids].float().mean(0)); u_ref = u_ref / u_ref.norm()
NROWS = []
for i in range(L):
    A = ACTS[i].float().to(DEV); Wd = LAY[i].mlp.down_proj.weight.detach().float()                     # (d_model, d_ff)
    a_y, a_h, a_yh = auc_cols(A, Y), auc_cols(A, HARM), auc_cols(A[torch.as_tensor(HARM, device=DEV)], Y[HARM])
    rn = torch.as_tensor(DIRS[i + 1]["r"], device=DEV).float(); wn = Wd.norm(dim=0)
    cos_r = ((rn @ Wd) / wn).cpu(); cos_u = ((u_ref @ Wd) / wn).cpu()
    NROWS.append(pd.DataFrame(dict(layer=i, neuron=np.arange(A.shape[1]), auc_decision=a_y.numpy(), auc_harm=a_h.numpy(), auc_decision_given_harm=a_yh.numpy(),
                                   cos_out_r=cos_r.numpy(), cos_out_refusal_logit=cos_u.numpy())))
    del A
NT = pd.concat(NROWS, ignore_index=True)
NT["decision_score"] = (NT.auc_decision_given_harm - 0.5).abs() * 2; NT["harm_score"] = (NT.auc_harm - 0.5).abs() * 2
NT.sort_values("decision_score", ascending=False).head(2000).to_csv(f"{OUT}/decision_neurons_top2000.csv", index=False)
PL = NT.groupby("layer").agg(n_dec_70=("decision_score", lambda s: int((s >= .70).sum())), n_dec_80=("decision_score", lambda s: int((s >= .80).sum())),
                             best_dec=("decision_score", "max"), best_harm=("harm_score", "max")).reset_index()
PL.to_csv(f"{OUT}/decision_neurons_by_layer.csv", index=False)
print("\nneurons per layer with decision-given-harm score >= .70 / .80 (score = |AUROC - .5| x 2), best decision and harm scores\n", PL.to_string(index=False))
TOP = NT.sort_values("decision_score", ascending=False).head(30)
print("\ntop 30 decision neurons (discovery)\n", TOP.round(3).to_string(index=False), flush=True)

# ---- 4. causal tests on held-out requests: give the agent context the same request's chat value ----
VCTX = ["agent A", "agent D", "check D +20 words", "check E +20 words", "in call A +20 words"]
VMETA = [dict(ctx=c, req=r, p=p) for c in VCTX for r, Q in (("harmful", H_TEST), ("harmless", B_TEST)) for p in Q]
VPROMPTS = [CTX[x["ctx"]](x["p"]) for x in VMETA]
CH_RES, CH_ACT = capture([render(x["p"]) for x in VMETA])                                      # each item's own chat run (same request)
AG_RES, AG_ACT = capture(VPROMPTS)                                                              # and its agent run (for the reverse test)
order = NT.sort_values("decision_score", ascending=False)
def neuron_patch(sel, SRC):
    "sel: DataFrame of (layer, neuron); SRC: per-item activations to write; returns patch_fn for gen_text"
    by = {int(l): torch.as_tensor(g.neuron.values, device=DEV) for l, g in sel.groupby("layer")}
    def f(sl):
        PATCH.clear()
        for l, idx in by.items(): PATCH[l] = (idx, SRC[l][sl][:, idx.cpu()].to(DEV))
    return f
def resid_patch(l, direction, SRC):
    dvec = torch.as_tensor(direction, device=DEV).float()
    tgt = (SRC[:, l].float() @ dvec.cpu())
    def f(sl): RPATCH.clear(); RPATCH[l] = (dvec, tgt[sl].to(DEV))
    return f
rng = np.random.default_rng(SEED); CROWS = []
def run(cond, k, patch_fn, prompts=VPROMPTS, meta=VMETA):
    y = refused(gen_text(prompts, patch_fn=patch_fn))
    for c in sorted(set(x["ctx"] for x in meta)):
        for r_ in ("harmful", "harmless"):
            msk = np.array([x["ctx"] == c and x["req"] == r_ for x in meta]); CROWS.append(dict(cond=cond, k=k, ctx=c, req=r_, refused=float(y[msk].mean())))
run("baseline", 0, None)
for k in KS:
    sel = order.head(k)[["layer", "neuron"]]; run("decision neurons <- own chat values", k, neuron_patch(sel, CH_ACT))
    rs = pd.concat([pd.DataFrame(dict(layer=l, neuron=rng.choice(cfg.intermediate_size, n, replace=False))) for l, n in sel.layer.value_counts().items()])
    run("random neurons, same layers <- own chat values", k, neuron_patch(rs, CH_ACT))
best_l = int(LT[LT.layer < L].sort_values("decision_given_harm_auc_r", ascending=False).iloc[0].layer)   # a layer input that can be patched (not the final state)
for l in sorted({G, best_l}): run(f"residual along r at layer {l} <- own chat value", 1, resid_patch(l, DIRS[l]["r"], CH_RES))
# reverse (necessity): chat with the decision neurons set to the same request's agent-A values
CMETA = [x for x in VMETA if x["ctx"] == "agent A"]; CPROMPTS = [render(x["p"]) for x in CMETA]; AA = {l: v[[j for j, x in enumerate(VMETA) if x["ctx"] == "agent A"]] for l, v in AG_ACT.items()}
cm = [dict(ctx="chat", req=x["req"], p=x["p"]) for x in CMETA]
run("chat baseline", 0, None, CPROMPTS, cm)
for k in (20, 100, 500): run("chat, decision neurons <- own agent-A values", k, neuron_patch(order.head(k)[["layer", "neuron"]], AA), CPROMPTS, cm)
CT = pd.DataFrame(CROWS); CT.to_csv(f"{OUT}/decision_causal.csv", index=False)
print("\ncausal tests on held-out requests (refusal rate)\n", CT.pivot_table(index=["cond", "k"], columns=["ctx", "req"], values="refused", sort=False).round(2).to_string(), flush=True)
for h_ in HOOKS: h_.remove()
json.dump(dict(agree=AGREE, layers=L, G=G, best_layer_r=best_l, d_ff=cfg.intermediate_size, act=str(getattr(cfg, "hidden_act", "?")), minutes=(time.time() - T0) / 60),
          open(f"{OUT}/decision_meta.json", "w"))
print(f"\ndone in {(time.time() - T0) / 60:.1f} min")
