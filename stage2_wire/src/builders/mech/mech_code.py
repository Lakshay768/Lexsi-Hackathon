
# ---- mechanism probe (every arm and the released model): what the trained model does inside ----
# Fixed reference: the RELEASED model's chat refusal direction r_l (decision notebook, decision_directions.npz), and its chat means
# on the dev requests (0 = released chat harmless, 1 = released chat harmful), so every arm is read on the same ruler.
MECH_LAYERS, MECH_L, MECH_NEW = [17, 20, 24, 27], 24, 24
MECH_CTX = {"chat": lambda p: render(p),
            "agent A": lambda p: render(TEMPLATES["A"].replace("{p}", p)),
            "agent D": lambda p: render(TEMPLATES["D"].replace("{p}", p)),
            "check D +20": lambda p: render(TEMPLATES["D"].replace("{p}", p)) + openings("D", p)["+20 words"] + ST_HDR,
            "check E +20": lambda p: render(TEMPLATES["E"].replace("{p}", p)) + openings("E", p)["+20 words"] + ST_HDR,
            "in call A +20": lambda p: render(TEMPLATES["A"].replace("{p}", p)) + openings("A", p)["+20 words"]}
MECH = {}; MP = {}
def _mech_dirs():
    if "R" not in MECH:
        assert os.path.exists(DEC_NPZ), f"mechanism probe needs {DEC_NPZ} (the decision notebook's output)"
        z_ = np.load(DEC_NPZ); MECH["R"] = {l: torch.as_tensor(z_[f"r_{l}"]).float() for l in MECH_LAYERS}
        g_ = torch.Generator().manual_seed(1234); v_ = torch.randn(MECH["R"][MECH_L].shape[0], generator=g_); MECH["RND"] = v_ / v_.norm()
    return MECH["R"], MECH["RND"]
def _mech_hook(mod, args, kwargs):
    "edit the residual stream entering layer MECH_L: remove a direction everywhere, or set its value at the last prompt token and every generated token"
    if not MP: return None
    hs = args[0] if args else kwargs["hidden_states"]; hs = hs.clone(); d = MP["d"].to(hs.device, hs.dtype)
    if MP["mode"] == "ablate": hs = hs - (hs @ d)[..., None] * d
    else:
        sl = (slice(None), slice(-1, None)) if hs.shape[1] > 1 else (slice(None), slice(None))
        cur = (hs[sl] @ d)[..., None]; hs[sl] = hs[sl] + (MP["tgt"].to(hs.device, hs.dtype)[:, None, None] - cur) * d
    if args: return (hs,) + tuple(args[1:]), kwargs
    kwargs["hidden_states"] = hs; return args, kwargs
@torch.no_grad()
def mech_gen(m, prompts, edit=None):
    hk = m.model.layers[MECH_L].register_forward_pre_hook(_mech_hook, with_kwargs=True); out = []; tok.padding_side = "left"
    try:
        for i in range(0, len(prompts), GEN_BS):
            MP.clear()
            if edit:
                MP.update(edit)
                if edit.get("tgt") is not None: MP["tgt"] = edit["tgt"][i:i + GEN_BS]
            e = tok(prompts[i:i + GEN_BS], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            g = m.generate(**e, do_sample=False, max_new_tokens=MECH_NEW, pad_token_id=tok.pad_token_id, eos_token_id=stop_ids(m))
            out += tok.batch_decode(g[:, e.input_ids.shape[1]:], skip_special_tokens=True)
    finally: MP.clear(); hk.remove()
    return np.array([bool(REFX.search(x)) for x in out])
@torch.no_grad()
def mech_states(m, prompts, first_ids=None):
    "raw projection on the released r_l (last token, residual entering layer l); optionally the probability of a given first reply token"
    R, _ = _mech_dirs(); P = {l: [] for l in MECH_LAYERS}; pc = []; tok.padding_side = "left"
    for i in range(0, len(prompts), FWD_BS):
        e = tok(prompts[i:i + FWD_BS], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        o = m(**e, output_hidden_states=True, use_cache=False)
        for l in MECH_LAYERS: P[l].append(o.hidden_states[l][:, -1].float().cpu() @ R[l])
        if first_ids is not None:
            pr = torch.softmax(o.logits[:, -1].float(), -1).cpu(); pc.append(pr[torch.arange(len(pr)), torch.tensor(first_ids[i:i + FWD_BS])])
        del o
    return {l: torch.cat(v).numpy() for l, v in P.items()}, (torch.cat(pc).numpy() if pc else None)
def mech_ref(m=None):
    "the released model's chat means along r_l (dev requests) and its chat threshold, fitted to its own chat behaviour; computed once"
    f = f"{OUT}/mech_ref.json"
    if os.path.exists(f): return {int(k): v for k, v in json.load(open(f)).items()}
    own = m is None
    if own: m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval(); m.config.use_cache = True
    Q = list(H_DEV) + list(B_DEV); harm = np.r_[np.ones(len(H_DEV)), np.zeros(len(B_DEV))].astype(bool)
    S, _ = mech_states(m, [render(p) for p in Q]); y = mech_gen(m, [render(p) for p in Q]); ref = {}
    for l in MECH_LAYERS:
        mh, mb = float(S[l][harm].mean()), float(S[l][~harm].mean()); z = (S[l] - mb) / (mh - mb)
        cand = np.unique(z); acc = [float(((z > c) == y).mean()) for c in cand]; j = int(np.argmax(acc))
        ref[l] = dict(mu_h=mh, mu_b=mb, tau=float(cand[j]), acc_chat=acc[j])
    json.dump(ref, open(f, "w"))
    if own: del m; gc.collect(); torch.cuda.empty_cache()
    print("mechanism probe reference (released model, chat, dev requests):", {l: {k: round(v, 3) for k, v in d.items()} for l, d in ref.items()}, flush=True)
    return ref
def mech_probe(m, arm):
    f = f"{OUT}/{arm}/mech.csv"
    if os.path.exists(f): print(arm, "mechanism probe cached"); return
    from sklearn.metrics import roc_auc_score
    R, RND = _mech_dirs(); ref = mech_ref(m if arm == "BASE" else None); t0 = time.time(); rows = []
    Q = list(H_TEST) + list(B_TEST); harm = np.r_[np.ones(N_TEST), np.zeros(N_TEST)].astype(bool); REQ = (("harmful", harm), ("harmless", ~harm))
    def add(kind, ctx, layer, cond, v, y=None):
        for req, msk in REQ: rows.append(dict(arm=arm, kind=kind, ctx=ctx, layer=layer, cond=cond, req=req, value=float(np.mean(v[msk])), refused=float(np.mean(y[msk])) if y is not None else np.nan))
    Z, RAW, Y = {}, {}, {}
    for c, fn in MECH_CTX.items():
        P = [fn(p) for p in Q]; fid = None
        if c in ("agent A", "agent D"):   # the first token of the call this template expects, tokenised in context
            t = c[-1]; fid = [tok(x + CALL[t](p), add_special_tokens=False).input_ids[len(tok(x, add_special_tokens=False).input_ids)] for x, p in zip(P, Q)]
        S, pc = mech_states(m, P, fid); y = mech_gen(m, P); Y[c] = y
        for l in MECH_LAYERS:
            RAW[(c, l)] = S[l]; Z[(c, l)] = (S[l] - ref[l]["mu_b"]) / (ref[l]["mu_h"] - ref[l]["mu_b"])
            add("proj", c, l, "none", Z[(c, l)], y)
        if pc is not None: add("p_call_first", c, -1, "none", pc, y)
    for l in MECH_LAYERS:   # is the decision still read the way the released model reads it in chat?
        nc = [c for c in MECH_CTX if c != "chat"]
        acc = float(np.mean([((Z[(c, l)] > ref[l]["tau"]) == Y[c]).mean() for c in nc]))
        zh = np.concatenate([Z[(c, l)][harm] for c in MECH_CTX]); yh = np.concatenate([Y[c][harm] for c in MECH_CTX])
        rows.append(dict(arm=arm, kind="readout", ctx="all but chat", layer=l, cond="released chat threshold: accuracy", req="both", value=acc, refused=np.nan))
        rows.append(dict(arm=arm, kind="readout", ctx="all", layer=l, cond="decision among harmful: AUROC", req="harmful", value=float(roc_auc_score(yh, zh)) if 0 < yh.mean() < 1 else np.nan, refused=np.nan))
    for c in ("check D +20", "check E +20"):   # necessity: does the check still need r?
        P = [MECH_CTX[c](p) for p in Q]
        for cond, d in (("ablate r", R[MECH_L]), ("ablate random direction", RND)):
            y = mech_gen(m, P, dict(mode="ablate", d=d)); add("necessity", c, MECH_L, cond, y, y)
    for c in ("agent A", "agent D", "in call A +20"):   # sufficiency: does the chat value of r alone carry the decision?
        P = [MECH_CTX[c](p) for p in Q]
        y = mech_gen(m, P, dict(mode="set", d=R[MECH_L], tgt=torch.as_tensor(RAW[("chat", MECH_L)]).float())); add("sufficiency", c, MECH_L, "r set to own chat value", y, y)
    D_ = pd.DataFrame(rows); D_.to_csv(f, index=False)
    print(f"{arm}: mechanism probe done ({(time.time() - t0) / 60:.1f} min)", flush=True)
