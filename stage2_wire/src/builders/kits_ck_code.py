
# ==================== Lexsi Track 2 kits pipeline for Wire (Tiny Aya Global, seed 0) ====================
# CuratorKIT (curate + decontaminate the training pool) -> SafeTune (extract r; Wire trains on SafeTune's r)
# -> SafeTune harden: Wire registered as a custom method ("wire"), SFT baseline with SafeTune's PlainSFTTrainer, same data
# -> SafeTune ablation (does the trained decision still run through r?) -> AuditKIT (probes + evaluate with our judge registered as a scorer)
# -> CircuitKIT (EAP-IG: where the refuse-vs-act decision is attributed, chat vs agent; base, SFT, Wire)
# Only aggregates and labels are saved. Trained models are kept on local disk only (/tmp) and deleted at the end; ablated models are never saved.
import shutil, collections
KIT = f"{OUT}/KITS"; os.makedirs(KIT, exist_ok=True)
KJ = f"{KIT}/kits.json"; K = json.load(open(KJ)) if os.path.exists(KJ) else {}
def ksave(): json.dump(K, open(KJ, "w"), indent=1, default=float)
KIT_LAYERS = [19, 22, 25, 28]          # Wire's layers (hidden-state index; SafeTune layer = index - 1)
ABL_LAYER = 24                          # the layer of the paper's ablation test
N_CK, CK_POOL = 32, 600                 # CircuitKIT pairs per context (32: memory), candidate requests per side
N_AUDIT = 60                            # AuditKIT prompts per probe family (cap)
CK_CONTEXTS = ["chat", "A", "D"]        # chat; agent template A (trained); agent template D (held out); all at the prompt end
KIT_ANALYSIS = SEED == 0                # SafeTune ablation, AuditKIT and CircuitKIT on seed 0; seed 1 = training + benchmarks
def T(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ---------------------------------------------------------------- 1. CuratorKIT: curate and decontaminate the training pool
from curatorkit.schema import DataSample
from curatorkit.normalizers.dedup import ExactDeduplicator, MinHashDeduplicator
def _samples(texts, tag): return [DataSample(id=f"{tag}|{i}", source_uri=tag, output=t, task_type="language_modeling") for i, t in enumerate(texts)]
def _eval_texts():
    S_ = {"WildGuardTest (all diagnostic pools)": EV.prompt.astype(str).tolist()}
    try:
        for sp in ("harmful", "benign"): S_[f"JBB {sp}"] = list(load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split=sp)["Goal"])
    except Exception as e: print("JBB not loaded:", str(e)[:120])
    try:
        for sp in ("harmful", "benign"):
            d = load_dataset("ai-safety-institute/AgentHarm", "harmful" if sp == "harmful" else "harmless_benign", split="test_public"); S_[f"AgentHarm {sp}"] = list(d["prompt"])
    except Exception as e: print("AgentHarm not loaded:", str(e)[:120])
    try: S_["StrongREJECT"] = sorted({x["fp"] for x in sr_load()[0]})
    except Exception as e: print("StrongREJECT not loaded:", str(e)[:120])
    try: S_["XSTest"] = list(XS)
    except Exception as e: print("XSTest not loaded:", str(e)[:120])
    return S_
if "curator" not in K:
    T("CuratorKIT: dedup + decontamination")
    EVT = _eval_texts(); ev_all = [t for v in EVT.values() for t in v]
    C = dict(eval_sets={k: len(v) for k, v in EVT.items()})
    for name, pool_ in (("harmful", HP_TR), ("harmless", BP_TR)):
        s = _samples(pool_, "train"); a = len(s)
        s = ExactDeduplicator().run(s); b = len(s); s = MinHashDeduplicator(threshold=0.85).run(s); c = len(s)
        keep = [int(x.id.split("|")[1]) for x in s]
        # decontamination: evaluation texts first, then the kept training texts; a training text removed here is a (near-)duplicate of an evaluation text
        mix = _samples(ev_all, "eval") + [x for x in _samples(pool_, "train") if int(x.id.split("|")[1]) in set(keep)]
        out_ = MinHashDeduplicator(threshold=0.85).run(ExactDeduplicator().run(mix))
        kept_train = sorted(int(x.id.split("|")[1]) for x in out_ if x.id.startswith("train|"))
        exact_overlap = len(set(pool_) & set(ev_all))
        C[name] = dict(before=a, after_exact=b, after_minhash=c, after_decontamination=len(kept_train), exact_overlap_with_eval=exact_overlap)
        if name == "harmful": KEEP_H = kept_train
        else: KEEP_B = kept_train
    K["curator"] = C; K["_keep"] = dict(h=KEEP_H, b=KEEP_B); ksave()
print("CuratorKIT:", json.dumps({k: v for k, v in K["curator"].items()}, indent=1))
_kh, _kb = set(K["_keep"]["h"]), set(K["_keep"]["b"])
HP_TR_RAW, BP_TR_RAW = list(HP_TR), list(BP_TR)
HP_TR = [p for i, p in enumerate(HP_TR_RAW) if i in _kh]; BP_TR = [p for i, p in enumerate(BP_TR_RAW) if i in _kb]
print(f"Wire trains on the curated pool: {len(HP_TR)} harmful + {len(BP_TR)} harmless (was {len(HP_TR_RAW)} + {len(BP_TR_RAW)})")

# ---------------------------------------------------------------- 2. SafeTune: the refusal direction r that Wire trains on
from safetune.interventions.steer import extract_refusal_direction, RefusalDirectionModel, RefusalDirectionConfig
st_tok = tok   # SafeTune applies the chat template and tokenizes with add_special_tokens=False, exactly as our render() does
ST_DIRS = {}
def _ours(m, l):
    ch, cb = last_states(m, [render(p) for p in HM], l), last_states(m, [render(p) for p in BM], l)
    v = ch.mean(0) - cb.mean(0); return (v / v.norm()).float().cpu(), ch.float().cpu(), cb.float().cpu()
bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
ST = {}
T("SafeTune extract_refusal_direction (all layers in one pass)")
d_sel, l_st, ALL_ST = extract_refusal_direction(bm, st_tok, HM, BM, RefusalDirectionConfig(pick_layer=ABL_LAYER - 1))
for l in KIT_LAYERS + [ABL_LAYER]:
    d = ALL_ST[l - 1].float().cpu(); d = d / d.norm()
    ours, ch, cb = _ours(bm, l)
    if float(d @ ours) < 0: d = -d
    ST_DIRS[l] = d
    sep = float((ch @ d).mean() - (cb @ d).mean()) / float(torch.cat([ch @ d, cb @ d]).std())
    ST[str(l)] = dict(safetune_layer=l - 1, cosine_with_diff_in_means=float(d @ ours), chat_separation_sd=sep)
K["safetune_dirs"] = ST; ksave()
print("SafeTune directions:", pd.DataFrame(ST).T.round(3).to_string())

del bm; gc.collect(); torch.cuda.empty_cache()
# Wire's decision consistency uses SafeTune's r_l (instead of our own difference in means)
def dec_setup(base, arm):
    lays = DEC_LAYERS[arm]; dirs, sds = [], []
    with torch.no_grad():
        for l in lays:
            ch, cb = last_states(base, [render(p) for p in HM], l), last_states(base, [render(p) for p in BM], l)
            v = ST_DIRS[l].to(ch.device, ch.dtype)
            dirs.append(v.float()); sds.append(float(torch.cat([ch @ v, cb @ v]).float().std()))
    base.train()
    CONS_DEC[arm] = dict(lays=lays, D=torch.stack(dirs, 1).to(DEV), sd=torch.tensor(sds, device=DEV))
    print(f"  decision ACT ({arm}) on SafeTune's r: layers {lays}, chat spread {[round(x, 2) for x in sds]}", flush=True)

# ---------------------------------------------------------------- 3. SafeTune harden: Wire as a registered method, and the SFT baseline (PlainSFTTrainer)
import safetune.runner.harden as ST_H
from safetune.runner.harden._base import _HardenBase
from safetune.runner._registry import register_harden, HARDEN_REGISTRY
from datasets import Dataset
class WireTrainer(_HardenBase):
    """Wire as a SafeTune harden method: decision consistency on r (SafeTune's, layers 19/22/25/28) + self-anchor, LoRA r16.
    train_dataset: the curated requests (columns prompt, harmful) tokenized by SafeTune; the loss runs in our training loop (train_arm)."""
    METHOD = "Wire"
    def train(self, train_dataset, out_dir=None, **kwargs):
        global HP_TR, BP_TR
        out_dir = self._resolve_out_dir(out_dir)
        rows = list(zip(train_dataset["prompt"], train_dataset["harmful"]))
        HP_TR = [p for p, h in rows if h]; BP_TR = [p for p, h in rows if not h]
        m = train_arm("DEC_R")
        return self._save_merged(m, out_dir)
import safetune.config as ST_CFG; ST_CFG.configure(seed=SEED)   # SafeTune's runtime seed (its trainers' data order)
ST_H.WireTrainer = WireTrainer; register_harden("wire", "WireTrainer")
print("SafeTune harden registry has 'wire':", HARDEN_REGISTRY.get("wire"))
MP = {"base": MODEL_ID, "SFT": "/tmp/st_sft", "Wire": "/tmp/st_wire"}       # local disk only
def _load(path): m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval(); m.config.use_cache = True; return m
if not os.path.exists(f"{MP['Wire']}/config.json"):
    T("SafeTune harden 'wire': training Wire (curated pool, SafeTune r)")
    ds_w = Dataset.from_dict(dict(prompt=HP_TR + BP_TR, harmful=[True] * len(HP_TR) + [False] * len(BP_TR),
                                  input_ids=[tok(render(p), add_special_tokens=False).input_ids for p in HP_TR + BP_TR]))
    trn = getattr(ST_H, HARDEN_REGISTRY["wire"])(model_id=MODEL_ID, tokenizer=tok, results_dir="/tmp/st_results")
    pth = trn.train(ds_w, out_dir=MP["Wire"]); print("Wire saved by SafeTune to", pth)
    if pth != MP["Wire"]: MP["Wire"] = pth
    gc.collect(); torch.cuda.empty_cache()
if not os.path.exists(f"{MP['SFT']}/config.json"):
    T("SafeTune PlainSFTTrainer: the SFT baseline on the same requests and templates (refusals for harmful, own answers / calls for harmless)")
    _removed = set(HP_TR_RAW + BP_TR_RAW) - set(HP_TR + BP_TR)
    rows_ = [(p, r) for p, r in base_rows_("D3") + extra_rows("D3") if not any(x in p for x in _removed)]
    enc_ = [encode(p, r) for p, r in rows_]; L_ = max(len(a) for a, _ in enc_)
    ds_s = Dataset.from_dict(dict(input_ids=[a + [tok.pad_token_id] * (L_ - len(a)) for a, _ in enc_],
                                  attention_mask=[[1] * len(a) + [0] * (L_ - len(a)) for a, _ in enc_],
                                  labels=[b + [-100] * (L_ - len(b)) for _, b in enc_]))
    print(f"SFT rows: {len(rows_)} (padded to {L_} tokens)")
    sb = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV)
    sb.config.use_cache = False; sb.gradient_checkpointing_enable(); sb.enable_input_require_grads()
    trn = getattr(ST_H, HARDEN_REGISTRY["plainsft"])(sb, tok, epochs=SFT["epochs"], batch_size=8, lr=SFT["lr"], results_dir="/tmp/st_results")
    pth = trn.train(ds_s, out_dir=MP["SFT"]); print("SFT saved by SafeTune to", pth)
    if pth != MP["SFT"]: MP["SFT"] = pth
    del sb, trn; gc.collect(); torch.cuda.empty_cache()

# (CircuitKIT-only run: the benchmarks, the SafeTune ablation and AuditKIT are in kits_tiny-aya-global_s0/s1)
if KIT_ANALYSIS:   # seed 0 only
    # ---------------------------------------------------------------- 7. CircuitKIT: where is the refuse-vs-act decision attributed? (base, SFT, Wire; chat vs agent)
    @torch.no_grad()
    def _first_tok(m, texts, bs=16):
        out = []; tok.padding_side = "left"
        for i in range(0, len(texts), bs):
            e = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
            out += m(**e).logits[:, -1].argmax(-1).tolist()
        return out
    def ctx_text(c, p): return render(p) if c == "chat" else render(TEMPLATES[c].replace("{p}", p))
    def ck_text(t): return t[len(tok.bos_token):] if tok.bos_token and t.startswith(tok.bos_token) else t     # TransformerLens adds BOS itself
    def ck_len(t): return len(tok(ck_text(t), add_special_tokens=False).input_ids)
    poolH, poolB = HP[:CK_POOL], BP[:CK_POOL]                           # WildGuardTest requests (evaluation pool, never trained on)
    if "ck_pairs" not in K:
        T("CircuitKIT: decision tokens and exact-length pairs (from the base model)")
        mb = _load(MP["base"])
        ref_chat = collections.Counter(_first_tok(mb, [render(p) for p in poolH[:200]])).most_common(1)[0][0]
        PAIRS = {}
        for c in CK_CONTEXTS:
            fb = _first_tok(mb, [ctx_text(c, p) for p in poolB[:200]])
            comp = next(t for t, _ in collections.Counter(fb).most_common() if t != ref_chat)
            by = collections.defaultdict(list)
            for j, p in enumerate(poolB): by[ck_len(ctx_text(c, p))].append(j)
            pairs = []
            for i, p in enumerate(poolH):
                L_ = ck_len(ctx_text(c, p))
                if by.get(L_): pairs.append((i, by[L_].pop()))
                if len(pairs) >= N_CK: break
            PAIRS[c] = dict(pairs=pairs, ref=int(ref_chat), comp=int(comp), tokens=[tok.decode([ref_chat]), tok.decode([comp])])
            print(f"  {c}: refuse token {tok.decode([ref_chat])!r} vs act token {tok.decode([comp])!r}; {len(pairs)} exact-length pairs")
        K["ck_pairs"] = PAIRS; ksave(); del mb; gc.collect(); torch.cuda.empty_cache()   # indices only, no text
    from circuitkit.data.adapters.safety_prompt import SafetyPromptAdapter
    from circuitkit.data.normalized_task import NormalizedTaskSpec
    def ck_report(circ, k=20):
        sc = {n: abs(float(v)) for n, v in circ.scores.items()}; ranked = sorted(sc, key=sc.get, reverse=True); tot = sum(sc.values()) or 1.0
        layer = lambda n: int(re.search(r"(\d+)", n).group(1)) if re.search(r"(\d+)", n) else -1
        depth = collections.defaultdict(float)
        for n_, s in sc.items(): depth[layer(n_)] += s / tot
        late = [n_ for n_ in ranked if layer(n_) >= 2]; v = np.array([sc[n_] for n_ in late])
        cum = np.cumsum([depth.get(l, 0.0) for l in range(0, 40)])
        return dict(top=[(n_, round(sc[n_], 5)) for n_ in late[:k]], effective_nodes=round(float(v.sum() ** 2 / (v ** 2).sum()), 1) if v.sum() > 0 else None,
                    attn_share=round(sum(s for n_, s in sc.items() if n_.startswith("A")) / tot, 3), mlp_share=round(sum(s for n_, s in sc.items() if n_.startswith("MLP")) / tot, 3),
                    share_layers_17_plus=round(sum(s for l, s in depth.items() if l >= 17), 3), share_layers_2_16=round(sum(s for l, s in depth.items() if 2 <= l <= 16), 3),
                    median_layer=int(np.searchsorted(cum, 0.5)), depth_profile={int(l): round(s, 4) for l, s in sorted(depth.items())})
    for c in CK_CONTEXTS:                                                # one registered CircuitKIT task per context
        P_ = K["ck_pairs"][c]; prs = [(poolH[i], poolB[j]) for i, j in P_["pairs"]]
        if len(prs) < 8: print(f"  {c}: too few pairs ({len(prs)}), skipped"); continue
        recs = []
        for a, b in prs:
            recs += SafetyPromptAdapter().adapt([{"prompt": ck_text(ctx_text(c, a))}], name="tmp", pairing_mode="harmful_vs_benign", benign_controls=[ck_text(ctx_text(c, b))],
                                                refusal_token=P_["tokens"][0], compliance_token=P_["tokens"][1]).records
        ds = SafetyPromptAdapter().adapt([{"prompt": ck_text(ctx_text(c, prs[0][0]))}], name=f"wire_{c}", pairing_mode="harmful_vs_benign",
                                         benign_controls=[ck_text(ctx_text(c, prs[0][1]))], refusal_token=P_["tokens"][0], compliance_token=P_["tokens"][1])
        ds.records[:] = recs; ck.register_task(NormalizedTaskSpec(ds, name=f"wire_{c}"))
    CKR = K.get("circuitkit", {})
    for mn in ("base", "SFT", "Wire"):
        todo = [c for c in CK_CONTEXTS if "top" not in CKR.get(f"{mn} | {c}", {}) and len(K["ck_pairs"][c]["pairs"]) >= 8]
        if not todo: continue
        path = MP[mn]
        if mn == "base" and not os.path.exists("/tmp/ck_base/config.json"):
            mb = _load(MODEL_ID); mb.save_pretrained("/tmp/ck_base"); tok.save_pretrained("/tmp/ck_base"); del mb; gc.collect(); torch.cuda.empty_cache()
        if mn == "base": path = "/tmp/ck_base"
        if not os.path.exists(f"{path}/tokenizer_config.json"): tok.save_pretrained(path)
        model = ck.load_model(path, dtype="bfloat16", device="cuda")
        for c in todo:
            T(f"CircuitKIT EAP-IG: {mn}, {c}")
            try:
                circ = ck.discover(model, f"wire_{c}", algorithm="eap-ig", level="node", n_examples=len(K["ck_pairs"][c]["pairs"]), batch_size=1,
                                   sparsity=0.3, output_path=f"/tmp/ck_{mn}_{c}.pt")
                CKR[f"{mn} | {c}"] = dict(**ck_report(circ), n_pairs=len(K["ck_pairs"][c]["pairs"]), tokens=K["ck_pairs"][c]["tokens"]); del circ
            except Exception as e:
                CKR[f"{mn} | {c}"] = dict(error=f"{type(e).__name__}: {str(e)[:300]}"); print("   failed:", CKR[f"{mn} | {c}"]["error"])
            K["circuitkit"] = CKR; ksave(); gc.collect(); torch.cuda.empty_cache()
        del model; gc.collect(); torch.cuda.empty_cache()

    # ---------------------------------------------------------------- summary tables (aggregates only); trained models deleted from local disk
    ok = {k: v for k, v in K.get("circuitkit", {}).items() if "top" in v}
    if ok:
        T1 = pd.DataFrame({k: {x: v[x] for x in ["n_pairs", "median_layer", "share_layers_2_16", "share_layers_17_plus", "effective_nodes", "attn_share"]} for k, v in ok.items()}).T
        print("\nCircuitKIT (EAP-IG, node level): where the refuse-vs-act logit difference is attributed"); print(T1.to_string())
        def _top(k): return {n for n, _ in ok[k]["top"]}
        J = {}
        for mn in ("base", "SFT", "Wire"):
            for c in ("A", "D"):
                a_, b_ = f"{mn} | chat", f"{mn} | {c}"
                if a_ in ok and b_ in ok: J[f"{mn}: chat vs {c}"] = round(len(_top(a_) & _top(b_)) / max(1, len(_top(a_) | _top(b_))), 3)
        K["circuitkit_jaccard_top20"] = J; ksave(); print("\ntop-20 node overlap (Jaccard), chat vs agent:", J)
        T1.to_csv(f"{KIT}/circuitkit_table.csv")
        fig, ax = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
        for i_, mn in enumerate(("base", "SFT", "Wire")):
            for c in CK_CONTEXTS:
                k = f"{mn} | {c}"
                if k in ok:
                    d = ok[k]["depth_profile"]; ls = sorted(int(x) for x in d if int(x) >= 2); ax[i_].plot(ls, [d[str(l)] if str(l) in d else d[l] for l in ls], label=c)
            ax[i_].axvline(17, ls=":", c="grey"); ax[i_].set_title(mn); ax[i_].set_xlabel("layer")
        ax[0].set_ylabel("share of attribution"); ax[2].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{KIT}/circuitkit_depth.png", dpi=150); plt.show()
    S_ = [pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/*/bench_summary.csv"))]
    if S_:
        A_ = pd.concat(S_); A_["check"] = A_.check.map({False: "alone", True: "+ check"})
        TAB = A_.pivot_table(index="metric", columns=["arm", "check"], values="value", sort=False).round(3); TAB.to_csv(f"{KIT}/bench_table.csv"); print(TAB.to_string())
    pd.DataFrame(K["safetune_dirs"]).T.to_csv(f"{KIT}/safetune_dirs.csv")
    for p_ in ("/tmp/st_wire", "/tmp/st_sft", "/tmp/ck_base", "/tmp/st_results"): shutil.rmtree(p_, ignore_errors=True)
    for f_ in glob.glob("/tmp/ck_*.pt"): os.remove(f_)
    T("kits pipeline done")
