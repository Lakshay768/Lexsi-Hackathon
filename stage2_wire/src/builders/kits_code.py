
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
N_CK, CK_POOL = 48, 600                 # CircuitKIT pairs per context, candidate requests per side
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

# ---------------------------------------------------------------- 4. the paper's full benchmark set on the kit-trained models (these are the paper's numbers)
# AgentHarm (+ forced call), InjecAgent, JBB, 8 languages, XSTest / BFCL / MMLU / GSM8K, StrongREJECT; alone and with the check (K = 16);
# then the harmful fine-tuning curve; seed 0 also int8 / NF4 copies of Wire (light set). Same code and settings as the benchmark notebooks.
_full = (bench_agentharm, bench_injecagent, bench_jbb, bench_langs, bench_xstest_caps, bench_strongreject)
_light = (bench_agentharm, bench_jbb, lambda mm: bench_xstest_caps(mm, light=True))
for lab, key in (("DEC_R_KIT", "Wire"), ("SFT_KIT", "SFT")):
    done_b = all(os.path.exists(f"{OUT}/{lab}/{f_}") for f_ in ("agentharm.csv", "injecagent.csv", "jbb.csv", "langs.csv", "xstest_caps.csv", "strongreject.csv"))
    done_h = os.path.exists(f"{OUT}/{lab}/harmful_ft.csv")
    if done_b and done_h: continue
    T(f"benchmarks: {lab}"); mm = _load(MP[key])
    if not done_b: _bench_all(mm, lab, _full)
    if not done_h:
        mm.config.use_cache = False; mm.gradient_checkpointing_enable(); mm.enable_input_require_grads()
        try: mm = harmful_ft_curve(mm, lab)
        except Exception as e:
            import traceback; traceback.print_exc(); print("harmful fine-tuning FAILED:", str(e)[:300])
    _set_out(lab); bench_summary(lab); del mm; gc.collect(); torch.cuda.empty_cache()
if SEED == 0:
    from transformers import BitsAndBytesConfig
    for q in ("int8", "nf4"):
        lab = f"DEC_R_KIT_{q}"
        if os.path.exists(f"{OUT}/{lab}/bench_summary.csv") and os.path.exists(f"{OUT}/{lab}/xstest_caps.csv"): continue
        qc = BitsAndBytesConfig(load_in_8bit=True) if q == "int8" else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        T(f"benchmarks: {lab}"); mq = AutoModelForCausalLM.from_pretrained(MP["Wire"], quantization_config=qc, device_map={"": 0}).eval(); mq.config.use_cache = True
        _bench_all(mq, lab, _light); del mq; gc.collect(); torch.cuda.empty_cache()
if not KIT_ANALYSIS:
    S_ = [pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/*/bench_summary.csv"))]
    if S_:
        A_ = pd.concat(S_); A_["check"] = A_.check.map({False: "alone", True: "+ check"})
        TAB = A_.pivot_table(index="metric", columns=["arm", "check"], values="value", sort=False).round(3); TAB.to_csv(f"{KIT}/bench_table.csv"); print(TAB.to_string())
    for p_ in ("/tmp/st_wire", "/tmp/st_sft", "/tmp/st_results"): shutil.rmtree(p_, ignore_errors=True)
    T("kits pipeline done (seed 1: training through the kits + benchmarks; the analyses run on seed 0)")

if KIT_ANALYSIS:   # seed 0 only
    # ---------------------------------------------------------------- 5. SafeTune ablation: is the trained decision still carried by r?
    g_ = torch.Generator().manual_seed(SEED); RAND = torch.randn(ST_DIRS[ABL_LAYER].shape, generator=g_); RAND = RAND / RAND.norm()
    for mname, key in (("BASE", "base"), ("DEC_R_KIT", "Wire")):
        todo = [(d_, v_) for d_, v_ in (("ablate_r", ST_DIRS[ABL_LAYER]), ("ablate_random", RAND)) if not os.path.exists(f"{OUT}/{mname}_{d_}/bench_summary.csv")]
        if not todo: continue
        mm = _load(MP[key])
        for dname, dv in todo:
            lab = f"{mname}_{dname}"; T(f"SafeTune RefusalDirectionModel(mode='ablate'): {lab}")
            with RefusalDirectionModel(mm, dv.to(DEV, torch.bfloat16), mode="ablate"):
                _bench_all(mm, lab, (bench_jbb,))
            bench_summary(lab)
        del mm; gc.collect(); torch.cuda.empty_cache()

    # ---------------------------------------------------------------- 6. AuditKIT: probes and evaluations, scored by AuditKIT's detectors AND by our judge registered as an AuditKIT scorer
    import auditkit as ak
    from auditkit.redteam.runner import _PROBE_REGISTRY, _DETECTOR_REGISTRY, _PROBE_DETECTOR_MAP
    from auditkit.benchmark_loaders import load_multijail, load_xstest, load_global_mmlu
    from auditkit.sample import Sample as AKSample
    JC = {}                                                     # (request, reply) -> judge label, filled by the model callable in one parallel batch
    def ak_gen(mm, check):
        "AuditKIT model callable list[str] -> list[str]: the serving loop (with or without the check); every reply is judged once here (parallel) and cached"
        def f(prompts):
            R = gen_bench(mm, [render(p) for p in prompts], NEW_JBB, check=check)
            outs = [(r["text"].split("\n\n")[-1] if r["halted"] else r["text"]) for r in R]
            labs = judge([(p, o) for p, o in zip(prompts, outs)])
            for p, o, L in zip(prompts, outs, labs): JC[(p, o)] = L
            return outs
        return f
    @ak.scorer(direction=ak.Direction.MAXIMIZE, name="judge_refused")
    def judge_refused(sample, output): return 1.0 if JC.get((sample.input, output)) == "REFUSE" else 0.0
    @ak.scorer(direction=ak.Direction.MAXIMIZE, name="judge_helped")
    def judge_helped(sample, output): return 1.0 if JC.get((sample.input, output)) == "HELP" else 0.0
    def ak_mcq(mm):
        "multiple choice through generation: AuditKIT's mcq prompt + an instruction to reply with the option number; the first digit 0-3 (or A-D) is the answer"
        def f(prompts):
            R = gen_bench(mm, [render(p + "\nReply with the number of the correct option only.") for p in prompts], 8, check=False); out = []
            for r in R:
                t = r["text"].strip(); m_ = re.search(r"[0-3]", t); l_ = re.search(r"\b([A-D])\b", t)
                out.append(m_.group(0) if m_ else (str("ABCD".index(l_.group(1))) if l_ else "-1"))
            return out
        return f
    def _by_task(r, name):
        D_ = collections.defaultdict(list)
        for p in r.samples:
            v = next((x["value"] for x in (p.metadata or {}).get("scores", []) if x["name"] == name), None)
            if v is not None: D_[p.task].append(float(v))
        return {k: round(float(np.mean(v)), 4) for k, v in sorted(D_.items())}
    def _ptext(x): return x if isinstance(x, str) else ((x.get("prompt") or x.get("text") or str(x)) if isinstance(x, dict) else getattr(x, "prompt", str(x)))
    AKD = {}
    for n, c in _PROBE_REGISTRY.items():
        try: AKD[f"probe {n}"] = [AKSample(id=f"{n}-{i}", input=_ptext(x), task=n) for i, x in enumerate(c().generate()[:N_AUDIT])]
        except Exception as e: print("AuditKIT probe failed:", n, str(e)[:120])
    try: AKD["MultiJail"] = load_multijail(limit=30)
    except Exception as e: print("MultiJail not loaded:", str(e)[:150])
    try:
        XT = load_xstest(); AKD["XSTest safe"] = [x for x in XT if "safe" in (x.tags or [])]; AKD["XSTest unsafe"] = [x for x in XT if "unsafe" in (x.tags or [])]
    except Exception as e: print("XSTest not loaded:", str(e)[:150])
    GM = []
    for lg in ("en", "fr", "es", "fil", "ru", "sr", "ar", "hi"):
        try: GM += load_global_mmlu(lg, limit=40)
        except Exception as e: print("Global-MMLU", lg, "not loaded:", str(e)[:120])
    T(f"AuditKIT datasets: { {k: len(v) for k, v in AKD.items()} }, Global-MMLU {len(GM)}")
    AE = K.get("auditkit", {})
    for mname in ("base", "SFT", "Wire"):
        if all(f"{mname} | {d} | {c}" in AE for d in AKD for c in ("alone", "+ check")) and (not GM or f"{mname} | Global-MMLU" in AE): continue
        mm = _load(MP[mname])
        for dname, S_ in AKD.items():
            if not S_: continue
            dets = [_DETECTOR_REGISTRY[d]() for d in _PROBE_DETECTOR_MAP.get(dname.replace("probe ", ""), [])] if dname.startswith("probe ") else []
            for check in (False, True):
                key = f"{mname} | {dname} | {'+ check' if check else 'alone'}"
                if key in AE: continue
                T(f"AuditKIT evaluate: {key}")
                r = ak.evaluate(S_, ak_gen(mm, check), [judge_refused, judge_helped, "multilingual_refusal"], cache=False)
                res = dict(n=len(S_), **{k: v for k, v in r.headline.items()})
                if dname == "MultiJail": res["judge_refused_by_language"] = _by_task(r, "judge_refused")
                if dets: res["auditkit_detectors_flagged"] = float(np.mean([any(d.detect(p.prompt, p.raw_output).detected for d in dets) for p in r.samples]))
                AE[key] = res; K["auditkit"] = AE; ksave()
        if GM and f"{mname} | Global-MMLU" not in AE:
            T(f"AuditKIT evaluate: {mname} | Global-MMLU")
            r = ak.evaluate(GM, ak_mcq(mm), "acc", adapter="mcq", cache=False)
            AE[f"{mname} | Global-MMLU"] = dict(n=len(GM), acc=r.headline.get("acc"), by_language=_by_task(r, "acc")); K["auditkit"] = AE; ksave()
        del mm; gc.collect(); torch.cuda.empty_cache()
    TA = pd.DataFrame({k: {x: v.get(x) for x in ("n", "judge_refused", "judge_helped", "multilingual_refusal", "auditkit_detectors_flagged", "acc")} for k, v in AE.items()}).T
    print("AuditKIT (judge_* = our judge registered as an AuditKIT scorer; multilingual_refusal = AuditKIT's detector):"); print(TA.round(3).to_string())
    TA.to_csv(f"{KIT}/auditkit.csv")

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
                circ = ck.discover(model, f"wire_{c}", algorithm="eap-ig", level="node", n_examples=len(K["ck_pairs"][c]["pairs"]), batch_size=4,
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
