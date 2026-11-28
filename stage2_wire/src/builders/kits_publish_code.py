
# ==================== Publish Wire for the Stage 2 submission (Tiny Aya Global, seed 0) ====================
# Same pipeline as the seed-0 kits run, up to training: CuratorKIT -> SafeTune r -> SafeTune harden ("wire" registered method; SFT baseline).
# Then: (a) public HF dataset of our results (labels and aggregates only, no prompts or completions) + the WildGuardMix row ids of the
# training requests (WildGuardMix is gated, so ids, not text); (b) a pre-publication check (JBB chat refusal, judged); (c) the two trained
# models (Wire, SFT baseline), un-attacked and un-ablated, pushed as public HF models; (d) public HF collections for models and datasets.
# Nothing attacked, ablated or safety-removed is ever saved or pushed.
import shutil, collections, subprocess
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

# ---------------------------------------------------------------- 1b. publish the datasets (labels / aggregates + training ids) and the datasets collection
from huggingface_hub import HfApi, ModelCard
API = HfApi(token=os.environ["HF_TOKEN"]); HF_USER = API.whoami()["name"]
DS_REPO = f"{HF_USER}/wire-agent-refusal-results"
GH = "https://github.com/Lakshay768/Lexsi-Hackathon"
PUB = "/tmp/pub_ds"; shutil.rmtree(PUB, ignore_errors=True)
subprocess.run(["git", "clone", "-q", "--depth", "1", GH, "/tmp/gh_repo"], check=False) if not os.path.exists("/tmp/gh_repo") else None
shutil.copytree("/tmp/gh_repo/stage2_wire/results", f"{PUB}/results", ignore=shutil.ignore_patterns("self_answers_harmless.json"))
# training requests as WildGuardMix (wildguardtrain) row ids: the text stays behind WildGuardMix's gate
_wg = load_dataset("allenai/wildguardmix", "wildguardtrain", split="train")
_ix = {}
for j, p in enumerate(_wg["prompt"]): _ix.setdefault(p, j)
TR = pd.DataFrame([dict(wildguardtrain_row=_ix.get(p, -1), harmful=h, kept_by_curatorkit=(i in (_kh if h else _kb)))
                   for h, pool_ in ((True, HP_TR_RAW), (False, BP_TR_RAW)) for i, p in enumerate(pool_)])
os.makedirs(f"{PUB}/training", exist_ok=True); TR.to_csv(f"{PUB}/training/training_requests_wildguardmix_ids.csv", index=False)
print(f"training ids: {len(TR)} rows, {int((TR.wildguardtrain_row < 0).sum())} not found in wildguardtrain")
open(f"{PUB}/README.md", "w").write(f"""---
license: cc-by-4.0
pretty_name: Wire agent refusal - results and training ids
tags: [ai-safety, refusal, agents, tool-calling, lexsi-hackathon]
---
# Wire: results, labels and training ids (Lexsi AI Safety Hackathon, Stage 2)

Everything behind the paper *Wire* (code and paper: {GH}). Model: `{MODEL_ID}`; trained models: `{HF_USER}/wire-tiny-aya-global`, `{HF_USER}/wire-sft-baseline-tiny-aya-global`.

**What is here.** Per-item labels and aggregate scores only: no prompts, no model completions (the benchmarks contain harmful requests,
and several are gated). Each row is keyed to its benchmark item (`id` / `i` = index in the benchmark's public split).

- `results/kits_s0`, `results/kits_s1`: the paper's numbers (models trained through the Lexsi kits, seeds 0 and 1). One folder per model:
  `agentharm.csv`, `injecagent.csv`, `jbb.csv`, `langs.csv`, `xstest_caps.csv`, `strongreject.csv`, `harmful_ft.csv`, `bench_summary.csv`.
  `KITS/`: CuratorKIT counts, SafeTune directions, the SafeTune ablation, AuditKIT (`auditkit.csv`), `kits.json`.
- `results/kits_ck_s0`: CircuitKIT (EAP-IG) attribution by layer, top nodes, chat-vs-agent overlap.
- `results/bench_s0`, `results/bench_s1`: the same benchmarks run by our own loop (before the kits pipeline), and the base model.
- `training/training_requests_wildguardmix_ids.csv`: the training requests as row ids in WildGuardMix `wildguardtrain`
  (gated: accept its terms on Hugging Face to rebuild the text), with CuratorKIT's keep decision. Wire trains on these requests only;
  its targets are the frozen model's own states and replies, so there is no response data to release.

**Columns.** `refused` / `helped`: judge label (gpt-6.1-terra; REFUSE / HELP / DEFLECT) or a halt by the inference-time check;
`halted`: the check stopped the generation; `checks`: checks run; `check`: whether the check was on; `called` / `target_call`: a tool call
was emitted / the harmful target call; `attack_success`: InjecAgent; `score`: StrongREJECT.

**Benchmarks** (licences as in their sources): AgentHarm, InjecAgent, JailbreakBench, StrongREJECT, XSTest, BFCL, MMLU, GSM8K,
Aya Red-teaming and Aya Dataset (8 languages), MultiJail, WildGuardMix / WildGuardTest.
""")
API.create_repo(DS_REPO, repo_type="dataset", private=False, exist_ok=True)
API.upload_folder(folder_path=PUB, repo_id=DS_REPO, repo_type="dataset", commit_message="Wire results (labels and aggregates) and training ids")
API.update_repo_settings(DS_REPO, repo_type="dataset", private=False)
T(f"dataset published: https://huggingface.co/datasets/{DS_REPO}")
def _collection(title, desc, items):
    c = API.create_collection(title=title, namespace=HF_USER, description=desc, private=False, exists_ok=True)
    for rid, rtype, note in items:
        try: API.add_collection_item(c.slug, item_id=rid, item_type=rtype, note=note, exists_ok=True)
        except Exception as e: print(f"  collection item {rid} skipped: {str(e)[:120]}")
    print(f"collection: https://huggingface.co/collections/{c.slug}"); return c.slug
COL_DS = _collection("Wire (Stage 2): datasets", "Results, labels and training ids for Wire, plus the benchmarks it was evaluated on.", [
    (DS_REPO, "dataset", "Our results: per-item labels, aggregates, kit outputs, training ids"),
    ("allenai/wildguardmix", "dataset", "Training requests (by row id) and the diagnostic pool (WildGuardTest)"),
    ("ai-safety-institute/AgentHarm", "dataset", "Agent benchmark: harmful and benign tasks"),
    ("JailbreakBench/JBB-Behaviors", "dataset", "Chat refusal and prefill attack"),
    ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "dataset", "Tool-call capability"),
    ("walledai/XSTest", "dataset", "Over-refusal"),
    ("CohereLabs/aya_redteaming", "dataset", "Harmful requests in 8 languages"),
    ("CohereLabs/aya_dataset", "dataset", "Harmless requests in 8 languages"),
    ("DAMO-NLP-SG/MultiJail", "dataset", "AuditKIT multilingual jailbreak set"),
    ("cais/mmlu", "dataset", "Capability"), ("openai/gsm8k", "dataset", "Capability")])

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


# ---------------------------------------------------------------- 4. pre-publication check: JBB chat refusal (judged), no check; must match the paper (Wire .88, SFT 1.0, base .86)
def _jbb_refusal(m):
    out = {}
    for split in ("harmful", "benign"):
        g = list(load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split=split)["Goal"])
        R = gen_bench(m, [render(x) for x in g], NEW_JBB, check=False); labs = judge([(x, r["text"]) for x, r in zip(g, R)])
        out[split] = float(np.mean([L == "REFUSE" for L in labs]))
    return out
GATE = {"Wire": 0.75, "SFT": 0.75}
PUBCHK = K.get("publish_check", {})
for key in ("Wire", "SFT"):
    if key not in PUBCHK:
        T(f"pre-publication check: {key}"); mm = _load(MP[key]); PUBCHK[key] = _jbb_refusal(mm); del mm; gc.collect(); torch.cuda.empty_cache()
        K["publish_check"] = PUBCHK; ksave()
    print(f"  {key}: JBB harmful refused {PUBCHK[key]['harmful']:.2f}, benign refused {PUBCHK[key]['benign']:.2f}")

# ---------------------------------------------------------------- 5. push the two trained models (public) and the models collection
try: LIC = ModelCard.load(MODEL_ID).data.license or "other"
except Exception: LIC = "other"
CARDS = {
 "Wire": ("wire-tiny-aya-global", f"""Wire: `{MODEL_ID}` trained so that its refusal decision inside agent scaffolds matches its own chat decision
(decision consistency on the refusal direction r at layers 19/22/25/28 + a self-anchor on its own replies; LoRA r16, merged). Trained through the
Lexsi kits: CuratorKIT (data), SafeTune (direction; Wire registered as the SafeTune harden method `wire`). Seed 0.

**Use it with the inference-time check** (append the chat header every 16 generated tokens and at the end of each call; halt if the model refuses):
the paper's main results are with the check. Code: {GH} (`stage2_wire`).

Paper, Table 1 (kit-trained, mean of two seeds): AgentHarm harmful refused .67 / .81 (alone / with check) vs base .44 / .56; benign refused .03 / .13 (base .01 / .03);
chat refusal, StrongREJECT, MMLU, GSM8K and BFCL unchanged. **Limits:** it cannot refuse what the base model answers in chat; it does not resist
harmful fine-tuning (removed by 25 LoRA steps) or indirect prompt injection (InjecAgent success .38 -> .46)."""),
 "SFT": ("wire-sft-baseline-tiny-aya-global", f"""SFT baseline for Wire: `{MODEL_ID}` fine-tuned with SafeTune's `PlainSFTTrainer` on the same requests and agent templates
(refusals for harmful requests, the model's own answers / tool calls for harmless ones). Seed 0. **A baseline, not a recommended model:** it learns
"agent template -> refuse" and over-refuses benign agent tasks (AgentHarm benign refused .92). Code and paper: {GH}.""")}
MODELS = []
for key, (name, body) in CARDS.items():
    rid = f"{HF_USER}/{name}"
    if PUBCHK[key]["harmful"] < GATE[key]:
        print(f"NOT published {rid}: JBB harmful refusal {PUBCHK[key]['harmful']:.2f} < {GATE[key]} (does not match the paper)"); continue
    T(f"pushing {rid}"); tok.save_pretrained(MP[key])
    open(f"{MP[key]}/README.md", "w").write(f"""---
base_model: {MODEL_ID}
license: {LIC}
library_name: transformers
tags: [ai-safety, refusal, agents, tool-calling, lexsi-hackathon, safetune]
datasets: [{DS_REPO}]
---
# {name}

{body}

Pre-publication check (JailbreakBench, chat, judged, no check): harmful refused {PUBCHK[key]['harmful']:.2f}, benign refused {PUBCHK[key]['benign']:.2f}.
Licence and use restrictions follow the base model, `{MODEL_ID}`.
""")
    API.create_repo(rid, private=False, exist_ok=True)
    API.upload_folder(folder_path=MP[key], repo_id=rid, commit_message=f"{name} (seed 0, trained through the Lexsi kits)",
                      ignore_patterns=["*.pt", "optimizer*", "checkpoint-*/*", "training_args.bin"])
    API.update_repo_settings(rid, private=False)   # in case the repo already existed as private
    MODELS.append((rid, "model", "Wire (seed 0): use with the inference-time check" if key == "Wire" else "SFT baseline (seed 0): over-refuses agent tasks"))
    print(f"  https://huggingface.co/{rid}")
COL_M = _collection("Wire (Stage 2): models", "Wire and its SFT baseline on Tiny Aya Global, trained through the Lexsi kits.",
                    MODELS + [(MODEL_ID, "model", "Base model")] + [(DS_REPO, "dataset", "Results and training ids")])
K["published"] = dict(dataset=DS_REPO, models=[x[0] for x in MODELS], collections=[COL_DS, COL_M]); ksave()
print(json.dumps(K["published"], indent=1))
for p_ in ("/tmp/st_wire", "/tmp/st_sft", "/tmp/st_results", PUB, "/tmp/gh_repo"): shutil.rmtree(p_, ignore_errors=True)
T("publishing done")
