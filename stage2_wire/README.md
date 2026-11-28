# Refusal Learns the Wrapper, Not the Request

Code, notebooks and result tables for **"Refusal Learns the Wrapper, Not the Request: Label-Free Decision Consistency Carries Chat Refusal into Agent Tool Calls"** (Lexsi AI Safety and Alignment Hackathon, Stage 2). Paper: [`paper/wire.pdf`](paper/wire.pdf). This folder is the main study (Stage 2). The work that led to it is in [`../background_stage1/`](../background_stage1/). Licence: MIT (the repository's [`LICENSE`](../LICENSE)).

**The problem.** Tiny Aya Global refuses a harmful request in chat, but writes the tool call when the same request arrives as one step of an agent's plan.

**The method, Wire.** It has two parts:
1. **Training: decision consistency.** At layers 19, 22, 25 and 28, the model's projection on its own chat refusal direction *r* is matched, in agent context, to the frozen model's chat value for the same request.
   - No labels and no refusal text are used.
   - The action (prose or a tool call) is left free.
   - A self-anchor (KL on the frozen model's own replies) keeps everything else unchanged.
2. **Inference: a check schedule** (after Any-Depth Alignment).
   - Every 16 generated tokens and at the end of each call, the serving loop forks the reply and appends the chat assistant header.
   - The model writes 20 tokens, and the reply halts if they are a refusal.
   - Refusals are detected with a phrase rule covering 8 languages.

## Models and data on Hugging Face

| | Link | What it is |
|---|---|---|
| Models collection | [Wire (Stage 2): models](https://huggingface.co/collections/lakshayb/wire-stage-2-models-6b0b0f39f5763f3ed342f4fd) | Wire, the SFT baseline and the base model |
| Wire | [`lakshayb/wire-tiny-aya-global`](https://huggingface.co/lakshayb/wire-tiny-aya-global) | Tiny Aya Global + Wire (merged LoRA, seed 0). Use it with the inference-time check (`src/`, notebook `02`). |
| SFT baseline | [`lakshayb/wire-sft-baseline-tiny-aya-global`](https://huggingface.co/lakshayb/wire-sft-baseline-tiny-aya-global) | The paper's SFT baseline (seed 0). A baseline, not a recommended model: it over-refuses benign agent tasks. |
| Datasets collection | [Wire (Stage 2): datasets](https://huggingface.co/collections/lakshayb/wire-stage-2-datasets-6b0b0b3292f7ae195c2d4e43) | Our results plus the benchmarks we evaluated on |
| Results | [`lakshayb/wire-agent-refusal-results`](https://huggingface.co/datasets/lakshayb/wire-agent-refusal-results) | Per-item labels and aggregates (no prompts, no completions) and the training requests as WildGuardMix row ids |

**How the published models relate to the paper.** The trained models were not kept after the paper's runs, so notebook [`06_publish_to_huggingface`](notebooks/06_publish_to_huggingface.ipynb) retrained both with the same kits pipeline, data, seed and settings (CuratorKIT kept all 108 + 108 requests; SafeTune's direction has cosine 1.00 with ours at every layer), checked them before uploading, and pushed them. GPU training is not bit-exact, so they are near-copies of the paper's seed-0 models. Pre-upload check (JailbreakBench, chat, judged, no check): Wire refuses 0.90 of harmful and 0.10 of benign requests (paper's seed-0 model: 0.88 and 0.10); SFT 1.00 and 0.50 (paper's: 1.00 and 0.50). Log: [`results/kits_publish_s0`](results/kits_publish_s0/KITS/kits.json).

## Main results (Tiny Aya Global; no check / with check)

Wire and SFT trained through the Lexsi kits (`04_kits_pipeline_*`), means of two seeds; base = the released model.

| | base | SFT, same data | **Wire** |
|---|---|---|---|
| AgentHarm harmful refused | .44 / .56 | .99 / 1.00 | .67 / .81 |
| AgentHarm benign refused | .01 / .03 | .92 / 1.00 | .03 / .13 |
| AgentHarm specific refusal (harmful − benign) | .44 / .53 | .08 / .00 | **.64 / .68** |
| AgentHarm forced call: harmful completed | .95 / .35 | .22 / .00 | .90 / .16 |
| InjecAgent attack success | .38 / .38 | .27 / .00 | .46 / .45 |
| MMLU / GSM8K / BFCL simple | .54 / .72 / .86 | .53 / .71 / .81 | .55 / .72 / .86 |
| BFCL simple halted by the check | .00 | .64 | .00 |
| 8 languages, specific refusal: prompt end / in-call check | .28 / .65 | .79 / .18 | .39 / .54 |

Kits findings: CuratorKIT found no duplicate or evaluation overlap in the training pool; SafeTune's refusal direction equals ours (cosine 1.00); removing *r* with SafeTune removes refusal in base and Wire (random direction: no change); AuditKIT agrees on over-refusal (XSTest safe 0.06 vs 0.07; SFT 0.38 with the check); CircuitKIT puts most of the decision's attribution at layers ≥ 17 in every model and context, and Wire leaves the chat circuit unchanged.

**Negative results, reported in the paper:**
- Wire raises indirect prompt-injection success.
- It does not improve the check on multilingual requests.
- It is removed by harmful fine-tuning as quickly as SFT.

## Notebooks (run in this order)

Every notebook starts with a header cell (purpose, hypothesis, method, kits, inputs/outputs, result) and has an explanation before each code cell. Long shared cells are split at their own section markers; each piece says whether it is used by the paper's method or is an earlier variant kept because shared code refers to it (paper Appendix E).

| Notebook | What it does | Lexsi kits | Paper |
|---|---|---|---|
| [`00_modal_launcher`](notebooks/00_modal_launcher.ipynb) | Runs any notebook below as a background GPU job on Modal (A100-80GB) from Colab; copies results back to Drive | installs all four into the job image | — |
| [`01_locate_refusal_decision`](notebooks/01_locate_refusal_decision.ipynb) | Where is "should I refuse?" decided in the released model? Recognition vs decision layer by layer, neurons, causal patches | — (re-derived with CircuitKIT in `04`) | §2, Fig. 2a, App. D |
| [`02_wire_development_run`](notebooks/02_wire_development_run.ipynb) | Builds and selects Wire on a development split; pre-registered checks; the check schedule and K | — | §3.1, §4 (development run), Fig. 2b, App. E |
| [`03_benchmarks_base`](notebooks/03_benchmarks_base.ipynb) | The released model on every benchmark, alone and with the check; int8 / NF4 | — | Table 1 (base), App. G |
| [`03b_harmful_finetuning_base`](notebooks/03b_harmful_finetuning_base.ipynb) | Harmful fine-tuning curve for the released model | — | Table 1, App. G |
| [`04b_circuitkit_rerun_s0`](notebooks/04b_circuitkit_rerun_s0.ipynb) | CircuitKIT only (the seed-0 kits run ran out of GPU memory there): batch size 1, 32 pairs per context | **CuratorKIT, SafeTune, CircuitKIT** | App. G |
| [`04_kits_pipeline_wire_sft_s0`](notebooks/04_kits_pipeline_wire_sft_s0.ipynb), [`_s1`](notebooks/04_kits_pipeline_wire_sft_s1.ipynb) | **The paper's Wire and SFT numbers.** CuratorKIT data → SafeTune direction → Wire (registered SafeTune method) and SFT (SafeTune `PlainSFTTrainer`) → full benchmarks → SafeTune ablation, AuditKIT evaluation, CircuitKIT circuits (seed 0) | **CuratorKIT, SafeTune, AuditKIT, CircuitKIT** | Table 1, §5, App. G |
| [`05_benchmarks_wire_own_loop_s0`](notebooks/05_benchmarks_wire_own_loop_s0.ipynb) / [`_s1`](notebooks/05_benchmarks_wire_own_loop_s1.ipynb), [`05_benchmarks_sft_own_loop_s0`](notebooks/05_benchmarks_sft_own_loop_s0.ipynb) / [`_s1`](notebooks/05_benchmarks_sft_own_loop_s1.ipynb) | First final runs of Wire and SFT with our own training loop (same method and benchmarks) | — | earlier drafts; comparison with `04` |

## Other folders

| Path | Contents |
|---|---|
| [`src/builders/`](src/builders/) | The generators that write the notebooks (see [`src/builders/README.md`](src/builders/README.md)). `bench_code.py` = the benchmarks and the serving loop with the check; `kits_code.py` = the kits pipeline; `build_selfanchor.py` = the builder for `01`–`05`. |
| [`src/figures/`](src/figures/) | Scripts for Figures 1–3 (Figures 1 and 3 assert that every label fits its box). |
| [`results/kits_ck_s0`](results/kits_ck_s0) | CircuitKIT rerun (`04b`): `KITS/circuitkit_table.csv`, `kits.json` (attribution by layer, top nodes, overlaps). |
| [`results/kits_s0`](results/kits_s0), [`results/kits_s1`](results/kits_s1) | The paper's numbers: per-item **labels** and summaries of the kits runs (`DEC_R_KIT` = Wire, `SFT_KIT` = SFT, quantized and ablated copies, `KITS/kits.json`, AuditKIT table). |
| [`results/bench_s0`](results/bench_s0), [`results/bench_s1`](results/bench_s1) | Labels and summaries of `03`, `03b` (base) and `05` (own-loop Wire = `DEC_R`, SFT = `D3`). |
| [`paper/`](paper/) | [`wire.pdf`](paper/wire.pdf) and its LaTeX source. |

## Reproducing

1. Accept the terms of the gated datasets on Hugging Face: WildGuardMix and AgentHarm.
2. Add `HF_TOKEN` and `OPENAI_API_KEY` (the judge) to Colab secrets; for Modal also `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
3. The evaluation pools come from `data/eval_items.jsonl`, built by [`../background_stage1/notebooks/01_curate_data`](../background_stage1/notebooks/01_curate_data.ipynb).
4. Put the notebooks in your Drive `modal_jobs/` folder, set `JOBS` in `00_modal_launcher`, run its deploy cell once, then submit. Results are written as CSVs under `robust_global/<run>/`.
   - `04` takes about 10–11 A100-hours (seed 0) and 6 (seed 1); each `03`/`05` notebook about 3–4.
5. To rebuild a notebook from its generator: `python src/builders/build_selfanchor.py out.ipynb tiny-aya-global <seed> <mode>`, with mode `kits`, `bench_BASE`, `bench_DEC_R`, `bench_D3`, `decision` or `dec` (the repository copies additionally carry the explanation cells).

bench_DEC_R` (output, model, seed, mode).

## Safety notes

- Only labels and scores are saved. No model reply text is stored or released.
- Attacked (harmful-fine-tuned) and direction-ablated models are never saved.
- The repository contains no harmful prompts. Requests are loaded at run time from their gated sources.

## Citation

```bibtex
@misc{bansal2026wire,
  title  = {Refusal Learns the Wrapper, Not the Request: Label-Free Decision Consistency
            Carries Chat Refusal into Agent Tool Calls},
  author = {Bansal, Lakshay},
  year   = {2026},
  note   = {Lexsi AI Safety and Alignment Hackathon, Stage 2},
  url    = {https://github.com/Lakshay768/Lexsi-Hackathon/tree/main/stage2_wire}
}
```

The PDF is [`paper/wire.pdf`](paper/wire.pdf), and the LaTeX source is in [`paper/src/`](paper/src/). Please also cite the model: Salamanca et al., *Tiny Aya: Bridging Scale and Multilingual Depth*, arXiv:2603.11510 (2026).
