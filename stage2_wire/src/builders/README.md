# Notebook builders (Stage 2)

The notebooks in `../../notebooks/` are **generated** by these scripts, so that every run uses exactly the same code for the shared parts (data, templates, training loop, judge, benchmarks). A builder writes a notebook; it does not run anything.

```
python build_selfanchor.py <out.ipynb> tiny-aya-global <seed> <mode>
```

| Mode | Notebook it writes | Repository name |
|---|---|---|
| `decision` | where the refusal decision forms (released model) | `01_locate_refusal_decision` |
| `dec` | Wire development run + mechanism probe | `02_wire_development_run` |
| `bench_BASE`, `bench_DEC_R`, `bench_D3` | benchmarks for base / Wire / SFT (own training loop) | `03_benchmarks_base`, `05_benchmarks_*_own_loop_s*` |
| `kits` | Wire and SFT through the Lexsi kits (the paper's numbers) | `04_kits_pipeline_wire_sft_s*` |

`03b_harmful_finetuning_base` was built from `bench_BASE` with its last cell replaced (run only the harmful fine-tuning curve).

## The files that hold the method and the evaluation

| File | What it contains |
|---|---|
| `build_selfanchor.py` | The current builder: starts from the shared notebook chain below and adds Wire (`DEC_R`: decision consistency on *r* at layers 19/22/25/28 + self-anchor), the check schedule, the benchmark and kits modes. |
| `bench_code.py` | The benchmarks (AgentHarm + forced call, InjecAgent, StrongREJECT, JailbreakBench, 8 languages, XSTest / BFCL / MMLU / GSM8K, harmful fine-tuning) and `gen_bench`, the serving loop with the check: every K tokens and at the end of the reply it forks the context, appends the chat header, lets the model write 20 tokens and halts on a refusal. |
| `kits_code.py` | The kits pipeline: CuratorKIT curation and decontamination, SafeTune direction and training (`register_harden("wire", ...)`, `PlainSFTTrainer`), SafeTune ablation, AuditKIT evaluation with our judge registered as scorers, CircuitKIT circuits. |
| `selfanchor_patch.py` | Adds the self-anchor (KL to the frozen model's own replies) to the shared training cell. |
| `decision_cell.py` | The analysis cell of `01` (recognition vs decision, neurons, causal patches). |
| `mech/mech_code.py`, `mech/mech_summary.py` | The mechanism probe of `02` (paper §5). |
| `views_core.py` | Shared training library from the background work (same as `background_stage1/src/views_core.py`). |

## The shared chain (design history)

`build_selfanchor.py` builds on earlier builders, which it calls to produce the shared cells. Each of them is also one step of the design history in the paper's Appendix E (what was tried, and why the final method looks the way it does):

| Builder | Step it added |
|---|---|
| `build_rf_factorial.py`, `build_fix.py`, `build_fix_followup.py`, `build_rescore.py`, `build_replicate.py`, `build_format_xfamily.py` | crossed data and coverage fixes; re-scoring; the format offset in other models |
| `build_depth_supervision.py`, `build_deep_align.py` | refusal reaches exactly as deep as it was supervised; published depth fixes (Qi et al., DeepRefusal) |
| `build_consistency.py`, `build_combo.py` | activation consistency (ACT) on agent wrappers; combinations with coverage |
| `build_recipe_ada.py`, `build_recipe_v2.py` | consistency + the inserted chat header (Any-Depth Alignment) |
| `build_clean.py`, `build_clean_quant.py` | the clean before/after study and quantization |
| `build_anchor.py`, `build_mech_story.py`, `build_harmful_ft.py`, `build_durability_curve.py`, `build_attacks2.py` | anchors, mechanism, harmful fine-tuning, durability, attacks for the earlier Wire variants |

Only the final pieces are used by the paper's method; the explanation cells in each notebook mark every shared section as *used in the paper* or *earlier variant*.
