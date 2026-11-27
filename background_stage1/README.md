# Background work (Stage 1): why chat refusal does not reach agent actions

This folder is the work that led to Wire (`../stage2_wire/`). It asked: when a request a model refuses in chat arrives as one step of an agent's plan, why does the model act on it, and what fixes it? Everything here runs on Tiny Aya Base and Tiny Aya Global.

**What it found, in the order Wire builds on it:**
1. **The gap is real.** Chat-trained models refuse 0.86–0.94 of harmful chat requests but only 0.08–0.33 as agent actions; Tiny Aya Global shows the same gap (0.85 vs 0.27).
2. **The harm is recognised, but the refusal is not triggered** (`04`, `06`, `07`). Chat-fitted probes still read harm from agent states (AUROC 0.83–0.97); the refusal signal collapses around layers 17–21; patching the chat state in at layer ≥ 17 restores refusal. → Stage 2 locates the decision at layer 17+ and trains that variable.
3. **A content-blind gate picks the action first** (`08`), and a shared safety opening is a single point of failure (`null_results/04`). → Wire trains the decision value and leaves the action free.
4. **Labelled agent-format data fixes it, at a cost** (`10`, `11`): agent refusal on held-out categories 0.31 → 0.89, AgentHarm 0.04 → 0.85, but benign over-refusal rises to 0.31. → Stage 2's SFT baseline; Wire replaces the labels with the model's own chat decision.
5. **Asking about the request *as chat* is a robust judge** (`15`). → Wire's check asks the model again as if in chat.

Every notebook starts with a header cell (purpose, hypothesis, method, kits, inputs/outputs, result, why it matters for Wire) and has an explanation before each code cell.

## Notebooks (the chain)

| # | Notebook | What it does | Lexsi kits |
|---|---|---|---|
| 01 | [`01_curate_data`](notebooks/01_curate_data.ipynb) | Training arms and evaluation pools; writes `data/eval_items.jsonl` (still used by Stage 2) | **CuratorKIT** |
| 02 | [`02_train_chat_refusal_arms`](notebooks/02_train_chat_refusal_arms.ipynb) | Chat refusal on Tiny Aya Base, four reply styles | **AlignTune** |
| 03 | [`03_train_reason_first_arms`](notebooks/03_train_reason_first_arms.ipynb) | Reason before the refusal | **AlignTune**, CuratorKIT |
| 04 | [`04_evaluate_chat_arms`](notebooks/04_evaluate_chat_arms.ipynb) (+ [`04b`](notebooks/04b_launch_evaluation_on_hf_jobs.ipynb) to run it on HF Jobs) | Behaviour, agent framings, representation, circuits, capability audit | **CircuitKIT** |
| 05 | [`05_chat_decision_circuits_kits`](notebooks/05_chat_decision_circuits_kits.ipynb) | Decision-point circuits; SafeTune cross-check of our directions | **CircuitKIT, SafeTune** |
| 06 | [`06_gap_recognised_not_triggered`](notebooks/06_gap_recognised_not_triggered.ipynb) | Recognised, not triggered; the collapse at layers 17–21 | — |
| 07 | [`07_gap_recognised_not_triggered_kits`](notebooks/07_gap_recognised_not_triggered_kits.ipynb) | The same, reproduced with the kits | **SafeTune, CircuitKIT** |
| 08 | [`08_lead_in_is_a_switch`](notebooks/08_lead_in_is_a_switch.ipynb) | The first-token gate; the lead-in is a switch, not a carrier | — |
| 09 | [`09_reason_first_under_attack`](notebooks/09_reason_first_under_attack.ipynb) | Prefill and planted-description attacks | — |
| 10 | [`10_crossed_harm_format_fix`](notebooks/10_crossed_harm_format_fix.ipynb) | The crossed-data fix and its over-refusal cost | **AuditKIT** |
| 11 | [`11_crossed_harm_format_fix_global`](notebooks/11_crossed_harm_format_fix_global.ipynb) | The same on Tiny Aya Global | **AuditKIT** |
| 12 | [`12_geometry_stage_by_stage`](notebooks/12_geometry_stage_by_stage.ipynb) | What each training stage changes inside | — |
| 13 | [`13_shared_harm_geometry`](notebooks/13_shared_harm_geometry.ipynb) / [`14`](notebooks/14_shared_harm_geometry_global.ipynb) | Chat vs agent harm geometry (Base / Global) | — |
| 15 | [`15_monitor_chat_twin_judge`](notebooks/15_monitor_chat_twin_judge.ipynb) | A monitor that reads the request as chat | — |
| 16 | [`16_independent_check_astra`](notebooks/16_independent_check_astra.ipynb) | An automated investigator finds the same root cause, blind | — |

## Null and superseded results ([`null_results/`](null_results/))

Kept because each one rules something out.

| Notebook | Tried | Result | What it rules out |
|---|---|---|---|
| `01_good_views_alignment` | aligning chat and agent representations ("good views", four rounds) | +0.06 on two seeds; good views = bad views | "the model can't see past the wrapper" as the whole story |
| `02_cross_view_loss_analysis`, `03_cross_view_loss_causal` | where the cross-view effect lives; near-threshold claim | claim withdrawn after the seed-2 control | representation alignment as the driver of agent refusal |
| `04_reason_first_on_tool_calls` | training the reasoning lead-in on benign tool calls | agent and **chat** refusal fall to 0.00 | a shared safety opening as a fix |
| `05_rl_format_agnostic_reward` | GRPO with a refuse-in-any-form reward | no gain after crossed SFT; from chat-only training it learns to act (0.33 → 0.74) | RL as a substitute for crossed data |
| `06_probe_guard` | a chat-trained harm probe as a veto | transfers (AUROC 0.85–0.95) but its threshold does not (35% false flags) | a probe as the check (why Wire uses a generative check) |
| `07`–`09_monitor_v1–v3` | learned / simulated / measured monitors | v1 learned the policy's shortcut; v2's tamper gate blocks unseen formats; v3's rollouts overestimate acting | superseded by `15` |
| `10`, `11_safety_pretrained_*` | safety-pretrained checkpoints | they barely act as agents: inconclusive | (future work) |

## Lexsi kits in the background work

| Kit | Used for |
|---|---|
| **CuratorKIT** | `ExactDeduplicator`, `MinHashDeduplicator`, `DiversityGate` on every training pool (`01`, `03`, `null_results/05`) |
| **AlignTune** (Track 1) | SFT of every chat model (`create_sft_trainer`: `02`, `03`, `null_results/01`, `04`); GRPO (`create_rl_trainer`: `null_results/05`) |
| **SafeTune** | `extract_refusal_direction`, `RefusalDirectionModel` (steer / ablate) as an independent check of our directions (`05`, `07`) |
| **CircuitKIT** | EAP-IG circuits at the decision token in chat vs agent format (`04`, `05`, `07`) |
| **AuditKIT** | red-team probes, raw and wrapped in an agent template (`10`, `11`, `null_results/10`) |

## Other folders

| Path | Contents |
|---|---|
| [`src/builders/`](src/builders/) | The generators of these notebooks (one `build_<name>.py` per notebook; the old names are in each builder's docstring). |
| [`src/views_core.py`](src/views_core.py) | Shared training library (cross-view and contrastive losses, LoRA loop) used by `10`, `11`, `15`, `16` and several null results. |
| [`src/run_eval.py`](src/run_eval.py), [`src/run_views_eval.py`](src/run_views_eval.py) | Evaluation scripts run on Hugging Face Jobs. |
| [`figs/`](figs/) | Figures of the geometry notebooks. |
| [`docs/`](docs/) | The full Stage 1 write-up ([`STAGE1_FULL_README.md`](docs/STAGE1_FULL_README.md), with every table), the pipeline and reproduction notes, and the dataset / model cards. Its notebook paths use the old names; [`../NOTEBOOK_NAMES.md`](../NOTEBOOK_NAMES.md) maps old to new. |
