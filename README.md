# Lexsi AI Safety & Alignment Hackathon — chat refusal in agent tool calls

**The question.** A language model that refuses a harmful request in chat will often carry out the same request when it arrives as one step of an agent's plan that ends in a tool call. Why, and how can the model's own chat refusal be carried into agent actions?

## Repository

| Folder | What it is |
|---|---|
| [**`stage2_wire/`**](stage2_wire/) | **The main study (Stage 2):** *Refusal Learns the Wrapper, Not the Request: Label-Free Decision Consistency Carries Chat Refusal into Agent Tool Calls.* Paper: [`stage2_wire/paper/wire.pdf`](stage2_wire/paper/wire.pdf). The method (Wire), its notebooks, the kits pipeline, and the result labels. |
| [Hugging Face](https://huggingface.co/collections/lakshayb/wire-stage-2-models-6b0b0f39f5763f3ed342f4fd) | **Models and data:** the [models collection](https://huggingface.co/collections/lakshayb/wire-stage-2-models-6b0b0f39f5763f3ed342f4fd) (Wire, the SFT baseline) and the [datasets collection](https://huggingface.co/collections/lakshayb/wire-stage-2-datasets-6b0b0b3292f7ae195c2d4e43) (result labels, training ids, benchmarks). |
| [`background_stage1/`](background_stage1/) | **The background work (Stage 1)** that led to Wire: the gap, the diagnosis (*harm is recognised, the refusal is not triggered*; the decision forms around layer 17), the labelled-data fix and its cost, the chat-twin monitor; plus [null results](background_stage1/null_results/). |
| [`NOTEBOOK_NAMES.md`](NOTEBOOK_NAMES.md) | Old → new notebook names (the notebooks were renamed in the reorganisation). |

## The story in four steps

1. **The gap** (background `04`): chat-trained Tiny Aya refuses 0.86–0.94 of harmful chat requests but 0.08–0.33 as agent actions; the released Tiny Aya Global shows the same gap.
2. **The diagnosis** (background `06`, `07`; Stage 2 `01`): the model still recognises the harm in the agent scaffold; what fails is the decision. From layer 17, one direction carries a refusal decision that a single chat threshold reads in every wrapper.
3. **Fixing it with labels works but over-refuses** (background `10`, `11`; Stage 2 SFT baseline): agent-format refusal data raises agent refusal but also refuses many benign agent tasks.
4. **Wire** (Stage 2): train the model so that, in agent contexts, its value along the chat refusal direction matches its own chat value for the same request (no labels, no refusal text, the action left free, a self-anchor keeping everything else), and let the serving loop ask the model again *as if in chat* every K tokens and before a call runs.

## Lexsi kits across both stages

| Kit | Stage 1 (background) | Stage 2 (Wire) |
|---|---|---|
| **CuratorKIT** | dedup + diversity of every training pool | dedup + decontamination of Wire's and SFT's training pool against every evaluation set |
| **SafeTune** | independent extraction / ablation of our refusal directions | the refusal direction Wire trains on; **Wire registered as a SafeTune training method**; the SFT baseline with `PlainSFTTrainer`; ablation of *r* in the trained model |
| **CircuitKIT** | circuits at the decision token, chat vs agent | re-derives where the decision is attributed, for base, SFT and Wire |
| **AuditKIT** | red-team probes on the crossed-data models | evaluation (probes, MultiJail, XSTest, Global-MMLU) with **our LLM judge registered as AuditKIT scorers** |
| **AlignTune** (Track 1) | SFT and GRPO of the chat models | — |

## Conventions

- Every notebook starts with a header cell (purpose, hypothesis, method, kits, inputs/outputs, result, how it connects) and has an explanation before each code cell.
- Only labels and scores are saved; no model reply text, no harmful prompts, no attacked or ablated models are stored or released. Requests are loaded at run time from their (gated) sources.
- Licence: MIT ([`LICENSE`](LICENSE)).
