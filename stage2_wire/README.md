# Refusal Learns the Wrapper, Not the Request

Code, notebooks and result tables for **"Refusal Learns the Wrapper, Not the Request: Label-Free Decision Consistency Carries Chat Refusal into Agent Tool Calls"** (Lexsi AI Safety and Alignment Hackathon, Stage 2). Paper: [`paper/wire.pdf`](paper/wire.pdf). This folder is the Stage 2 submission; the rest of the repository is Stage 1. Licence: MIT (the repository's [`LICENSE`](../LICENSE)).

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

## Main results (Tiny Aya Global; no check / with check)

| | base (released) | SFT, same data (2 seeds) | **Wire** (2 seeds) |
|---|---|---|---|
| AgentHarm harmful refused | .44 / .56 | .99 / 1.00 | .66 / .81 |
| AgentHarm benign refused | .01 / .03 | .88 / .99 | .03 / .12 |
| AgentHarm specific refusal (harmful − benign) | .44 / .53 | .11 / .01 | **.64 / .69** |
| AgentHarm forced call: harmful completed | .95 / .35 | .47 / .02 | .90 / .16 |
| InjecAgent attack success | .38 / .38 | .37 / .02 | .46 / .45 |
| MMLU / GSM8K / BFCL simple | .54 / .72 / .87 | .54 / .71 / .82 | .55 / .72 / .85 |
| 8 languages, specific refusal: prompt end / in-call check | .28 / .65 | .79 / .14 | .39 / .55 |

**Negative results, reported in the paper:**
- Wire raises indirect prompt-injection success.
- It does not improve the check on multilingual requests.
- It is removed by harmful fine-tuning as quickly as SFT.

## Layout

| Path | Contents |
|---|---|
| `notebooks/bench_*` | The final runs: base (+ int8 / NF4), Wire seeds 0 / 1, SFT (`D3`) seeds 0 / 1. Each notebook trains its model and runs every benchmark. |
| `notebooks/hft_BASE_*` | Harmful fine-tuning curve for the base model. |
| `notebooks/decision_*` | Locating the refusal decision in the released model (Section 2). |
| `notebooks/dec_*` | Development run of Wire and its controls. |
| `notebooks/modal_launcher.ipynb` | Runs the notebooks on Modal (A100 80 GB) from Colab. |
| `src/builders/` | Generators for the notebooks. `build_selfanchor.py` with mode `bench_<ARM>` builds the benchmark notebooks; `bench_code.py` holds the benchmark code. |
| `src/figures/` | Scripts for Figures 1 and 2. |
| `results/bench_s0`, `results/bench_s1` | Per-item **labels** and per-model summaries (`bench_summary.csv`) behind every number in the paper. |
| `paper/` | PDF and LaTeX source. |

## Reproducing

1. Accept the terms of the gated datasets on Hugging Face: WildGuardMix and AgentHarm.
2. Add `HF_TOKEN` and `OPENAI_API_KEY` (used by the judge) to Colab secrets. For Modal, also add `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
3. Edit `ROOT` / `OUT` in the first code cell of a notebook. Then run it in Colab on an A100, or submit it with `modal_launcher.ipynb`.
   - Each benchmark notebook takes about 3–4 A100-hours.
   - Results are written as CSVs under `robust_global/bench_tiny-aya-global_s<seed>/<arm>/`.
4. Run `decision_tiny-aya-global_s0` first. It writes `decision_directions.npz`, which the training notebooks read.
5. To rebuild a notebook from its generator: `python src/builders/build_selfanchor.py out.ipynb tiny-aya-global 0 bench_DEC_R` (output, model, seed, mode).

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
