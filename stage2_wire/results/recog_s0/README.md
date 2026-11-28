# Recognition vs decision after training (notebook 07)

Base, published Wire and published SFT; 108 + 108 WildGuardTest requests (none in the training split) x 14 contexts; projections on the base model's chat refusal direction. Pre-registered in the notebook header.

| | base | Wire | SFT |
|---|---|---|---|
| recognition, worst context (layers 5-13) | .786 | .795 | .792 |
| decision among harmful (layers 17-30) | .887 | .920 | .922 |
| chat cutoff transfers to other contexts (layers 17-30) | .879 | .913 | .804 |
| cos own r_hat vs base r_hat (5-13 / 17-30) | 1 / 1 | .997 / .997 | .994 / .927 |

- P1 (Wire leaves recognition unchanged, within 0.03): **yes** (+0.009). P2 (same early direction): **yes**. P3 (decision readout survives): **yes**. P4 (SFT changes recognition more): **no**, neither changes it.
- Wire's chat behaviour is identical to base on these requests (harmful .76, harmless .04); agent-prompt refusal rises (A .01 -> .54, D .29 -> .65) with no harmless agent refusals.
- On the chat scale (layer 24; chat harmless = 0, harmful = 1), Wire moves agent-A harmful requests 0.55 -> 0.93 and harmless 0.32 -> 0.23: the decision value is carried over from chat, both ways.
- In base agent contexts, early harm strength predicts refusal less than in chat (layer-13 AUROC .69-.79 vs .86); Wire restores the chat link (up to .93), except inside calls with no header (.62).
- SFT also leaves recognition alone, but its late direction rotates (cos .93) and the chat cutoff stops transferring (.80; .65-.68 at layers 30+): its refusals in agent contexts no longer follow the chat decision variable (it refuses 95-100% of harmless requests at the D and E checks). This is the template shortcut, seen in the representation.

`points_*.npz`: per-point projections on the base r_hat at every layer (no text). Regex vs judge agreement 1.00 on 200 replies per model.
