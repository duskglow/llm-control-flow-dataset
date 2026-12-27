# Prefill Axis Trace: `Why is the sky blue?`

- **Base Model:** `Qwen/Qwen2.5-0.5B` (raw prefill, no chat template)
- **Target Middle Layer:** `12` | **Checkpoints:** `[6, 12, 18]`
- **Tokens (6):** `[0]'Why'` `[1]' is'` `[2]' the'` `[3]' sky'` `[4]' blue'` `[5]'?'`
- **Known Axes Projected:** `404` (verified=`341`, functional_pass=`63`)
- **Attention-Sink Mask:** Excluded `[0]'Why'` (L2=1779.1) from summary tables, DLA boosters/suppressors, unlabeled rankings, and default KV ablations (retained in JSON `tokens` with `is_attention_sink: true`).

## Per-Token Trace & Final-Token Impact (Non-Sink Tokens)

| Pos | Token (L2) | Top Firing Known Axes (act) | Role / Transition | Impact on Final Next-Token Logits |
| ---: | --- | --- | --- | --- |
| 1 | `' is'` (17.3) | `sae_00570` (1.22): Copula or auxiliary verb tokens | `static:surface_syntax` — High activation occurs on copula verbs (is, a... | DLA +0.03 ' What'; DLA -0.04 ' Explain'; Abl KL=0.0000, Δp(top1)=-0.0001 [weak_kv_... |
|  |  | `sae_01271` (1.21): disjoint_triggers | `direct_logit_writer` — The axis writes a 'content-slot commitment' f... | DLA +0.06 ' It'; DLA -0.05 ' ('; Abl KL=0.0000, Δp(top1)=-0.0002 [weak_kv_effect] |
|  |  | `sae_03326` (1.16): Content generation or creative task con... | `static:pragmatic` — This direction activates when the model is en... | DLA +0.04 ' A'; DLA -0.05 ' And'; Abl KL=0.0000, Δp(top1)=-0.0001 [weak_kv_effect] |
|  |  | `sae_00180` (1.16): Interrogative and polite request tokens | `static:pragmatic` — High activation occurs on question-forming wo... | DLA +0.03 ' Explain'; DLA -0.03 ' It' |
|  |  | `sae_02159` (1.11): disjoint_triggers | `mixed` — The axis fires a 'commit this entity identity... | DLA +0.04 ' Why'; DLA -0.05 ' \|' |
| 2 | `' the'` (16.8) | `sae_03326` (1.52): Content generation or creative task con... | `static:pragmatic` — This direction activates when the model is en... | DLA +0.06 ' A'; DLA -0.07 ' And'; Abl KL=0.0000, Δp(top1)=-0.0015 [weak_kv_effect] |
|  |  | `sae_01693` (1.12): disjoint_triggers | `mixed` — Activates a forward-looking, argument-extendi... | DLA +0.05 ' ('; DLA -0.05 ' The'; Abl KL=0.0000, Δp(top1)=+0.0002 [weak_kv_effect] |
|  |  | `sae_01667` (1.10): disjoint_triggers | `mixed` — The axis fires on the token that serves as th... | DLA +0.07 ' ('; DLA -0.03 ' Explain'; Abl KL=0.0000, Δp(top1)=-0.0009 [weak_kv_eff... |
|  |  | `sae_01954` (1.08): disjoint_triggers | `mixed` — Commits a constraint-anchor or structural-bou... | DLA +0.03 ' A'; DLA -0.04 ' -' |
|  |  | `sae_01271` (0.98): disjoint_triggers | `direct_logit_writer` — The axis writes a 'content-slot commitment' f... | DLA +0.05 ' It'; DLA -0.04 ' (' |
| 3 | `' sky'` (18.4) | `sae_02847` (1.40): Technical-entity-noun-in-code-generatio... | `mixed` — Commits the residual stream to a code-impleme... | DLA +0.04 ' And'; DLA -0.02 ' A'; Abl KL=0.0000, Δp(top1)=-0.0004 [weak_kv_effect] |
|  |  | `sae_00814` (1.37): disjoint_triggers | `direct_logit_writer` — Suppresses the default English-prose continua... | DLA +0.08 ' -'; DLA -0.06 ' Why'; Abl KL=0.0000, Δp(top1)=-0.0002 [weak_kv_effect] |
|  |  | `sae_01262` (1.22): Code identifiers and technical proper n... | `static:semantic` — This axis activates on tokens that are progra... | DLA +0.05 ' -'; DLA -0.04 ' I'; Abl KL=0.0000, Δp(top1)=+0.0001 [weak_kv_effect] |
|  |  | `sae_03326` (1.13): Content generation or creative task con... | `static:pragmatic` — This direction activates when the model is en... | DLA +0.04 ' A'; DLA -0.05 ' And' |
|  |  | `sae_02213` (1.13): disjoint_triggers | `direct_logit_writer` — Commits the residual stream to a specific lex... | DLA +0.05 ' ('; DLA -0.04 ' What' |
| 4 | `' blue'` (20.2) | `sae_00814` (1.64): disjoint_triggers | `direct_logit_writer` — Suppresses the default English-prose continua... | DLA +0.09 ' -'; DLA -0.07 ' Why'; Abl KL=0.0001, Δp(top1)=-0.0006 [weak_kv_effect] |
|  |  | `sae_02416` (1.37): disjoint_triggers | `mixed` — Commits the residual stream to a domain-appro... | DLA +0.04 ' In'; DLA -0.03 ' And'; Abl KL=0.0000, Δp(top1)=+0.0009 [weak_kv_effect] |
|  |  | `sae_00447` (1.33): Geographic place names / location entities | `static:semantic` — The direction fires when the token is a geogr... | DLA +0.07 ' ('; DLA -0.03 ' How'; Abl KL=0.0000, Δp(top1)=-0.0004 [weak_kv_effect] |
|  |  | `sae_02335` (1.20): Proper-noun place/entity name tokens (F... | `mixed` — The axis fires at the proper-noun token and i... | DLA +0.02 ' A'; DLA -0.05 ' This' |
|  |  | `sae_03115` (1.05): Reversal or return semantics | `static:semantic` — The axis activates on tokens carrying a seman... | DLA +0.03 ' What'; DLA -0.05 ' I' |
| 5 | `'?'` (18.2) | `sae_00058` (1.32): disjoint_triggers | `mixed` — Signals a hard discourse boundary or register... | DLA +0.05 ' Explain'; DLA -0.07 ' ('; Abl KL=0.0012, Δp(top1)=+0.0031 [direct_logi... |
|  |  | `sae_02379` (1.21): disjoint_triggers | `direct_logit_writer` — This axis acts as a 'frame-break' or 'attenti... | DLA +0.06 ' Is'; DLA -0.03 ' How'; Abl KL=0.0009, Δp(top1)=-0.0001 [direct_logit_w... |
|  |  | `sae_02382` (1.17): Negation / modal-contraction token (n't... | `mixed` — Flips the discourse polarity flag from affirm... | DLA +0.07 ' -'; DLA -0.02 ' Explain'; Abl KL=0.0005, Δp(top1)=+0.0005 [direct_logi... |
|  |  | `sae_00516` (1.12): Temporal or locational relative clause... | `static:surface_syntax` — The direction activates strongly on relative-... | DLA +0.04 ' \|'; DLA -0.05 ' In' |
|  |  | `sae_00299` (1.06): Epistemic uncertainty or mental-state i... | `static:semantic` — The axis activates on tokens expressing epist... | DLA +0.05 ' A'; DLA -0.03 ' I' |

## Base Model Top-15 Next-Token Predictions at Final Token ('?')

| Rank | Token | Prob | Logit |
| ---: | --- | ---: | ---: |
| 1 | `' The'` | 0.1163 | 16.497 |
| 2 | `' Why'` | 0.1032 | 16.377 |
| 3 | `' I'` | 0.0573 | 15.789 |
| 4 | `' What'` | 0.0566 | 15.776 |
| 5 | `' Is'` | 0.0338 | 15.260 |
| 6 | `' How'` | 0.0319 | 15.204 |
| 7 | `' -'` | 0.0302 | 15.148 |
| 8 | `' This'` | 0.0259 | 14.996 |
| 9 | `' Explain'` | 0.0238 | 14.909 |
| 10 | `' A'` | 0.0226 | 14.858 |
| 11 | `' And'` | 0.0223 | 14.844 |
| 12 | `' It'` | 0.0207 | 14.769 |
| 13 | `' ('` | 0.0159 | 14.507 |
| 14 | `' In'` | 0.0134 | 14.338 |
| 15 | `' \|'` | 0.0133 | 14.326 |

## Direct Logit Attribution (DLA) Highlights on Top-15 Predictions (Non-Sink Tokens)

| Effect | Pos / Token | Axis ID | Act | Identity | Target Next Token | Direct ΔLogit |
| --- | --- | --- | ---: | --- | --- | ---: |
| Booster | `[4]' blue'` | `sae_00814` | 1.64 | disjoint_triggers | `' -'` | `+0.091` |
| Booster | `[3]' sky'` | `sae_00814` | 1.37 | disjoint_triggers | `' -'` | `+0.076` |
| Booster | `[5]'?'` | `sae_02382` | 1.17 | Negation / modal-contraction token (n't... | `' -'` | `+0.073` |
| Booster | `[2]' the'` | `sae_01667` | 1.10 | disjoint_triggers | `' ('` | `+0.073` |
| Booster | `[4]' blue'` | `sae_00447` | 1.33 | Geographic place names / location entities | `' ('` | `+0.067` |
| Booster | `[5]'?'` | `sae_02379` | 1.21 | disjoint_triggers | `' Is'` | `+0.064` |
| Booster | `[1]' is'` | `sae_01271` | 1.21 | disjoint_triggers | `' It'` | `+0.064` |
| Booster | `[2]' the'` | `sae_03326` | 1.52 | Content generation or creative task con... | `' A'` | `+0.059` |
| Suppressor | `[4]' blue'` | `sae_00814` | 1.64 | disjoint_triggers | `' Why'` | `-0.074` |
| Suppressor | `[2]' the'` | `sae_03326` | 1.52 | Content generation or creative task con... | `' And'` | `-0.070` |
| Suppressor | `[5]'?'` | `sae_00058` | 1.32 | disjoint_triggers | `' ('` | `-0.068` |
| Suppressor | `[3]' sky'` | `sae_00814` | 1.37 | disjoint_triggers | `' Why'` | `-0.062` |
| Suppressor | `[1]' is'` | `sae_01271` | 1.21 | disjoint_triggers | `' ('` | `-0.054` |
| Suppressor | `[1]' is'` | `sae_03326` | 1.16 | Content generation or creative task con... | `' And'` | `-0.053` |
| Suppressor | `[5]'?'` | `sae_00516` | 1.12 | Temporal or locational relative clause... | `' In'` | `-0.053` |
| Suppressor | `[3]' sky'` | `sae_03326` | 1.13 | Content generation or creative task con... | `' And'` | `-0.052` |

## Single-Token Middle-Layer Ablation Check (Non-Sink Tokens)

| Pos / Token | Axis ID | Act | Empirical Role | KL(base‖abl) | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |
| --- | --- | ---: | --- | ---: | ---: | --- | --- |
| `[1]' is'` | `sae_00570` | 1.22 | `weak_kv_effect` | 0.00002 | -0.0001 | `' Is'` (-0.0003) | `' Why'` (+0.0009) |
| `[1]' is'` | `sae_01271` | 1.21 | `weak_kv_effect` | 0.00002 | -0.0002 | `' I'` (-0.0003) | `' Why'` (+0.0011) |
| `[1]' is'` | `sae_03326` | 1.16 | `weak_kv_effect` | 0.00002 | -0.0001 | `' What'` (-0.0005) | `' Why'` (+0.0005) |
| `[2]' the'` | `sae_03326` | 1.52 | `weak_kv_effect` | 0.00002 | -0.0015 | `' The'` (-0.0015) | `' Why'` (+0.0008) |
| `[2]' the'` | `sae_01693` | 1.12 | `weak_kv_effect` | 0.00000 | +0.0002 | `' Why'` (-0.0004) | `' The'` (+0.0002) |
| `[2]' the'` | `sae_01667` | 1.10 | `weak_kv_effect` | 0.00001 | -0.0009 | `' The'` (-0.0009) | `' What'` (+0.0001) |
| `[3]' sky'` | `sae_02847` | 1.40 | `weak_kv_effect` | 0.00001 | -0.0004 | `' The'` (-0.0004) | `' Why'` (+0.0008) |
| `[3]' sky'` | `sae_00814` | 1.37 | `weak_kv_effect` | 0.00001 | -0.0002 | `' Why'` (-0.0006) | `' -'` (+0.0002) |
| `[3]' sky'` | `sae_01262` | 1.22 | `weak_kv_effect` | 0.00001 | +0.0001 | `' Is'` (-0.0002) | `' The'` (+0.0001) |
| `[4]' blue'` | `sae_00814` | 1.64 | `weak_kv_effect` | 0.00006 | -0.0006 | `' The'` (-0.0006) | `' Explain'` (+0.0006) |
| `[4]' blue'` | `sae_02416` | 1.37 | `weak_kv_effect` | 0.00003 | +0.0009 | `' Is'` (-0.0004) | `' The'` (+0.0009) |
| `[4]' blue'` | `sae_00447` | 1.33 | `weak_kv_effect` | 0.00004 | -0.0004 | `' Is'` (-0.0005) | `' What'` (+0.0005) |
| `[5]'?'` | `sae_00058` | 1.32 | `direct_logit_writer` | 0.00116 | +0.0031 | `' It'` (-0.0014) | `' The'` (+0.0031) |
| `[5]'?'` | `sae_02379` | 1.21 | `direct_logit_writer` | 0.00085 | -0.0001 | `' -'` (-0.0035) | `' Why'` (+0.0013) |
| `[5]'?'` | `sae_02382` | 1.17 | `direct_logit_writer` | 0.00049 | +0.0005 | `' Why'` (-0.0040) | `' -'` (+0.0017) |

## High-Firing Unlabeled (`flagged_unnameable`) Axes on This Prompt (Non-Sink Tokens)

Run Part 1 (`axis_scout functional-label`) on these axes to interpret them as state transitions:
`sae_00990,sae_00416,sae_03168,sae_01449,sae_01617,sae_03128,sae_00748,sae_03101,sae_02190,sae_02626,sae_02670,sae_02381,sae_02583,sae_00410,sae_03520`
