# Prefill Axis Trace: `Why is the sky blue?`

- **Base Model:** `Qwen/Qwen2.5-0.5B` (raw prefill, no chat template)
- **Target Middle Layer:** `12` | **Checkpoints:** `[6, 12, 18]`
- **Tokens (7):** `[0]'\n'` `[1]'Why'` `[2]' is'` `[3]' the'` `[4]' sky'` `[5]' blue'` `[6]'?'`
- **Known Axes Projected:** `404` (verified=`341`, functional_pass=`63`)
- **Prefix Prepended:** `newline=[198] (['\n'])` (sink shifted onto dummy prefix: `True`)
- **Attention-Sink Mask:** Excluded `[0]'\n'` (L2=1681.3) from summary tables, DLA boosters/suppressors, unlabeled rankings, and default KV ablations (retained in JSON `tokens` with `is_attention_sink: true`).

## Per-Token Trace & Final-Token Impact (Non-Sink Tokens)

| Pos | Token (L2) | Top Firing Known Axes (act) | Role / Transition | Impact on Final Next-Token Logits |
| ---: | --- | --- | --- | --- |
| 1 | `'Why'` (18.2) | `sae_00180` (1.25): Interrogative and polite request tokens | `static:pragmatic` — High activation occurs on question-forming wo... | DLA +0.04 ' Blue'; DLA -0.03 ' It'; Abl KL=0.0001, Δp(top1)=+0.0017 [indirect_kv_s... |
|  |  | `sae_00299` (1.17): Epistemic uncertainty or mental-state i... | `static:semantic` — The axis activates on tokens expressing epist... | DLA +0.05 ' A'; DLA -0.03 ' And'; Abl KL=0.0001, Δp(top1)=+0.0006 [weak_kv_effect] |
|  |  | `sae_02382` (1.04): Negation / modal-contraction token (n't... | `mixed` — Flips the discourse polarity flag from affirm... | DLA +0.06 ' -'; DLA -0.02 ' Because'; Abl KL=0.0001, Δp(top1)=-0.0001 [weak_kv_eff... |
|  |  | `sae_02159` (0.86): disjoint_triggers | `mixed` — The axis fires a 'commit this entity identity... | DLA +0.03 ' Why'; DLA -0.02 ' ' |
|  |  | `sae_03251` (0.85): Sentence-initial possessive pronouns (H... | `static:surface_syntax` — High activation occurs when the token is a se... | DLA +0.03 ' A'; DLA -0.03 ' (' |
| 2 | `' is'` (17.4) | `sae_00570` (1.89): Copula or auxiliary verb tokens | `static:surface_syntax` — High activation occurs on copula verbs (is, a... | DLA +0.05 ' Answer'; DLA -0.03 ' -'; Abl KL=0.0000, Δp(top1)=-0.0001 [weak_kv_effect] |
|  |  | `sae_01157` (1.14): disjoint_triggers | `mixed` — Suppresses formal, encyclopedic, or highly te... | DLA +0.06 ' '; DLA -0.02 ' Answer'; Abl KL=0.0000, Δp(top1)=+0.0002 [weak_kv_effect] |
|  |  | `sae_01083` (1.11): Copula or auxiliary verb tokens | `static:surface_syntax` — High activation occurs on copula and auxiliar... | DLA +0.05 ' And'; DLA -0.08 ' '; Abl KL=0.0000, Δp(top1)=-0.0004 [weak_kv_effect] |
|  |  | `sae_00180` (1.02): Interrogative and polite request tokens | `static:pragmatic` — High activation occurs on question-forming wo... | DLA +0.03 ' Blue'; DLA -0.02 ' It' |
|  |  | `sae_03326` (1.01): Content generation or creative task con... | `static:pragmatic` — This direction activates when the model is en... | DLA +0.05 ' \n'; DLA -0.04 ' And' |
| 3 | `' the'` (16.5) | `sae_03326` (1.28): Content generation or creative task con... | `static:pragmatic` — This direction activates when the model is en... | DLA +0.06 ' \n'; DLA -0.05 ' And'; Abl KL=0.0000, Δp(top1)=-0.0006 [weak_kv_effect] |
|  |  | `sae_01693` (1.19): disjoint_triggers | `mixed` — Activates a forward-looking, argument-extendi... | DLA +0.13 ' '; DLA -0.05 ' Because'; Abl KL=0.0000, Δp(top1)=+0.0002 [weak_kv_effect] |
|  |  | `sae_01667` (0.99): disjoint_triggers | `mixed` — The axis fires on the token that serves as th... | DLA +0.06 ' ('; DLA -0.02 ' Answer'; Abl KL=0.0000, Δp(top1)=-0.0005 [weak_kv_effect] |
|  |  | `sae_01954` (0.94): disjoint_triggers | `mixed` — Commits a constraint-anchor or structural-bou... | DLA +0.03 ' A'; DLA -0.03 ' -' |
|  |  | `sae_01271` (0.89): disjoint_triggers | `direct_logit_writer` — The axis writes a 'content-slot commitment' f... | DLA +0.04 ' It'; DLA -0.04 ' (' |
| 4 | `' sky'` (18.2) | `sae_02847` (1.43): Technical-entity-noun-in-code-generatio... | `mixed` — Commits the residual stream to a code-impleme... | DLA +0.04 ' And'; DLA -0.06 ' Answer'; Abl KL=0.0000, Δp(top1)=-0.0003 [weak_kv_ef... |
|  |  | `sae_00814` (1.38): disjoint_triggers | `direct_logit_writer` — Suppresses the default English-prose continua... | DLA +0.07 ' -'; DLA -0.07 ' Answer'; Abl KL=0.0000, Δp(top1)=+0.0000 [weak_kv_effect] |
|  |  | `sae_01262` (1.23): Code identifiers and technical proper n... | `static:semantic` — This axis activates on tokens that are progra... | DLA +0.05 ' -'; DLA -0.03 ' The'; Abl KL=0.0000, Δp(top1)=+0.0004 [weak_kv_effect] |
|  |  | `sae_03326` (1.15): Content generation or creative task con... | `static:pragmatic` — This direction activates when the model is en... | DLA +0.05 ' \n'; DLA -0.05 ' And' |
|  |  | `sae_02213` (1.09): disjoint_triggers | `direct_logit_writer` — Commits the residual stream to a specific lex... | DLA +0.05 ' '; DLA -0.03 ' Blue' |
| 5 | `' blue'` (20.2) | `sae_00814` (1.74): disjoint_triggers | `direct_logit_writer` — Suppresses the default English-prose continua... | DLA +0.09 ' -'; DLA -0.09 ' Answer'; Abl KL=0.0001, Δp(top1)=-0.0005 [weak_kv_effect] |
|  |  | `sae_02416` (1.39): disjoint_triggers | `mixed` — Commits the residual stream to a domain-appro... | DLA +0.05 ' Because'; DLA -0.03 ' And'; Abl KL=0.0000, Δp(top1)=+0.0004 [weak_kv_e... |
|  |  | `sae_00447` (1.29): Geographic place names / location entities | `static:semantic` — The direction fires when the token is a geogr... | DLA +0.07 ' \n'; DLA -0.03 ' How'; Abl KL=0.0000, Δp(top1)=-0.0002 [weak_kv_effect] |
|  |  | `sae_02335` (1.07): Proper-noun place/entity name tokens (F... | `mixed` — The axis fires at the proper-noun token and i... | DLA +0.02 ' Answer'; DLA -0.04 ' This' |
|  |  | `sae_03115` (1.01): Reversal or return semantics | `static:semantic` — The axis activates on tokens carrying a seman... | DLA +0.02 ' What'; DLA -0.04 ' ' |
| 6 | `'?'` (18.1) | `sae_02379` (1.36): disjoint_triggers | `direct_logit_writer` — This axis acts as a 'frame-break' or 'attenti... | DLA +0.05 ' \n'; DLA -0.03 ' How'; Abl KL=0.0009, Δp(top1)=+0.0003 [direct_logit_w... |
|  |  | `sae_00058` (1.24): disjoint_triggers | `mixed` — Signals a hard discourse boundary or register... | DLA +0.02 ' How'; DLA -0.06 ' ('; Abl KL=0.0011, Δp(top1)=+0.0016 [direct_logit_wr... |
|  |  | `sae_03089` (1.15): Human given names (personal first names) | `static:semantic` — The axis fires on tokens that are capitalized... | DLA +0.06 ' Blue'; DLA -0.02 ' It'; Abl KL=0.0007, Δp(top1)=-0.0005 [direct_logit_... |
|  |  | `sae_00516` (1.05): Temporal or locational relative clause... | `static:surface_syntax` — The direction activates strongly on relative-... | DLA +0.03 ' '; DLA -0.04 ' Answer' |
|  |  | `sae_00564` (1.04): Discourse-connective and continuation-t... | `static:pragmatic` — High activation occurs on short function word... | DLA +0.06 ' What'; DLA -0.03 ' \n' |

## Base Model Top-15 Next-Token Predictions at Final Token ('?')

| Rank | Token | Prob | Logit |
| ---: | --- | ---: | ---: |
| 1 | `' The'` | 0.0914 | 15.495 |
| 2 | `' Why'` | 0.0842 | 15.413 |
| 3 | `' Because'` | 0.0763 | 15.314 |
| 4 | `' What'` | 0.0395 | 14.655 |
| 5 | `' ('` | 0.0351 | 14.537 |
| 6 | `' It'` | 0.0322 | 14.451 |
| 7 | `' This'` | 0.0276 | 14.298 |
| 8 | `' '` | 0.0230 | 14.114 |
| 9 | `' \n'` | 0.0224 | 14.089 |
| 10 | `' A'` | 0.0218 | 14.062 |
| 11 | `' How'` | 0.0215 | 14.046 |
| 12 | `' -'` | 0.0179 | 13.864 |
| 13 | `' And'` | 0.0142 | 13.632 |
| 14 | `' Blue'` | 0.0132 | 13.561 |
| 15 | `' Answer'` | 0.0106 | 13.341 |

## Direct Logit Attribution (DLA) Highlights on Top-15 Predictions (Non-Sink Tokens)

| Effect | Pos / Token | Axis ID | Act | Identity | Target Next Token | Direct ΔLogit |
| --- | --- | --- | ---: | --- | --- | ---: |
| Booster | `[3]' the'` | `sae_01693` | 1.19 | disjoint_triggers | `' '` | `+0.134` |
| Booster | `[5]' blue'` | `sae_00814` | 1.74 | disjoint_triggers | `' -'` | `+0.088` |
| Booster | `[5]' blue'` | `sae_00447` | 1.29 | Geographic place names / location entities | `' \n'` | `+0.073` |
| Booster | `[4]' sky'` | `sae_00814` | 1.38 | disjoint_triggers | `' -'` | `+0.070` |
| Booster | `[2]' is'` | `sae_01157` | 1.14 | disjoint_triggers | `' '` | `+0.064` |
| Booster | `[3]' the'` | `sae_01667` | 0.99 | disjoint_triggers | `' ('` | `+0.060` |
| Booster | `[1]'Why'` | `sae_02382` | 1.04 | Negation / modal-contraction token (n't... | `' -'` | `+0.060` |
| Booster | `[6]'?'` | `sae_03089` | 1.15 | Human given names (personal first names) | `' Blue'` | `+0.058` |
| Suppressor | `[5]' blue'` | `sae_00814` | 1.74 | disjoint_triggers | `' Answer'` | `-0.094` |
| Suppressor | `[2]' is'` | `sae_01083` | 1.11 | Copula or auxiliary verb tokens | `' '` | `-0.075` |
| Suppressor | `[4]' sky'` | `sae_00814` | 1.38 | disjoint_triggers | `' Answer'` | `-0.074` |
| Suppressor | `[4]' sky'` | `sae_02847` | 1.43 | Technical-entity-noun-in-code-generatio... | `' Answer'` | `-0.060` |
| Suppressor | `[6]'?'` | `sae_00058` | 1.24 | disjoint_triggers | `' ('` | `-0.058` |
| Suppressor | `[3]' the'` | `sae_03326` | 1.28 | Content generation or creative task con... | `' And'` | `-0.054` |
| Suppressor | `[3]' the'` | `sae_01693` | 1.19 | disjoint_triggers | `' Because'` | `-0.052` |
| Suppressor | `[4]' sky'` | `sae_03326` | 1.15 | Content generation or creative task con... | `' And'` | `-0.049` |

## Single-Token Middle-Layer Ablation Check (Non-Sink Tokens)

| Pos / Token | Axis ID | Act | Empirical Role | KL(base‖abl) | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |
| --- | --- | ---: | --- | ---: | ---: | --- | --- |
| `[1]'Why'` | `sae_00180` | 1.25 | `indirect_kv_state_writer` | 0.00014 | +0.0017 | `' Why'` (-0.0018) | `' The'` (+0.0017) |
| `[1]'Why'` | `sae_00299` | 1.17 | `weak_kv_effect` | 0.00009 | +0.0006 | `' \n'` (-0.0007) | `' The'` (+0.0006) |
| `[1]'Why'` | `sae_02382` | 1.04 | `weak_kv_effect` | 0.00009 | -0.0001 | `' \n'` (-0.0004) | `' Why'` (+0.0012) |
| `[2]' is'` | `sae_00570` | 1.89 | `weak_kv_effect` | 0.00001 | -0.0001 | `' ('` (-0.0002) | `' Why'` (+0.0001) |
| `[2]' is'` | `sae_01157` | 1.14 | `weak_kv_effect` | 0.00001 | +0.0002 | `' Because'` (-0.0001) | `' The'` (+0.0002) |
| `[2]' is'` | `sae_01083` | 1.11 | `weak_kv_effect` | 0.00001 | -0.0004 | `' The'` (-0.0004) | `' Because'` (+0.0006) |
| `[3]' the'` | `sae_03326` | 1.28 | `weak_kv_effect` | 0.00001 | -0.0006 | `' The'` (-0.0006) | `' Why'` (+0.0003) |
| `[3]' the'` | `sae_01693` | 1.19 | `weak_kv_effect` | 0.00000 | +0.0002 | `' Why'` (-0.0005) | `' The'` (+0.0002) |
| `[3]' the'` | `sae_01667` | 0.99 | `weak_kv_effect` | 0.00000 | -0.0005 | `' The'` (-0.0005) | `' Blue'` (+0.0001) |
| `[4]' sky'` | `sae_02847` | 1.43 | `weak_kv_effect` | 0.00002 | -0.0003 | `' Because'` (-0.0004) | `' Why'` (+0.0006) |
| `[4]' sky'` | `sae_00814` | 1.38 | `weak_kv_effect` | 0.00002 | +0.0000 | `' Why'` (-0.0010) | `' A'` (+0.0001) |
| `[4]' sky'` | `sae_01262` | 1.23 | `weak_kv_effect` | 0.00001 | +0.0004 | `' Why'` (-0.0002) | `' The'` (+0.0004) |
| `[5]' blue'` | `sae_00814` | 1.74 | `weak_kv_effect` | 0.00009 | -0.0005 | `' Blue'` (-0.0006) | `' Because'` (+0.0008) |
| `[5]' blue'` | `sae_02416` | 1.39 | `weak_kv_effect` | 0.00003 | +0.0004 | `' Because'` (-0.0003) | `' Why'` (+0.0007) |
| `[5]' blue'` | `sae_00447` | 1.29 | `weak_kv_effect` | 0.00004 | -0.0002 | `' Because'` (-0.0008) | `' What'` (+0.0003) |
| `[6]'?'` | `sae_02379` | 1.36 | `direct_logit_writer` | 0.00090 | +0.0003 | `' -'` (-0.0018) | `' Why'` (+0.0026) |
| `[6]'?'` | `sae_00058` | 1.24 | `direct_logit_writer` | 0.00110 | +0.0016 | `' Because'` (-0.0024) | `' \n'` (+0.0021) |
| `[6]'?'` | `sae_03089` | 1.15 | `direct_logit_writer` | 0.00071 | -0.0005 | `' '` (-0.0012) | `' Why'` (+0.0052) |

## High-Firing Unlabeled (`flagged_unnameable`) Axes on This Prompt (Non-Sink Tokens)

Run Part 1 (`axis_scout functional-label`) on these axes to interpret them as state transitions:
`sae_03083,sae_02139,sae_02433,sae_00416,sae_03128,sae_02626,sae_00869,sae_01953,sae_02534,sae_02131,sae_00748,sae_03168,sae_02437,sae_00497,sae_01935`
