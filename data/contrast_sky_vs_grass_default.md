# Contrastive Prefill Axis Diff

- **Base Model:** `Qwen/Qwen2.5-0.5B` (raw prefill) | **Target Layer:** `12`
- **Known Axes Projected:** `424` (verified=`341`, functional_pass=`83`) | **Unlabeled Pool:** `2597`
- **Attention-Sink Mask:** All `is_attention_sink` positions excluded from shared, differential, unlabeled, and KV-ablation rankings.
- **Prefix Prepended:** `newline=[198] (['\n'])`

## Pair: `question_mode`

- **Prompt A:** `Why is the sky blue?` (masked sink pos: `[0]`)
- **Prompt B:** `Why is the grass green?` (masked sink pos: `[0]`)

### Final-Token Top-15 Next-Token Predictions

| Rank | Prompt A Token | Prob A | Logit A | Prompt B Token | Prob B | Logit B |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 1 | `' The'` | 0.0914 | 15.49 | `' The'` | 0.0851 | 14.89 |
| 2 | `' Why'` | 0.0842 | 15.41 | `' Because'` | 0.0749 | 14.76 |
| 3 | `' Because'` | 0.0763 | 15.31 | `' Why'` | 0.0667 | 14.65 |
| 4 | `' What'` | 0.0395 | 14.66 | `' It'` | 0.0403 | 14.14 |
| 5 | `' ('` | 0.0351 | 14.54 | `' What'` | 0.0343 | 13.98 |
| 6 | `' It'` | 0.0322 | 14.45 | `' This'` | 0.0286 | 13.80 |
| 7 | `' This'` | 0.0276 | 14.30 | `' ('` | 0.0275 | 13.76 |
| 8 | `' '` | 0.0230 | 14.11 | `' How'` | 0.0187 | 13.38 |
| 9 | `' \n'` | 0.0224 | 14.09 | `' \n'` | 0.0186 | 13.37 |
| 10 | `' A'` | 0.0218 | 14.06 | `' '` | 0.0168 | 13.27 |
| 11 | `' How'` | 0.0215 | 14.05 | `' A'` | 0.0151 | 13.16 |
| 12 | `' -'` | 0.0179 | 13.86 | `' I'` | 0.0141 | 13.10 |
| 13 | `' And'` | 0.0142 | 13.63 | `' Is'` | 0.0114 | 12.88 |
| 14 | `' Blue'` | 0.0132 | 13.56 | `' -'` | 0.0113 | 12.87 |
| 15 | `' Answer'` | 0.0106 | 13.34 | `'<\|endoftext\|>'` | 0.0109 | 12.83 |

### Shared Causal-Framing Known Axes (Non-Sink Positions)

| Axis ID | Pos (`A` / `B`) | Act A | Act B | A - B | Role | Identity |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `sae_00570` | `[2]' is'` / `' is'` | 1.89 | 1.89 | `+0.00` | `static:surface_syntax` | Copula or auxiliary verb tokens |
| `sae_02379` | `[6]'?'` / `'?'` | 1.36 | 1.51 | `-0.14` | `direct_logit_writer` | disjoint_triggers |
| `sae_03326` | `[3]' the'` / `' the'` | 1.28 | 1.28 | `+0.00` | `static:pragmatic` | Content generation or creative task context |
| `sae_00180` | `[1]'Why'` / `'Why'` | 1.25 | 1.25 | `+0.00` | `static:pragmatic` | Interrogative and polite request tokens |
| `sae_02416` | `[5]' blue'` / `' green'` | 1.39 | 1.28 | `+0.11` | `mixed` | disjoint_triggers |
| `sae_01693` | `[3]' the'` / `' the'` | 1.19 | 1.19 | `+0.00` | `mixed` | disjoint_triggers |

### Differential Known Axes: Prompt-A-Specific vs Prompt-B-Specific (Non-Sink)

| Favors | Axis ID | Pos (`A` vs `B`) | Act A | Act B | A - B | Role | Identity |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **A** | `sae_00748` | `[4]' sky'` vs `' grass'` | 1.08 | 0.00 | `+1.08` | `mixed` | disjoint_triggers |
| **A** | `sae_02335` | `[5]' blue'` vs `' green'` | 1.07 | 0.00 | `+1.07` | `mixed` | Proper-noun place/entity name tokens (Frank... |
| **A** | `sae_00814` | `[4]' sky'` vs `' grass'` | 1.38 | 0.36 | `+1.02` | `direct_logit_writer` | disjoint_triggers |
| **A** | `sae_01180` | `[5]' blue'` vs `' green'` | 1.01 | 0.00 | `+1.01` | `indirect_kv_state_writer` | disjoint_triggers |
| **A** | `sae_02154` | `[5]' blue'` vs `' green'` | 1.05 | 0.07 | `+0.97` | `direct_logit_writer` | disjoint_triggers |
| **B** | `sae_02288` | `[4]' sky'` vs `' grass'` | 0.03 | 1.37 | `-1.34` | `mixed` | disjoint_triggers |
| **B** | `sae_03171` | `[4]' sky'` vs `' grass'` | 0.00 | 1.25 | `-1.25` | `mixed` | disjoint_triggers |
| **B** | `sae_01451` | `[5]' blue'` vs `' green'` | 0.00 | 1.07 | `-1.07` | `direct_logit_writer` | disjoint_triggers |
| **B** | `sae_00089` | `[5]' blue'` vs `' green'` | 0.02 | 1.07 | `-1.04` | `direct_logit_writer` | Mid-word BPE fragment activation — fires on... |
| **B** | `sae_00391` | `[5]' blue'` vs `' green'` | 0.02 | 1.00 | `-0.98` | `direct_logit_writer` | disjoint_triggers |

### Final-Token Only (`'?'`): Top Shared & Differential

- **Shared:** `sae_02379` (1.36/1.51: disjoint_triggers), `sae_00058` (1.24/1.50: disjoint_triggers), `sae_00564` (1.04/0.88: Discourse-connective and co...)
- **A-specific:** `sae_02024` (+0.49: Discourse connective or tra...), `sae_00360` (+0.42: Adjectival modification of...), `sae_02864` (+0.37: Math problem-solving step-b...)
- **B-specific:** `sae_03251` (-0.54: Sentence-initial possessive...), `sae_03256` (-0.40: Boilerplate, metadata, and...), `sae_02743` (-0.28: Creative/poetic verse gener...)

### Top 10 Unlabeled Differential Axes (Candidates for `functional-label`)

| Favors | Axis ID | Pos (`A` vs `B`) | Act A | Act B | A - B | Static Attempt |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **B** | `sae_03351` | `[5]' blue'` vs `' green'` | 0.00 | 0.93 | `-0.93` | UNNAMEABLE |
| **B** | `sae_03430` | `[4]' sky'` vs `' grass'` | 0.00 | 0.93 | `-0.93` | UNNAMEABLE |
| **B** | `sae_00271` | `[5]' blue'` vs `' green'` | 0.00 | 0.93 | `-0.93` | UNNAMEABLE |
| **A** | `sae_02137` | `[5]' blue'` vs `' green'` | 0.92 | 0.00 | `+0.92` | UNNAMEABLE |
| **A** | `sae_03228` | `[5]' blue'` vs `' green'` | 0.92 | 0.00 | `+0.92` | UNNAMEABLE |
| **A** | `sae_01876` | `[5]' blue'` vs `' green'` | 0.93 | 0.01 | `+0.92` | UNNAMEABLE |
| **A** | `sae_03254` | `[5]' blue'` vs `' green'` | 0.91 | 0.00 | `+0.91` | UNNAMEABLE |
| **B** | `sae_03327` | `[4]' sky'` vs `' grass'` | 0.09 | 1.00 | `-0.91` | UNNAMEABLE |
| **B** | `sae_00050` | `[4]' sky'` vs `' grass'` | 0.00 | 0.91 | `-0.91` | UNNAMEABLE |
| **A** | `sae_01173` | `[5]' blue'` vs `' green'` | 0.90 | 0.00 | `+0.90` | UNNAMEABLE |

`--axis-ids sae_03351,sae_03430,sae_00271,sae_02137,sae_03228,sae_01876,sae_03254,sae_03327,sae_00050,sae_01173`

### KV-Ablation Check at Layer 12 (Top 3 Differential & Top 3 Shared, Non-Sink)

| Group | Prompt | Pos / Token | Axis ID | Act | KL(base‖abl) | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `differential` | **B** | `[4]' grass'` | `sae_02288` | 1.37 | 0.00002 | -0.0002 | `' The'` (-0.0002) | `'<\|endoftext\|>'` (+0.0002) |
| `differential` | **B** | `[4]' grass'` | `sae_03171` | 1.25 | 0.00002 | +0.0001 | `' Because'` (-0.0006) | `' Why'` (+0.0003) |
| `differential` | **A** | `[4]' sky'` | `sae_00748` | 1.08 | 0.00001 | -0.0000 | `' What'` (-0.0001) | `' Because'` (+0.0002) |
| `shared` | **A** | `[2]' is'` | `sae_00570` | 1.89 | 0.00001 | -0.0001 | `' ('` (-0.0002) | `' Why'` (+0.0001) |
| `shared` | **B** | `[2]' is'` | `sae_00570` | 1.89 | 0.00002 | -0.0001 | `' ('` (-0.0002) | `' Because'` (+0.0005) |
| `shared` | **A** | `[6]'?'` | `sae_02379` | 1.36 | 0.00090 | +0.0003 | `' -'` (-0.0018) | `' Why'` (+0.0026) |
| `shared` | **B** | `[6]'?'` | `sae_02379` | 1.51 | 0.00106 | -0.0001 | `' -'` (-0.0011) | `' Because'` (+0.0017) |
| `shared` | **A** | `[3]' the'` | `sae_03326` | 1.28 | 0.00001 | -0.0006 | `' The'` (-0.0006) | `' Why'` (+0.0003) |
| `shared` | **B** | `[3]' the'` | `sae_03326` | 1.28 | 0.00000 | -0.0003 | `' The'` (-0.0003) | `' Because'` (+0.0001) |

## Pair: `answer_completion`

- **Prompt A:** `Why is the sky blue? The sky is blue because` (masked sink pos: `[0]`)
- **Prompt B:** `Why is the grass green? The grass is green because` (masked sink pos: `[0]`)

### Final-Token Top-15 Next-Token Predictions

| Rank | Prompt A Token | Prob A | Logit A | Prompt B Token | Prob B | Logit B |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 1 | `' it'` | 0.4827 | 20.79 | `' it'` | 0.6982 | 20.34 |
| 2 | `' of'` | 0.3241 | 20.39 | `' of'` | 0.1209 | 18.58 |
| 3 | `' the'` | 0.0677 | 18.83 | `' the'` | 0.0589 | 17.86 |
| 4 | `' sunlight'` | 0.0312 | 18.05 | `' sunlight'` | 0.0155 | 16.53 |
| 5 | `' blue'` | 0.0195 | 17.58 | `' its'` | 0.0138 | 16.41 |
| 6 | `' light'` | 0.0107 | 16.98 | `' plants'` | 0.0103 | 16.12 |
| 7 | `' water'` | 0.0089 | 16.79 | `' green'` | 0.0100 | 16.09 |
| 8 | `' oxygen'` | 0.0065 | 16.48 | `' chlor'` | 0.0065 | 15.66 |
| 9 | `' air'` | 0.0051 | 16.24 | `' there'` | 0.0037 | 15.10 |
| 10 | `' when'` | 0.0041 | 16.01 | `' all'` | 0.0036 | 15.07 |
| 11 | `' all'` | 0.0026 | 15.57 | `' water'` | 0.0034 | 15.02 |
| 12 | `' we'` | 0.0023 | 15.46 | `' when'` | 0.0031 | 14.94 |
| 13 | `' nitrogen'` | 0.0023 | 15.45 | `' light'` | 0.0031 | 14.91 |
| 14 | `' most'` | 0.0021 | 15.36 | `' oxygen'` | 0.0028 | 14.83 |
| 15 | `' our'` | 0.0018 | 15.22 | `' we'` | 0.0020 | 14.47 |

### Shared Causal-Framing Known Axes (Non-Sink Positions)

| Axis ID | Pos (`A` / `B`) | Act A | Act B | A - B | Role | Identity |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `sae_01972` | `[9]' is'` / `' is'` | 2.93 | 2.96 | `-0.03` | `static:surface_syntax` | Copula or auxiliary verb tokens |
| `sae_00570` | `[9]' is'` / `' is'` | 2.01 | 2.22 | `-0.22` | `static:surface_syntax` | Copula or auxiliary verb tokens |
| `sae_02416` | `[10]' blue'` / `' green'` | 2.16 | 1.66 | `+0.50` | `mixed` | disjoint_triggers |
| `sae_02379` | `[6]'?'` / `'?'` | 1.36 | 1.51 | `-0.14` | `direct_logit_writer` | disjoint_triggers |
| `sae_03326` | `[3]' the'` / `' the'` | 1.28 | 1.28 | `+0.00` | `static:pragmatic` | Content generation or creative task context |
| `sae_00180` | `[1]'Why'` / `'Why'` | 1.25 | 1.25 | `+0.00` | `static:pragmatic` | Interrogative and polite request tokens |

### Differential Known Axes: Prompt-A-Specific vs Prompt-B-Specific (Non-Sink)

| Favors | Axis ID | Pos (`A` vs `B`) | Act A | Act B | A - B | Role | Identity |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **A** | `sae_00748` | `[4]' sky'` vs `' grass'` | 1.08 | 0.00 | `+1.08` | `mixed` | disjoint_triggers |
| **A** | `sae_02335` | `[5]' blue'` vs `' green'` | 1.07 | 0.00 | `+1.07` | `mixed` | Proper-noun place/entity name tokens (Frank... |
| **A** | `sae_00814` | `[4]' sky'` vs `' grass'` | 1.38 | 0.36 | `+1.02` | `direct_logit_writer` | disjoint_triggers |
| **A** | `sae_01180` | `[5]' blue'` vs `' green'` | 1.01 | 0.00 | `+1.01` | `indirect_kv_state_writer` | disjoint_triggers |
| **A** | `sae_02464` | `[10]' blue'` vs `' green'` | 1.00 | 0.00 | `+1.00` | `direct_logit_writer` | disjoint_triggers |
| **B** | `sae_02288` | `[4]' sky'` vs `' grass'` | 0.03 | 1.37 | `-1.34` | `mixed` | disjoint_triggers |
| **B** | `sae_03171` | `[4]' sky'` vs `' grass'` | 0.00 | 1.25 | `-1.25` | `mixed` | disjoint_triggers |
| **B** | `sae_00041` | `[8]' sky'` vs `' grass'` | 0.00 | 1.24 | `-1.24` | `mixed` | disjoint_triggers |
| **B** | `sae_01833` | `[8]' sky'` vs `' grass'` | 0.00 | 1.09 | `-1.09` | `mixed` | disjoint_triggers |
| **B** | `sae_01451` | `[5]' blue'` vs `' green'` | 0.00 | 1.07 | `-1.07` | `direct_logit_writer` | disjoint_triggers |

### Final-Token Only (`' because'`): Top Shared & Differential

- **Shared:** `sae_00516` (1.08/0.98: Temporal or locational rela...), `sae_00236` (0.90/0.93: First/second-person possess...), `sae_02403` (0.89/0.87: Causal or relational prepos...)
- **A-specific:** `sae_03414` (+0.30: Mathematical word problem s...), `sae_02829` (+0.23: Enumeration or exemplificat...), `sae_02945` (+0.22: Step-transition markers in...)
- **B-specific:** `sae_03251` (-0.29: Sentence-initial possessive...), `sae_00520` (-0.21: Programming language or cod...), `sae_00341` (-0.18: Technical/instructional cod...)

### Top 10 Unlabeled Differential Axes (Candidates for `functional-label`)

| Favors | Axis ID | Pos (`A` vs `B`) | Act A | Act B | A - B | Static Attempt |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **B** | `sae_03351` | `[5]' blue'` vs `' green'` | 0.00 | 0.93 | `-0.93` | UNNAMEABLE |
| **B** | `sae_03430` | `[4]' sky'` vs `' grass'` | 0.00 | 0.93 | `-0.93` | UNNAMEABLE |
| **B** | `sae_02725` | `[8]' sky'` vs `' grass'` | 0.92 | 1.85 | `-0.93` | UNNAMEABLE |
| **B** | `sae_00271` | `[5]' blue'` vs `' green'` | 0.00 | 0.93 | `-0.93` | UNNAMEABLE |
| **B** | `sae_03474` | `[10]' blue'` vs `' green'` | 0.62 | 1.55 | `-0.93` | UNNAMEABLE |
| **A** | `sae_03029` | `[8]' sky'` vs `' grass'` | 0.93 | 0.00 | `+0.93` | UNNAMEABLE |
| **A** | `sae_02137` | `[5]' blue'` vs `' green'` | 0.92 | 0.00 | `+0.92` | UNNAMEABLE |
| **A** | `sae_03228` | `[5]' blue'` vs `' green'` | 0.92 | 0.00 | `+0.92` | UNNAMEABLE |
| **A** | `sae_01876` | `[5]' blue'` vs `' green'` | 0.93 | 0.01 | `+0.92` | UNNAMEABLE |
| **A** | `sae_03254` | `[5]' blue'` vs `' green'` | 0.91 | 0.00 | `+0.91` | UNNAMEABLE |

`--axis-ids sae_03351,sae_03430,sae_02725,sae_00271,sae_03474,sae_03029,sae_02137,sae_03228,sae_01876,sae_03254`

### KV-Ablation Check at Layer 12 (Top 3 Differential & Top 3 Shared, Non-Sink)

| Group | Prompt | Pos / Token | Axis ID | Act | KL(base‖abl) | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `differential` | **B** | `[4]' grass'` | `sae_02288` | 1.37 | 0.00001 | -0.0010 | `' it'` (-0.0010) | `' the'` (+0.0002) |
| `differential` | **B** | `[4]' grass'` | `sae_03171` | 1.25 | 0.00001 | +0.0013 | `' of'` (-0.0009) | `' it'` (+0.0013) |
| `differential` | **B** | `[8]' grass'` | `sae_00041` | 1.24 | 0.00007 | -0.0039 | `' it'` (-0.0039) | `' the'` (+0.0015) |
| `shared` | **A** | `[9]' is'` | `sae_01972` | 2.93 | 0.00002 | -0.0007 | `' it'` (-0.0007) | `' of'` (+0.0016) |
| `shared` | **B** | `[9]' is'` | `sae_01972` | 2.96 | 0.00002 | +0.0007 | `' sunlight'` (-0.0004) | `' it'` (+0.0007) |
| `shared` | **A** | `[9]' is'` | `sae_00570` | 2.01 | 0.00000 | +0.0001 | `' of'` (-0.0004) | `' blue'` (+0.0001) |
| `shared` | **B** | `[9]' is'` | `sae_00570` | 2.22 | 0.00001 | +0.0011 | `' of'` (-0.0007) | `' it'` (+0.0011) |
| `shared` | **A** | `[10]' blue'` | `sae_02416` | 2.16 | 0.00016 | -0.0072 | `' it'` (-0.0072) | `' of'` (+0.0059) |
| `shared` | **B** | `[10]' green'` | `sae_02416` | 1.66 | 0.00003 | -0.0004 | `' it'` (-0.0004) | `' of'` (+0.0012) |
