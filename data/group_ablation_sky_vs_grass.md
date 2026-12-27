# Layer-12 Group Ablation: Sky vs. Grass (`answer_completion`)

- **Model:** `Qwen/Qwen2.5-0.5B` | **Layer:** `12` | **Prefix:** `newline=[198] (['\n'])`
- **Prompt A:** `Why is the sky blue? The sky is blue because` (sink masked: `[0]`)
- **Prompt B:** `Why is the grass green? The grass is green because` (sink masked: `[0]`)
- **Clamped Positions:** `[4, 5, 8, 10]`

## 1. KL Divergence Summary & Super-Additivity Check

| Condition | Cluster -> Prompt | Max Single KL | Sum Single KLs | Group KL | Group / Sum Ratio | Super-Additive? | Δp(top1) | Biggest Drop (Top-15) | Biggest Rise (Top-15) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| **Matched A** | `sky_cluster` -> **A** | 0.000429 | 0.001413 | **0.001408** | 1.00x | `False` | `-0.0105` (`' it'`) | `' it'` (-0.0105) | `' water'` (+0.0031) |
| **Cross A (ctrl)** | `grass_cluster` -> **A** | 0.000003 | 0.000005 | **0.000010** | 2.00x | `True` | `-0.0016` (`' it'`) | `' it'` (-0.0016) | `' of'` (+0.0008) |
| **Matched B** | `grass_cluster` -> **B** | 0.000120 | 0.000375 | **0.000238** | 0.63x | `False` | `-0.0020` (`' it'`) | `' it'` (-0.0020) | `' plants'` (+0.0006) |
| **Cross B (ctrl)** | `sky_cluster` -> **B** | 0.000088 | 0.000094 | **0.000097** | 1.03x | `True` | `+0.0035` (`' it'`) | `' of'` (-0.0023) | `' it'` (+0.0035) |

- **Domain Specificity (Matched / Cross KL):** Prompt A (`sky_on_A / grass_on_A`) = **140.80x** | Prompt B (`grass_on_B / sky_on_B`) = **2.45x**

## 2. Domain & Function Token Shifts — Prompt A (`...sky is blue because`): Sky Cluster vs. Grass Cross-Control

| Token | Base Prob | Matched ΔProb | Matched ΔLogit | Cross-Ctrl ΔProb | Cross-Ctrl ΔLogit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `' of'` | 0.3241 | `-0.00327` | `-0.070` | `+0.00080` | `-0.001` |
| `' it'` | 0.4827 | `-0.01047` | `-0.082` | `-0.00164` | `-0.007` |
| `' sunlight'` | 0.0312 | `+0.00308` | `+0.034` | `+0.00012` | `+0.001` |
| `' light'` | 0.0107 | `+0.00214` | `+0.123` | `+0.00009` | `+0.005` |
| `' blue'` | 0.0195 | `+0.00148` | `+0.014` | `-0.00005` | `-0.006` |
| `' water'` | 0.0089 | `+0.00313` | `+0.243` | `+0.00018` | `+0.016` |
| `' air'` | 0.0051 | `-0.00005` | `-0.069` | `+0.00003` | `+0.002` |
| `' nitrogen'` | 0.0023 | `+0.00013` | `-0.003` | `-0.00003` | `-0.014` |

## 2. Domain & Function Token Shifts — Prompt B (`...grass is green because`): Grass Cluster vs. Sky Cross-Control

| Token | Base Prob | Matched ΔProb | Matched ΔLogit | Cross-Ctrl ΔProb | Cross-Ctrl ΔLogit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `' it'` | 0.6982 | `-0.00197` | `-0.036` | `+0.00351` | `-0.019` |
| `' of'` | 0.1209 | `-0.00160` | `-0.047` | `-0.00231` | `-0.044` |
| `' plants'` | 0.0103 | `+0.00056` | `+0.019` | `-0.00011` | `-0.036` |
| `' chlor'` | 0.0065 | `+0.00024` | `+0.003` | `-0.00033` | `-0.076` |
| `' green'` | 0.0100 | `-0.00038` | `-0.072` | `-0.00019` | `-0.044` |
| `' sunlight'` | 0.0155 | `+0.00046` | `-0.004` | `-0.00064` | `-0.067` |
| `' carbon'` | 0.0018 | `+0.00011` | `+0.023` | `-0.00005` | `-0.050` |
| `' light'` | 0.0031 | `-0.00000` | `-0.035` | `-0.00013` | `-0.068` |

## 3. Single-Axis Baselines Within Each Matched Cluster

| Cluster | Axis ID | Sum Act (Pos 4,5,8,10) | Single KL | Δp(top1) | Identity |
| --- | --- | ---: | ---: | ---: | --- |
| `sky_cluster` | `sae_00814` | 4.71 | 0.000429 | `+0.0015` | disjoint_triggers |
| `sky_cluster` | `sae_02464` | 3.18 | 0.000254 | `-0.0078` | disjoint_triggers |
| `sky_cluster` | `sae_02154` | 2.86 | 0.000245 | `+0.0074` | disjoint_triggers |
| `sky_cluster` | `sae_01180` | 2.54 | 0.000186 | `-0.0074` | disjoint_triggers |
| `sky_cluster` | `sae_02130` | 2.99 | 0.000135 | `+0.0013` | disjoint_triggers |
| `sky_cluster` | `sae_02335` | 1.95 | 0.000075 | `-0.0002` | Proper-noun place/entity name tokens (Franklin, Beverly |
| `sky_cluster` | `sae_03101` | 2.19 | 0.000068 | `-0.0028` | disjoint_triggers |
| `sky_cluster` | `sae_00748` | 1.73 | 0.000021 | `-0.0021` | disjoint_triggers |
| `grass_cluster` | `sae_00041` | 2.49 | 0.000120 | `-0.0050` | disjoint_triggers |
| `grass_cluster` | `sae_01451` | 2.26 | 0.000075 | `+0.0017` | disjoint_triggers |
| `grass_cluster` | `sae_03171` | 3.82 | 0.000050 | `+0.0024` | disjoint_triggers |
| `grass_cluster` | `sae_00089` | 2.65 | 0.000042 | `-0.0017` | Mid-word BPE fragment activation — fires on subword tok |
| `grass_cluster` | `sae_00391` | 2.59 | 0.000035 | `+0.0022` | disjoint_triggers |
| `grass_cluster` | `sae_02288` | 2.85 | 0.000031 | `-0.0023` | disjoint_triggers |
| `grass_cluster` | `sae_01833` | 1.82 | 0.000011 | `-0.0005` | disjoint_triggers |
| `grass_cluster` | `sae_00361` | 1.47 | 0.000011 | `+0.0015` | disjoint_triggers |
