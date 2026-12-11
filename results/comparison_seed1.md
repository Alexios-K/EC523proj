# Dev comparison (745 utterances, speakers p226, p230)

## 1. Main table

Noisy-in columns score enhanced noisy speech; clean-in A(D) scores the model run on clean speech (clean preservation). Score = 100(0.85 A_noisy + 0.15 A_clean), the leaderboard formula applied to dev.

| System | PESQ | STOI | SI-SDR (dB) | A(D) noisy-in | A(D) clean-in | Score |
|---|---|---|---|---|---|---|
| noisy input | 1.554 | 0.8259 | 6.27 | 0.4331 | (identity) | |
| dccrn_s1 | 2.422 | 0.8716 | 15.57 | 0.6157 | 0.9181 | 66.11 |
| comp_c03_s1 | 2.672 | 0.8835 | 15.59 | 0.6481 | 0.9306 | 69.05 |

## 2. Paired differences vs `dccrn_s1` (95% bootstrap CI over utterance IDs, 10000 resamples)

An interval that excludes 0 means the difference is unlikely to be utterance-sampling noise. It says nothing about seed-to-seed variation.

| System | ΔPESQ | ΔSTOI | ΔSI-SDR (dB) | ΔA noisy-in | ΔA clean-in | ΔScore | better A on |
|---|---|---|---|---|---|---|---|
| comp_c03_s1 | +0.251 [+0.237, +0.265] | +0.0119 [+0.0105, +0.0133] | +0.02 [-0.01, +0.04] | +0.0324 [+0.0305, +0.0342] | +0.0125 [+0.0114, +0.0137] | +2.94 [+2.78, +3.09] | 91% |

## 3a. By SNR (dB, as logged): mean PESQ / A(D) noisy-in

| snr_db | n | noisy input | dccrn_s1 | comp_c03_s1 | Δcomp_c03_s1 A |
|---|---|---|---|---|---|
| 0.0 | 185 | 1.21 / 0.314 | 1.81 / 0.498 | 2.01 / 0.526 | +0.0276 [+0.0239, +0.0311] |
| 5.0 | 187 | 1.37 / 0.387 | 2.19 / 0.578 | 2.49 / 0.616 | +0.0383 [+0.0349, +0.0417] |
| 10.0 | 186 | 1.64 / 0.472 | 2.64 / 0.658 | 2.91 / 0.693 | +0.0348 [+0.0311, +0.0386] |
| 15.0 | 187 | 1.99 / 0.558 | 3.04 / 0.727 | 3.27 / 0.756 | +0.0287 [+0.0252, +0.0319] |

## 3b. By noise type: mean PESQ / A(D) noisy-in

| noise | n | noisy input | dccrn_s1 | comp_c03_s1 | Δcomp_c03_s1 A |
|---|---|---|---|---|---|
| babble | 74 | 1.33 / 0.382 | 1.98 / 0.530 | 2.27 / 0.571 | +0.0407 [+0.0349, +0.0463] |
| cafeteria | 75 | 1.40 / 0.406 | 2.07 / 0.561 | 2.32 / 0.592 | +0.0315 [+0.0267, +0.0364] |
| car | 76 | 2.67 / 0.595 | 3.46 / 0.785 | 3.74 / 0.820 | +0.0348 [+0.0299, +0.0400] |
| kitchen | 74 | 1.61 / 0.468 | 3.03 / 0.727 | 3.32 / 0.763 | +0.0366 [+0.0308, +0.0427] |
| meeting | 74 | 1.48 / 0.425 | 2.18 / 0.579 | 2.44 / 0.610 | +0.0311 [+0.0250, +0.0373] |
| metro | 74 | 1.67 / 0.452 | 2.53 / 0.640 | 2.83 / 0.678 | +0.0383 [+0.0317, +0.0445] |
| restaurant | 76 | 1.25 / 0.378 | 1.93 / 0.531 | 2.10 / 0.554 | +0.0224 [+0.0160, +0.0287] |
| ssn | 75 | 1.28 / 0.383 | 2.23 / 0.573 | 2.50 / 0.608 | +0.0352 [+0.0299, +0.0406] |
| station | 74 | 1.35 / 0.408 | 2.27 / 0.590 | 2.49 / 0.619 | +0.0291 [+0.0240, +0.0347] |
| traffic | 73 | 1.47 / 0.431 | 2.53 / 0.640 | 2.72 / 0.664 | +0.0241 [+0.0194, +0.0292] |

## 4. Listening shortlist vs `dccrn_s1`

Listen to these in data/dev/{clean,noisy} and each system's dev_eval/enhanced_noisy, and look at spectrograms. Disagreements show where the metrics trade off; extremes show the clearest wins and failures.

### comp_c03_s1

**PESQ up, SI-SDR down** (296 utterances)

- p226_343 (restaurant, 10.0 dB): ΔPESQ +0.84, ΔSI-SDR -0.00, ΔA +0.113
- p226_131 (cafeteria, 10.0 dB): ΔPESQ +0.82, ΔSI-SDR -0.01, ΔA +0.099
- p230_104 (kitchen, 5.0 dB): ΔPESQ +0.73, ΔSI-SDR -0.01, ΔA +0.087
- p226_101 (meeting, 15.0 dB): ΔPESQ +0.63, ΔSI-SDR -0.97, ΔA +0.079
- p226_137 (car, 0.0 dB): ΔPESQ +0.67, ΔSI-SDR -0.35, ΔA +0.077

**SI-SDR up, PESQ down** (26 utterances)

- p230_072 (restaurant, 10.0 dB): ΔPESQ -0.40, ΔSI-SDR +0.19, ΔA -0.047
- p230_114 (metro, 0.0 dB): ΔPESQ -0.24, ΔSI-SDR +0.20, ΔA -0.034
- p226_185 (meeting, 15.0 dB): ΔPESQ -0.16, ΔSI-SDR +0.83, ΔA -0.006
- p230_280 (metro, 5.0 dB): ΔPESQ -0.23, ΔSI-SDR +0.20, ΔA -0.025
- p226_067 (restaurant, 15.0 dB): ΔPESQ -0.15, ΔSI-SDR +0.46, ΔA -0.013

**largest A gains**

- p226_107 (metro, 5.0 dB): ΔPESQ +0.95, ΔSI-SDR +0.85, ΔA +0.121
- p226_343 (restaurant, 10.0 dB): ΔPESQ +0.84, ΔSI-SDR -0.00, ΔA +0.113
- p230_208 (station, 10.0 dB): ΔPESQ +0.83, ΔSI-SDR +0.08, ΔA +0.112
- p230_314 (kitchen, 5.0 dB): ΔPESQ +0.75, ΔSI-SDR +0.91, ΔA +0.103
- p226_150 (metro, 0.0 dB): ΔPESQ +0.70, ΔSI-SDR +0.24, ΔA +0.103

**largest A losses**

- p230_072 (restaurant, 10.0 dB): ΔPESQ -0.40, ΔSI-SDR +0.19, ΔA -0.047
- p226_039 (traffic, 15.0 dB): ΔPESQ -0.25, ΔSI-SDR -0.09, ΔA -0.042
- p230_370 (restaurant, 0.0 dB): ΔPESQ -0.12, ΔSI-SDR -1.07, ΔA -0.041
- p230_114 (metro, 0.0 dB): ΔPESQ -0.24, ΔSI-SDR +0.20, ΔA -0.034
- p230_145 (kitchen, 10.0 dB): ΔPESQ -0.29, ΔSI-SDR -0.12, ΔA -0.032

