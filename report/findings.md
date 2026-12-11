# Findings: implementation and results (working notes for the final report)

Team: Alexios Kontothanassis, Jason Redick, Bharath Srividhya. EC523 Project B.
Compiled 2026-12-10 from the repository, `results/`, `runs/` and numbers the team supplied.
These are notes and tables, not report prose. Items marked **TODO** are facts we do not have yet.

Sources for every number:
- `results/comparison.md`: midway comparison (DCCRN seed 0, c=0.3, c=1).
- `runs/comparison_followups.md`: all seven DCCRN systems with paired 95% intervals against DCCRN seed 0, plus SNR and noise breakdowns and the listening shortlist.
- `runs/comparison_seed1.md`: c=0.3 seed 1 against DCCRN seed 1.
- `runs/<run>/{config.json,history.jsonl,dev_eval/}`: per-run settings, training curves and per-utterance reports.
- Course-baseline and leaderboard numbers, and Jason's dev numbers: supplied by the team, not stored in the repository.

---

## 1. Question and hypothesis

- **Task:** single-channel speech enhancement. The input is noisy 16 kHz mono audio, and the output is an enhanced waveform of exactly the same length.
- **Baseline network:** DCCRN-E (Hu et al., 2020) trained with negative SI-SNR, as in the paper.
- **The one change:** add a power-law compressed spectral loss (Braun & Tashev, 2021):
  - L = L_SI-SNR + λ · L_comp(c)
  - L_comp = 0.7 · MSE(|Ŝ|^c, |S|^c) + 0.3 · MSE(|Ŝ|^c e^{j∠Ŝ}, |S|^c e^{j∠S}), with c = 0.3.
- **Mechanism:** compression (c < 1) raises the relative weight of quiet time-frequency bins, which SI-SNR largely ignores and PESQ is sensitive to.
- **Prediction (midway):** PESQ and STOI improve, and SI-SDR does not get worse.
- **Mechanism ablation:** c = 1 keeps the same spectral loss without compression. If c = 1 gives most of the gain, the gain comes from "any spectral term", not from compression.

## 2. What we implemented

### Course starter kit, used as-is (Oct 21, "initial setup" commit)
- `cli/enhance.py`: the official runner. It loads `submission/model.py` and the `.safetensors` checkpoint, enhances each WAV, validates the output and writes `run.json` (hashes, peaks, RTF).
- `cli/evaluate.py`, `cli/metrics.py`, `cli/score.py`: PESQ-WB (`pesq` 0.0.4), STOI, SI-SDR, A(D) = 0.4P + 0.3S + 0.3R, and Score = 100(0.85 A_noisy + 0.15 A_clean).
- `cli/common.py`, `cli/make_demo.py`, `cli/smoke_test.py`, `cli/tests/`: WAV reading and writing, the untrained interface demo, and unit tests.

### Data verification and split: `train/prepare_data.py`
- **Checks on all 11,572 VoiceBank-DEMAND 16 kHz pairs:** int16 mono at 16 kHz, equal length, finite samples, non-silent clean audio, zero lag at the cross-correlation peak, and measured SNR consistent with the corpus log.
- **Split:** speaker-grouped, written to `data/manifest.csv`. Dev holds speakers p226 (male) and p230 (female): 745 dev files and 10,827 training files.
- **Dev mirror:** dev files are mirrored as `data/dev/{clean,noisy}` for the official enhance-then-evaluate chain.

### Model: `cli/submission/model.py` (frozen copy: `train/dccrn_causal.py`)
- **STFT:** DCCRN-E with a 400-sample (25 ms) sqrt-Hann window, 100-sample hop and 512-point FFT. The DC bin is dropped, leaving 256 bins.
- **Encoder:** 6 complex Conv2d layers with channels {32, 64, 128, 256, 256, 256}, kernel (5,2), stride (2,1), batch norm and PReLU. Padding covers past frames only, so the model is causal.
- **Middle:** a 2-layer complex LSTM (128 real + 128 imaginary units) with a projection back to 1024.
- **Decoder:** mirrored complex transposed convolutions with skip connections.
- **E-mask:** output = noisy spectrum × complex mask × tanh(|M|)/|M|. This bounds the magnitude and rotates the phase. Written without `angle()`, so gradients stay finite.
- **Size:** 3,671,053 parameters.
  - The paper's text lists channels {32, 64, 128, 128, 256, 256}, which gives 2.93M parameters. Its reported 3.7M matches the reference code's channels, which we follow.
- **Length handling:** `enhance()` pads inputs shorter than 512 samples and trims the output back to the input length.

### Training: `train/train.py`
- **Losses:** `neg_si_snr` and `compressed_spectral_loss(power=c, alpha=0.3)`, combined in `make_objective`.
  - λ was set so the two terms have similar initial gradient norms: λ = 500 for c = 0.3 and λ = 100 for c = 1.
- **Optimisation:** aligned 4 s random crops (shorter files are zero-padded), batch size 16, Adam with lr 1e-3, gradient-norm clipping at 5. Steps with a non-finite gradient are skipped.
- **Learning-rate schedule:** the rate halves after 2 epochs without improvement in the run's own dev loss.
- **Early stopping:** after 10 epochs with no improvement in dev A(D).
- **Model selection:** keep the epoch with the highest dev A(D) on noisy input.
- **Per-epoch dev evaluation:** all 745 dev files go through `model.enhance` one at a time (the exact submission path) and are scored with the course metrics in a process pool.
- **Robustness:** atomic writes, so a crash mid-training cannot corrupt saved weights. `last.pt` makes resumption exact (model, optimiser, scheduler and RNG states). `config.json` records the git commit, GPU and torch version.

### Cluster jobs: `jobs/`
- `train.sh`: one L40S, 8 cores, 12 h limit. Resubmitting resumes the run (resume and environment fix by Jason).
- `eval_dev.sh`: runs the official chain on dev for noisy input, on clean input, and for the noisy-input reference, then applies the leaderboard formula. The new optional `SOURCE` variable selects which model file to load.
- `followups.sh`: the Dec 9 seed and λ runs. Each run's evaluation job waits on its training job.

### Analysis: `train/compare.py`
- **Tables:** the main table, plus paired bootstrap 95% intervals over utterance IDs (10,000 resamples) for each system minus the reference, with the share of files where the system's A beats the reference.
- **Breakdowns:** per-SNR and per-noise-type breakdowns with paired intervals.
- **Listening shortlist:** files where PESQ improves but SI-SDR drops (or the reverse), plus the largest wins and losses.

### Submission checks
- `cli/infer.py`: enhances one file or a folder. Folder mode calls the unmodified course runner.
- `cli/edge_cases.py` (Bharath): 22 synthetic stress inputs (silence, very quiet, very long or short, full-scale). For each it checks shape, finite samples, peak ≤ 1.0, and bitwise-identical output on a second run.

### Report tooling (Bharath)
- `report/make_figures.py`: fig1 method diagram, fig2 A(D) by SNR, fig3 ΔA by noise type with intervals.
- `report/build_report.py`: Markdown to two-column PDF via headless Chrome, with MathML for inline math.

### Leaderboard model (Jason, branch `jasondev`, not merged)
- **Model change:** each complex LSTM is bidirectional, so the model is no longer causal. The convolution encoder and decoder are unchanged. 4,985,869 parameters, counted from the checkpoint on `jasondev`.
- **Training additions:**
  - `--remix-prob`: replace an example's noise with another training file's noise at an SNR drawn uniformly from [−5, 20] dB.
  - `--clean-prob`: clean input with a clean target.
  - `--gain-db`: random gain applied identically to input and target.
  - `--ema`: weight averaging.
  - `--init`: fine-tune from a checkpoint, loading matching tensors only.
  - `--select score`: pick the epoch by the dev leaderboard formula, including clean input.
- **Optional `SOFT_LIMIT`:** a fixed tanh knee above |y| = 0.9 with a ceiling of 0.999, applied inside `forward`. It is **off** in the pushed code, pending staff approval.
- **TODO:** the exact command and flags, the loss used (c = 0.3 comp?), the training GPU-hours, and the run's `config.json` / `history.jsonl` / `dev_eval` reports for `results/`.

## 3. Experimental setup

- **Data:** the course 16 kHz VoiceBank-DEMAND (28-speaker train set).
- **Dev set:** 745 files. 10 noise types (babble, cafeteria, car, kitchen, meeting, metro, restaurant, ssn, station, traffic), about 74 each. 4 SNRs (0, 5, 10, 15 dB), about 186 each.
- **What dev measures:** unseen speakers only. The noise types and SNRs also appear in training.
- **Metrics:** official evaluator on the exact `enhance.py` outputs, with equal weight per utterance. A_clean is the same model run on the clean dev inputs.
- **Model selection:** best dev A(D) epoch. All systems share this rule, so dev numbers are optimistic for every system equally.

| Run | Loss | c | λ | Seed | Epochs (best) | GPU-h | Source |
|---|---|---|---|---|---|---|---|
| dccrn_seed0 | SI-SNR | – | – | 0 | **TODO** (trained on a teammate's account) | ~2.5–2.8 | `results/` |
| dccrn_seed1 | SI-SNR | – | – | 1 | 49 (39) | 2.86 | `runs/` |
| dccrn_comp_c03_seed0 | SI-SNR + comp | 0.3 | 500 | 0 | 42 (32) | 2.47 | `results/` (midway submission) |
| dccrn_comp_c03_seed1 | SI-SNR + comp | 0.3 | 500 | 1 | 47 (37) | 2.76 | `runs/` |
| dccrn_comp_c03_l250_seed0 | SI-SNR + comp | 0.3 | 250 | 0 | 41 (31) | 2.39 | `runs/` |
| dccrn_comp_c03_l1000_seed0 | SI-SNR + comp | 0.3 | 1000 | 0 | 39 (29) | 2.29 | `runs/` |
| dccrn_comp_c1_seed0 | SI-SNR + comp | 1.0 | 100 | 0 | 47 (37) | 2.75 | `results/` |
| BiLSTM + aug (fine-tuned) | **TODO** | | | | | **TODO** | Jason |
| BiLSTM + aug (from scratch) | **TODO** | | | | | **TODO** | Jason |

- **Training code:** all DCCRN runs use the same model file, unchanged since commit 7cf0e43.
- **Seed baseline caveat:** the seed-1 DCCRN run assumes seed 0 used the default flags with `--loss sisnr`. **TODO:** confirm with whoever trained seed 0.

## 4. Results

### 4.1 Main table (dev, 745 files)

| System | PESQ | STOI | SI-SDR (dB) | A noisy | A clean | Score |
|---|---|---|---|---|---|---|
| Noisy input | 1.554 | 0.8259 | 6.27 | 0.4331 | (identity) | |
| Course BLSTM baseline | **TODO** (no dev run yet) | | | | | |
| DCCRN (SI-SNR), seed 0 | 2.414 | 0.8720 | 15.59 | 0.6151 | 0.9201 | 66.09 |
| DCCRN (SI-SNR), seed 1 | 2.422 | 0.8716 | 15.57 | 0.6157 | 0.9181 | 66.11 |
| + comp c=0.3, λ=500, seed 0 | 2.681 | 0.8836 | 15.57 | 0.6489 | 0.9309 | 69.12 |
| + comp c=0.3, λ=500, seed 1 | 2.672 | 0.8835 | 15.59 | 0.6481 | 0.9306 | 69.05 |
| + comp c=0.3, λ=250 | 2.658 | 0.8830 | 15.64 | 0.6467 | 0.9246 | 68.84 |
| + comp c=0.3, λ=1000 | 2.698 | 0.8847 | 15.49 | 0.6506 | 0.9297 | 69.25 |
| + comp c=1 (no compression), λ=100 | 2.423 | 0.8748 | 15.56 | 0.6168 | 0.9270 | 66.33 |
| BiLSTM + aug, fine-tuned | 2.896 | 0.896 | 16.18 | 0.682 | 0.983 | 72.71 |
| BiLSTM + aug, from scratch | 2.892 | 0.897 | 16.13 | 0.681 | 0.999 | 72.90 |

The handout requires the course baseline as its own row in every main table. Only its leaderboard aggregate exists (§4.8).

### 4.2 Paired differences vs DCCRN seed 0 (95% bootstrap CI over utterance IDs)

| System | ΔPESQ | ΔSTOI | ΔSI-SDR (dB) | ΔA noisy | ΔA clean | ΔScore | Better A on |
|---|---|---|---|---|---|---|---|
| DCCRN seed 1 | +0.007 [−0.002, +0.017] | −0.0005 [−0.0012, +0.0003] | −0.02 [−0.04, +0.01] | +0.0006 [−0.0007, +0.0018] | −0.0019 [−0.0030, −0.0009] | +0.02 [−0.09, +0.12] | 51% |
| c=0.3 seed 0 | +0.266 [+0.252, +0.281] | +0.0116 [+0.0103, +0.0129] | −0.02 [−0.05, +0.01] | +0.0338 [+0.0320, +0.0356] | +0.0108 [+0.0095, +0.0122] | +3.03 [+2.88, +3.19] | 92% |
| c=0.3 seed 1 | +0.258 [+0.243, +0.274] | +0.0115 [+0.0100, +0.0129] | +0.00 [−0.03, +0.03] | +0.0329 [+0.0310, +0.0349] | +0.0106 [+0.0091, +0.0120] | +2.96 [+2.79, +3.13] | 90% |
| c=0.3 λ=250 | +0.244 [+0.230, +0.258] | +0.0109 [+0.0098, +0.0121] | +0.06 [+0.04, +0.08] | +0.0316 [+0.0299, +0.0333] | +0.0045 [+0.0034, +0.0056] | +2.75 [+2.61, +2.90] | 92% |
| c=0.3 λ=1000 | +0.284 [+0.268, +0.299] | +0.0126 [+0.0114, +0.0140] | −0.09 [−0.12, −0.07] | +0.0355 [+0.0336, +0.0374] | +0.0096 [+0.0084, +0.0109] | +3.16 [+3.00, +3.32] | 92% |
| c=1 | +0.009 [+0.000, +0.018] | +0.0028 [+0.0020, +0.0036] | −0.02 [−0.04, +0.00] | +0.0017 [+0.0006, +0.0028] | +0.0069 [+0.0059, +0.0079] | +0.25 [+0.15, +0.34] | 55% |

**Within seed 1** (c=0.3 seed 1 minus DCCRN seed 1, from `runs/comparison_seed1.md`):
- ΔPESQ +0.251 [+0.237, +0.265]
- ΔSTOI +0.0119 [+0.0105, +0.0133]
- ΔSI-SDR +0.02 [−0.01, +0.04] dB
- ΔA noisy +0.0324 [+0.0305, +0.0342]
- ΔA clean +0.0125 [+0.0114, +0.0137]
- **ΔScore +2.94 [+2.78, +3.09]**, better on 91% of files.

There are no paired intervals for the BiLSTM models yet, because their per-utterance reports aren't in the repo. **TODO:** add them, then run `compare.py` with comp_c03 as the reference.

### 4.3 Seed variation (2 seeds per system)
- **Seed changes are small.** Scores for DCCRN: 66.09 and 66.11, a spread of 0.02. Scores for c=0.3: 69.12 and 69.05, a spread of 0.07.
- **The gain replicates.** It is +3.03 at seed 0 and +2.94 at seed 1, about 40 times the seed spread observed. With only n = 2 seeds, a seed standard deviation can't be estimated properly. Report the two values.
- **Per-file seed noise is large.** DCCRN seed 1 vs seed 0 shows per-file swings of up to ΔA ≈ ±0.06 (for example p226_097 +0.065 and p226_096 −0.060). PESQ goes up on one seed and SI-SDR on the other for about 160 files each. So per-file differences of this size, from any single comparison, are not evidence on their own.
- **Interval caveat:** the bootstrap intervals capture variation across utterances, not across training runs. The handout asks for this distinction to be stated.

### 4.4 λ sensitivity (c = 0.3, seed 0)

| λ | Score | ΔScore vs DCCRN | ΔPESQ | ΔSI-SDR (dB) | ΔA clean |
|---|---|---|---|---|---|
| 250 | 68.84 | +2.75 [+2.61, +2.90] | +0.244 | +0.06 [+0.04, +0.08] | +0.0045 |
| 500 | 69.12 | +3.03 [+2.88, +3.19] | +0.266 | −0.02 [−0.05, +0.01] | +0.0108 |
| 1000 | 69.25 | +3.16 [+3.00, +3.32] | +0.284 | −0.09 [−0.12, −0.07] | +0.0096 |

- **The gain does not depend on one particular λ.** Every λ in a 4× range gives +2.75 to +3.16.
- **Larger λ shifts the balance.** PESQ rises steadily and SI-SDR falls steadily. At λ = 250, SI-SDR significantly *improves*. At λ = 1000 it falls by a small amount whose interval excludes zero. The share of files with "PESQ up, SI-SDR down" vs DCCRN rises from 245 to 357 to 421.
- **So the hypothesis holds with a qualifier:** "without hurting SI-SDR" holds for λ ≤ 500. At λ = 1000 there is a small, measurable SI-SDR cost.
- **Do not call λ = 1000 best.** Its lead over λ = 500 is +0.13 from one seed, comparable to seed noise. λ was also explored on dev. The submitted midway checkpoint is λ = 500, seed 0.

### 4.5 Mechanism ablation (compression)
- c = 1 gives only +0.25 [+0.15, +0.34] and is better on 55% of files. c = 0.3 gives +3.03 and is better on 92%.
- About 92% of the gain therefore requires compression; adding a spectral term alone does not produce it.
- **Caveat:** c = 1 used λ = 100, not 500, so that the initial gradient norms match. λ and c are not changed independently. The λ sweep suggests λ alone moves the score by only about ±0.2, so the conclusion stands, but state this mismatch.
- **One significant regression:** c = 1 is significantly worse than DCCRN on car noise (ΔA −0.0077 [−0.0113, −0.0044]). No c = 0.3 variant regresses on any condition.

### 4.6 By SNR (ΔA noisy vs DCCRN seed 0)

| SNR | n | Noisy A | DCCRN A | c=0.3 s0 | c=0.3 s1 | λ=250 | λ=1000 | c=1 |
|---|---|---|---|---|---|---|---|---|
| 0 dB | 185 | 0.314 | 0.502 | +0.0243 [+0.0210, +0.0278] | +0.0240 | +0.0247 | +0.0250 | +0.0005 [−0.0017, +0.0027] |
| 5 dB | 187 | 0.387 | 0.578 | +0.0384 [+0.0349, +0.0419] | +0.0383 | +0.0363 | +0.0411 | +0.0032 |
| 10 dB | 186 | 0.472 | 0.657 | +0.0379 [+0.0344, +0.0416] | +0.0365 | +0.0347 | +0.0408 | +0.0017 |
| 15 dB | 187 | 0.558 | 0.723 | +0.0344 [+0.0308, +0.0381] | +0.0328 | +0.0306 | +0.0350 | +0.0013 |

- **The gain is smallest at 0 dB in every c = 0.3 variant:** about +0.024, against +0.031 to +0.041 at other SNRs.
- **The 0 dB gain doesn't change with λ** (+0.0243 to +0.0250). Larger λ helps only at 5–15 dB.
- **PESQ at 0 dB:** 1.21 (noisy), 1.84 (DCCRN), 2.01 (c = 0.3).

### 4.7 By noise type (ΔA noisy, c=0.3 seed 0 vs DCCRN seed 0)

| Noise | Noisy PESQ | DCCRN PESQ | c=0.3 PESQ | ΔA [95% CI] |
|---|---|---|---|---|
| kitchen | 1.61 | 2.99 | 3.34 | +0.0428 [+0.0376, +0.0478] |
| car | 2.67 | 3.41 | 3.74 | +0.0396 [+0.0351, +0.0443] |
| ssn | 1.28 | 2.23 | 2.52 | +0.0370 [+0.0316, +0.0424] |
| station | 1.35 | 2.25 | 2.52 | +0.0349 [+0.0297, +0.0400] |
| metro | 1.67 | 2.51 | 2.79 | +0.0342 [+0.0288, +0.0394] |
| babble | 1.33 | 2.01 | 2.26 | +0.0338 [+0.0272, +0.0402] |
| cafeteria | 1.40 | 2.06 | 2.33 | +0.0330 [+0.0272, +0.0387] |
| meeting | 1.48 | 2.19 | 2.44 | +0.0301 [+0.0239, +0.0359] |
| restaurant | 1.25 | 1.95 | 2.15 | +0.0263 [+0.0209, +0.0319] |
| traffic | 1.47 | 2.53 | 2.74 | +0.0260 [+0.0207, +0.0309] |

- **Every noise type improves significantly, for every c = 0.3 variant.**
- **Smallest gains:** restaurant and traffic, the non-stationary noises with transient events. Restaurant is also the hardest condition in absolute terms (DCCRN PESQ 1.95).
- **Largest gains:** kitchen, car and ssn (stationary or narrowband noise).
- **Seed robustness:** the per-noise ranking is broadly stable across seeds. One exception: restaurant at seed 1 gives only +0.0195 [+0.0134, +0.0254].

### 4.8 Leaderboard (midpoint server submission, public feedback partition)

| System | A noisy (85%) | A clean (15%) | Score |
|---|---|---|---|
| Course BLSTM baseline | 0.700 | 1.000 | 74.46 |
| DCCRN + comp c=0.3 (midway checkpoint) | 0.709 | 0.955 | 74.57 |

- **We tie the course baseline on the leaderboard (+0.11).** The noisy-input gain (+0.009 × 0.85 ≈ +0.8) is almost cancelled by worse clean-input preservation (−0.045 × 0.15 ≈ −0.7).
- **Why the baseline scores 1.000 on clean input:** its [0,1] real magnitude mask can learn to pass clean speech through unchanged. DCCRN's complex mask colours or suppresses some of it.
- **Leaderboard and dev numbers are not comparable.** The evaluation partition uses different SNRs and noise excerpts. For example, the c = 0.3 model's A_clean is 0.931 on dev and 0.955 on the leaderboard.
- **The research claim is relative to DCCRN.** Against the common baseline, the midway model is at best level. State this plainly.
- **TODO:** the leaderboard score of the final nominated checkpoint (BiLSTM + aug, from scratch).

### 4.9 Leaderboard model: BiLSTM + augmentation (Jason)
- **Gain over c=0.3 seed 0:** +3.78 Score on dev (72.90 vs 69.12). Every metric improves: PESQ +0.21, STOI +0.013, SI-SDR +0.56 dB, A noisy +0.032, A clean +0.068.
- **The clean-input jump (A clean 0.931 to 0.999) fixes the weakness that cost us on the leaderboard.** It is very likely due to the clean-input training examples (`--clean-prob`), but that is not tested.
- **From scratch vs fine-tuned:** the from-scratch model is the nominated checkpoint. It scores 72.90 vs 72.71, has better A clean (0.999 vs 0.983), and was trained in one run without depending on the midway checkpoint.
- **Confounded:** it changes the architecture (bidirectional, so non-causal) and the training data (remixing, clean-input examples, gain), plus EMA and score-based selection, all at once. **Neither part can be credited for the gain.**
  - The missing control is causal DCCRN + comp + aug (no BiLSTM). Put it under future work.
- **Not a compute-matched comparison:** 4.99M vs 3.67M parameters, and it is not causal, so it is not a streaming model.
- **TODO:** paired intervals vs c = 0.3, the SNR and noise breakdowns, and the edge-case test on this checkpoint (whether gain augmentation fixed the peak > 1.0 failures, and whether `SOFT_LIMIT` stays off).

### 4.10 Metric disagreement and listening shortlist
Counts vs DCCRN seed 0. "DCCRN seed 1" is the noise floor, since two runs of the same system already disagree on this many files.

| System | PESQ ↑ & SI-SDR ↓ | SI-SDR ↑ & PESQ ↓ |
|---|---|---|
| DCCRN seed 1 (seed noise) | 172 | 155 |
| c=0.3 seed 0 | 357 | 21 |
| c=0.3 seed 1 | 296 | 38 |
| c=0.3 λ=250 | 245 | 38 |
| c=0.3 λ=1000 | 421 | 18 |
| c=1 | 202 | 122 |

- **The compressed loss leans towards PESQ, and λ controls how strongly.** It almost never trades PESQ away for SI-SDR (18–38 files vs 155 from seed noise).
- **Consistent win across all four c = 0.3 runs:** **p226_211** (babble, 15 dB), with ΔPESQ +1.02 to +1.23 and ΔA +0.12 to +0.15.
- **Extreme disagreement example:** **p226_132** (cafeteria, 5 dB) gets PESQ +0.37 but SI-SDR −5.9 dB at seed 0 (−5.6 at λ = 1000, −1.4 at seed 1). Good for listening and a spectrogram: does it sound better while being less waveform-faithful?
- **Recurring loss:** **p226_001** (babble, 15 dB) is a top loss for c=0.3 seed 1, λ = 250 and λ = 1000. But DCCRN seed 1 also loses on it (−0.060), so it is probably not caused by the compressed loss.
- **Other recurring losses:** p226_326 (ssn, 15 dB) for 3 of 4 c = 0.3 runs, and p226_039 (traffic, 15 dB). All c = 0.3 losses are small (|ΔA| ≤ 0.056) and within the per-file seed-noise range.
- **Figures and audio:** Jason has produced figures and listening examples. **TODO:** list which files they use, and say how they were chosen. The handout asks for examples that aren't hand-picked, so a rule such as "best, median and worst ΔA" is needed.

## 5. Resources and efficiency

| Item | DCCRN / c=0.3 (causal) | BiLSTM + aug |
|---|---|---|
| Trainable parameters | 3,671,053 (limit 15M) | 4,985,869 |
| Checkpoint size | 14.7 MB | ~20.0 MB |
| Peak training memory, L40S | 6.6 GiB (limit 32 GiB) | **TODO** |
| GPU-hours per run | 2.3–2.9 (6 logged DCCRN runs, total 15.5 h) | **TODO** |
| RTF on L40S | ≈ 0.006 | **TODO** (cuDNN is turned off in `enhance` on `jasondev`, which may be slower) |
| MACs / FLOPs, latency, inference memory, warm-up protocol | **TODO** (required by the handout) | **TODO** |

Total compute: 15.5 logged GPU-hours, plus DCCRN seed 0 (~2.5–2.8 h), plus Jason's runs (**TODO**).

## 6. Validity checks done
- **Data:** all 11,572 pairs pass the format, length, alignment (zero lag) and SNR checks.
- **Scoring:** training-loop dev scores exactly match the official `enhance.py` + `evaluate.py` chain.
- **Output range on dev:** no output peak above 1.0 and no PESQ failures for the c = 0.3 checkpoint.
- **Edge cases (midway, c = 0.3 checkpoint):** 22 synthetic inputs all keep the input length, stay finite and repeat exactly.
  - **Exception:** 3 full-scale inputs (heavily clipped speech-like audio, a 1 kHz sine, a 200 Hz square wave) give peaks above 1.0, which the runner would reject.
  - **TODO:** rerun on the nominated checkpoint.

## 7. Supported claims (candidate wording; keep claims narrow)
1. On unseen dev speakers, adding a compressed spectral loss (c = 0.3) to SI-SNR training of a causal DCCRN-E improves:
   - the dev leaderboard score by about +3.0 points, replicated across 2 seeds;
   - PESQ by about +0.26 and STOI by about +0.012;
   - with no significant change in SI-SDR at λ ≤ 500.
2. The gain needs compression: the same loss without compression (c = 1) gives about +0.25.
3. The gain holds for λ from 250 to 1000. λ trades PESQ against SI-SDR.
4. The gain is smallest at 0 dB SNR and for transient noises (restaurant, traffic), and does not change with λ at 0 dB.
5. On the leaderboard, the midway compressed-loss model only ties the course BLSTM-mask baseline (+0.11), because of weaker clean-input preservation.
6. The leaderboard model (BiLSTM + augmentation) improves dev Score by a further +3.8 and almost perfectly preserves clean input (A clean 0.999). Its changes are confounded, so this is an engineering result, not a controlled one.

**Not supported:**
- any perceptual or listener claim beyond the PESQ/STOI proxies;
- any claim about unseen noise types or SNRs, since the dev noises are all in training;
- ranking λ = 1000 above λ = 500;
- crediting the BiLSTM or the augmentation separately.

## 8. Limitations and threats
- **Dev-only:** model selection and evaluation both use the same dev split, so results are optimistic for every system. It contains only 2 unseen speakers, and its noise types and SNRs all appear in training.
- **Few seeds:** 2 per DCCRN system and 1 for the λ, c = 1 and BiLSTM runs.
- **λ and c not varied independently** in the ablation (λ = 100 for c = 1).
- **Leaderboard model confounded** (architecture + data + EMA + selection rule), with a different parameter count and no causality.
- **Course baseline missing** from the dev tables. It is compared only through the leaderboard aggregate.
- **Edge cases:** some full-scale inputs exceed 1.0 for the midway checkpoint. The soft limiter is not approved.
- **Metrics are intrusive proxies.** There was no listening study.

## 9. Still missing vs the handout's final checklist
- [ ] Course baseline row on dev, with per-utterance reports for paired intervals.
- [ ] Jason's run files in `results/`; paired intervals and breakdowns for BiLSTM + aug.
- [ ] Edge-case test and clean-input result on the nominated checkpoint; final leaderboard score.
- [ ] MACs/FLOPs, latency, inference memory and the timing protocol; GPU-hours for every run.
- [ ] Peak amplitude, clipped-sample count and DC offset on dev outputs.
- [ ] Waveforms, spectrograms and listening examples chosen by a stated rule (Jason's figures).
- [ ] Training instructions, pinned environment and hashes; a fresh offline run of the exact `enhance.py` command.
- [ ] Copy the Dec 9 runs into `results/`; commit `train/dccrn_causal.py`, `jobs/followups.sh` and the `jobs/eval_dev.sh` change; merge everything into `main`.
- [ ] Contribution log (owner and reviewer per experiment) and the AI/code-use disclosure.

## 10. Contributions (fill in and confirm)
- **Alexios:**
  - DCCRN model, training script and compressed loss.
  - Data verification and split (`prepare_data.py`), `compare.py`, `infer.py`.
  - Midway training runs and submitted checkpoint.
  - Dec 9 seed and λ runs.
- **Jason:**
  - SCC job scripts and checkpoint-resume fix.
  - Dev evaluation through the official chain.
  - BiLSTM + augmentation leaderboard model (training options in `train.py` on `jasondev`).
  - Final figures and listening examples.
  - **TODO:** anything else.
- **Bharath:**
  - Model and training debugging.
  - `make_figures.py`, `build_report.py`, `edge_cases.py` and the edge-case checks.
  - Midway report.
  - **TODO:** final work.
- **AI use:** Claude helped write support scripts (`make_figures.py`, `edge_cases.py`, the Dec 9 job launcher `jobs/followups.sh` and `train/dccrn_causal.py`) and compiled these notes. **TODO:** check against the actual use and the course policy. The report text itself must be written by the team.

## Reproduction
```sh
# train one run (resumes if runs/<RUN>/last.pt exists)
qsub -N <name> -v RUN=<run>,SEED=<seed> jobs/train.sh --source $PWD/train/dccrn_causal.py --loss sisnr+comp --comp-power 0.3 --comp-weight 500
# dev evaluation through the official chain
qsub -v RUN=<run>,SOURCE=$PWD/train/dccrn_causal.py jobs/eval_dev.sh
# the Dec 9 follow-ups
bash jobs/followups.sh
# all tables in this document
python train/compare.py dccrn=results/dccrn_seed0/dev_eval dccrn_s1=runs/dccrn_seed1/dev_eval \
  comp_c03=results/dccrn_comp_c03_seed0/dev_eval comp_c03_s1=runs/dccrn_comp_c03_seed1/dev_eval \
  comp_c03_l250=runs/dccrn_comp_c03_l250_seed0/dev_eval comp_c03_l1000=runs/dccrn_comp_c03_l1000_seed0/dev_eval \
  comp_c1=results/dccrn_comp_c1_seed0/dev_eval \
  --noisy-input results/noisy_input_dev_report.json --out runs/comparison_followups.md
```
