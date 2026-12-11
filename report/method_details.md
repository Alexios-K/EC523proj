# Method details: data split, DCCRN baseline, compressed spectral loss, and loss ablations

Working notes for the final report (EC523 Project B), compiled 2026-12-10. Companion to `report/findings.md`.
Every statement below comes from the code (`train/prepare_data.py`, `train/dccrn_causal.py`, `train/train.py`), from `data/manifest.csv`, or from run logs (`config.json`, `history.jsonl`, `dev_eval/`, `runs/comparison_followups.md`).

---

## 1. Data and split

### 1.1 Source
- **Corpus:** VoiceBank-DEMAND (Valentini-Botinhao et al.), the 28-speaker training set, as the course's 16 kHz package. Path: `/projectnb/ec523kb/projects/DeNoise/16khz/{clean,noisy}_trainset_28spk_wav`.
- **Noise and SNR labels:** taken from the corpus log `log_trainset_28spk.txt`. Each line gives the file ID, the noise type and the mixing SNR.
- **Noise types (10):** 8 DEMAND recordings (cafeteria, car, kitchen, meeting, metro, restaurant, station, traffic) plus 2 artificial noises (babble and speech-shaped noise, "ssn").
- **SNRs:** 0, 5, 10 and 15 dB.
- **What we did not use:** the standard public test set (824 files, 2 other speakers). Nothing in our training or model selection touches it.

### 1.2 Checks on every pair (`check_pair` in `train/prepare_data.py`)
- **Pairing:** the clean and noisy folders must contain identical file IDs, and every ID must appear in the noise log. Otherwise the script stops.
- **Format:** both files must be 16 kHz, int16, mono, and the same length.
- **Silence:** clean energy must be ≥ 1e-6 after scaling to [-1, 1).
- **Alignment:** the lag of the clean/noisy cross-correlation peak, searched within ±10 ms (±160 samples) via FFT, must be exactly 0.
- **Recorded per file:** sample count, measured SNR = 10 log10(‖y‖² / ‖x − y‖²), lag, clean and noisy peaks, and SHA-256 of both files.
- **Failures:** any failure moves the pair to `data/rejected.csv` instead of the manifest.

**Outcome:**
- All **11,572** pairs pass, none are rejected, and every pair has zero lag.
- The measured SNR is on average about 1.3 dB *below* the logged SNR: mean −1.38 dB on train and −1.23 dB on dev, with a train range of −5.25 to +7.75 dB.
- **Likely cause:** the corpus sets SNR from the active speech level, while we compute it from whole-file energy, pauses included. Labels and measurements are strongly correlated. We kept the logged label for all breakdowns.

### 1.3 Split rule
- **Speaker-grouped:** a file goes to dev if its speaker is p226 or p230, and to train otherwise (`DEV_SPEAKERS` in `prepare_data.py`).
- **Why these two:** one male (p226) and one female (p230), mirroring the standard test set's one-male, one-female unseen speakers.
- **No utterance-level mixing:** a dev speaker never appears in training, so dev measures generalisation to **new voices**.
- **Same noises and SNRs:** the noise types and SNRs on dev also occur in training. Dev therefore does **not** measure robustness to unseen noise or unseen SNRs.

| | Train | Dev |
|---|---|---|
| Files | 10,827 | 745 |
| Speakers | 26 (p227–p287; 313–499 files each) | 2 (p226: 353, p230: 392) |
| Audio | 8.73 h | 0.67 h |
| Duration min / median / max | 1.09 / 2.67 / 15.11 s | 1.41 / 2.90 / 13.44 s |
| Per noise type | 1,078–1,093 | 73–76 |
| Per SNR (0/5/10/15 dB) | 2,708 / 2,700 / 2,713 / 2,706 | 185 / 187 / 186 / 187 |

### 1.4 How the split is used
- **Training:** each step uses one random, aligned 4 s crop per file. The same offset is used for clean and noisy. Files shorter than 4 s are zero-padded at the end. Batches are 16 crops, and the file order is reshuffled every epoch with a seeded NumPy generator.
- **Dev:** each epoch, every full dev file goes through `model.enhance` one at a time, which is the submission path. Scoring uses the course metrics. There is no cropping, and every file counts equally.
- **Official chain:** `data/dev/{clean,noisy}` are symlink mirrors of the dev files. The official `enhance.py` and `evaluate.py` run on them unchanged, through `jobs/eval_dev.sh`.
- **Clean-input scoring:** `eval_dev.sh` also feeds the clean dev files to the model and scores the outputs against themselves. This gives "A clean", which enters the leaderboard formula: Score = 100(0.85 A_noisy + 0.15 A_clean).

---

## 2. Baseline model: DCCRN-E (`train/dccrn_causal.py` = `cli/submission/model.py` on `main`)

DCCRN (Hu et al., Interspeech 2020) with the "E" mask, in the reference code's configuration. **3,671,053** trainable parameters.

### 2.1 Signal path and tensor shapes (B = batch, T = samples, M = frames)

| Step | Operation | Shape |
|---|---|---|
| Input | noisy waveform, 16 kHz | [B, T] |
| STFT | 400-sample (25 ms) sqrt-Hann window, 100-sample (6.25 ms) hop, 512-point FFT, `center=True` | complex [B, 257, M], M = ⌊T/100⌋ + 1 |
| Stack and drop DC | real and imaginary parts as 2 channels; bin 0 removed | [B, 2, 256, M] |
| Encoder ×6 | complex Conv2d, kernel (5 freq × 2 time), stride (2, 1), + BatchNorm + PReLU. Channels 32 → 64 → 128 → 256 → 256 → 256 (half real, half imaginary) | frequency 256 → 128 → 64 → 32 → 16 → 8 → **4**; output [B, 256, 4, M] |
| Flatten for the RNN | real half and imaginary half, each 128 ch × 4 freq | 2 × [M, B, 512] |
| Complex LSTM, layer 1 | 512 → 128 hidden per part | 2 × [M, B, 128] |
| Complex LSTM, layer 2 | 128 → 128 hidden, then a Linear projection to 512 per part | 2 × [M, B, 512] |
| Reshape | back to channels × frequency | [B, 256, 4, M] |
| Decoder ×6 | complex ConvTranspose2d, kernel (5, 2), stride (2, 1). Input = decoder output concatenated with the matching encoder skip, keeping the real/imaginary layout. BatchNorm + PReLU on all but the last layer. The last (future) frame is dropped after each layer | frequency 4 → … → 256; final [B, 2, 256, M] |
| Restore DC | zero-pad bin 0 back | mask M ∈ ℂ^[B, 257, M] |
| E-mask | Ŝ = X · M · tanh(\|M\|)/\|M\|, i.e. magnitude tanh(\|M\|)·\|X\| and phase ∠X + ∠M | complex [B, 257, M] |
| iSTFT | same window and hop, trimmed to the input length | [B, T] |

### 2.2 Components
- **Complex convolution:** two real convolutions, W_r and W_i, implement (W_r + jW_i)(x_r + jx_i). The real output is W_r x_r − W_i x_i, and the imaginary output is W_r x_i + W_i x_r. Weights are initialised N(0, 0.05²), biases to zero.
- **Causal in time:** encoder convolutions pad one past frame only. Decoder transposed convolutions produce M + 1 frames, and the extra future frame is cut. The LSTMs run forward only. So each output frame depends only on the current and past STFT frames.
- **Complex LSTM** (the reference code's "NavieComplexLSTM"): two real LSTMs, L_r and L_i. The real output is L_r(r) − L_i(i), and the imaginary output is L_r(i) + L_i(r). This approximates complex multiplication; it is not a true complex-valued LSTM, since the LSTM is nonlinear.
- **E-mask:** the mask's magnitude is bounded by tanh, so it is at most 1 and can only attenuate. Its phase is unbounded, so the model *can correct phase*, unlike the course's real [0, 1] magnitude mask that keeps the noisy phase. Writing it as M·tanh(|M|)/|M| instead of using `angle()` keeps gradients finite where M = 0.
- **Channel choice:** the paper's text lists channels {32, 64, 128, 128, 256, 256}, which would give 2.93M parameters. Its reported 3.7M matches the reference code's {32, 64, 128, 256, 256, 256}, which we use.
- **Submission interface:** `enhance(waveform [1, T], 16000)` zero-pads inputs shorter than 512 samples (the STFT's reflect padding needs a few frames), runs `forward`, and trims back to T. The output always has exactly the input length.

### 2.3 Baseline training recipe (identical for every DCCRN run)
- **Loss:** negative SI-SNR (the DCCRN paper's loss).
  - Zero-mean the estimate ŝ and target s.
  - s_t = (⟨ŝ, s⟩ / ‖s‖²) s, and e = ŝ − s_t.
  - L_SI-SNR = −mean over the batch of 10 log10(‖s_t‖² / ‖e‖²).
  - eps = 1e-8 in the denominators.
- **Optimiser:** Adam with lr 1e-3, batch size 16, 4 s crops, gradient-norm clipping at 5. A step is skipped if the gradient is not finite.
- **Learning-rate schedule:** ReduceLROnPlateau on the run's own dev loss, with factor 0.5 and patience 2. The selected epochs had learning rates between 6e-5 and 3e-4.
- **Model selection:** keep the epoch with the highest dev A(D) on noisy input.
- **Early stopping:** after 10 epochs without improvement (at most 100 epochs).
- **Typical run:** 39–49 epochs, with the best epoch at 29–39. Each run took 2.3–2.9 GPU-hours on one L40S, with 6.6 GiB peak training memory.
- **SI-SNR's blind spot:** SI-SNR ignores the overall output scale. That's why we score A(D) on the exact runner output rather than on a rescaled version.

---

## 3. The change: power-law compressed spectral loss (`compressed_spectral_loss` and `make_objective` in `train/train.py`)

### 3.1 Definition
The total loss is L = L_SI-SNR + λ · L_comp(c), and nothing else changes: data, model, optimiser, schedule and model selection are all as in §2.

With Ŝ = STFT(ŝ) and S = STFT(s), using the **same STFT as the model** (sqrt-Hann, 400/100/512, all 257 bins including DC):

L_comp = (1 − α) · mean | |Ŝ|^c − |S|^c |² + α · mean | |Ŝ|^c e^{j∠Ŝ} − |S|^c e^{j∠S} |²

- **α = 0.3:** a 70% compressed-magnitude term plus a 30% compressed-complex term (Braun & Tashev, 2021).
- **Averaging:** the means run over batch × 257 bins × frames.
- **Implementation:**
  - |S| = sqrt(Re² + Im² + 1e-8).
  - The compressed complex value is formed as (Re, Im) · |S|^(c−1), which equals |S|^c e^{j∠S} without computing an angle.
  - c = 1 reduces to plain (uncompressed) magnitude MSE and complex MSE.

### 3.2 Why compression should help PESQ (the hypothesis)
- **Error per bin:** a squared error on |S|^c penalises a bin's error roughly in proportion to c|S|^{c−1}. With c = 0.3, that weight grows like |S|^{−0.7} as the magnitude falls.
  - A bin 40 dB quieter than another (|S| 100× smaller) gets about 100^0.7 ≈ 25× more weight per unit of magnitude error than it would get with c = 1.
- **Dynamic range:** in dB terms, compression maps a 60 dB range to 18 dB, since 20 log10(|S|^0.3) = 0.3 × the level in dB.
- **Compared with SI-SNR and plain MSE:** both are dominated by high-energy bins (vowels, low-frequency harmonics). So residual noise and distortion in quiet bins (consonants, high frequencies, speech pauses) are barely penalised. PESQ compresses loudness perceptually and is sensitive to those regions.
- **Prediction:** adding the compressed term should raise PESQ (and somewhat STOI) while SI-SNR still anchors waveform fidelity, so SI-SDR shouldn't drop.
- **The complex part (α = 0.3):** it penalises phase errors in proportion to the compressed magnitude. It ties the phase rotation of the E-mask to the target as well.

### 3.3 Choosing λ
- **Midway rule:** λ was chosen so that the spectral term's initial gradient norm roughly matches the SI-SNR term's. That gave λ = 500 for c = 0.3 and λ = 100 for c = 1.
- **Logged term sizes:** the table gives the training-loss values per epoch (λ·L_comp in loss units; SI-SNR as the negative loss, so 16.7 means 16.7 dB on training crops).

| Run | Epoch 1: SI-SNR term | Epoch 1: λ·L_comp | Selected epoch: train SI-SNR (dB) | Selected epoch: λ·L_comp |
|---|---|---|---|---|
| DCCRN seed 1 (no comp) | −11.92 | – | 16.96 | – |
| c=0.3, λ=500, seed 0 | −11.92 | 14.92 | 16.70 | 9.00 |
| c=0.3, λ=500, seed 1 | −7.10 | 20.70 | 16.85 | 8.93 |
| c=0.3, λ=250 | −12.07 | 7.53 | 16.77 | 4.56 |
| c=0.3, λ=1000 | −11.78 | 29.41 | 16.49 | 17.97 |
| c=1, λ=100 | −11.70 | 5.56 | 16.79 | 1.29 |

Two things to note:
- **Training SI-SNR barely moves.** At the selected epoch it is 16.5–17.0 dB for every run, so adding the spectral term costs almost nothing on the SI-SNR objective itself. Only λ = 1000 is lower, by about 0.3–0.5 dB, matching its small dev SI-SDR drop.
- **The c = 1 term ends up much weaker than intended.** Its λ·L_comp falls to 1.3 at the selected epoch, against 9.0 for c = 0.3 at λ = 500 and 4.6 even at λ = 250. Gradient-norm matching at the start of training does not keep the terms matched later.

---

## 4. Ablation results for the compressed loss (dev, 745 files)

**Reference:** DCCRN SI-SNR baseline, seed 0 (Score 66.09; PESQ 2.414, STOI 0.8720, SI-SDR 15.59 dB, A noisy 0.6151, A clean 0.9201).
**Intervals:** paired bootstrap 95% CIs over utterance IDs, 10,000 resamples (`train/compare.py`). They reflect utterance sampling, not training-run variation.

### 4.1 Summary of all loss variants

| Variant | c | λ | Seed | PESQ | STOI | SI-SDR | A noisy | A clean | Score | ΔScore [95% CI] | Better on |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SI-SNR only (baseline) | – | – | 0 | 2.414 | 0.8720 | 15.59 | 0.6151 | 0.9201 | 66.09 | – | – |
| SI-SNR only | – | – | 1 | 2.422 | 0.8716 | 15.57 | 0.6157 | 0.9181 | 66.11 | +0.02 [−0.09, +0.12] | 51% |
| + comp (no compression) | 1.0 | 100 | 0 | 2.423 | 0.8748 | 15.56 | 0.6168 | 0.9270 | 66.33 | +0.25 [+0.15, +0.34] | 55% |
| + comp | 0.3 | 250 | 0 | 2.658 | 0.8830 | 15.64 | 0.6467 | 0.9246 | 68.84 | +2.75 [+2.61, +2.90] | 92% |
| **+ comp (submitted midway)** | 0.3 | 500 | 0 | 2.681 | 0.8836 | 15.57 | 0.6489 | 0.9309 | 69.12 | +3.03 [+2.88, +3.19] | 92% |
| + comp | 0.3 | 500 | 1 | 2.672 | 0.8835 | 15.59 | 0.6481 | 0.9306 | 69.05 | +2.96 [+2.79, +3.13] | 90% |
| + comp | 0.3 | 1000 | 0 | 2.698 | 0.8847 | 15.49 | 0.6506 | 0.9297 | 69.25 | +3.16 [+3.00, +3.32] | 92% |

Per-metric paired differences vs the baseline:

| Variant | ΔPESQ | ΔSTOI | ΔSI-SDR (dB) | ΔA noisy | ΔA clean |
|---|---|---|---|---|---|
| SI-SNR seed 1 | +0.007 [−0.002, +0.017] | −0.0005 [−0.0012, +0.0003] | −0.02 [−0.04, +0.01] | +0.0006 [−0.0007, +0.0018] | −0.0019 [−0.0030, −0.0009] |
| c=1, λ=100 | +0.009 [+0.000, +0.018] | +0.0028 [+0.0020, +0.0036] | −0.02 [−0.04, +0.00] | +0.0017 [+0.0006, +0.0028] | +0.0069 [+0.0059, +0.0079] |
| c=0.3, λ=250 | +0.244 [+0.230, +0.258] | +0.0109 [+0.0098, +0.0121] | **+0.06 [+0.04, +0.08]** | +0.0316 [+0.0299, +0.0333] | +0.0045 [+0.0034, +0.0056] |
| c=0.3, λ=500, s0 | +0.266 [+0.252, +0.281] | +0.0116 [+0.0103, +0.0129] | −0.02 [−0.05, +0.01] | +0.0338 [+0.0320, +0.0356] | +0.0108 [+0.0095, +0.0122] |
| c=0.3, λ=500, s1 | +0.258 [+0.243, +0.274] | +0.0115 [+0.0100, +0.0129] | +0.00 [−0.03, +0.03] | +0.0329 [+0.0310, +0.0349] | +0.0106 [+0.0091, +0.0120] |
| c=0.3, λ=1000 | +0.284 [+0.268, +0.299] | +0.0126 [+0.0114, +0.0140] | **−0.09 [−0.12, −0.07]** | +0.0355 [+0.0336, +0.0374] | +0.0096 [+0.0084, +0.0109] |

### 4.2 Ablation 1: compression (c = 0.3 vs c = 1)
- **Result:** with no compression, the spectral term adds +0.25 Score (PESQ +0.009, essentially zero). With c = 0.3 it adds +3.03 (PESQ +0.266). About 92% of the gain appears only with compression.
- **The c = 1 run's small gains:** STOI +0.003 and clean-input A +0.007, both significant.
- **The c = 1 run's one significant regression:** on car noise, ΔA = −0.0077 [−0.0113, −0.0044].
- **Car noise background:** it is mostly low-frequency, high-energy noise. An uncompressed magnitude loss puts its weight exactly there. A plausible but untested reading is that it trades speech detail for suppressing that noise.
- **Caveat 1, λ differs:** c = 1 used λ = 100, not 500.
- **Caveat 2, the c = 1 term was weaker throughout training (§3.3):** at the selected epoch it contributed 1.3 loss units, against 9.0 for c = 0.3.
  - So the data can't yet fully rule out "c = 1 would help with a stronger weight".
  - **Evidence against it:** c = 0.3 at λ = 250, whose term was 4.6 units, still gave +2.75. And c = 1 shows essentially zero PESQ change, not a reduced one.
  - **The clean test** is c = 1 with λ = 500 (or a λ giving similar term sizes at convergence). That is about 2.5 GPU-hours.
- **What to report:** "Most of the gain depends on compression," with the λ caveat stated.

### 4.3 Ablation 2: loss weight λ (c = 0.3, seed 0)
- **Robust gain:** the gain is significant and similar across a 4× range: +2.75 at λ = 250, +3.03 at λ = 500 and +3.16 at λ = 1000.
- **Steady trade-off:** as λ rises, PESQ goes 2.658 → 2.681 → 2.698, STOI goes 0.8830 → 0.8836 → 0.8847, and SI-SDR goes **+0.06 → −0.02 → −0.09 dB** relative to the baseline.
- **Matches training SI-SNR (§3.3):** only λ = 1000 lowers it noticeably.
- **Disagreement counts:** files where PESQ improves but SI-SDR drops vs the baseline rise from 245 to 357 to 421 out of 745. Files with the opposite pattern stay at 18–38. Two seeds of the plain baseline disagree in each direction on about 155–172 files.
- **Clean input:** λ = 250 preserves clean speech less well (ΔA clean +0.0045, against +0.010 to +0.011 at λ = 500 and 1000).
- **SNR pattern (§4.5):** λ only matters at 5–15 dB. At 0 dB the gain is about +0.024 to +0.025 A for every λ.
- **Not a basis for choosing λ:** λ = 1000's +0.13 over λ = 500 is from one seed, which is close to seed noise, and λ was explored on dev. The submitted checkpoint stays at λ = 500.

### 4.4 Ablation 3: training seed (λ = 500)
- **Seed 0 vs seed 1 Scores:** baseline 66.09 vs 66.11, and c = 0.3 69.12 vs 69.05.
- **The gain replicates:** within seed 1, c = 0.3 minus baseline = **+2.94 [+2.78, +3.09]**, with PESQ +0.251, STOI +0.0119, SI-SDR +0.02 [−0.01, +0.04] dB, A clean +0.0125, and better A on 91% of files.
- **Seed noise vs gain:** the observed seed-to-seed spread of the system mean (≤ 0.07 points) is about 40 times smaller than the gain. With n = 2 per system, report both values rather than a standard deviation.
- **File-level seed noise:** two baseline seeds differ by up to ±0.06 A on single files. A single-file improvement or failure of that size can't be credited to the loss.
- **Convergence:** seed 1 of c = 0.3 started worse (epoch-1 training SI-SNR 7.1 dB vs 11.9 dB) but converged to the same place (16.85 vs 16.70 dB, dev A 0.6481 vs 0.6489).

### 4.5 Where the gain comes from (ΔA noisy vs baseline)

By SNR:

| SNR | Baseline A | c=0.3 λ500 s0 | s1 | λ250 | λ1000 | c=1 |
|---|---|---|---|---|---|---|
| 0 dB | 0.502 | +0.0243 [+0.0210, +0.0278] | +0.0240 | +0.0247 | +0.0250 | +0.0005 (n.s.) |
| 5 dB | 0.578 | +0.0384 [+0.0349, +0.0419] | +0.0383 | +0.0363 | +0.0411 | +0.0032 |
| 10 dB | 0.657 | +0.0379 [+0.0344, +0.0416] | +0.0365 | +0.0347 | +0.0408 | +0.0017 (n.s.) |
| 15 dB | 0.723 | +0.0344 [+0.0308, +0.0381] | +0.0328 | +0.0306 | +0.0350 | +0.0013 (n.s.) |

- **The gain is smallest at 0 dB in all four c = 0.3 runs.**
- **A plausible reading:** at 0 dB, quiet speech bins are largely buried in noise. Weighting them more can't recover what the noisy input doesn't contain, so the advantage of compression shrinks where SNR is lowest.

By noise type (c = 0.3, λ = 500, seed 0):
- **Largest gains:** kitchen +0.043, car +0.040, ssn +0.037.
- **Smallest gains:** restaurant +0.026 and traffic +0.026. At seed 1, restaurant drops to +0.020 [+0.013, +0.025].
- **Every noise type improves significantly for every c = 0.3 run.**
- **Pattern:** gains are smaller for non-stationary noise with transient events (restaurant, traffic) than for steady or narrowband noise.

### 4.6 Listening and spectrogram candidates from the ablation runs
- **Consistent win:** **p226_211** (babble, 15 dB) is the largest gain in every c = 0.3 run, with ΔPESQ +1.02 to +1.23 and ΔA +0.12 to +0.15. It's the best clean illustration of the mechanism.
- **Extreme metric disagreement:** **p226_132** (cafeteria, 5 dB) has PESQ +0.37 but SI-SDR −5.9 dB at λ = 500 seed 0 (−5.6 at λ = 1000, −1.4 at seed 1). It's the clearest case of "the compressed loss trades waveform fidelity for perceived quality". Check whether it actually sounds better.
- **Recurring small losses:** p226_326 (ssn, 15 dB) in 3 of 4 c = 0.3 runs, and p226_039 (traffic, 15 dB).
  - All are within |ΔA| ≤ 0.056, inside the file-level seed-noise range.
  - p226_001 (babble, 15 dB) is also a top loss, but the baseline's own second seed loses on it too, so it isn't attributable to the loss.

### 4.7 One-line conclusions for the report
1. Compression is what matters: c = 0.3 gives +3.0 Score, and the same loss uncompressed (c = 1) gives +0.25. This comes with the λ caveat in §4.2.
2. The gain replicates across seeds (+3.03 and +2.94) and holds across λ from 250 to 1000 (+2.75 to +3.16).
3. "No SI-SDR cost" holds for λ ≤ 500. Larger λ moves the balance from SI-SDR towards PESQ in a steady, measurable way.
4. The benefit is smallest at 0 dB and for transient noises, and increasing λ does not change that.
