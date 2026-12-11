---
header: Deep Learning Fall 2026, Final Report
title: A Compressed Spectral Loss and Better Training for DCCRN Speech Enhancement
authors: Bharath Srividhya, Jason Redick, Alexios Kontothanassis
emails: "bksri27@bu.edu, jredick@bu.edu, alexiosk@bu.edu"
---

## 1. Task and Hypothesis

This project focuses on single channel speech enhancement: the model maps a noisy 16 kHz recording to a clean estimate of the same length. Our starting point is DCCRN-E [1] trained with SI-SNR loss. At the midpoint we showed that adding a power law compressed spectral loss [2] raises PESQ and STOI without hurting SI-SDR. For the final model we kept that loss and changed the recurrent layer and the training data, to close our gap to the course baseline on clean input and to improve noisy input further.

## 2. Method

**Backbone and loss.** We use the DCCRN-E configuration and the authors' reference code. The STFT uses a 400 sample square root Hann window, a 100 sample hop and a 512 point FFT. Six complex convolutional layers (32 to 256 channels) feed a two layer complex LSTM and a mirrored complex decoder with skip connections. The mask limits the magnitude with tanh and rotates the phase of the noisy input. The loss is $L = L_{\text{SI-SNR}} + \lambda L_{\text{comp}}(c)$, where $L_{\text{comp}}$ combines a compressed magnitude MSE (0.7 weight) and a compressed complex MSE (0.3 weight). We keep $c = 0.3$ and $\lambda = 500$ from the midpoint, which gives both terms roughly the same initial gradient norm.

**Why we changed the training.** Our midway model scored 74.57 on the leaderboard against the baseline's 74.46. We were ahead on noisy input (about +0.8 points) but behind on clean input (about −0.7 points). The baseline leaves clean speech untouched, while our model had never seen clean input in training and slightly damaged it.

**What we changed.** We made five changes. None of them touch the loss.

- **Bidirectional LSTM.** Both complex LSTM layers read the sequence in both directions, so every frame sees past and future context. The model becomes non-causal and grows from 3.67M to 4.99M parameters.
- **Noise remixing (p = 0.5).** We take the noise of another training utterance (its noisy minus clean signal) and add it to the clean crop at a random SNR from −5 to 20 dB. This creates new pairs and SNRs below 0 dB.
- **Clean-input examples (p = 0.1).** One in ten examples uses clean speech as both input and target, so the model learns to pass clean speech through unchanged.
- **Random gain (−10 to +6 dB).** Input and target are scaled together.
- **Weight averaging and selection.** We keep an exponential moving average of the weights (decay 0.999) [4] and evaluate the averaged weights. We choose the checkpoint by the full dev Score, which includes clean input, instead of dev loss.

**Training.** We keep the midway recipe: Adam with a 1e-3 learning rate, a batch size of 16, aligned 4 second random crops and gradient clipping at 5. The learning rate halves when dev loss does not improve for two epochs. We trained the final model from scratch (seed 0, 100 epochs). Fine-tuning the midway weights with the same changes reached a dev Score of 72.71 but failed 3 of 22 edge cases, so we submitted the from-scratch model.

**Inference.** We disable cuDNN inside enhance(), so repeated runs on the GPU give bit-identical outputs.

## 3. Data and Metrics

We use the 16 kHz VoiceBank-DEMAND dataset [3] (11,572 pairs). Speakers p226 (male) and p230 (female) form the dev set, which leaves 10,827 training files and 745 dev files. The dev set covers 10 noise types at 0, 5, 10 and 15 dB SNR. A(D) is a weighted average of normalized PESQ (0.4), STOI (0.3) and SI-SDR (0.3). The dev Score is $100 \times (0.85\,A(\text{noisy}) + 0.15\,A(\text{clean input}))$, as on the leaderboard. All scores come from the official enhance.py and evaluate.py scripts. We compare systems with a paired bootstrap over the 745 dev files (10,000 resamples, 95% confidence intervals).

## 4. Results

<!-- table1 -->
| System | PESQ | STOI | SI-SDR | A noisy | A clean | Score |
|---|---|---|---|---|---|---|
| Noisy input | 1.554 | 0.826 | 6.27 | 0.433 | | |
| DCCRN (SI-SNR) | 2.414 | 0.872 | 15.59 | 0.615 | 0.920 | 66.09 |
| + comp, c = 1 | 2.423 | 0.875 | 15.56 | 0.617 | 0.927 | 66.33 |
| + comp, c = 0.3 | 2.681 | 0.884 | 15.57 | 0.649 | 0.931 | 69.12 |
| **Final: + BiLSTM + aug.** | **2.893** | **0.897** | **16.13** | **0.681** | **0.999** | **72.90** |

*Table 1. Dev results, 745 utterances, one seed each. SI-SDR in dB. "A clean" scores the model run on clean input.*

**The compressed loss.** As at the midpoint, $c = 0.3$ improves the Score over DCCRN by +3.03 [+2.88, +3.19] while $c = 1$ gains only +0.25 [+0.15, +0.34], so the benefit comes from the compression.

**The final model.** Against the midway $c = 0.3$ model, the final model improves the Score by +3.78 [+3.60, +3.95] and has a higher A(D) on 91% of files. Every metric improves: PESQ by +0.212 [+0.197, +0.227], STOI by +0.013 [+0.012, +0.015] and SI-SDR by +0.56 [+0.53, +0.60] dB. Clean-input A(D) rises from 0.931 to 0.999 (+0.068 [+0.066, +0.070]), which is close to the untouched baseline. In Score points, the noisy-input gain contributes +2.76 and the clean-input gain +1.02, so most of the improvement is still on noisy input.

<!-- figure:fig2_final_snr.png
Figure 1. Dev A(D) on noisy input by input SNR.
-->

Figure 1 shows that the final model improves at every SNR. Its gain over $c = 0.3$ is largest at 0 dB (+0.044 [+0.039, +0.048] in A(D)) and falls to +0.023 at 15 dB. This reverses the midway pattern, where $c = 0.3$ gained the least at 0 dB. Remixing down to −5 dB may explain this, but we did not test it alone.

<!-- figure:fig3_final_noise.png
Figure 2. Paired change in dev A(D) by noise type, with 95% bootstrap intervals.
-->

Figure 2 shows that the final model improves on all 10 noise types. The largest gains are on babble (+0.053), meeting (+0.048) and cafeteria (+0.041), which all contain competing speech. The smallest gain is on car noise (+0.015), where the midway model was already strong (A(D) 0.820).

**Leaderboard.** The midway model scored 74.57, against 74.46 for the baseline. The final model scored **[TODO: final leaderboard score]**.

## 5. Example and Failure Analysis

<!-- figure:fig4_spectrogram.png
Figure 3. Dev file p230_298 (traffic, 0 dB), picked at random from the 0 dB files with seed 0. Top: noisy input. Middle: final model. Bottom: clean reference.
-->

In Figure 3, a random 0 dB file (13th percentile of final A(D)), the model removes the broadband traffic noise and keeps the voiced harmonics. PESQ rises from 1.05 to 1.93, STOI from 0.783 to 0.847 and SI-SDR from −1.9 to 12.7 dB.

Compared with $c = 0.3$, 91 files gain SI-SDR but lose PESQ, 25 gain PESQ but lose SI-SDR, and only 4 lose both. The largest drop is small: p230_070 (metro, 0 dB, A(D) −0.052), where PESQ falls by 0.40 and SI-SDR barely moves.

## 6. Checks and Resource Use

The final model passes all 22 edge case inputs from the midpoint: every output keeps its length, is finite, stays within the 1.0 peak limit and is bit-identical on repeated GPU runs. At the midpoint, three did not. No dev output peaks above 0.53. The model has 4,985,869 parameters (limit 15M), peaks at 7.0 GiB of training memory on one L40S and took 6.96 GPU hours to train. Its real time factor is [TODO] on L40S (midway about 0.006).

## 7. Limitations

- One seed per system. We spent the GPU time planned for a second seed and a $\lambda$ sweep on the clean-input problem.
- The final model bundles five changes and trained much longer, so we cannot credit the gain to any single change. The missing control is the same training with a unidirectional LSTM.
- Checkpoints were chosen on dev, and dev noises appear in training, so dev scores are slightly optimistic. The model is also non-causal.

## 8. Contributions

- **Alexios Kontothanassis:** DCCRN model, training script and the compressed loss, midway training runs, the dev comparison script and the midway checkpoint. [TODO: final-phase work]
- **Jason Redick:** SCC batch job scripts, checkpoint resume fix, dev evaluation through the official chain, and the final training runs, edge case checks and submission. [TODO: check]
- **Bharath Srividhya:** model and training code debugging, figure scripts, edge case tests, spectrogram examples and the reports. [TODO: check]

**AI use.** We used Claude, an AI assistant. It helped write the final training changes (noise remixing, clean-input examples, gain augmentation, weight averaging and score-based selection), the bidirectional LSTM option and deterministic inference, and the figure and spectrogram scripts. We reviewed and ran all of this code ourselves. We also used it for grammatical changes on this report.

## References

1. Y. Hu, Y. Liu, S. Lv, M. Xing, S. Zhang, Y. Fu, J. Wu, B. Zhang, L. Xie. DCCRN: Deep Complex Convolution Recurrent Network for Phase Aware Speech Enhancement. Interspeech, 2020.
2. S. Braun, I. Tashev. A Consolidated View of Loss Functions for Supervised Deep Learning Based Speech Enhancement. TSP, 2021.
3. C. Valentini-Botinhao, X. Wang, S. Takaki, J. Yamagishi. Investigating RNN Based Speech Enhancement Methods for Noise Robust Text to Speech. SSW, 2016.
4. A. Tarvainen, H. Valpola. Mean Teachers Are Better Role Models: Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning Results. NeurIPS, 2017.