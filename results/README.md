# Dev-split results

Copies of the small result files from `runs/` (which is gitignored), so the
team can work from them without access to the training account. All numbers
are on the dev split in `data/manifest.csv` (speakers p226 and p230, 745
utterances).

| Path | Contents |
|---|---|
| `dccrn_seed0/dev_eval/` | DCCRN seed-paper baseline (SI-SNR loss): official-chain reports on noisy and on clean input. Trained on a teammate's account, so its `config.json` and `history.jsonl` are not here. |
| `dccrn_comp_c03_seed0/` | SI-SNR + compressed spectral loss, c = 0.3, lambda = 500. Its best epoch is the submitted checkpoint, `cli/submission/model.safetensors`. |
| `dccrn_comp_c1_seed0/` | Ablation: same loss with c = 1 (no compression), lambda = 100. |
| `dccrn_seed1/` | DCCRN SI-SNR baseline, second seed (Dec 9 follow-up). |
| `dccrn_comp_c03_seed1/` | c = 0.3, lambda = 500, second seed (Dec 9 follow-up). |
| `dccrn_comp_c03_l250_seed0/` | c = 0.3, lambda = 250 (Dec 9 lambda sweep). |
| `dccrn_comp_c03_l1000_seed0/` | c = 0.3, lambda = 1000 (Dec 9 lambda sweep). |
| `*/config.json` | Run settings, parameter count, GPU, and the git commit trained from. |
| `*/history.jsonl` | One line per epoch: train and dev losses, dev PESQ/STOI/SI-SDR/A(D), learning rate, time, and peak GPU memory. |
| `*/dev_eval/noisy_report.json`, `clean_report.json` | `cli/evaluate.py` output with per-utterance PESQ, STOI and SI-SDR, for the model run on noisy input and on clean input. |
| `noisy_input_dev_report.json` | The same metrics for the unprocessed noisy input. |
| `comparison.md` | Output of `train/compare.py` for the three systems. |
| `comparison_followups.md` | `train/compare.py` for all seven DCCRN systems, reference DCCRN seed 0. |
| `comparison_seed1.md` | c = 0.3 seed 1 against DCCRN seed 1. |

Regenerate `comparison.md` from these files:

```sh
python train/compare.py dccrn=results/dccrn_seed0/dev_eval \
    comp_c03=results/dccrn_comp_c03_seed0/dev_eval comp_c1=results/dccrn_comp_c1_seed0/dev_eval \
    --noisy-input results/noisy_input_dev_report.json --out results/comparison.md
```

Not included: training checkpoints other than the submitted one, `last.pt`
resume states, and enhanced audio. The audio can be regenerated with
`cli/infer.py`.

The Dec 9 follow-up runs (trained and evaluated with the frozen causal model
`train/dccrn_causal.py`, launched by `jobs/followups.sh`) regenerate with:

```sh
python train/compare.py dccrn=results/dccrn_seed0/dev_eval dccrn_s1=results/dccrn_seed1/dev_eval \
    comp_c03=results/dccrn_comp_c03_seed0/dev_eval comp_c03_s1=results/dccrn_comp_c03_seed1/dev_eval \
    comp_c03_l250=results/dccrn_comp_c03_l250_seed0/dev_eval comp_c03_l1000=results/dccrn_comp_c03_l1000_seed0/dev_eval \
    comp_c1=results/dccrn_comp_c1_seed0/dev_eval \
    --noisy-input results/noisy_input_dev_report.json --out results/comparison_followups.md
python train/compare.py dccrn_s1=results/dccrn_seed1/dev_eval comp_c03_s1=results/dccrn_comp_c03_seed1/dev_eval \
    --noisy-input results/noisy_input_dev_report.json --out results/comparison_seed1.md
```
