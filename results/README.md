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
| `*/config.json` | Run settings, parameter count, GPU, and the git commit trained from. |
| `*/history.jsonl` | One line per epoch: train and dev losses, dev PESQ/STOI/SI-SDR/A(D), learning rate, time, and peak GPU memory. |
| `*/dev_eval/noisy_report.json`, `clean_report.json` | `cli/evaluate.py` output with per-utterance PESQ, STOI and SI-SDR, for the model run on noisy input and on clean input. |
| `noisy_input_dev_report.json` | The same metrics for the unprocessed noisy input. |
| `comparison.md` | Output of `train/compare.py` for the three systems. |

Regenerate `comparison.md` from these files:

```sh
python train/compare.py dccrn=results/dccrn_seed0/dev_eval \
    comp_c03=results/dccrn_comp_c03_seed0/dev_eval comp_c1=results/dccrn_comp_c1_seed0/dev_eval \
    --noisy-input results/noisy_input_dev_report.json --out results/comparison.md
```

Not included: training checkpoints other than the submitted one, `last.pt`
resume states, and enhanced audio. The audio can be regenerated with
`cli/infer.py`.
