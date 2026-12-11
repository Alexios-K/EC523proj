#!/usr/bin/env python3
"""Spectrogram + listening example for one dev utterance: noisy input, enhanced
output, clean reference. Run from the repo root after jobs/eval_dev.sh.

    python report/spectrogram_example.py --run bilstm_aug_seed0 --snr 0
    python report/spectrogram_example.py --run bilstm_aug_seed0 --id p230_123

Without --id, the utterance is drawn at random (fixed --seed) from the dev files
at the chosen SNR, so it is an unselected example. Writes
runs/<run>/examples/<id>.png and the three WAV files next to it.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft

REPO = Path(__file__).resolve().parents[1]
FS = 16_000


def read(path: Path) -> np.ndarray:
    rate, x = wavfile.read(path)
    assert rate == FS, f"{path}: {rate} Hz"
    return x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)


def db_spec(x: np.ndarray) -> np.ndarray:
    _, _, z = stft(x, FS, window="hann", nperseg=512, noverlap=384)
    return 20 * np.log10(np.abs(z) + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder name under runs/")
    ap.add_argument("--id", help="dev utterance id (default: random at --snr)")
    ap.add_argument("--snr", type=float, default=0.0, help="logged SNR to draw from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = REPO / "runs" / args.run
    enhanced_dir = run / "dev_eval" / "enhanced_noisy"
    if not enhanced_dir.is_dir():
        raise SystemExit(f"{enhanced_dir} not found: run jobs/eval_dev.sh for {args.run} first")
    with (REPO / "data/manifest.csv").open() as f:
        meta = {r["id"]: r for r in csv.DictReader(f) if r["split"] == "dev"}

    uid = args.id
    if uid is None:
        pool = sorted(i for i, r in meta.items() if float(r["snr_db"]) == args.snr)
        if not pool:
            raise SystemExit(f"no dev files at {args.snr} dB")
        uid = pool[np.random.default_rng(args.seed).integers(len(pool))]

    paths = {
        "Noisy input": REPO / "data/dev/noisy" / f"{uid}.wav",
        "Enhanced (our model)": enhanced_dir / f"{uid}.wav",
        "Clean reference": REPO / "data/dev/clean" / f"{uid}.wav",
    }
    signals = {k: read(p) for k, p in paths.items()}

    # Per-file scores from the official evaluator, if present.
    scores = {}
    report = run / "dev_eval" / "noisy_report.json"
    if report.exists():
        for row in json.loads(report.read_text())["files"]:
            if Path(row["id"]).stem == uid:
                scores = row
    noisy_report = REPO / "runs/noisy_input_dev_report.json"
    noisy_scores = {}
    if noisy_report.exists():
        for row in json.loads(noisy_report.read_text())["files"]:
            if Path(row["id"]).stem == uid:
                noisy_scores = row

    def label(name):
        s = noisy_scores if name == "Noisy input" else scores if name.startswith("Enhanced") else {}
        if not s:
            return name
        return f"{name}   (PESQ {s['pesq']:.2f}, STOI {s['stoi']:.3f}, SI-SDR {s['si_sdr']:.1f} dB)"

    specs = {k: db_spec(v) for k, v in signals.items()}
    vmax = max(s.max() for s in specs.values())
    duration = len(signals["Clean reference"]) / FS

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, constrained_layout=True)
    for ax, (name, spec) in zip(axes, specs.items()):
        im = ax.imshow(spec, origin="lower", aspect="auto", cmap="gray_r",
                       extent=[0, duration, 0, FS / 2000], vmin=vmax - 80, vmax=vmax)
        ax.set_title(label(name), fontsize=11, loc="left")
        ax.set_ylabel("kHz")
    axes[-1].set_xlabel("Time (s)")
    fig.colorbar(im, ax=axes, label="dB", shrink=0.8)
    r = meta[uid]
    fig.suptitle(f"Dev utterance {uid}: {r['noise']} noise, {float(r['snr_db']):g} dB SNR "
                 f"(drawn at random, seed {args.seed})", fontsize=12)

    out = run / "examples"
    out.mkdir(exist_ok=True)
    png = out / f"{uid}.png"
    fig.savefig(png, dpi=200)
    for name, p in paths.items():
        tag = {"Noisy input": "noisy", "Enhanced (our model)": "enhanced", "Clean reference": "clean"}[name]
        shutil.copyfile(p, out / f"{uid}_{tag}.wav")
    print(f"{png}\n{out}/{uid}_{{noisy,enhanced,clean}}.wav")


if __name__ == "__main__":
    main()
