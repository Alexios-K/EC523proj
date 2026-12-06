#!/usr/bin/env python3
"""Train the submission model (cli/submission/model.py) on the course split.

Objective: negative SI-SNR on aligned random crops (the DCCRN paper's loss),
optionally plus a power-law compressed spectral loss (--loss sisnr+comp).
After every epoch the whole dev split is enhanced one utterance at a time
through model.enhance (the exact submission path) and scored with the pinned
PESQ-WB / STOI / SI-SDR metrics and the course composite A(D).

Model-selection rule: keep the epoch with the highest dev A(D) on noisy
inputs. The learning rate halves when the run's own objective on dev stops
improving (for --loss sisnr, dev SI-SNR loss);
training stops early when dev A(D) has not improved for --early-stop epochs.
With --select score, the kept epoch is instead the one with the highest
leaderboard formula on dev, 100(0.85 A_noisy + 0.15 A_clean), where A_clean
scores the model run on the clean dev inputs (clean preservation).

Training-data options (all off by default, which reproduces the midway runs):
  --remix-prob p   replace an example's noise with the noise (noisy - clean) of a
                   different *training* utterance, at an SNR drawn uniformly from
                   --remix-snr LO HI (new speech/noise/SNR combinations).
  --clean-prob p   feed the clean crop as input with itself as target, so the
                   model learns to leave clean speech untouched.
  --gain-db LO HI  random level change applied identically to input and target.
Any augmented pair whose input peak exceeds 1.0 is scaled down (both signals
by the same factor), so the clean/noisy relationship is preserved.
  --ema DECAY      keep an exponential moving average of the weights; dev
                   evaluation and the saved model.safetensors use the average.
  --init FILE      start from an existing .safetensors checkpoint (fine-tuning).
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.io import wavfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "cli"))
from metrics import leaderboard, quality, si_sdr  # noqa: E402

DATA_ROOT = Path("/projectnb/ec523kb/projects/DeNoise/16khz")
SAMPLE_RATE = 16_000
# lambda for --loss sisnr+comp. At initialisation, on 16 real 4 s training
# crops, the SI-SNR gradient norm is ~535x that of the compressed loss with
# c=0.3 (~100x with c=1), so lambda=500 starts the two terms at about equal
# gradient strength. Use --comp-weight 100 for the c=1 ablation to match.
COMP_WEIGHT = 500.0


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("student_submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_split(manifest: Path, split: str, workers: int) -> tuple[list[dict], list, list]:
    with manifest.open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]

    def read(row):
        _, clean = wavfile.read(DATA_ROOT / "clean_trainset_28spk_wav" / f"{row['id']}.wav")
        _, noisy = wavfile.read(DATA_ROOT / "noisy_trainset_28spk_wav" / f"{row['id']}.wav")
        return clean, noisy  # int16; converted to float per batch

    with ThreadPoolExecutor(workers) as pool:
        pairs = list(pool.map(read, rows))
    return rows, [c for c, _ in pairs], [n for _, n in pairs]


def remix(y, length, clean, noisy, rng, snr_range):
    """Clean crop y plus the noise of a random training utterance at a random SNR.

    The noise n = noisy - clean of utterance j is cropped (or tiled) to the
    valid length and scaled so that 10 log10(|y|^2 / |n|^2) equals the drawn SNR.
    Returns None when the crop is (near) silent, so the caller keeps the original.
    """
    j = rng.integers(len(clean))
    nz = (noisy[j].astype(np.float32) - clean[j].astype(np.float32)) / 32768.0
    if len(nz) >= length:
        o = rng.integers(0, len(nz) - length + 1)
        nz = nz[o:o + length]
    else:
        nz = np.resize(nz, length)  # tile short noise
    snr = rng.uniform(*snr_range)
    ey = float(np.dot(y[:length], y[:length]))
    en = float(np.dot(nz, nz))
    if ey < 1e-6 or en < 1e-10:
        return None
    x = y.copy()
    x[:length] += nz * np.sqrt(ey / (en * 10.0 ** (snr / 10.0)))
    return x


def batches(clean, noisy, batch_size, crop, rng, aug=None):
    """Yield aligned crops; utterances shorter than the crop are zero-padded.

    aug (argparse namespace) enables remixing, clean-input examples and gain;
    with aug=None or all options off, the random stream and the batches are
    identical to the midway version.
    """
    use_mix = aug is not None and (aug.remix_prob > 0 or aug.clean_prob > 0)
    use_gain = aug is not None and aug.gain_db is not None
    order = rng.permutation(len(clean))
    for start in range(0, len(order) - batch_size + 1, batch_size):
        xb = np.zeros((batch_size, crop), np.float32)
        yb = np.zeros((batch_size, crop), np.float32)
        for k, idx in enumerate(order[start:start + batch_size]):
            n = len(clean[idx])
            off = rng.integers(0, n - crop + 1) if n > crop else 0
            seg = slice(off, off + crop)
            length = min(n, crop)
            xb[k, :length] = noisy[idx][seg] / 32768.0
            yb[k, :length] = clean[idx][seg] / 32768.0
            changed = False
            if use_mix:
                u = rng.random()
                if u < aug.clean_prob:
                    xb[k] = yb[k]
                    changed = True
                elif u < aug.clean_prob + aug.remix_prob:
                    x = remix(yb[k], length, clean, noisy, rng, aug.remix_snr)
                    if x is not None:
                        xb[k] = x
                        changed = True
            if use_gain:
                g = np.float32(10.0 ** (rng.uniform(*aug.gain_db) / 20.0))
                xb[k] *= g
                yb[k] *= g
                changed = True
            if changed:
                peak = float(np.abs(xb[k]).max())
                if peak > 1.0:
                    s = np.float32(0.999 / peak)
                    xb[k] *= s
                    yb[k] *= s
        yield torch.from_numpy(xb), torch.from_numpy(yb)


class EMA:
    """Exponential moving average of every floating-point tensor in the state
    dict (parameters and BatchNorm statistics); integer buffers are copied."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.steps = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))  # short warm-up
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                s.copy_(v)


def neg_si_snr(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    estimate = estimate - estimate.mean(-1, keepdim=True)
    target = target - target.mean(-1, keepdim=True)
    scale = (estimate * target).sum(-1, keepdim=True) / (target.pow(2).sum(-1, keepdim=True) + eps)
    projection = scale * target
    noise = estimate - projection
    ratio = projection.pow(2).sum(-1) / (noise.pow(2).sum(-1) + eps)
    return -10 * torch.log10(ratio + eps).mean()


def compressed_spectral_loss(estimate, target, stft, power, alpha, eps=1e-8):
    """Power-law compressed magnitude + complex MSE (Braun & Tashev, 2021).

    (1-alpha) * mean| |S^|^c - |S|^c |^2 + alpha * mean| |S^|^c e^{j<S^} - |S|^c e^{j<S} |^2.
    power=1 removes the compression (the mechanism ablation).
    """
    def compress(spec):
        mag = (spec.real ** 2 + spec.imag ** 2 + eps).sqrt()
        scale = mag ** (power - 1)
        return mag ** power, spec.real * scale, spec.imag * scale

    em, er, ei = compress(stft(estimate))
    rm, rr, ri = compress(stft(target))
    magnitude = (em - rm).pow(2).mean()
    complex_ = ((er - rr).pow(2) + (ei - ri).pow(2)).mean()
    return (1 - alpha) * magnitude + alpha * complex_


def make_objective(args, model):
    """Training objective; returns (total, {term: value}) for logging."""
    def stft(x):
        return torch.stft(x, model.n_fft, model.hop, model.win_len, model.window,
                          center=True, return_complex=True)

    def objective(estimate, target):
        sisnr = neg_si_snr(estimate, target)
        if args.loss == "sisnr":
            return sisnr, {"sisnr": sisnr.item()}
        comp = compressed_spectral_loss(estimate, target, stft, args.comp_power, args.comp_alpha)
        return sisnr + args.comp_weight * comp, {"sisnr": sisnr.item(), "comp": comp.item()}

    return objective


def score_one(args):
    """PESQ-WB, STOI, SI-SDR for one utterance (runs in a worker process)."""
    clean, enhanced = args
    from pesq import pesq
    from pystoi import stoi
    try:
        p = float(pesq(SAMPLE_RATE, clean, enhanced, "wb"))
        failed = False
    except Exception:  # an official run would be held; here record the floor and count it
        p, failed = 1.0, True
    s = float(stoi(clean, enhanced, SAMPLE_RATE, extended=False))
    return p, s, si_sdr(clean, enhanced), failed


@torch.no_grad()
def evaluate(model, clean, noisy, device, pool, objective):
    model.eval()
    outputs, losses, terms = [], [], []
    for c, n in zip(clean, noisy):
        x = torch.from_numpy(n / np.float32(32768.0)).view(1, -1).to(device)
        y = torch.from_numpy(c / np.float32(32768.0)).view(1, -1).to(device)
        out = model.enhance(x, SAMPLE_RATE)
        loss, parts = objective(out, y)
        losses.append(loss.item())
        terms.append(parts)
        outputs.append(out.float().cpu().numpy().reshape(-1))
    model.train()
    refs = [c.astype(np.float32) / 32768.0 for c in clean]
    scores = list(pool.map(score_one, zip(refs, outputs), chunksize=8))
    p, s, r, failed = map(list, zip(*scores))
    peaks = np.array([np.abs(o).max() for o in outputs])
    result = quality(p, s, r)
    result.update(
        loss=float(np.mean(losses)),
        **{k: float(np.mean([t[k] for t in terms])) for k in terms[0]},
        pesq_failures=int(sum(failed)),
        max_peak=float(peaks.max()), over_unit_peak=int((peaks > 1.0).sum()),
    )
    return result


def atomic_write(path: Path, write) -> None:
    """write(tmp_path), then rename over path, so a crash (quota, timeout)
    mid-write leaves the previous file intact."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="output directory")
    ap.add_argument("--source", type=Path, default=REPO / "cli/submission/model.py")
    ap.add_argument("--manifest", type=Path, default=REPO / "data/manifest.csv")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop-seconds", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--early-stop", type=int, default=10)
    ap.add_argument("--clip-grad", type=float, default=5.0)
    ap.add_argument("--loss", choices=["sisnr", "sisnr+comp"], default="sisnr")
    ap.add_argument("--comp-power", type=float, default=0.3, help="compression exponent c")
    ap.add_argument("--comp-alpha", type=float, default=0.3, help="weight of the complex term")
    ap.add_argument("--comp-weight", type=float, default=COMP_WEIGHT, help="lambda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", 4)))
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N utterances per split")
    ap.add_argument("--remix-prob", type=float, default=0.0,
                    help="probability of re-mixing an example with another training noise")
    ap.add_argument("--remix-snr", type=float, nargs=2, default=(-5.0, 20.0), metavar=("LO", "HI"))
    ap.add_argument("--clean-prob", type=float, default=0.0,
                    help="probability of a clean-in/clean-out example")
    ap.add_argument("--gain-db", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="random level change in dB applied to input and target")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay, e.g. 0.999 (0 = off)")
    ap.add_argument("--init", type=Path, default=None,
                    help="initial weights (.safetensors) when not resuming")
    ap.add_argument("--select", choices=["noisy", "score"], default="noisy",
                    help="model selection: dev A(D) on noisy input, or the dev leaderboard formula")
    args = ap.parse_args()
    if args.remix_prob + args.clean_prob > 1.0:
        ap.error("--remix-prob + --clean-prob must be <= 1")

    args.run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    module = load_module(args.source)
    model = module.build_enhancer(SAMPLE_RATE).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    objective = make_objective(args, model)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="min", factor=0.5, patience=args.lr_patience)

    t0 = time.time()
    _, train_clean, train_noisy = load_split(args.manifest, "train", args.workers)
    _, dev_clean, dev_noisy = load_split(args.manifest, "dev", args.workers)
    if args.limit:
        train_clean, train_noisy = train_clean[: args.limit], train_noisy[: args.limit]
        dev_clean, dev_noisy = dev_clean[: args.limit], dev_noisy[: args.limit]
    print(f"loaded {len(train_clean)} train / {len(dev_clean)} dev in {time.time()-t0:.0f}s; "
          f"{params:,} parameters on {device}", flush=True)

    start_epoch, best, stale, history = 1, -1.0, 0, []
    resume = args.run / "last.pt"
    ema = None
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        start_epoch, best, stale, history = (state["epoch"] + 1, state["best"],
                                             state["stale"], state["history"])
        if args.ema > 0:
            ema = EMA(model, args.ema)
            if state.get("ema") is not None:
                ema.shadow = state["ema"]
                ema.steps = state.get("ema_steps", 0)
        print(f"resumed from epoch {state['epoch']} (best = {best:.4f})", flush=True)
    else:
        if args.init is not None:
            # Load every tensor whose name and shape match (e.g. the conv encoder/
            # decoder and the forward LSTM direction of a causal checkpoint into the
            # bidirectional model); everything else keeps its fresh initialisation.
            src = load_file(str(args.init), device=str(device))
            own = model.state_dict()
            used = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
            model.load_state_dict(used, strict=False)
            fresh = sorted(k for k in own if k not in used)
            print(f"initialised {len(used)}/{len(own)} tensors from {args.init}; "
                  f"fresh: {len(fresh)} ({', '.join(fresh[:4])}{', ...' if len(fresh) > 4 else ''})",
                  flush=True)
        (args.run / "config.json").write_text(json.dumps({
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "parameters": params, "git_commit": git_commit(),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch": torch.__version__, "train_utterances": len(train_clean),
            "dev_utterances": len(dev_clean),
        }, indent=2) + "\n")

    if args.ema > 0 and ema is None:
        ema = EMA(model, args.ema)
    # The network that is evaluated and saved: the EMA copy when enabled.
    eval_model = copy.deepcopy(model) if ema is not None else model

    crop = int(args.crop_seconds * SAMPLE_RATE)
    with ProcessPoolExecutor(args.workers) as pool:
        for epoch in range(start_epoch, args.epochs + 1):
            t_epoch = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model.train()
            losses, terms = [], []
            for x, y in batches(train_clean, train_noisy, args.batch_size, crop, rng, args):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                loss, parts = objective(model(x), y)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                if torch.isfinite(grad_norm):
                    optim.step()
                    if ema is not None:
                        ema.update(model)
                losses.append(loss.item())
                terms.append(parts)
            train_seconds = time.time() - t_epoch
            peak_gib = (torch.cuda.max_memory_allocated(device) / 2**30
                        if device.type == "cuda" else 0.0)

            if ema is not None:
                eval_model.load_state_dict(ema.shadow)
            dev = evaluate(eval_model, dev_clean, dev_noisy, device, pool, objective)
            sched.step(dev["loss"])
            if args.select == "score":
                # Clean preservation: the same model run on the clean dev inputs.
                devc = evaluate(eval_model, dev_clean, dev_clean, device, pool, objective)
                dev["clean_quality"] = devc["quality"]
                dev["clean_max_peak"] = devc["max_peak"]
                dev["score"] = leaderboard(dev["quality"], devc["quality"])
                criterion = dev["score"]
            else:
                criterion = dev["quality"]
            improved = criterion > best
            if improved:
                best, stale = criterion, 0
                weights = {k: v.detach().cpu().contiguous()
                           for k, v in eval_model.state_dict().items()}
                atomic_write(args.run / "model.safetensors", lambda p: save_file(weights, str(p)))
            else:
                stale += 1

            record = {
                "epoch": epoch, "train_loss": float(np.mean(losses)),
                **{f"train_{k}": float(np.mean([t[k] for t in terms])) for k in terms[0]},
                "lr": optim.param_groups[0]["lr"], "train_seconds": train_seconds,
                "epoch_seconds": time.time() - t_epoch, "peak_train_gib": peak_gib,
                **{f"dev_{k}": v for k, v in dev.items()}, "best": improved,
            }
            history.append(record)
            # Rewritten from the checkpointed history, so a resumed epoch is never duplicated.
            atomic_write(args.run / "history.jsonl", lambda p: p.write_text(
                "".join(json.dumps(h) + "\n" for h in history)))
            print(f"epoch {epoch:3d}  train {record['train_loss']:7.3f}  dev {dev['loss']:7.3f}  "
                  f"PESQ {dev['pesq']:.3f}  STOI {dev['stoi']:.4f}  SI-SDR {dev['si_sdr']:6.2f}  "
                  f"A {dev['quality']:.4f}"
                  + (f"  Aclean {dev['clean_quality']:.4f}  score {dev['score']:.2f}"
                     if args.select == "score" else "")
                  + f"{' *' if improved else '  '}  lr {record['lr']:.1e}  "
                  f"peak {dev['max_peak']:.3f}  "
                  f"{record['epoch_seconds']:.0f}s  {peak_gib:.1f} GiB", flush=True)

            state = {
                "model": model.state_dict(), "optim": optim.state_dict(),
                "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "epoch": epoch, "best": best,
                "stale": stale, "history": history,
                "ema": ema.shadow if ema is not None else None,
                "ema_steps": ema.steps if ema is not None else 0,
            }
            atomic_write(resume, lambda p: torch.save(state, p))
            if stale >= args.early_stop:
                print(f"early stop: no dev A improvement for {stale} epochs", flush=True)
                break

    gpu_hours = sum(h["epoch_seconds"] for h in history) / 3600
    label = "dev score" if args.select == "score" else "dev A"
    print(f"best {label} = {best:.4f}; {gpu_hours:.2f} GPU-hours over {len(history)} epochs")


if __name__ == "__main__":
    main()