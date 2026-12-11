"""Parameter count, MACs per second of audio, and timing for the submitted enhancer.

  python measure_model.py --submission cli/submission --device cuda --dev-noisy data/dev/noisy

MAC convention: multiply-accumulates of Conv2d, ConvTranspose2d, Linear and LSTM
layers for one second of 16 kHz audio. STFT/iSTFT, BatchNorm, PReLU and the mask
are not counted. Timing: model.enhance on one [1,T] waveform, 3 warm-up runs,
then the median of 20 runs; RTF = processing seconds / audio seconds.
"""
import argparse, importlib.util, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

SR = 16_000

def load(sub, device):
    spec = importlib.util.spec_from_file_location("sub_model", Path(sub) / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    model = mod.build_enhancer(SR)
    model.load_state_dict(load_file(str(Path(sub) / "model.safetensors")))
    return model.to(device).eval()

def count_macs(model, seconds=1.0):
    macs = {"conv": 0, "convT": 0, "linear": 0, "lstm": 0}
    def conv(m, i, o): macs["conv"] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def convT(m, i, o): macs["convT"] += i[0].numel() * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
    def lin(m, i, o): macs["linear"] += o.numel() * m.in_features
    def lstm(m, i, o):
        steps = i[0].shape[0] * (i[0].shape[1] if i[0].dim() == 3 else 1)
        dirs = 2 if m.bidirectional else 1
        H = m.hidden_size
        for layer in range(m.num_layers):
            I = m.input_size if layer == 0 else H * dirs
            macs["lstm"] += steps * dirs * 4 * H * (I + H)
    hooks = []
    for mod in model.modules():
        f = {nn.Conv2d: conv, nn.ConvTranspose2d: convT, nn.Linear: lin, nn.LSTM: lstm}.get(type(mod))
        if f: hooks.append(mod.register_forward_hook(f))
    x = torch.zeros(1, int(SR * seconds), device=next(model.parameters()).device)
    with torch.no_grad(): model.enhance(x, SR)
    for h in hooks: h.remove()
    return macs

def time_enhance(model, seconds, device, runs=20, warmup=3):
    g = torch.Generator().manual_seed(0)
    x = (0.1 * torch.randn(1, int(SR * seconds), generator=g)).to(device)
    ts = []
    with torch.no_grad():
        for k in range(warmup + runs):
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); model.enhance(x, SR)
            if device == "cuda": torch.cuda.synchronize()
            if k >= warmup: ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    return med, med / seconds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="cli/submission")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--runs", type=int, default=20)
    a = ap.parse_args()
    model = load(a.submission, a.device)
    n = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n:,}")
    macs = count_macs(model)
    print("GMACs per second of audio:", f"{sum(macs.values())/1e9:.3f}",
          {k: f"{v/1e9:.3f}" for k, v in macs.items()})
    print(f"device: {a.device} {torch.cuda.get_device_name() if a.device == 'cuda' else ''}")
    print(f"torch {torch.__version__}")
    for s in (1.0, 3.0, 10.0):
        if a.device == "cuda": torch.cuda.reset_peak_memory_stats()
        lat, rtf = time_enhance(model, s, a.device, a.runs)
        mem = f", peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB" if a.device == "cuda" else ""
        print(f"{s:>5.1f} s input: latency {lat*1000:.1f} ms, RTF {rtf:.4f}{mem}")

if __name__ == "__main__":
    main()
