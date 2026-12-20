"""Render synthetic data with the research PyTorch checkpoint, without a native runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from stemgenrt import stem_balance_export
from stemgenrt.fused_specialists import verify_bundle


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def signal():
    # Nonsymmetric channels, onsets at both sides of hop boundaries, silence,
    # quiet tails and a partial last hop. The final silent hop drains synthesis.
    t = np.arange(128 * 96 + 73, dtype=np.float64) * (2 * np.pi / 44100)
    mix = np.stack([
        .19 * np.sin(64 * t) + .05 * np.sin(2111 * t),
        .17 * np.cos(77 * t) - .08 * np.cos(3097 * t),
    ])
    mix[:, :256] = 0
    mix[0, [0, 127, 256, 513, -1]] = [.3, -.45, .72, -.55, .2]
    mix[1, [1, 128, 255, 512, -2]] = [-.4, .63, -.32, .74, -.3]
    mix[:, 3000:4900] = 1.e-6 * mix[:, 3000:4900]
    mix[:, 4900:9300] = 0
    return mix.astype("<f4")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ids = json.loads((Path(__file__).resolve().parents[1] / "model.json").read_text())
    plan = args.experiment / "experiment-plan.json"
    records = args.experiment / "records"
    if digest(plan) != ids["plan"] or digest(records / "endpoint.json") != ids["endpoint"]:
        raise ValueError("Unexpected training run")
    verify_bundle(args.native, ids["manifest"])
    model = stem_balance_export.load_fitted(json.loads(plan.read_bytes()), records, ids["plan"], "balance")
    if model.training or any(p.requires_grad or p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Frozen CPU reference required")
    if model.graph_alignment_samples != 127 or model.algorithmic_latency_samples != 255:
        raise ValueError("Unexpected timing")
    raw = signal()
    x = torch.from_numpy(np.pad(raw, ((0, 0), (0, -raw.shape[1] % 128 + 128)))).unsqueeze(0)
    state = model.initial_state(1)
    if len(state) != 15 or sum(a.numel() for a in state) != 30688:
        raise ValueError("Unexpected recurrent state")
    rows = []
    for block in x.split(128, dim=-1):
        row, state = model.process_inline(block.contiguous(), *state)
        if tuple(row.shape) != (1, 4, 2, 128) or not torch.isfinite(row).all():
            raise ValueError("Invalid reference waveforms")
        rows.append(row[0])
    y = torch.cat(rows, dim=-1)
    expected = torch.nn.functional.pad(x[0], (127, 0))[:, :x.size(-1)]
    torch.testing.assert_close(y.sum(0), expected, atol=1e-6, rtol=1e-5)
    dst = args.destination
    dst.mkdir(parents=True, exist_ok=True)
    binary = dst / "balanced-pytorch.bin"
    with binary.open("xb") as handle:
        for array in (x[0], y):
            handle.write(array.numpy().astype("<f4", copy=False).tobytes())
    info = dict(format="little-endian-f32", input=list(x.shape[1:]), output=list(y.shape),
                original_frames=raw.shape[1], order=["drums", "bass", "vocals", "other"],
                checkpoint=ids["checkpoint"], source=ids["source"], pytorch=str(torch.__version__),
                manifest=ids["manifest"], sha256=digest(binary))
    with (dst / "balanced-pytorch.json").open("x") as handle:
        handle.write(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print("Verified PyTorch reference", info["input"], info["output"], info["sha256"])


if __name__ == "__main__":
    main()
