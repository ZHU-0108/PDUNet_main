import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import PDUnet


def add_args(parser):
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--enc_in", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./revision_outputs/efficiency")

    parser.add_argument("--r", type=int, default=128)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--d_model_c", type=int, default=7)
    parser.add_argument("--d_ff", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--patch_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fc_dropout", type=float, default=0.25)
    parser.add_argument("--head_dropout", type=float, default=0.0)
    parser.add_argument("--pre_norm", type=bool, default=True)


def build_config(args):
    return SimpleNamespace(
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        enc_in=args.enc_in,
        r=args.r,
        k=args.k,
        d_model_c=args.d_model_c,
        d_ff=args.d_ff,
        d_model=args.d_model,
        patch_len=args.patch_len,
        stride=args.stride,
        dropout=args.dropout,
        fc_dropout=args.fc_dropout,
        head_dropout=args.head_dropout,
        pre_norm=args.pre_norm,
        return_stage_outputs=0,
        use_struct_loss=0,
        use_stage_grad=0,
    )


def append_csv(path, row):
    import csv

    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Profile PDUNet efficiency.")
    add_args(parser)
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model = PDUnet.Model(build_config(args)).to(device).eval()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)

    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(args.batch_size, args.seq_len, args.enc_in, device=device)
    x_mark = torch.zeros(args.batch_size, args.seq_len, 4, device=device)
    dec_inp = torch.zeros(args.batch_size, args.label_len + args.pred_len, args.enc_in, device=device)
    y_mark = torch.zeros(args.batch_size, args.label_len + args.pred_len, 4, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(args.warmup):
            model(x, x_mark, dec_inp, y_mark)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(args.runs):
            start = time.perf_counter()
            model(x, x_mark, dec_inp, y_mark)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)

    row = {
        "model": "PDUNet",
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "enc_in": args.enc_in,
        "batch_size": args.batch_size,
        "params": int(params),
        "params_m": params / 1e6,
        "latency_ms_mean": float(np.mean(times)),
        "latency_ms_std": float(np.std(times)),
        "latency_ms_p50": float(np.percentile(times, 50)),
        "latency_ms_p90": float(np.percentile(times, 90)),
        "peak_memory_mb": float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0,
        "device": str(device),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    tag = f"PDUNet_sl{args.seq_len}_pl{args.pred_len}_c{args.enc_in}_bs{args.batch_size}"
    with open(os.path.join(args.output_dir, f"{tag}.json"), "w") as f:
        json.dump(row, f, indent=2)
    append_csv(os.path.join(args.output_dir, "summary.csv"), row)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
