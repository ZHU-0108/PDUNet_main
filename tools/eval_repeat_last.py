import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.data_factory import data_provider
from utils.metrics import metric


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate repeat-last baseline.")
    parser.add_argument("--root_path", type=str, default="./data")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--features", type=str, default="M")
    parser.add_argument("--target", type=str, default="OT")
    parser.add_argument("--freq", type=str, default="h")
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./revision_outputs/repeat_last")
    parser.add_argument("--save_arrays", action="store_true")
    return parser


def evaluate(args):
    _, loader = data_provider(args, "test")
    preds, trues = [], []
    for batch_x, batch_y, _, _ in loader:
        batch_x = batch_x.float().numpy()
        batch_y = batch_y.float().numpy()
        f_dim = -1 if args.features == "MS" else 0
        true = batch_y[:, -args.pred_len :, f_dim:]
        pred = np.repeat(batch_x[:, -1:, f_dim:], args.pred_len, axis=1)
        preds.append(pred)
        trues.append(true)

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
    return {
        "model": "RepeatLast",
        "data": args.data,
        "data_path": args.data_path,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "samples": int(preds.shape[0]),
        "channels": int(preds.shape[-1]),
        "mse": float(mse),
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "mspe": float(mspe),
        "rse": float(rse),
        "corr": float(np.mean(corr)),
    }, preds, trues


def append_csv(path, row):
    import csv

    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    row, preds, trues = evaluate(args)
    dataset_tag = Path(args.data_path).stem
    tag = f"{dataset_tag}_sl{args.seq_len}_pl{args.pred_len}"
    json_path = os.path.join(args.output_dir, f"{tag}.json")
    with open(json_path, "w") as f:
        json.dump(row, f, indent=2)
    append_csv(os.path.join(args.output_dir, "summary.csv"), row)
    if args.save_arrays:
        np.savez_compressed(os.path.join(args.output_dir, f"{tag}.npz"), pred=preds, true=trues)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
