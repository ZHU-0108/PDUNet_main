import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.data_factory import data_provider
from models import PDUnet
from utils.metrics import metric


def build_parser():
    parser = argparse.ArgumentParser(description="Export PDUNet stage-wise refinement metrics.")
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
    parser.add_argument("--enc_in", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./revision_outputs/stage_refinement")
    parser.add_argument("--save_examples", type=int, default=4)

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
    return parser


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
        return_stage_outputs=1,
        use_struct_loss=1,
        use_stage_grad=0,
    )


def mae_mse_sum(pred, true):
    diff = pred - true
    return np.abs(diff).sum(), np.square(diff).sum(), diff.size


def main():
    args = build_parser().parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    _, loader = data_provider(args, "test")
    model = PDUnet.Model(build_config(args)).to(device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    stage_stats = [{"full_abs": 0.0, "full_sq": 0.0, "full_n": 0, "hist_abs": 0.0, "hist_sq": 0.0, "hist_n": 0, "fut_abs": 0.0, "fut_sq": 0.0, "fut_n": 0} for _ in range(args.k)]
    final_preds, final_trues = [], []
    examples = []

    with torch.no_grad():
        for batch_idx, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(loader):
            if args.max_batches and batch_idx >= args.max_batches:
                break
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len :, :]).float()
            dec_inp = torch.cat([batch_y[:, : args.label_len, :], dec_inp], dim=1).float().to(device)
            outputs, x_list = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            f_dim = -1 if args.features == "MS" else 0
            true_fut = batch_y[:, -args.pred_len :, f_dim:].detach().cpu().numpy()
            pred_fut = outputs[:, -args.pred_len :, f_dim:].detach().cpu().numpy()
            final_preds.append(pred_fut)
            final_trues.append(true_fut)

            full_target = torch.cat((batch_x.permute(0, 2, 1), batch_y[:, -args.pred_len :, :].permute(0, 2, 1)), dim=-1)
            full_target_np = full_target.detach().cpu().numpy()
            hist_target_np = batch_x.permute(0, 2, 1).detach().cpu().numpy()
            fut_target_np = batch_y[:, -args.pred_len :, :].permute(0, 2, 1).detach().cpu().numpy()

            for k, x_stage in enumerate(x_list):
                x_np = x_stage.detach().cpu().numpy()
                vals = mae_mse_sum(x_np, full_target_np)
                stage_stats[k]["full_abs"] += vals[0]
                stage_stats[k]["full_sq"] += vals[1]
                stage_stats[k]["full_n"] += vals[2]
                vals = mae_mse_sum(x_np[:, :, : args.seq_len], hist_target_np)
                stage_stats[k]["hist_abs"] += vals[0]
                stage_stats[k]["hist_sq"] += vals[1]
                stage_stats[k]["hist_n"] += vals[2]
                vals = mae_mse_sum(x_np[:, :, args.seq_len :], fut_target_np)
                stage_stats[k]["fut_abs"] += vals[0]
                stage_stats[k]["fut_sq"] += vals[1]
                stage_stats[k]["fut_n"] += vals[2]

            if len(examples) < args.save_examples:
                examples.append(
                    {
                        "history": batch_x[0].detach().cpu().numpy(),
                        "true": true_fut[0],
                        "pred": pred_fut[0],
                        "stages": np.stack([x.detach().cpu().numpy()[0] for x in x_list], axis=0),
                    }
                )

    final_preds = np.concatenate(final_preds, axis=0)
    final_trues = np.concatenate(final_trues, axis=0)
    mae, mse, rmse, mape, mspe, rse, corr = metric(final_preds, final_trues)

    stages = []
    for i, s in enumerate(stage_stats, start=1):
        stages.append(
            {
                "stage": i,
                "full_mae": s["full_abs"] / max(s["full_n"], 1),
                "full_mse": s["full_sq"] / max(s["full_n"], 1),
                "hist_mae": s["hist_abs"] / max(s["hist_n"], 1),
                "hist_mse": s["hist_sq"] / max(s["hist_n"], 1),
                "future_mae": s["fut_abs"] / max(s["fut_n"], 1),
                "future_mse": s["fut_sq"] / max(s["fut_n"], 1),
            }
        )

    row = {
        "model": "PDUNet",
        "data": args.data,
        "data_path": args.data_path,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "final_mse": float(mse),
        "final_mae": float(mae),
        "final_rmse": float(rmse),
        "final_mape": float(mape),
        "final_mspe": float(mspe),
        "final_rse": float(rse),
        "final_corr": float(np.mean(corr)),
        "stages": stages,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    dataset_tag = Path(args.data_path).stem
    tag = f"{dataset_tag}_sl{args.seq_len}_pl{args.pred_len}"
    with open(os.path.join(args.output_dir, f"{tag}.json"), "w") as f:
        json.dump(row, f, indent=2)
    if examples:
        np.savez_compressed(
            os.path.join(args.output_dir, f"{tag}_examples.npz"),
            history=np.stack([e["history"] for e in examples]),
            true=np.stack([e["true"] for e in examples]),
            pred=np.stack([e["pred"] for e in examples]),
            stages=np.stack([e["stages"] for e in examples]),
        )
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
