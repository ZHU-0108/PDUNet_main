import argparse
import copy
import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.data_factory import data_provider
from models import PDUnet


DATASETS = {
    "ETTh1": dict(group="ETT", data="ETTh1", data_path="ETTh1.csv", enc_in=7, batch_size=16),
    "ETTh2": dict(group="ETT", data="ETTh2", data_path="ETTh2.csv", enc_in=7, batch_size=16),
    "ETTm1": dict(group="ETT", data="ETTm1", data_path="ETTm1.csv", enc_in=7, batch_size=16),
    "ETTm2": dict(group="ETT", data="ETTm2", data_path="ETTm2.csv", enc_in=7, batch_size=16),
    "Electricity": dict(group="Electricity", data="custom", data_path="electricity.csv", enc_in=321, batch_size=16),
    "Exchange": dict(group="Exchange", data="custom", data_path="exchange_rate/exchange_rate.csv", enc_in=8, batch_size=16),
    "Weather": dict(group="Weather", data="custom", data_path="weather.csv", enc_in=21, batch_size=16),
    "Solar": dict(group="Solar", data="Solar", data_path="Solar/solar_AL.txt", enc_in=137, batch_size=16),
    "PEMS07": dict(group="PEMS07", data="PEMS", data_path="PEMS/PEMS07.npz", enc_in=883, batch_size=16),
}


def make_args(base, dataset, info, use_struct_loss):
    return SimpleNamespace(
        random_seed=2021,
        is_training=1,
        model_id=dataset,
        model="PDUNet",
        data=info["data"],
        root_path=base.root_path,
        data_path=info["data_path"],
        features="M",
        target="OT",
        freq="h",
        checkpoints="./checkpoints/",
        seq_len=base.seq_len,
        label_len=base.label_len,
        pred_len=base.pred_len,
        c_dropout=0.1,
        t_dropout=0.1,
        fc_dropout=0.25,
        head_dropout=0.0,
        dropout=0.1,
        pre_norm=True,
        r=base.r,
        k=base.k,
        alphe=0.1,
        stage_loss_weight=base.stage_loss_weight,
        use_struct_loss=1 if use_struct_loss else 0,
        use_stage_grad=1 if use_struct_loss else 0,
        return_stage_outputs=0,
        train_epochs=1,
        batch_size=info.get("batch_size", base.batch_size),
        learning_rate=base.learning_rate,
        enc_in=info["enc_in"],
        d_model_c=info["enc_in"],
        d_ff=base.d_ff,
        d_model=base.d_model,
        patch_len=base.patch_len,
        stride=base.stride,
        padding_patch="end",
        revin=1,
        affine=0,
        subtract_last=0,
        decomposition=0,
        kernel_size=25,
        individual=0,
        embed_type=0,
        sparse_in=137,
        ratio=2,
        dec_in=info["enc_in"],
        c_out=info["enc_in"],
        n_heads=8,
        e_layers=2,
        d_layers=1,
        moving_avg=25,
        factor=1,
        distil=True,
        embed="timeF",
        activation="gelu",
        output_attention=False,
        do_predict=False,
        num_workers=0,
        itr=1,
        patience=1,
        des="efficiency",
        loss="mse",
        lradj="type3",
        pct_start=0.3,
        use_amp=False,
        use_gpu=True,
        gpu=0,
        use_multi_gpu=False,
        devices="0,1,2,3",
        test_flop=False,
    )


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_memory_gb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 3)


def reset_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_batch(args, device):
    _, loader = data_provider(args, "train")
    batch_x, batch_y, batch_x_mark, batch_y_mark = next(iter(loader))
    return (
        batch_x.float().to(device),
        batch_y.float().to(device),
        batch_x_mark.float().to(device),
        batch_y_mark.float().to(device),
    )


def forward_loss(model, args, batch, criterion, use_struct_loss):
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float()
    outputs, stage_outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    outputs = outputs[:, -args.pred_len:, :]
    target = batch_y[:, -args.pred_len:, :]
    loss = criterion(outputs, target)
    if use_struct_loss and stage_outputs:
        stage_target = torch.cat((batch_x.permute(0, 2, 1), target.permute(0, 2, 1)), dim=-1)
        stage_loss = 0.0
        for stage in stage_outputs:
            stage_loss = stage_loss + criterion(stage, stage_target)
        loss = loss + args.stage_loss_weight * stage_loss
    return loss


def time_training(model, args, batch, iters, warmup, use_struct_loss):
    model.train()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        loss = forward_loss(model, args, batch, criterion, use_struct_loss)
        loss.backward()
        optimizer.step()
    sync()
    reset_memory()
    start = time.perf_counter()
    for _ in range(iters):
        optimizer.zero_grad(set_to_none=True)
        loss = forward_loss(model, args, batch, criterion, use_struct_loss)
        loss.backward()
        optimizer.step()
    sync()
    elapsed = time.perf_counter() - start
    return elapsed / iters * 1000.0, peak_memory_gb()


def time_inference(model, args, batch, iters, warmup):
    model.eval()
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float()
    with torch.no_grad():
        for _ in range(warmup):
            model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        sync()
        reset_memory()
        start = time.perf_counter()
        for _ in range(iters):
            model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        sync()
    elapsed = time.perf_counter() - start
    return elapsed / iters * 1000.0, peak_memory_gb()


def profile_flops(model, batch, args):
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float()
    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(
            activities=activities,
            with_flops=True,
            record_shapes=True,
        ) as prof:
            with torch.no_grad():
                model.eval()
                model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        flops = sum((evt.flops or 0) for evt in prof.key_averages())
        # PyTorch profiler reports FLOPs for common matmul/conv ops only.
        # Custom selective-scan/state-space kernels may be under-counted.
        return flops if flops else None
    except Exception:
        return None


def fmt_flops(value):
    if value is None:
        return "-"
    if value >= 1e9:
        return f"{value / 1e9:.2f}G"
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if value >= 1e3:
        return f"{value / 1e3:.2f}K"
    return f"{value:.0f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Exchange", "Weather", "Solar", "PEMS07"])
    parser.add_argument("--root_path", default="./data")
    parser.add_argument("--out", default="pdunet_results_paper/pdunet_efficiency_benchmark.tsv")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--label_len", type=int, default=48)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--r", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--d_ff", type=int, default=128)
    parser.add_argument("--patch_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=0.00025)
    parser.add_argument("--stage_loss_weight", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--flops", action="store_true")
    base = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for dataset in base.datasets:
        if dataset not in DATASETS:
            print(f"skip unknown dataset: {dataset}")
            continue
        info = DATASETS[dataset]
        args_core = make_args(base, dataset, info, use_struct_loss=False)
        args_core.dataset = dataset
        try:
            batch = get_batch(args_core, device)
            model = PDUnet.Model(args_core).float().to(device)
            params_m = sum(p.numel() for p in model.parameters()) / 1e6
            flops = profile_flops(model, batch, args_core) if base.flops else None
            train_core_ms, train_core_mem = time_training(model, args_core, batch, base.iters, base.warmup, False)
            infer_ms, infer_mem = time_inference(model, args_core, batch, base.iters, base.warmup)

            args_full = make_args(base, dataset, info, use_struct_loss=True)
            args_full.dataset = dataset
            model_full = PDUnet.Model(args_full).float().to(device)
            train_full_ms, train_full_mem = time_training(model_full, args_full, batch, base.iters, base.warmup, True)

            rows.append({
                "Dataset": info["group"],
                "Detail": dataset,
                "Method": "PDUNet",
                "Params": f"{params_m:.2f}M",
                "FLOPs": fmt_flops(flops),
                "T.T.": f"{train_core_ms:.2f} ms/iter",
                "T.T.full": f"{train_full_ms:.2f} ms/iter",
                "T.M.": f"{train_core_mem:.2f} GB",
                "T.M.full": f"{train_full_mem:.2f} GB",
                "I.T.": f"{infer_ms:.2f} ms/iter",
                "I.M.": f"{infer_mem:.2f} GB",
                "Config": f"k={base.k},r={base.r},dm={base.d_model},dff={base.d_ff},patch={base.patch_len},stride={base.stride},bs={info.get('batch_size', base.batch_size)}",
            })
            print(f"done {dataset}: params={params_m:.2f}M, train={train_core_ms:.2f} ms/iter, infer={infer_ms:.2f} ms/iter")
        except Exception as exc:
            rows.append({
                "Dataset": info["group"],
                "Detail": dataset,
                "Method": "PDUNet",
                "Params": "-",
                "FLOPs": "-",
                "T.T.": "-",
                "T.T.full": "-",
                "T.M.": "-",
                "T.M.full": "-",
                "I.T.": "-",
                "I.M.": "-",
                "Config": f"FAILED: {exc}",
            })
            print(f"failed {dataset}: {exc}")

    out = Path(base.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out}")
    print("")
    for row in rows:
        print(" | ".join(str(row[k]) for k in ["Dataset", "Detail", "Method", "Params", "FLOPs", "T.T.", "T.M.", "I.T.", "I.M."]))


if __name__ == "__main__":
    main()
