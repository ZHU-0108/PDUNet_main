import argparse
import re
from pathlib import Path


def last_or_none(items):
    return items[-1] if items else None


def fmt_float(value, digits=6):
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--pred_len", required=True)
    parser.add_argument("--k", required=True)
    parser.add_argument("--r", required=True)
    parser.add_argument("--sw", required=True)
    parser.add_argument("--lr", required=True)
    parser.add_argument("--bs", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--d_model", required=True)
    parser.add_argument("--d_ff", required=True)
    parser.add_argument("--patch_len", required=True)
    parser.add_argument("--stride", required=True)
    parser.add_argument("--struct", required=True)
    parser.add_argument("--stage_grad", required=True)
    parser.add_argument("--started_at", required=True)
    parser.add_argument("--ended_at", required=True)
    args = parser.parse_args()

    text = Path(args.log).read_text(errors="replace")

    epoch_re = re.compile(
        r"Epoch: (?P<epoch>\d+), Steps: (?P<steps>\d+) \| Train Loss: (?P<train>[0-9.eE+-]+) "
        r"Vali Loss: (?P<val>[0-9.eE+-]+) Test Loss: (?P<test>[0-9.eE+-]+)"
    )
    time_re = re.compile(r"Epoch: (?P<epoch>\d+) cost time: (?P<time>[0-9.eE+-]+)")
    param_re = re.compile(r"PDUNet total parameters: (?P<params>[0-9.eE+-]+) M")
    metric_re = re.compile(r"mse:(?P<mse>[0-9.eE+-]+), mae:(?P<mae>[0-9.eE+-]+), rse:(?P<rse>[0-9.eE+-]+)")

    times = {int(m.group("epoch")): float(m.group("time")) for m in time_re.finditer(text)}
    epochs = []
    for m in epoch_re.finditer(text):
        epoch = int(m.group("epoch"))
        epochs.append(
            {
                "epoch": epoch,
                "steps": int(m.group("steps")),
                "train": float(m.group("train")),
                "val": float(m.group("val")),
                "test": float(m.group("test")),
                "time": times.get(epoch),
            }
        )

    last_epoch = last_or_none(epochs)
    best_epoch = min(epochs, key=lambda x: x["val"]) if epochs else None
    valid_times = [x["time"] for x in epochs if x["time"] is not None]
    avg_time = sum(valid_times) / len(valid_times) if valid_times else None
    params = last_or_none([float(x) for x in param_re.findall(text)])
    metrics = last_or_none(metric_re.findall(text))
    mse, mae, rse = (map(float, metrics) if metrics else (None, None, None))
    early_stop = "Yes" if "Early stopping" in text else "No"

    interesting = []
    for line in text.splitlines():
        if (
            "cost time" in line
            or "PDUNet total parameters" in line
            or "Train Loss:" in line
            or "EarlyStopping" in line
            or "Early stopping" in line
            or line.startswith("mse:")
        ):
            interesting.append(line)
    tail_trace = interesting[-12:]
    if not tail_trace or args.status.startswith("FAILED"):
        tail_trace = text.splitlines()[-30:]

    print("=" * 88)
    print(f"Run        : {args.run_name}")
    print(f"Status     : {args.status}")
    print(f"Time       : {args.started_at} -> {args.ended_at}")
    print(f"Dataset    : {args.dataset} ({args.data_path})")
    print(f"Config     : pred={args.pred_len}, k={args.k}, r={args.r}, sw={args.sw}, lr={args.lr}, bs={args.bs}, seed={args.seed}")
    print(f"Loss       : struct={args.struct}, stage_grad={args.stage_grad}")
    print(f"Model      : d_model={args.d_model}, d_ff={args.d_ff}, patch_len={args.patch_len}, stride={args.stride}")
    print(f"GPU        : {args.gpu}")
    print("")
    print("Metrics")
    print(f"  Final MSE      : {fmt_float(mse)}")
    print(f"  Final MAE      : {fmt_float(mae)}")
    print(f"  Final RSE      : {fmt_float(rse)}")
    print(f"  Best Val       : {fmt_float(best_epoch['val']) if best_epoch else 'NA'}")
    print(f"  Test@BestVal   : {fmt_float(best_epoch['test']) if best_epoch else 'NA'}")
    print(f"  Best Epoch     : {best_epoch['epoch'] if best_epoch else 'NA'}")
    print(f"  Epochs Ran     : {len(epochs)}")
    print(f"  Early Stop     : {early_stop}")
    print("")
    print("Efficiency")
    print(f"  Params         : {fmt_float(params, 2)} M")
    print(f"  Avg Epoch Time : {fmt_float(avg_time, 2)} s")
    print(f"  Last Epoch Time: {fmt_float(last_epoch['time'], 2) if last_epoch else 'NA'} s")
    print(f"  Steps/Epoch    : {last_epoch['steps'] if last_epoch else 'NA'}")
    print("")
    print("Last Training State")
    print(f"  Train Loss     : {fmt_float(last_epoch['train']) if last_epoch else 'NA'}")
    print(f"  Val Loss       : {fmt_float(last_epoch['val']) if last_epoch else 'NA'}")
    print(f"  Test Loss      : {fmt_float(last_epoch['test']) if last_epoch else 'NA'}")
    print("")
    print("Trace Tail")
    for line in tail_trace:
        print(f"  {line}")
    print("=" * 88)
    print("")


if __name__ == "__main__":
    main()
