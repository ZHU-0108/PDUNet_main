import argparse
import re
from pathlib import Path


def last_or_none(items):
    return items[-1] if items else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--dataset", required=True)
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
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()

    text = Path(args.log).read_text(errors="replace")
    metric_re = re.compile(r"mse:(?P<mse>[0-9.eE+-]+), mae:(?P<mae>[0-9.eE+-]+), rse:(?P<rse>[0-9.eE+-]+)")
    epoch_re = re.compile(
        r"Epoch: (?P<epoch>\d+), Steps: (?P<steps>\d+) \| Train Loss: (?P<train>[0-9.eE+-]+) "
        r"Vali Loss: (?P<val>[0-9.eE+-]+) Test Loss: (?P<test>[0-9.eE+-]+)"
    )
    time_re = re.compile(r"Epoch: (?P<epoch>\d+) cost time: (?P<time>[0-9.eE+-]+)")
    param_re = re.compile(r"PDUNet total parameters: (?P<params>[0-9.eE+-]+) M")

    metrics = last_or_none(metric_re.findall(text))
    mse, mae, rse = metrics if metrics else ("NA", "NA", "NA")
    epochs = list(epoch_re.finditer(text))
    times = [float(m.group("time")) for m in time_re.finditer(text)]
    params = last_or_none(param_re.findall(text)) or "NA"
    best_val = "NA"
    test_at_best = "NA"
    best_epoch = "NA"
    if epochs:
        rows = []
        for m in epochs:
            rows.append(
                (
                    int(m.group("epoch")),
                    int(m.group("steps")),
                    float(m.group("train")),
                    float(m.group("val")),
                    float(m.group("test")),
                )
            )
        best = min(rows, key=lambda row: row[3])
        best_epoch, steps, train, best_val, test_at_best = best

    avg_epoch_time = f"{sum(times) / len(times):.4f}" if times else "NA"
    epochs_ran = str(len(epochs))
    steps_per_epoch = str(rows[-1][1]) if epochs else "NA"
    train_ms_per_iter = "NA"
    if times and epochs:
        train_ms_per_iter = f"{(sum(times) / len(times)) / rows[-1][1] * 1000:.4f}"
    early_stop = "1" if "Early stopping" in text else "0"

    values = [
        args.dataset,
        args.run_name,
        args.status,
        args.attempt,
        args.pred_len,
        args.k,
        args.r,
        args.sw,
        args.lr,
        args.bs,
        args.seed,
        args.gpu,
        args.d_model,
        args.d_ff,
        args.patch_len,
        args.stride,
        str(mse),
        str(mae),
        str(rse),
        str(best_val),
        str(test_at_best),
        str(best_epoch),
        epochs_ran,
        early_stop,
        str(params),
        avg_epoch_time,
        steps_per_epoch,
        train_ms_per_iter,
        args.log,
    ]
    print("\t".join(values))


if __name__ == "__main__":
    main()
