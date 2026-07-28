# PDUNet

This repository contains the core implementation of PDUNet for multivariate time-series forecasting. The code includes the model, data pipeline, training/testing entry, paper experiment configurations, and lightweight analysis tools.

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

The original experiments used PyTorch 1.11.0. Newer PyTorch versions may also work, but exact numerical reproduction is not guaranteed.

## Data

Create a data directory:

```bash
mkdir -p data
```

Place the forecasting datasets under `./data`. The provided configuration files in `configs_paper/` expect dataset paths such as:

- `ETTh1.csv`
- `ETTh2.csv`
- `ETTm1.csv`
- `ETTm2.csv`
- `weather.csv`
- `electricity.csv`
- `exchange_rate.csv`
- `solar_AL.txt`
- `PEMS03.npz`
- `PEMS04.npz`
- `PEMS07.npz`
- `PEMS08.npz`

If your data layout is different, update `DATA_PATH` in the corresponding `configs_paper/*.conf` file.

## Quick Start

Run a single configuration:

```bash
GPU_IDS="0" bash tools/run_dataset_queue.sh configs_paper/ETTm2.conf
```

Run several paper configurations:

```bash
GPU_IDS="0" DATASETS="ETTm1 ETTm2 weather" bash run_paper_ltsf_all.sh
```

The scripts will create result folders locally according to the `RESULT_DIR` value in each config file.

## Direct Training Command

Example for ETTm2 with prediction length 96:

```bash
python run_longExp.py \
  --is_training 1 \
  --model_id ETTm2_96_96 \
  --model PDUNet \
  --data ETTm2 \
  --root_path ./data \
  --data_path ETTm2.csv \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 7 \
  --d_model_c 7 \
  --r 128 \
  --k 2 \
  --d_model 64 \
  --d_ff 128 \
  --patch_len 8 \
  --stride 4 \
  --stage_loss_weight 0.01 \
  --train_epochs 30 \
  --patience 5 \
  --batch_size 128 \
  --learning_rate 0.00025 \
  --itr 1
```

## Tools

- `tools/run_dataset_queue.sh`: run all candidate settings in a config file.
- `tools/format_pdunet_result.py`: format a training log into a readable record.
- `tools/extract_pdunet_summary.py`: extract compact summary rows from logs.
- `tools/profile_efficiency.py`: profile parameter count, FLOPs, latency, and memory.
- `tools/export_stage_refinement.py`: export intermediate stage predictions for visualization.
- `tools/eval_repeat_last.py`: evaluate the repeat-last baseline.

## Notes

This public version intentionally excludes checkpoints, generated outputs, private machine paths, temporary revision files, and large experiment result folders.

