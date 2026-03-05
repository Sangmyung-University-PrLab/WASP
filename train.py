# train.py
import argparse
import os
import pandas as pd
from trainer import integrated_training
import random
import torch
import numpy as np
import torch.backends.cudnn as cudnn

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train model using experiment settings from a CSV file."
    )
    parser.add_argument(
        "--exp_csv",
        type=str,
        default="experiments.csv",
        help="Path to the experiments CSV file (default: experiments.csv)",
    )
    parser.add_argument(
        "--exp_id",
        type=int,
        required=False,
        default=1,
        help="Experiment ID (row index) in the CSV file to run",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="pd_vs_hc",
        help="Mode for the experiment (options: pd_vs_dd, pd_vs_hc, all)",
    )
    parser.add_argument(
        "--root",
        type=str,
        default="./results",
        help="Root directory for outputs and checkpoints (default: ./results)",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=500,
        help="Number of training epochs (default: 10)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of workers for data loading (default: 4)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=12,
        help="Batch size for training (default: 32)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="Learning rate for the optimizer (default: 0.001)",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay for the optimizer (default: 0.0001)",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=112,
        help="MTF image size (default: 112)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Enable deterministic mode for reproducibility",
    )
    parser.add_argument(
        "--non_deterministic",
        dest="deterministic",
        action="store_false",
        help="Disable deterministic mode for faster but non-reproducible runs",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Dataset root path. If set, exported to WASP_DATA_ROOT.",
    )
    parser.add_argument(
        "--cv_splits",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--start_fold",
        type=int,
        default=1,
        help="1-based fold index to start from (default: 1).",
    )
    parser.add_argument(
        "--end_fold",
        type=int,
        default=5,
        help="1-based fold index to end at (default: 5).",
    )
    parser.add_argument(
        "--use_augmentation",
        action="store_true",
        help="Enable training-time augmentation in dataloader.",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    if args.data_root:
        os.environ["WASP_DATA_ROOT"] = args.data_root

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # CSV 파일에서 실험 설정 읽기
    experiments = pd.read_csv(args.exp_csv)
    if args.exp_id < 0 or args.exp_id >= len(experiments):
        raise ValueError(
            f"Invalid experiment ID: {args.exp_id}. CSV contains {len(experiments)} experiments."
        )
    
    # 선택한 행을 dictionary로 변환
    experiment_config = experiments.iloc[args.exp_id].to_dict()
    experiment_config.setdefault("exp_name", f"exp_{args.exp_id}")
    experiment_config["root"] = args.root
    args.mode = experiment_config.get("mode", args.mode)

    print("Running experiment with the following configuration:")
    for key, value in experiment_config.items():
        print(f"  {key}: {value}")

    # integrated_training은 experiment_config와 num_epochs를 인자로 받음
    integrated_training(experiment_config, args=args)

if __name__ == "__main__":
    main()
