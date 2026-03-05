import argparse
import json
import os

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate fold metrics JSON into mean/std table.")
    parser.add_argument("--path", type=str, default=None, help="Path to all_folds_best_metrics.json")
    parser.add_argument("--exp_csv", type=str, default="experiments.csv")
    parser.add_argument("--exp_id", type=int, default=1)
    parser.add_argument("--root", type=str, default="./results")
    parser.add_argument("--output_csv", type=str, default=None, help="Optional output CSV path")
    return parser.parse_args()


def resolve_metrics_path(args):
    if args.path:
        return args.path
    experiments = pd.read_csv(args.exp_csv)
    if args.exp_id < 0 or args.exp_id >= len(experiments):
        raise ValueError(f"Invalid exp_id={args.exp_id}; CSV length={len(experiments)}")
    exp_name = experiments.iloc[args.exp_id].to_dict().get("exp_name", f"exp_{args.exp_id}")
    return os.path.join(args.root, "ckpt", f"cp_{exp_name}", "all_folds_best_metrics.json")


def main():
    args = parse_args()
    metrics_path = resolve_metrics_path(args)
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Metrics JSON not found: {metrics_path}")

    with open(metrics_path, "r") as f:
        data = json.load(f)

    keys = [
        "val_accuracy",
        "val_balanced_accuracy",
        "val_recall",
        "val_f1",
        "val_precision",
    ]
    results = {}
    for key in keys:
        values = [fold[key] for fold in data if key in fold]
        if not values:
            continue
        results[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}

    for key, value in results.items():
        print(f"{key}: mean={value['mean']:.4f}, std={value['std']:.4f}")

    df = pd.DataFrame(results).T
    df.index.name = "metric"
    df.reset_index(inplace=True)

    output_csv = args.output_csv or os.path.join(os.path.dirname(metrics_path), "metrics.csv")
    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved: {output_csv}")


if __name__ == "__main__":
    main()
