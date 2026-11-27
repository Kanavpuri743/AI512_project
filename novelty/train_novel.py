import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

nightcity_dir = Path(__file__).resolve().parent.parent / "NightCity"
if str(nightcity_dir) not in sys.path:
    sys.path.insert(0, str(nightcity_dir))

from dataset import CLASS_NAMES, IGNORE_INDEX, NightCityDataset
from engine_novel import run_epoch
from model_novel import Model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Novel Illumination-Gated (IG-Skip) NightCity model."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=nightcity_dir / "data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument(
        "--weighted-loss",
        action="store_true",
        help="Apply smooth inverse-frequency class weights for rare nighttime classes.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Print training loss and running mIoU every N batches (e.g., 1 for every batch, 10 for every 10).",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def limit_dataset(
    dataset: NightCityDataset, limit: Optional[int]
) -> torch.utils.data.Dataset:
    if limit is None:
        return dataset
    if limit <= 0:
        raise ValueError("Sample limits must be positive.")
    return Subset(dataset, range(min(limit, len(dataset))))


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("Epochs and batch size must be positive.")
    if args.learning_rate <= 0 or args.num_workers < 0:
        raise ValueError("Learning rate must be positive and workers non-negative.")
    if args.height <= 0 or args.width <= 0 or args.height % 32 or args.width % 32:
        raise ValueError("Height and width must be positive multiples of 32.")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = NightCityDataset(
        args.data_root, "train", size=(args.height, args.width)
    )
    val_dataset = NightCityDataset(
        args.data_root, "val", size=(args.height, args.width)
    )
    train_loader = DataLoader(
        limit_dataset(train_dataset, args.max_train_samples),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        limit_dataset(val_dataset, args.max_val_samples),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = Model(num_classes=len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=1e-4
    )

    class_weights = None
    if args.weighted_loss:
        train_counts = torch.tensor(
            [
                332263998, 29426991, 457249288, 18866875, 31951326,
                10009667, 948713, 3211120, 100443450, 9894611,
                302920553, 5934569, 306194, 66510057, 4255283,
                9614139, 923032, 167933, 561527
            ],
            dtype=torch.float32,
            device=device,
        )
        median_count = train_counts.median()
        raw_weights = (median_count / train_counts) ** 0.25
        class_weights = (raw_weights / raw_weights.mean()).clamp(min=0.4, max=3.5)
        print("Tail-class balanced loss enabled. Weights:", [round(w, 2) for w in class_weights.tolist()])

    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume_from is not None:
        if not args.resume_from.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {args.resume_from}")
        checkpoint = torch.load(
            args.resume_from, map_location=device, weights_only=True
        )
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(f"Unsupported resume checkpoint: {args.resume_from}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_loss = float(
            checkpoint.get(
                "best_val_loss",
                checkpoint.get("val_metrics", {}).get("loss", float("inf")),
            )
        )
        print(f"Resuming from epoch {start_epoch - 1}: {args.resume_from}")

    print(
        f"Novel Model (IG-Skip); Device={device}; train={len(train_loader.dataset)}; "
        f"val={len(val_loader.dataset)}; size={args.height}x{args.width}; "
        f"epochs={args.epochs}; lr={args.learning_rate}; log_interval={args.log_interval}"
    )

    log_path = args.output_dir / "training_log.csv"
    log_mode = "a" if args.resume_from is not None and log_path.exists() else "w"
    with log_path.open(log_mode, newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=(
                "epoch",
                "train_loss",
                "train_miou",
                "val_loss",
                "val_miou",
                "learning_rate",
            ),
        )
        if log_mode == "w":
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs + 1):
            print(f"\n=== Epoch {epoch}/{args.epochs} Starting ===", flush=True)
            train_stats = run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                len(CLASS_NAMES),
                class_weights=class_weights,
                log_interval=args.log_interval,
            )
            print(f"--- Running Validation for Epoch {epoch} ---", flush=True)
            val_stats = run_epoch(
                model,
                val_loader,
                None,
                device,
                len(CLASS_NAMES),
                class_weights=class_weights,
                log_interval=0,  # Silent during validation
            )

            row = {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "train_miou": train_stats["miou"],
                "val_loss": val_stats["loss"],
                "val_miou": val_stats["miou"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            writer.writerow(row)
            log_file.flush()

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_metrics": train_stats,
                "val_metrics": val_stats,
                "best_val_loss": min(best_val_loss, val_stats["loss"]),
                "config": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                "class_names": CLASS_NAMES,
                "ignore_index": IGNORE_INDEX,
            }
            torch.save(checkpoint, args.output_dir / "last_checkpoint.pt")
            if val_stats["loss"] < best_val_loss:
                best_val_loss = val_stats["loss"]
                torch.save(checkpoint, args.output_dir / "best_checkpoint.pt")

            print(
                f"\n>>> [Epoch {epoch}/{args.epochs} Summary] "
                f"Train Loss: {train_stats['loss']:.4f} | "
                f"Train mIoU: {train_stats['miou']:.4f} | "
                f"Val Loss: {val_stats['loss']:.4f} | "
                f"Val mIoU: {val_stats['miou']:.4f}\n",
                flush=True,
            )

    print(f"Novel model training log saved to: {log_path}")


if __name__ == "__main__":
    main()
