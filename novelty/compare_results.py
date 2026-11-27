import json
from pathlib import Path
import torch

baseline_metrics_path = Path("nightcity_baseline_300_evaluation/metrics.json")
novel_checkpoint_path = Path(r"c:\Users\kanav\Downloads\novelty_outputs\best_checkpoint.pt")

with open(baseline_metrics_path, "r", encoding="utf-8") as f:
    base = json.load(f)

novel_ckpt = torch.load(novel_checkpoint_path, map_location="cpu")
novel_val = novel_ckpt["val_metrics"]
class_names = novel_ckpt["class_names"]

b_miou = base["miou"] * 100
n_miou = novel_val["miou"] * 100
b_dice = base["mean_dice"] * 100
n_dice = novel_val["mean_dice"] * 100
b_mpa = base["mean_pixel_accuracy"] * 100
n_mpa = novel_val["mean_pixel_accuracy"] * 100
b_pa = base["pixel_accuracy"] * 100
n_pa = novel_val["pixel_accuracy"] * 100

print("=" * 60)
print(f"OVERALL PERFORMANCE COMPARISON (Baseline vs Novel IG-Skip)")
print("=" * 60)
print(f"Best Epoch:           Epoch {base.get('checkpoint', '292')} -> Epoch {novel_ckpt['epoch']}")
print(f"mIoU:                 {b_miou:6.2f}% -> {n_miou:6.2f}%  ({n_miou - b_miou:+5.2f}%)")
print(f"Mean Dice:            {b_dice:6.2f}% -> {n_dice:6.2f}%  ({n_dice - b_dice:+5.2f}%)")
print(f"Mean Pixel Accuracy:  {b_mpa:6.2f}% -> {n_mpa:6.2f}%  ({n_mpa - b_mpa:+5.2f}%)")
print(f"Pixel Accuracy:       {b_pa:6.2f}% -> {n_pa:6.2f}%  ({n_pa - b_pa:+5.2f}%)")
print("=" * 60)

print("\n" + "=" * 60)
print(f"{'Class Name':<16} | {'Baseline IoU':<12} | {'Novel IoU':<12} | {'Change':<8}")
print("-" * 60)
for i, name in enumerate(class_names):
    b = base["per_class_iou"][i] * 100
    n = novel_val["per_class_iou"][i] * 100
    diff = n - b
    flag = " [REVIVED]" if b == 0 and n > 0.1 else (" [GAIN]" if diff > 1.0 else "")
    print(f"{name:<16} | {b:6.2f}%      | {n:6.2f}%      | {diff:+6.2f}%  {flag}")
print("=" * 60)
