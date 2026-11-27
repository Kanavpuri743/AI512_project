from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# Load palette from visualize_dataset
import sys
nightcity_dir = Path("NightCity")
if str(nightcity_dir.resolve()) not in sys.path:
    sys.path.insert(0, str(nightcity_dir.resolve()))

from dataset import RAW_CLASS_IDS, IGNORE_INDEX
from visualize_dataset import PALETTE

data_root = Path("NightCity/data")
base_pred_dir = Path("nightcity_baseline_300_evaluation")
novel_pred_dir = Path("novelty/novelty_predictions")
out_dir = Path("novelty/visual_comparisons")
out_dir.mkdir(parents=True, exist_ok=True)

# Lookup to map raw label IDs to palette indices
raw_to_index = np.zeros(256, dtype=np.uint8)
for i, raw_id in enumerate(RAW_CLASS_IDS):
    raw_to_index[raw_id] = i

# Hand-selected diverse failure scenes from baseline:
# Chicago_0001: bright intersection with traffic light & bus
# Chicago_0033: bicycle scene
# Chicago_0104: truck scene
# Dubai_0064: road structure & vehicle
samples = [
    ("Chicago_0001", "Traffic Light & Bus Scene"),
    ("Chicago_0033", "Bicycle & Street Scene"),
    ("Chicago_0104", "Truck & Highway Scene"),
    ("Dubai_0064", "Motorcycle & Urban Road Scene"),
]

for stem, description in samples:
    img_path = data_root / "NightCity-images/images/val" / f"{stem}.png"
    lbl_path = data_root / "NightCity-label/label/val" / f"{stem}_labelIds.png"
    base_path = base_pred_dir / f"{stem}_pred_color.png"
    nov_path = novel_pred_dir / f"{stem}_pred_color.png"

    if not (img_path.exists() and lbl_path.exists() and base_path.exists() and nov_path.exists()):
        print(f"Skipping {stem}, some files missing.")
        continue

    # Load and downsample to 512x256 for compact visual panel
    w, h = 512, 256
    img = Image.open(img_path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    
    # Ground truth colorization
    lbl_raw = np.array(Image.open(lbl_path))
    lbl_idx = raw_to_index[lbl_raw]
    gt_rgb = Image.fromarray(PALETTE[lbl_idx]).resize((w, h), Image.Resampling.NEAREST)

    base_pred = Image.open(base_path).convert("RGB").resize((w, h), Image.Resampling.NEAREST)
    nov_pred = Image.open(nov_path).convert("RGB").resize((w, h), Image.Resampling.NEAREST)

    # 2x2 grid panel
    panel = Image.new("RGB", (w * 2, h * 2 + 60), color=(25, 25, 25))
    draw = ImageDraw.Draw(panel)

    panel.paste(img, (0, 30))
    panel.paste(gt_rgb, (w, 30))
    panel.paste(base_pred, (0, h + 60))
    panel.paste(nov_pred, (w, h + 60))

    draw.text((10, 8), f"Input Image: {stem} ({description})", fill=(255, 255, 255))
    draw.text((w + 10, 8), "Ground Truth (Semantic Labels)", fill=(255, 255, 255))
    draw.text((10, h + 38), "Baseline Prediction (300 Epochs)", fill=(255, 180, 180))
    draw.text((w + 10, h + 38), "Novel IG-Skip Prediction (300 Epochs)", fill=(180, 255, 180))

    save_path = out_dir / f"comparison_{stem}.png"
    panel.save(save_path)
    print(f"Saved visual comparison: {save_path}")

print("All visual comparison panels generated successfully!")
