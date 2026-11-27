from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import sys

nightcity_dir = Path("NightCity")
if str(nightcity_dir.resolve()) not in sys.path:
    sys.path.insert(0, str(nightcity_dir.resolve()))

from dataset import RAW_CLASS_IDS
from visualize_dataset import PALETTE

data_root = Path("NightCity/data")
base_dir = Path("nightcity_baseline_300_evaluation")
novel_dir = Path("novelty/novelty_predictions")
out_dir = Path("novelty/report_images")
out_dir.mkdir(parents=True, exist_ok=True)

raw_to_index = np.zeros(256, dtype=np.uint8)
for i, raw_id in enumerate(RAW_CLASS_IDS):
    raw_to_index[raw_id] = i

# Load font
font_path = Path("C:/Windows/Fonts/arialbd.ttf")
title_font = ImageFont.truetype(str(font_path), size=22) if font_path.exists() else ImageFont.load_default()
sub_font = ImageFont.truetype(str(font_path), size=16) if font_path.exists() else ImageFont.load_default()

candidates = [
    ("Helsinki_0058", "Image 1: Night Highway Truck Scene", "Truck (Base: 2.7% -> Novel: 44.3%)"),
    ("HK_0221", "Image 2: Night Downtown City Bus Scene", "Bus (Base: 0.0% -> Novel: 47.8%)"),
    ("Helsinki_0284", "Bonus: Night Intersection Traffic Light Scene", "Traffic Light (Base: 0.0% -> Novel: 41.4%)"),
]

for stem, title, metric_text in candidates:
    img_path = data_root / "NightCity-images/images/val" / f"{stem}.png"
    lbl_path = data_root / "NightCity-label/label/val" / f"{stem}_labelIds.png"
    base_path = base_dir / f"{stem}_pred_color.png"
    nov_path = novel_dir / f"{stem}_pred_color.png"

    img = Image.open(img_path).convert("RGB")
    w, h = img.size  # original resolution (1024 x 512)

    lbl_raw = np.array(Image.open(lbl_path))
    lbl_idx = raw_to_index[lbl_raw]
    gt_rgb = Image.fromarray(PALETTE[lbl_idx])

    base_pred = Image.open(base_path).convert("RGB")
    nov_pred = Image.open(nov_path).convert("RGB")

    # Save individual high-resolution files (1024 x 512)
    img.save(out_dir / f"{stem}_1_input.png")
    gt_rgb.save(out_dir / f"{stem}_2_ground_truth.png")
    base_pred.save(out_dir / f"{stem}_3_baseline.png")
    nov_pred.save(out_dir / f"{stem}_4_novelty.png")

    # Create a clean side-by-side comparison strip for easy viewing (4 columns)
    # Downsample each view to 512 x 256 for the combined strip
    sw, sh = 512, 256
    strip = Image.new("RGB", (sw * 4, sh + 60), color=(20, 20, 20))
    draw = ImageDraw.Draw(strip)

    strip.paste(img.resize((sw, sh), Image.Resampling.BILINEAR), (0, 50))
    strip.paste(gt_rgb.resize((sw, sh), Image.Resampling.NEAREST), (sw, 50))
    strip.paste(base_pred.resize((sw, sh), Image.Resampling.NEAREST), (sw * 2, 50))
    strip.paste(nov_pred.resize((sw, sh), Image.Resampling.NEAREST), (sw * 3, 50))

    draw.text((15, 12), f"{title} | {metric_text}", fill=(255, 255, 255), font=title_font)
    draw.text((15, sh + 20), "", fill=(255, 255, 255))

    draw.text((10, 28), "1. Input Night Image", fill=(200, 200, 200), font=sub_font)
    draw.text((sw + 10, 28), "2. Ground Truth", fill=(200, 200, 200), font=sub_font)
    draw.text((sw * 2 + 10, 28), "3. Baseline Prediction (Failed)", fill=(255, 120, 120), font=sub_font)
    draw.text((sw * 3 + 10, 28), "4. Novel IG-Skip (Recovered!)", fill=(120, 255, 120), font=sub_font)

    strip.save(out_dir / f"comparison_{stem}_strip.png")
    print(f"Generated comparison for {stem}")

print("Done generating report images in novelty/report_images/")
