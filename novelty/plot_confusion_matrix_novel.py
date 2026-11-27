import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    font_path = Path("C:/Windows/Fonts") / font_name
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except OSError:
        return ImageFont.load_default()


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Render a row-normalized confusion-matrix heatmap for novel IG-Skip from metrics.json."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=project_root / "novelty" / "novelty_predictions" / "metrics.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "novelty" / "confusion_matrix_novel.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.metrics.is_file():
        raise FileNotFoundError(f"Metrics JSON not found: {args.metrics}")

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    confusion = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    class_names = metrics["class_names"]
    if confusion.shape != (len(class_names), len(class_names)):
        raise ValueError(
            "Confusion-matrix dimensions do not match the number of class names."
        )

    row_totals = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion,
        row_totals,
        out=np.zeros_like(confusion),
        where=row_totals != 0,
    )

    cell_width = 48
    cell_height = 42
    left = 185
    top = 105
    right = 30
    bottom = 260
    matrix_width = cell_width * len(class_names)
    matrix_height = cell_height * len(class_names)
    image = Image.new(
        "RGB",
        (left + matrix_width + right, top + matrix_height + bottom),
        "white",
    )
    draw = ImageDraw.Draw(image)
    title_font = load_font(24, bold=True)
    subtitle_font = load_font(14)
    label_font = load_font(15)
    cell_font = load_font(11)

    draw.text(
        (left, 20),
        "NightCity Novel IG-Skip Validation Confusion Matrix (300 Epochs)",
        fill="black",
        font=title_font,
    )
    draw.text(
        (left, 58),
        "Rows: ground truth | Columns: prediction | Values: row-normalized % (mIoU: 31.17%)",
        fill="#333333",
        font=subtitle_font,
    )

    for row, class_name in enumerate(class_names):
        y0 = top + row * cell_height
        y1 = y0 + cell_height
        bbox = draw.textbbox((0, 0), class_name, font=label_font)
        text_y = y0 + (cell_height - (bbox[3] - bbox[1])) // 2 - bbox[1]
        draw.text(
            (left - 12 - (bbox[2] - bbox[0]), text_y),
            class_name,
            fill="black",
            font=label_font,
        )

        for column in range(len(class_names)):
            x0 = left + column * cell_width
            x1 = x0 + cell_width
            value = float(normalized[row, column])
            
            # Highlight diagonal in a distinct cool blue/teal gradient
            if row == column:
                intensity = int(255 * (1 - value))
                color = (intensity, 230, intensity)  # greenish-tint for true positives
            else:
                intensity = int(255 * (1 - value))
                color = (intensity, intensity, 255)  # blue tint for confusion
                
            draw.rectangle((x0, y0, x1, y1), fill=color, outline=(220, 220, 220))
            if value >= 0.005 or row == column:
                text = f"{value * 100:.0f}"
                text_bbox = draw.textbbox((0, 0), text, font=cell_font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
                text_color = "white" if value >= 0.55 else "black"
                draw.text(
                    (
                        x0 + (cell_width - text_width) // 2,
                        y0 + (cell_height - text_height) // 2 - text_bbox[1],
                    ),
                    text,
                    fill=text_color,
                    font=cell_font,
                )

    draw.text(
        (left + matrix_width // 2 - 50, top + matrix_height + 205),
        "Predicted class",
        fill="black",
        font=label_font,
    )
    for column, class_name in enumerate(class_names):
        label = Image.new("RGBA", (190, 24), (255, 255, 255, 0))
        ImageDraw.Draw(label).text((0, 0), class_name, fill="black", font=label_font)
        rotated = label.rotate(55, expand=True, resample=Image.Resampling.BICUBIC)
        x = left + column * cell_width + (cell_width - rotated.width) // 2
        y = top + matrix_height + 8
        image.paste(rotated, (x, y), rotated)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Saved row-normalized confusion matrix heatmap: {args.output}")


if __name__ == "__main__":
    main()
