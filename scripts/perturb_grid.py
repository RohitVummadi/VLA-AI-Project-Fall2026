"""Run from the repository root: python3 -m scripts.perturb_grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont, ImageOps

from perturb.perturb import SEVERITIES, perturb_clip


def demo_image():
    """Draw a synthetic road scene; this is not a dataset frame."""
    image = Image.new("RGB", (480, 270), (100, 165, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 130, 480, 270), fill=(65, 125, 65))
    draw.polygon(((210, 130), (270, 130), (460, 270), (20, 270)), fill=(65, 65, 70))
    for y in range(145, 270, 30):
        draw.rectangle((237, y, 243, y + 15), fill="white")
    draw.rectangle((285, 175, 350, 210), fill=(190, 35, 30))
    draw.rectangle((295, 165, 335, 183), fill=(65, 95, 120))
    draw.ellipse((292, 202, 305, 215), fill="black")
    draw.ellipse((330, 202, 343, 215), fill="black")
    draw.rectangle((85, 60, 145, 137), fill=(180, 150, 110))
    for x in range(92, 140, 15):
        for y in range(67, 130, 20):
            draw.rectangle((x, y, x + 7, y + 10), fill=(40, 60, 80))
    draw.line((380, 105, 380, 160), fill="black", width=3)
    draw.rectangle((365, 85, 395, 110), fill=(240, 210, 40))
    draw.text((371, 92), "30", fill="black")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Actual dataset RGB frame, if available")
    parser.add_argument("--seed", type=int, default=4420)
    parser.add_argument("--output", type=Path, default=Path("artifacts/perturb/example_grid.png"))
    args = parser.parse_args()
    if args.image:
        with Image.open(args.image) as source:
            clean = ImageOps.exif_transpose(source).convert("RGB")
        source_label = f"User-supplied image: {args.image.name} (dataset provenance unverified)"
    else:
        clean = demo_image()
        source_label = "SYNTHETIC DEMO: no dataset frames available; not a model experiment"

    pixels = np.asarray(clean, dtype=np.uint8)[None, ...]
    tile_w, tile_h = 480, 270
    label_h, header_h = 30, 65
    grid = Image.new("RGB", (4 * tile_w, header_h + 6 * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=17)
    draw.text((10, 8), "Student E: camera perturbation examples", fill="black", font=font)
    draw.text((10, 35), source_label, fill="black", font=font)
    for row, (kind, values) in enumerate(SEVERITIES.items()):
        for column in range(4):
            if column == 0:
                tile, label = clean, "Clean reference"
            else:
                changed = perturb_clip({"reference": pixels}, kind, column, seed=args.seed)
                tile = Image.fromarray(changed["reference"][0])
                label = f"{kind} L{column}: {values[column - 1]}"
            x, y = column * tile_w, header_h + row * (tile_h + label_h)
            draw.text((x + 8, y + 6), label, fill="black", font=font)
            grid.paste(ImageOps.contain(tile, (tile_w, tile_h)), (x, y + label_h))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.output)
    metadata = {
        "source": str(args.image.resolve()) if args.image else "synthetic road drawing",
        "is_demo": args.image is None,
        "seed": args.seed,
        "severity_values": SEVERITIES,
        "source_dimensions": list(clean.size),
        "display_tile_dimensions": [tile_w, tile_h],
        "fog_depth": "constant d=1 dimensionless approximation; A=(1,1,1)",
        "numpy": np.__version__,
        "Pillow": PIL.__version__,
        "model_experiment_performed": False,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Grid: {args.output}\nMetadata: {args.output.with_suffix('.json')}\n{source_label}")


if __name__ == "__main__":
    main()
