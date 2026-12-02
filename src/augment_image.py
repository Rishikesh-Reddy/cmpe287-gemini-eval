#!/usr/bin/env python3

import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

RANDOM_SEED = 287
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "images"
OUT_DIR = IMAGES_DIR / "augmented"
SCREENSHOTS_DIR = ROOT / "screenshots"
STATS_PATH = SCREENSHOTS_DIR / "augmented_image_stats.csv"

SOURCE_TYPES = ("COD", "DIA", "EQU", "TAB")
METHODS = ("rotate", "blur", "noise", "brightness", "lowres", "jpeg")


def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def to_rgb(img):
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def rotate_image(img):
    angle = random.uniform(-10.0, 10.0)
    return img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor="white")


def blur_image(img):
    radius = random.uniform(1.0, 2.0)
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def noise_image(img):
    arr = np.asarray(to_rgb(img)).astype(np.float32)
    sigma = 18.0
    noise = np.random.normal(0.0, sigma, arr.shape)
    out = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def brightness_contrast_image(img):
    # Apply both brightness and contrast changes within +/-30%.
    brightness_factor = random.uniform(0.7, 1.3)
    contrast_factor = random.uniform(0.7, 1.3)
    out = ImageEnhance.Brightness(to_rgb(img)).enhance(brightness_factor)
    out = ImageEnhance.Contrast(out).enhance(contrast_factor)
    return out


def lowres_image(img):
    img = to_rgb(img)
    w, h = img.size
    small = img.resize(
        (max(1, w // 2), max(1, h // 2)),
        resample=Image.Resampling.BILINEAR,
    )
    return small.resize((w, h), resample=Image.Resampling.BILINEAR)


def jpeg_image(img):
    img = to_rgb(img)
    temp_path = OUT_DIR / "_temp_quality30.jpg"
    img.save(temp_path, format="JPEG", quality=30)
    out = Image.open(temp_path).convert("RGB")
    out.load()
    temp_path.unlink(missing_ok=True)
    return out


def mean_abs_pixel_difference(original, augmented):
    a = np.asarray(to_rgb(original)).astype(np.float32)
    b_img = to_rgb(augmented)
    if b_img.size != original.size:
        b_img = b_img.resize(original.size, Image.Resampling.BILINEAR)
    b = np.asarray(b_img).astype(np.float32)
    return float(np.mean(np.abs(a - b)))


def collect_sources():
    sources = []
    for type_code in SOURCE_TYPES:
        for path in sorted(IMAGES_DIR.glob(f"MM-{type_code}-*.png")):
            sources.append((type_code, path))
    return sources


def main():
    ensure_dirs()

    sources = collect_sources()
    if len(sources) != 28:
        print(f"Warning: expected 28 clean source images, found {len(sources)}.")

    method_counts = {method: 0 for method in METHODS}
    type_counts = {type_code: 0 for type_code in SOURCE_TYPES}
    diffs = {method: [] for method in METHODS}

    transforms = {
        "rotate": rotate_image,
        "blur": blur_image,
        "noise": noise_image,
        "brightness": brightness_contrast_image,
        "lowres": lowres_image,
        "jpeg": jpeg_image,
    }

    for type_code, source_path in sources:
        with Image.open(source_path) as opened:
            original = opened.convert("RGB")

        type_counts[type_code] += 1
        stem = source_path.stem

        for method, transform in transforms.items():
            augmented = transform(original.copy())
            out_path = OUT_DIR / f"{stem}__{method}.png"
            to_rgb(augmented).save(out_path, format="PNG")

            method_counts[method] += 1
            diffs[method].append(
                mean_abs_pixel_difference(original, augmented)
            )

    with STATS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["section", "name", "count", "mean_absolute_pixel_difference"])

        for method in METHODS:
            avg_diff = (
                sum(diffs[method]) / len(diffs[method])
                if diffs[method]
                else 0.0
            )
            writer.writerow([
                "method",
                method,
                method_counts[method],
                f"{avg_diff:.4f}",
            ])

        for type_code in SOURCE_TYPES:
            writer.writerow([
                "source_type",
                type_code,
                type_counts[type_code],
                "",
            ])

    print(f"Source images: {len(sources)}")
    print(f"Augmented images created: {sum(method_counts.values())}")
    print()

    print("Files per method:")
    for method in METHODS:
        print(f"  {method}: {method_counts[method]}")

    print()
    print("Source images per type:")
    for type_code in SOURCE_TYPES:
        print(f"  {type_code}: {type_counts[type_code]}")

    print()
    print("Mean absolute pixel difference by method:")
    for method in METHODS:
        avg_diff = (
            sum(diffs[method]) / len(diffs[method])
            if diffs[method]
            else 0.0
        )
        print(f"  {method}: {avg_diff:.4f}")

    print()
    print(f"Augmented files: {OUT_DIR}")
    print(f"Statistics: {STATS_PATH}")


if __name__ == "__main__":
    main()
