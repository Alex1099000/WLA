"""Image-space coordinate grid overlays for render outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

GRID_DIVISIONS = 10


def draw_coordinate_grid(
    image_path: str | Path,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    divisions: int = GRID_DIVISIONS,
    style: str = "dark",
) -> dict[str, Any]:
    """Draw a 10x10 coordinate grid over an existing image."""

    if divisions <= 0:
        raise ValueError("grid divisions must be positive")
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("grid bounds must have positive extent")

    target_path = Path(image_path).expanduser().resolve()
    image = Image.open(target_path).convert("RGBA")
    width, height = image.size
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    line_width = max(1, min(width, height) // 900)
    major_width = line_width + 1
    if style == "light":
        line_color = (255, 255, 255, 95)
        major_color = (255, 255, 255, 155)
        label_fill = (255, 255, 255, 235)
        label_shadow = (0, 0, 0, 180)
    else:
        line_color = (0, 0, 0, 80)
        major_color = (0, 0, 0, 135)
        label_fill = (0, 0, 0, 220)
        label_shadow = (255, 255, 255, 180)
    font_size = max(14, min(width, height) // 95)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    x_step = (x_max - x_min) / divisions
    y_step = (y_max - y_min) / divisions
    for index in range(divisions + 1):
        x = round(index * (width - 1) / divisions)
        y = round(index * (height - 1) / divisions)
        is_major = index in (0, divisions // 2, divisions)
        draw.line((x, 0, x, height), fill=major_color if is_major else line_color, width=major_width if is_major else line_width)
        draw.line((0, y, width, y), fill=major_color if is_major else line_color, width=major_width if is_major else line_width)
        x_value = x_min + x_step * index
        y_value = y_max - y_step * index
        if index < divisions:
            x_label = f"{x_value:.1f}"
            draw.text((x + 4, height - font_size - 6), x_label, fill=label_shadow, font=font)
            draw.text((x + 3, height - font_size - 7), x_label, fill=label_fill, font=font)
        if index > 0:
            y_label = f"{y_value:.1f}"
            draw.text((5, y + 3), y_label, fill=label_shadow, font=font)
            draw.text((4, y + 2), y_label, fill=label_fill, font=font)

    image.alpha_composite(overlay)
    image.convert("RGB").save(target_path)
    return {
        "enabled": True,
        "divisions": int(divisions),
        "x_range_m": [float(x_min), float(x_max)],
        "y_range_m": [float(y_min), float(y_max)],
        "x_step_m": float(x_step),
        "y_step_m": float(y_step),
    }
