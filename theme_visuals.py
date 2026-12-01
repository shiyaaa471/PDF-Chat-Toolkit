"""
theme_visuals.py
-----------------
Ports DeckSpark's (the web app's) visual theme system into Python: the
same 4 gradient themes and procedural abstract motifs (rings, bars, dots,
circles), rendered here with Pillow instead of HTML canvas, and saved as
PNG files used as full-bleed PowerPoint slide backgrounds.

This exact file is shared between two projects: the standalone PDF-to-PPT
Converter app, and the /slides command in this PDF Chat Toolkit -- both
use it to give AI-generated decks the same designed look instead of a
plain white slide with a colored side bar.

Images are cached on disk in a temp folder and reused across slides of the
same (theme, "big"/"content") kind, so this stays fast even for a 40-slide
deck -- at most 2 renders per theme per run.
"""

import math
import os
import tempfile

from PIL import Image, ImageDraw, ImageOps

THEMES = {
    "aurora":   {"c1": (0x3D, 0x5A, 0xFE), "c2": (0x7C, 0x4D, 0xFF), "shape": "rings"},
    "ember":    {"c1": (0xFF, 0x6B, 0x35), "c2": (0xC1, 0x12, 0x1F), "shape": "bars"},
    "sage":     {"c1": (0x2E, 0x7D, 0x5B), "c2": (0x0F, 0x4C, 0x3A), "shape": "dots"},
    "graphite": {"c1": (0x4A, 0x4E, 0x5A), "c2": (0x1B, 0x1D, 0x24), "shape": "circles"},
}

THEME_LABELS = {
    "aurora": "Aurora (blue -> violet)",
    "ember": "Ember (orange -> red)",
    "sage": "Sage (green)",
    "graphite": "Graphite (grey, neutral)",
}

_W, _H = 1280, 720
_cache = {}
_tmp_dir = None


def _get_tmp_dir():
    global _tmp_dir
    if _tmp_dir is None:
        _tmp_dir = tempfile.mkdtemp(prefix="pdf2ppt_theme_")
    return _tmp_dir


def _gradient(w, h, c1, c2, angle_deg=35):
    """Diagonal two-color gradient, built with PIL's fast native ops
    (no per-pixel Python loop)."""
    base = Image.linear_gradient("L").rotate(angle_deg, expand=True)
    base = base.resize((w, h))
    return ImageOps.colorize(base, black=c1, white=c2).convert("RGB")


def _vignette(img, side="left"):
    """Darkens one side of the image a little so white text stays legible
    on top of a bright gradient -- mirrors DeckSpark's radial vignette."""
    w, h = img.size
    overlay = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(overlay)
    steps = 60
    for i in range(steps):
        t = i / steps
        alpha = int(120 * (1 - t))
        x = int(w * 0.62 * t) if side == "left" else int(w * (1 - 0.62 * t))
        box = [0, 0, x, h] if side == "left" else [x, 0, w, h]
        d.rectangle(box, fill=alpha)
    black = Image.new("RGB", (w, h), (0, 0, 0))
    return Image.composite(black, img, overlay)


def _draw_motif(img, shape, big):
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    alpha = 46 if big else 32
    white = (255, 255, 255, alpha)

    if shape == "circles":
        n = 6 if big else 4
        for i in range(n):
            r = (60 if big else 32) + (i * 27) % 90
            cx = w * (0.78 if big else 0.85) + math.cos(i * 1.7) * 40
            cy = h * (0.55 if big else 0.75) + math.sin(i * 1.3) * 40
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=white)

    elif shape == "rings":
        n = 5 if big else 3
        for i in range(n):
            r = (90 if big else 50) + i * (55 if big else 34)
            cx, cy = w * (0.8 if big else 0.87), h * (0.4 if big else 0.7)
            width = 14 if big else 8
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=white, width=width)

    elif shape == "bars":
        n = 7 if big else 5
        bar_w = 34 if big else 20
        for i in range(n):
            bh = (90 if big else 45) + (i * 31) % (220 if big else 110)
            bx = w * (0.62 if big else 0.8) + i * (bar_w + 10)
            d.rectangle([bx, h - bh - h * 0.08, bx + bar_w, h - h * 0.08], fill=white)

    else:  # dots
        cols, rows = (8, 6) if big else (6, 4)
        spacing = 30 if big else 20
        ox, oy = w * (0.68 if big else 0.82), h * (0.18 if big else 0.62)
        rad = 5 if big else 3
        for r in range(rows):
            for c in range(cols):
                cx, cy = ox + c * spacing, oy + r * spacing
                d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=white)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def get_background_path(theme_key, big):
    """Returns a file path to a themed 1280x720 PNG background, generating
    and caching it on first use. `big` = True for title/section/closing
    slides (larger centered motif), False for regular content slides."""
    theme_key = theme_key if theme_key in THEMES else "aurora"
    cache_key = (theme_key, big)
    if cache_key in _cache:
        return _cache[cache_key]

    theme = THEMES[theme_key]
    img = _gradient(_W, _H, theme["c1"], theme["c2"])
    img = _draw_motif(img, theme["shape"], big)
    img = _vignette(img, side="left")

    path = os.path.join(_get_tmp_dir(), f"{theme_key}_{'title' if big else 'content'}.png")
    img.save(path, "PNG")
    _cache[cache_key] = path
    return path
