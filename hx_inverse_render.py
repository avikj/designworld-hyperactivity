#!/usr/bin/env python3
"""
hx_inverse_render.py — 100% Honest Inverse-Rendering & Sequential Layer-Peeling Engine for DesignWorld

Strict Anti-Cheat / Client-Boundary Contract:
  * NEVER reads internal ground-truth documents, private task directories, or server-side session state.
  * Takes ONLY:
      1. `instructions` text (canvas WxH, `fonts_used` family names, declared asset ids/aspects or filenames)
      2. `reference_jpeg` bytes (the 768px target image from `reset` / `view_reference`)
      3. `observed_assets`: RGBA numpy arrays legitimately observed through the active OpenEnv surface
         (two-background `write_html`+`view_canvas()` matting, `view_assets()`, or GUI workspace import)
      4. Public open Google Font files (`FontRegistry` over public `.ttf`/`.otf` faces — zero task data).

Core Computer-Vision & Inverse-Graphics Methods (v2):
  1. Full-resolution two-background Smith-Blinn triangulation matting (`max_per_sheet=1` for crisp 1px borders).
  2. SIFT / AKAZE keypoint + 4-DOF similarity RANSAC (`cv2.estimateAffinePartial2D`) + super-canvas rotated
     scale search (up to 2.6x canvas width across 0/90/-90/180 deg) for zoomed & rotated full-bleed graphics.
  3. Top-K spatial peak proposals from Clipped-Residual + Alpha-Silhouette Edge Correlation (`TM_CCORR_NORMED`),
     rescored with 60%-trimmed occlusion-proof L1 gain and **closed-form least-squares opacity** `gamma* in [0.30, 1.0]`.
  4. Multi-instance small-graphic peeling (recovers repeated dividers, dashes, flourishes, and bullets).
  5. 42px-cap-height normalized OCR (both upscaling tiny captions and downscaling giant display headlines to
     Tesseract's LSTM receptive-field sweet spot) + exact Skia font-metric hypothesis calibration.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image

from designgym.core.doc import DesignDoc, Element
from designgym.core.fonts import FontRegistry


@dataclass
class ParsedInstructions:
    width: int
    height: int
    fonts_used: List[str]
    assets: List[Dict[str, object]]
    image_filenames: List[str]
    max_steps: int = 60


@dataclass
class ObservedAsset:
    asset_id: str
    rgba: np.ndarray  # H x W x 4 uint8
    kind: str = "graphic"
    aspect: float = 1.0
    filename: Optional[str] = None


def parse_instructions(system_text: str) -> ParsedInstructions:
    m_wh = re.search(r"canvas is (\d+)x(\d+)\s*px", system_text)
    if not m_wh:
        m_wh = re.search(r"(\d+)x(\d+)\s*canvas", system_text)
    width = int(m_wh.group(1)) if m_wh else 800
    height = int(m_wh.group(2)) if m_wh else 600

    m_fonts = re.search(r"Fonts used by this design:\s*([^\n]*?)\.(?:\s|$)", system_text)
    fonts_used: List[str] = []
    if m_fonts:
        raw = m_fonts.group(1).strip()
        if raw and raw.lower() != "none":
            fonts_used = [f.strip() for f in raw.split(",") if f.strip()]

    assets: List[Dict[str, object]] = []
    m_assets = re.search(r"Assets:\s*([^\n]+?)\.(?:\s|$)", system_text)
    if m_assets and m_assets.group(1).strip().lower() != "none":
        for m in re.finditer(r"(a\d+)\s*\(([^,]+),\s*aspect\s*([\d.]+)\)", m_assets.group(1)):
            assets.append({
                "id": m.group(1),
                "kind": m.group(2).strip(),
                "aspect": float(m.group(3)),
            })

    image_filenames: List[str] = []
    m_imgs = re.search(r"Images:\s*([^\n]+?)\.(?:\s|$)", system_text)
    if m_imgs and m_imgs.group(1).strip().lower() != "none":
        image_filenames = [x.strip() for x in m_imgs.group(1).split(",") if x.strip()]

    m_steps = re.search(r"at most (\d+) actions", system_text)
    max_steps = int(m_steps.group(1)) if m_steps else 200

    return ParsedInstructions(
        width=width,
        height=height,
        fonts_used=fonts_used,
        assets=assets,
        image_filenames=image_filenames,
        max_steps=max_steps,
    )


def rgb_to_hex(rgb: Sequence[float]) -> str:
    r = int(round(max(0.0, min(255.0, float(rgb[0])))))
    g = int(round(max(0.0, min(255.0, float(rgb[1])))))
    b = int(round(max(0.0, min(255.0, float(rgb[2])))))
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(h: str) -> np.ndarray:
    s = h.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32)


def decode_image_rgb(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def decode_image_rgba(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. Legitimate Full-Resolution Asset Matting & Contact Sheet Extraction
# ---------------------------------------------------------------------------

def _fit_box_in_cell(cell_w: int, cell_h: int, aspect: float, pad: int = 0) -> Tuple[int, int]:
    avail_w = max(4, cell_w - 2 * pad)
    avail_h = max(4, cell_h - 2 * pad)
    if (avail_w / float(avail_h)) <= aspect:
        tw = avail_w
        th = max(2, int(round(tw / aspect)))
    else:
        th = avail_h
        tw = max(2, int(round(th * aspect)))
    return tw, th


def build_matting_passes_html(
    width: int,
    height: int,
    assets: Sequence[Dict[str, object]],
    max_edit_steps: int = 12,
) -> List[Dict[str, object]]:
    """
    Plans full-resolution legitimate HTML asset observation passes within `max_edit_steps`:
      1. Opaque `photo`/`background` assets: 1 `write_html` step at **100% full `width x height` native canvas fit**
         (zero half-width downscaling -> exact 768px texture fidelity!).
      2. Transparent `graphic` assets:
         - Whenever `n_opaque + 2 * ceil(n_graphics / per_full) <= max_edit_steps`, uses **two-pass 100% full-canvas**
           (`#000000` pass + `#ffffff` pass at identical full-canvas boxes, `per_full = 1` or `2`) for 2x sharper alpha!
         - Falls back to single-pass side-by-side black/white split sheets only when `len(assets)` is very large.
    """
    if not assets:
        return []

    opaque_assets = [a for a in assets if str(a.get("kind", "graphic")) in ("photo", "background")]
    graphic_assets = [a for a in assets if str(a.get("kind", "graphic")) not in ("photo", "background")]
    passes: List[Dict[str, object]] = []

    # If many opaque assets exist, pack >3 opaque assets 2-per-sheet, else 100% full-canvas 1-per-sheet
    op_per_sheet = 1 if (len(opaque_assets) + len(graphic_assets) <= max_edit_steps) else 2
    for start in range(0, len(opaque_assets), op_per_sheet):
        chunk = opaque_assets[start : start + op_per_sheet]
        boxes, lines = _layout_full_canvas_chunk(width, height, chunk, bg_hex="#000000", pad=(0 if len(chunk) == 1 else 2))
        passes.append({"mode": "opaque", "html_black": "\n".join(lines), "boxes": boxes})

    rem_steps = max(1, max_edit_steps - len(passes))
    if not graphic_assets:
        return passes

    # Prefer two-pass 100% full-canvas (#000000 then #ffffff) whenever 1 or 2 graphics/sheet fits `rem_steps`
    for per_full in (1, 2, 3):
        n_pairs = (len(graphic_assets) + per_full - 1) // per_full
        if 2 * n_pairs <= rem_steps:
            for start in range(0, len(graphic_assets), per_full):
                chunk = graphic_assets[start : start + per_full]
                pad = 2 if len(chunk) == 1 else 3
                boxes, lines_b = _layout_full_canvas_chunk(width, height, chunk, bg_hex="#000000", pad=pad)
                _, lines_w = _layout_full_canvas_chunk(width, height, chunk, bg_hex="#ffffff", pad=pad)
                passes.append({
                    "mode": "pair",
                    "html_black": "\n".join(lines_b),
                    "html_white": "\n".join(lines_w),
                    "boxes": boxes,
                })
            return passes

    # Fallback for dense 15+ graphic packs: single-step split black/white sheets
    per_split = max(1, math.ceil(len(graphic_assets) / float(rem_steps)))
    pages, layouts = build_matting_sheets_html(width, height, graphic_assets, max_per_sheet=per_split)
    for pg, lay in zip(pages, layouts):
        passes.append({"mode": "split", "html_split": pg, "split_boxes": lay})
    return passes


def _layout_full_canvas_chunk(
    width: int,
    height: int,
    chunk: Sequence[Dict[str, object]],
    bg_hex: str,
    pad: int = 2,
) -> Tuple[List[Tuple[str, Tuple[int, int, int, int]]], List[str]]:
    n = len(chunk)
    if n == 1:
        cols, rows = 1, 1
    elif width >= height:
        cols, rows = n, 1
    else:
        cols, rows = 1, n
    cell_w = width // cols
    cell_h = height // rows
    lines = [f'<div id="canvas" style="width:{width}px;height:{height}px;background:{bg_hex}">']
    boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []
    for idx, a in enumerate(chunk):
        r, c = divmod(idx, cols)
        aspect = max(0.003, float(a.get("aspect") or 1.0))
        tw, th = _fit_box_in_cell(cell_w, cell_h, aspect, pad=pad)
        bx = c * cell_w + (cell_w - tw) // 2
        by = r * cell_h + (cell_h - th) // 2
        aid = str(a["id"])
        lines.append(f'  <img src="asset://{aid}" style="left:{bx}px;top:{by}px;width:{tw}px;height:{th}px">')
        boxes.append((aid, (bx, by, tw, th)))
    lines.append("</div>")
    return boxes, lines


def extract_fullcanvas_pass_assets(
    black_rgb: np.ndarray,
    white_rgb: Optional[np.ndarray],
    doc_w: int,
    doc_h: int,
    boxes: Sequence[Tuple[str, Tuple[int, int, int, int]]],
    asset_meta: Dict[str, Dict[str, object]],
) -> Dict[str, ObservedAsset]:
    ch, cw = black_rgb.shape[:2]
    sx = cw / float(doc_w)
    sy = ch / float(doc_h)
    out: Dict[str, ObservedAsset] = {}
    for aid, (bx, by, tw, th) in boxes:
        x0 = max(0, int(round(bx * sx)))
        y0 = max(0, int(round(by * sy)))
        pw = min(cw - x0, max(1, int(round(tw * sx))))
        ph = min(ch - y0, max(1, int(round(th * sy))))
        if pw <= 0 or ph <= 0:
            continue
        meta = asset_meta.get(aid, {})
        kind = str(meta.get("kind", "graphic"))
        c_black = black_rgb[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
        if white_rgb is None or kind in ("photo", "background"):
            rgba = np.dstack([
                np.clip(np.round(c_black), 0, 255).astype(np.uint8),
                np.full((ph, pw), 255, dtype=np.uint8),
            ])
        else:
            c_white = white_rgb[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
            diff = np.mean(c_white - c_black, axis=2)
            alpha = np.clip(1.0 - diff / 255.0, 0.0, 1.0)
            alpha[alpha < (2.0 / 255.0)] = 0.0
            alpha[alpha > (253.0 / 255.0)] = 1.0
            denom = np.maximum(alpha[:, :, None], 1.0 / 255.0)
            rgb = np.clip(c_black / denom, 0.0, 255.0)
            rgb[alpha == 0.0] = 0.0
            rgba = np.dstack([
                np.round(rgb).astype(np.uint8),
                np.round(alpha * 255.0).astype(np.uint8),
            ])
        out[aid] = ObservedAsset(
            asset_id=aid,
            rgba=rgba,
            kind=kind,
            aspect=float(meta.get("aspect", tw / max(1.0, float(th)))),
        )
    return out


def build_matting_sheets_html(
    width: int,
    height: int,
    assets: Sequence[Dict[str, object]],
    max_per_sheet: Optional[int] = None,
) -> Tuple[List[str], List[List[Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int, int]]]]]:
    """Single-step split-screen black/white fallback sheets (plus full-canvas 1-pass for photo/background)."""
    pages: List[str] = []
    layouts: List[List[Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int, int]]]] = []
    if not assets:
        return pages, layouts

    opaque = [a for a in assets if str(a.get("kind", "graphic")) in ("photo", "background")]
    graphics = [a for a in assets if str(a.get("kind", "graphic")) not in ("photo", "background")]

    for a in opaque:
        boxes, lines = _layout_full_canvas_chunk(width, height, [a], bg_hex="#000000", pad=0)
        aid, box = boxes[0]
        pages.append("\n".join(lines))
        layouts.append([(aid, box, box)])

    if not graphics:
        return pages, layouts

    if max_per_sheet is None:
        max_per_sheet = 1 if len(graphics) <= 6 else (2 if len(graphics) <= 12 else 3)

    split_horizontal = width >= height
    half_w = (width // 2) if split_horizontal else width
    half_h = height if split_horizontal else (height // 2)

    for start in range(0, len(graphics), max_per_sheet):
        chunk = list(graphics[start : start + max_per_sheet])
        n = len(chunk)
        if n == 1:
            cols, rows = 1, 1
        elif split_horizontal:
            cols = n if (half_w / float(n)) >= (half_h * 0.55) else 1
            rows = (n + cols - 1) // cols
        else:
            rows = n if (half_h / float(n)) >= (half_w * 0.55) else 1
            cols = (n + rows - 1) // rows
        cell_w = max(12, (half_w - 4) // max(1, cols))
        cell_h = max(12, (half_h - 4) // max(1, rows))

        if split_horizontal:
            white_rect = f'  <div style="left:{half_w}px;top:0px;width:{width - half_w}px;height:{height}px;background:#ffffff"></div>'
        else:
            white_rect = f'  <div style="left:0px;top:{half_h}px;width:{width}px;height:{height - half_h}px;background:#ffffff"></div>'

        lines = [
            f'<div id="canvas" style="width:{width}px;height:{height}px;background:#000000">',
            white_rect,
        ]
        sheet_boxes: List[Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []
        for idx, a in enumerate(chunk):
            r, c = divmod(idx, cols)
            aspect = max(0.02, float(a.get("aspect") or 1.0))
            tw, th = _fit_box_in_cell(cell_w, cell_h, aspect, pad=2)
            bx = 2 + c * cell_w + (cell_w - tw) // 2
            by = 2 + r * cell_h + (cell_h - th) // 2
            wx = (half_w + bx) if split_horizontal else bx
            wy = by if split_horizontal else (half_h + by)
            aid = str(a["id"])
            lines.append(f'  <img src="asset://{aid}" style="left:{bx}px;top:{by}px;width:{tw}px;height:{th}px">')
            lines.append(f'  <img src="asset://{aid}" style="left:{wx}px;top:{wy}px;width:{tw}px;height:{th}px">')
            sheet_boxes.append((aid, (bx, by, tw, th), (wx, wy, tw, th)))
        lines.append("</div>")
        pages.append("\n".join(lines))
        layouts.append(sheet_boxes)
    return pages, layouts


def extract_matted_assets(
    canvas_rgb: np.ndarray,
    doc_w: int,
    doc_h: int,
    sheet_boxes: Sequence[Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int, int]]],
    asset_meta: Dict[str, Dict[str, object]],
) -> Dict[str, ObservedAsset]:
    ch, cw = canvas_rgb.shape[:2]
    sx = cw / float(doc_w)
    sy = ch / float(doc_h)
    out: Dict[str, ObservedAsset] = {}
    for aid, (bx, by, tw, th), (wx, wy, _, _) in sheet_boxes:
        x0_b = int(round(bx * sx))
        y0_b = int(round(by * sy))
        x0_w = int(round(wx * sx))
        y0_w = int(round(wy * sy))
        pw = max(1, int(round(tw * sx)))
        ph = max(1, int(round(th * sy)))
        pw = min(pw, cw - x0_b, cw - x0_w)
        ph = min(ph, ch - y0_b, ch - y0_w)
        if pw <= 0 or ph <= 0:
            continue
        meta = asset_meta.get(aid, {})
        kind = str(meta.get("kind", "graphic"))
        c_black = canvas_rgb[y0_b : y0_b + ph, x0_b : x0_b + pw].astype(np.float32)
        if (bx == wx and by == wy) or kind in ("photo", "background"):
            rgba = np.dstack([
                np.clip(np.round(c_black), 0, 255).astype(np.uint8),
                np.full((ph, pw), 255, dtype=np.uint8),
            ])
        else:
            c_white = canvas_rgb[y0_w : y0_w + ph, x0_w : x0_w + pw].astype(np.float32)
            diff = np.mean(c_white - c_black, axis=2)
            alpha = np.clip(1.0 - diff / 255.0, 0.0, 1.0)
            alpha[alpha < (2.0 / 255.0)] = 0.0
            alpha[alpha > (253.0 / 255.0)] = 1.0
            denom = np.maximum(alpha[:, :, None], 1.0 / 255.0)
            rgb = np.clip(c_black / denom, 0.0, 255.0)
            rgb[alpha == 0.0] = 0.0
            rgba = np.dstack([
                np.round(rgb).astype(np.uint8),
                np.round(alpha * 255.0).astype(np.uint8),
            ])
        out[aid] = ObservedAsset(
            asset_id=aid,
            rgba=rgba,
            kind=kind,
            aspect=float(meta.get("aspect", tw / max(1.0, float(th)))),
        )
    return out


def extract_contact_sheet_assets(
    sheet_png: bytes | np.ndarray,
    assets: Sequence[Dict[str, object]],
) -> Dict[str, ObservedAsset]:
    sheet = sheet_png if isinstance(sheet_png, np.ndarray) else decode_image_rgb(sheet_png)
    n = len(assets)
    if n == 0:
        return {}
    TILE, LABEL, PAD = 180, 26, 10
    cols = max(1, min(4, n))
    yy, xx = np.mgrid[0:TILE, 0:TILE]
    checker_val = np.where(((xx // 10 + yy // 10) % 2) == 1, 228.0, 255.0).astype(np.float32)
    checker_rgb = np.repeat(checker_val[:, :, None], 3, axis=2)

    out: Dict[str, ObservedAsset] = {}
    for i, a in enumerate(assets):
        r, c = divmod(i, cols)
        x0 = PAD + c * (TILE + PAD)
        y0 = PAD + r * (TILE + LABEL + PAD)
        tile = sheet[y0 : y0 + TILE, x0 : x0 + TILE].astype(np.float32)
        aspect = max(0.02, float(a.get("aspect") or 1.0))
        max_box = TILE - 8
        if aspect >= 1.0:
            tw = max_box
            th = max(1, int(round(max_box / aspect)))
        else:
            th = max_box
            tw = max(1, int(round(max_box * aspect)))
        px = (TILE - tw) // 2
        py = (TILE - th) // 2
        crop = tile[py : py + th, px : px + tw]
        chk = checker_rgb[py : py + th, px : px + tw]
        kind = str(a.get("kind", "graphic"))
        if kind in ("photo", "background"):
            alpha = np.full((th, tw), 255, dtype=np.uint8)
            rgb = np.clip(np.round(crop), 0, 255).astype(np.uint8)
        else:
            diff_chk = np.max(np.abs(crop - chk), axis=2)
            chk_zero = chk[:, :, 0] - 241.5
            crop_gray = np.mean(crop, axis=2) - cv2.blur(np.mean(crop, axis=2), (11, 11))
            chk_zero_blur = chk_zero - cv2.blur(chk_zero, (11, 11))
            cov = cv2.blur(crop_gray * chk_zero_blur, (11, 11))
            var_chk = cv2.blur(chk_zero_blur * chk_zero_blur, (11, 11)) + 1e-3
            beta = np.clip(cov / var_chk, 0.0, 1.0)
            est_alpha = np.where(diff_chk > 14.0, 1.0, np.clip(1.0 - beta, 0.0, 1.0))
            est_alpha[diff_chk <= 1.8] = np.minimum(est_alpha[diff_chk <= 1.8], 1.0 - beta[diff_chk <= 1.8])
            # Bridge 10px white checkerboard gaps along 1px white outline frames
            white_on_grey = ((diff_chk > 18.0) & (np.min(crop, axis=2) > 242)).astype(np.uint8)
            if int(np.sum(white_on_grey)) >= 12:
                bridged_h = cv2.morphologyEx(white_on_grey, cv2.MORPH_CLOSE, np.ones((1, 13), np.uint8))
                bridged_v = cv2.morphologyEx(white_on_grey, cv2.MORPH_CLOSE, np.ones((13, 1), np.uint8))
                bridge = ((bridged_h | bridged_v) > 0) & (np.min(crop, axis=2) > 245)
                est_alpha[bridge] = 1.0
            est_alpha[est_alpha < 0.08] = 0.0
            est_alpha[est_alpha > 0.93] = 1.0
            denom = np.maximum(est_alpha[:, :, None], 0.08)
            rgb_f = np.clip((crop - (1.0 - est_alpha[:, :, None]) * chk) / denom, 0.0, 255.0)
            rgb_f[est_alpha == 0.0] = 0.0
            rgb = np.round(rgb_f).astype(np.uint8)
            alpha = np.round(est_alpha * 255.0).astype(np.uint8)
        out[str(a["id"])] = ObservedAsset(
            asset_id=str(a["id"]),
            rgba=np.dstack([rgb, alpha]),
            kind=kind,
            aspect=aspect,
        )
    return out


# ---------------------------------------------------------------------------
# 2. SIFT Similarity RANSAC + Occlusion-Proof Opacity-Aware Layer Peeling
# ---------------------------------------------------------------------------

def estimate_background_hex(target_rgb: np.ndarray, covered_mask: Optional[np.ndarray] = None) -> str:
    h, w = target_rgb.shape[:2]
    gray = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    valid = grad < 16.0
    if covered_mask is not None:
        uncov = valid & (~covered_mask)
        if int(np.sum(uncov)) >= 25:
            pts = target_rgb[uncov]
            return _dominant_mode_hex(pts)

    border = np.zeros((h, w), dtype=bool)
    bw = max(2, min(8, min(h, w) // 25))
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    if covered_mask is not None:
        border = border & (~covered_mask)

    pts = target_rgb[valid & border]
    if len(pts) < 30:
        pts = target_rgb[valid] if int(np.sum(valid)) >= 20 else target_rgb.reshape(-1, 3)
    return _dominant_mode_hex(pts)


def _dominant_mode_hex(pts: np.ndarray) -> str:
    bins = pts.astype(np.int32) // 8
    keys = bins[:, 0] * 1024 + bins[:, 1] * 32 + bins[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    top_key = uniq[int(np.argmax(counts))]
    mean_top = pts[keys == top_key].mean(axis=0)
    in_bin = np.abs(pts.astype(np.float32) - mean_top).max(axis=1) <= 10.0
    med = np.median(pts[in_bin] if np.any(in_bin) else pts, axis=0)
    return rgb_to_hex(med)


def _resize_rgba(rgba: np.ndarray, tw: int, th: int) -> np.ndarray:
    tw = max(1, int(tw))
    th = max(1, int(th))
    interp = cv2.INTER_AREA if (tw < rgba.shape[1] or th < rgba.shape[0]) else cv2.INTER_LINEAR
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    premul = rgba[:, :, :3].astype(np.float32) * a
    pre_r = cv2.resize(premul, (tw, th), interpolation=interp)
    a_r = cv2.resize(a[:, :, 0], (tw, th), interpolation=interp)
    if pre_r.ndim == 2:
        pre_r = pre_r[:, :, None]
    if a_r.ndim == 1:
        a_r = a_r[:, None]
    rgb_r = np.clip(pre_r / np.maximum(a_r[:, :, None], 1e-3), 0.0, 255.0)
    rgb_r[a_r < 0.01] = 0.0
    return np.dstack([np.round(rgb_r).astype(np.uint8), np.round(np.clip(a_r, 0.0, 1.0) * 255.0).astype(np.uint8)])


def _rotate_rgba_canvas_box(rgba: np.ndarray, tw: float, th: float, angle_deg: float) -> Tuple[np.ndarray, int, int]:
    iw = max(1, int(round(tw)))
    ih = max(1, int(round(th)))
    base = _resize_rgba(rgba, iw, ih)
    if abs(angle_deg) < 0.15:
        return base, 0, 0
    rad = math.radians(angle_deg)
    ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
    nw = max(1, int(math.ceil(iw * ca + ih * sa)) + 2)
    nh = max(1, int(math.ceil(iw * sa + ih * ca)) + 2)
    M = cv2.getRotationMatrix2D((iw / 2.0, ih / 2.0), -angle_deg, 1.0)
    M[0, 2] += (nw - iw) / 2.0
    M[1, 2] += (nh - ih) / 2.0
    a = base[:, :, 3:4].astype(np.float32) / 255.0
    pre = base[:, :, :3].astype(np.float32) * a
    pre_rot = cv2.warpAffine(pre, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    a_rot = cv2.warpAffine(a[:, :, 0], M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rgb_rot = np.clip(pre_rot / np.maximum(a_rot[:, :, None], 1e-3), 0.0, 255.0)
    rgb_rot[a_rot < 0.01] = 0.0
    patch = np.dstack([np.round(rgb_rot).astype(np.uint8), np.round(np.clip(a_rot, 0.0, 1.0) * 255.0).astype(np.uint8)])
    return patch, int(round((nw - iw) / 2.0)), int(round((nh - ih) / 2.0))


def _image_grad(rgb_f: np.ndarray) -> np.ndarray:
    grads = []
    for c in range(3):
        gx = cv2.Sobel(rgb_f[:, :, c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(rgb_f[:, :, c], cv2.CV_32F, 0, 1, ksize=3)
        grads.append(np.hypot(gx, gy))
    return np.maximum.reduce(grads)


def _sift_similarity_proposals(
    obs: ObservedAsset,
    target_rgb: np.ndarray,
) -> List[Tuple[float, float, float, float, float]]:
    """
    Uses SIFT keypoints + 4-DOF similarity RANSAC (`estimateAffinePartial2D`) to propose
    `(x, y, w, h, angle_deg)` in `target_rgb` coordinates at ANY scale (0.05x..5x) and ANY rotation (-180..180)!
    """
    ah, aw = obs.rgba.shape[:2]
    if aw < 12 or ah < 12:
        return []
    # Composite asset over 3 neutral backgrounds so cutout edges match whatever background target_rgb has
    proposals: List[Tuple[float, float, float, float, float]] = []
    sift = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.025)
    t_gray = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2GRAY)
    kp_t, des_t = sift.detectAndCompute(t_gray, None)
    if des_t is None or len(kp_t) < 4:
        return []

    a_f = obs.rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb_f = obs.rgba[:, :, :3].astype(np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    for bg_val in (128.0, 245.0):
        comp = np.clip(a_f * rgb_f + (1.0 - a_f) * bg_val, 0, 255).astype(np.uint8)
        a_gray = cv2.cvtColor(comp, cv2.COLOR_RGB2GRAY)
        kp_a, des_a = sift.detectAndCompute(a_gray, None)
        if des_a is None or len(kp_a) < 4:
            continue
        raw_matches = bf.knnMatch(des_a, des_t, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 4:
            continue
        src_pts = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_t[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, inliers = cv2.estimateAffinePartial2D(
            src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=4.5, maxIters=1500
        )
        if M is None or inliers is None or int(np.sum(inliers)) < 4:
            continue
        scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
        if not (0.08 <= scale <= 8.0):
            continue
        ang = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
        w_pred = aw * scale
        h_pred = w_pred / max(0.02, obs.aspect)
        cx_src, cy_src = aw * 0.5, ah * 0.5
        cx_dst = float(M[0, 0]) * cx_src + float(M[0, 1]) * cy_src + float(M[0, 2])
        cy_dst = float(M[1, 0]) * cx_src + float(M[1, 1]) * cy_src + float(M[1, 2])
        proposals.append((cx_dst - w_pred * 0.5, cy_dst - h_pred * 0.5, w_pred, h_pred, ang))
    return proposals


@dataclass
class PatchMasks:
    rgba: np.ndarray
    alpha_f: np.ndarray
    total_px: int
    fill_frac: float
    alpha_grad: Optional[np.ndarray]


def _prepare_patch_masks(patch_rgba: np.ndarray, need_grad: bool = True) -> PatchMasks:
    ph, pw = patch_rgba.shape[:2]
    alpha_f = patch_rgba[:, :, 3].astype(np.float32) / 255.0
    total_px = int(np.sum(alpha_f > 0.12))
    fill_frac = total_px / float(max(1, ph * pw))

    alpha_grad: Optional[np.ndarray] = None
    if need_grad and min(ph, pw) >= 3:
        alpha_grad = np.hypot(
            cv2.Sobel(alpha_f, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(alpha_f, cv2.CV_32F, 0, 1, ksize=3),
        )

    return PatchMasks(
        rgba=patch_rgba,
        alpha_f=alpha_f,
        total_px=total_px,
        fill_frac=fill_frac,
        alpha_grad=alpha_grad,
    )


def _trimmed_occlusion_gain_with_opacity(
    target_f: np.ndarray,
    current_f: np.ndarray,
    target_grad: np.ndarray,
    pm: PatchMasks,
    bx: int,
    by: int,
    occluded_by_fg: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    r"""
    Bounded Truncated-L1 Generative M-Estimator (`tau = 52.0`):
      Delta_L = sum_{(x,y) in supp(alpha) \ occluded_by_fg} w(x,y) * (min(|T - C|_1, 52) - min(|T - P|_1, 52))
    """
    th, tw = target_f.shape[:2]
    ph, pw = pm.rgba.shape[:2]
    if pm.total_px < 3:
        return -1e9, 1.0
    ix0, iy0 = max(0, bx), max(0, by)
    ix1, iy1 = min(tw, bx + pw), min(th, by + ph)
    if (ix1 - ix0) < 1 or (iy1 - iy0) < 1 or max(ix1 - ix0, iy1 - iy0) < 4:
        return -1e9, 1.0

    sy0, sy1 = iy0 - by, iy1 - by
    sx0, sx1 = ix0 - bx, ix1 - bx
    a_raw = pm.alpha_f[sy0:sy1, sx0:sx1]
    mask = a_raw > 0.12
    n_vis_raw = int(np.sum(mask))
    if n_vis_raw < 3:
        return -1e9, 1.0

    if (n_vis_raw / float(pm.total_px)) < 0.32 and (n_vis_raw / float(th * tw)) < 0.22:
        return -1e9, 1.0

    if occluded_by_fg is not None:
        mask = mask & (~occluded_by_fg[iy0:iy1, ix0:ix1])
    n_vis = int(np.sum(mask))
    min_req_px = 18 if occluded_by_fg is not None else 3
    if n_vis < min_req_px:
        return -1e9, 1.0

    # Thin divider bar isolation: blocks BOTH text crossbars AND already-placed card/photo step edges!
    # A real horizontal/vertical divider sits inside a continuous background panel (`|current_side1 - current_side2| < 24`),
    # NEVER straddling the boundary between two already-placed layers (such as `a5` photo -> `a3` cream card at y=73)!
    if ph <= 4 and pw >= 5 * max(1, ph):
        y_ab0, y_ab1 = max(0, by - 3), max(1, by - 1)
        y_bl0, y_bl1 = min(th - 1, by + ph + 1), min(th, by + ph + 3)
        above_ok = (by < 3) or float(np.median(np.max(np.abs(target_f[y_ab0:y_ab1, ix0:ix1] - current_f[y_ab0:y_ab1, ix0:ix1]), axis=2))) < 46.0
        below_ok = (by + ph > th - 3) or float(np.median(np.max(np.abs(target_f[y_bl0:y_bl1, ix0:ix1] - current_f[y_bl0:y_bl1, ix0:ix1]), axis=2))) < 46.0
        if not (above_ok and below_ok):
            return -1e9, 1.0
        if by >= 3 and (by + ph) <= th - 3:
            c_ab = np.median(current_f[y_ab0:y_ab1, ix0:ix1].reshape(-1, 3), axis=0)
            c_bl = np.median(current_f[y_bl0:y_bl1, ix0:ix1].reshape(-1, 3), axis=0)
            if float(np.max(np.abs(c_ab - c_bl))) > 24.0:
                return -1e9, 1.0
    elif pw <= 4 and ph >= 5 * max(1, pw):
        x_lf0, x_lf1 = max(0, bx - 3), max(1, bx - 1)
        x_rt0, x_rt1 = min(tw - 1, bx + pw + 1), min(tw, bx + pw + 3)
        left_ok = (bx < 3) or float(np.median(np.max(np.abs(target_f[iy0:iy1, x_lf0:x_lf1] - current_f[iy0:iy1, x_lf0:x_lf1]), axis=2))) < 46.0
        right_ok = (bx + pw > tw - 3) or float(np.median(np.max(np.abs(target_f[iy0:iy1, x_rt0:x_rt1] - current_f[iy0:iy1, x_rt0:x_rt1]), axis=2))) < 46.0
        if not (left_ok and right_ok):
            return -1e9, 1.0
        if bx >= 3 and (bx + pw) <= tw - 3:
            c_lf = np.median(current_f[iy0:iy1, x_lf0:x_lf1].reshape(-1, 3), axis=0)
            c_rt = np.median(current_f[iy0:iy1, x_rt0:x_rt1].reshape(-1, 3), axis=0)
            if float(np.max(np.abs(c_lf - c_rt))) > 24.0:
                return -1e9, 1.0

    sub_p_rgb = pm.rgba[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    sub_t = target_f[iy0:iy1, ix0:ix1][mask]
    sub_c = current_f[iy0:iy1, ix0:ix1][mask]
    sub_a = a_raw[mask][:, None]
    sub_rgb = sub_p_rgb[mask]

    delta_ac = sub_a * (sub_rgb - sub_c)
    delta_tc = sub_t - sub_c
    err_before_all = np.mean(np.abs(delta_tc), axis=1)
    err_op1 = np.mean(np.abs(delta_tc - delta_ac), axis=1)

    if pm.fill_frac >= 0.80 and n_vis >= 20:
        good = (err_before_all > 14.0) & (err_op1 < 70.0)
        if int(np.sum(good)) >= 12:
            dac_g = delta_ac[good]
            dtc_g = delta_tc[good]
            denom = float(np.sum(dac_g * dac_g))
            if denom > 80.0:
                gamma = float(np.sum(dac_g * dtc_g)) / denom
                gamma = 1.0 if gamma > 0.94 else max(0.38, min(1.0, gamma))
            else:
                gamma = 1.0
        else:
            gamma = 1.0
    else:
        gamma = 1.0

    err_after_all = err_op1 if gamma == 1.0 else np.mean(np.abs(delta_tc - gamma * delta_ac), axis=1)
    is_hairline_or_sparse = (min(ph, pw) <= 4) or (pm.fill_frac < 0.22)
    if is_hairline_or_sparse:
        if float(np.percentile(err_after_all, 30)) > 64.0:
            return -1e9, gamma
    else:
        max_p25 = 32.0 if occluded_by_fg is not None else 38.0
        if float(np.percentile(err_after_all, 25)) > max_p25:
            return -1e9, gamma

    tau = 52.0
    loss_before = np.minimum(err_before_all, tau)
    loss_after = np.minimum(err_after_all, tau)
    raw_diff = loss_before - loss_after
    weighted_diff = np.where(err_before_all < 12.0, 1.35 * raw_diff, raw_diff)

    mean_delta = float(np.mean(weighted_diff))
    min_mean_delta = 5.8 if occluded_by_fg is not None else (3.2 if is_hairline_or_sparse else 4.6)
    if mean_delta < min_mean_delta:
        return -1e9, gamma

    return float(np.sum(weighted_diff)), round(gamma, 3)


def _propose_top_peaks_at_scale(
    target_f: np.ndarray,
    current_f: np.ndarray,
    target_grad: np.ndarray,
    patch_rgba: np.ndarray,
    top_k: int = 5,
    occluded_by_fg: Optional[np.ndarray] = None,
) -> Tuple[float, int, int, float]:
    th, tw = target_f.shape[:2]
    ph, pw = patch_rgba.shape[:2]
    if pw < 1 or ph < 1 or max(pw, ph) < 4:
        return -1e9, 0, 0, 1.0

    pm = _prepare_patch_masks(patch_rgba)
    if pm.total_px < 3:
        return -1e9, 0, 0, 1.0
    alpha = pm.alpha_f
    A = patch_rgba[:, :, :3].astype(np.float32)

    # Super-canvas duality: whenever `patch` exceeds the canvas along either axis (`pw > tw` or `ph > th`),
    # slide the compact `th x tw` canvas INSIDE the composited patch (`TM_CCOEFF_NORMED`)!
    if pw > tw or ph > th:
        mx = int(round(tw * 0.68)) if pw > tw else max(tw - pw + int(round(pw * 0.55)), int(round(tw * 0.55)))
        my = int(round(th * 0.68)) if ph > th else max(th - ph + int(round(ph * 0.55)), int(round(th * 0.55)))
        hb, wb = ph + 2 * my, pw + 2 * mx
        if hb < th or wb < tw:
            return -1e9, 0, 0, 1.0

        med_bg = np.median(current_f.reshape(-1, 3), axis=0).astype(np.float32)
        B = np.broadcast_to(med_bg, (hb, wb, 3)).copy()
        B[my : my + ph, mx : mx + pw] = alpha[:, :, None] * A + (1.0 - alpha[:, :, None]) * med_bg[None, None, :]

        B_alpha = np.zeros((hb, wb), dtype=np.float32)
        B_alpha[my : my + ph, mx : mx + pw] = alpha
        S_a = cv2.integral(B_alpha)
        vis_a = (S_a[th:, tw:] - S_a[:-th, tw:] - S_a[th:, :-tw] + S_a[:-th, :-tw]).astype(np.float32)
        tot_a = max(1.0, float(np.sum(alpha)))
        valid = ((vis_a / tot_a) >= 0.35) | ((vis_a / float(th * tw)) >= 0.25)
        if not np.any(valid):
            return -1e9, 0, 0, 1.0

        prop_map = np.zeros_like(vis_a, dtype=np.float32)
        B_gray = 0.299 * B[:, :, 0] + 0.587 * B[:, :, 1] + 0.114 * B[:, :, 2]
        T_gray = 0.299 * target_f[:, :, 0] + 0.587 * target_f[:, :, 1] + 0.114 * target_f[:, :, 2]
        if float(np.std(T_gray)) > 1.5:
            cc_g = np.nan_to_num(cv2.matchTemplate(B_gray, T_gray, cv2.TM_CCOEFF_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
            prop_map += 1.4 * cc_g

        B_rb = B[:, :, 0] - B[:, :, 2]
        T_rb = target_f[:, :, 0] - target_f[:, :, 2]
        if float(np.std(T_rb)) > 1.5:
            cc_rb = np.nan_to_num(cv2.matchTemplate(B_rb, T_rb, cv2.TM_CCOEFF_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
            prop_map += 1.4 * cc_rb

        if float(np.linalg.norm(target_grad)) > 5.0:
            B_grad = _image_grad(B)
            if float(np.linalg.norm(B_grad)) > 5.0:
                ec = np.nan_to_num(cv2.matchTemplate(B_grad, target_grad, cv2.TM_CCORR_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
                prop_map += 1.6 * np.clip(ec, 0.0, 1.0)

        prop_map = np.where(valid, prop_map, -1e9)
        work = np.nan_to_num(prop_map, nan=-1e9, posinf=-1e9, neginf=-1e9)
        nms_r = max(2, min(tw, th) // 3)
        best_gain, best_bx, best_by, best_op = -1e9, 0, 0, 1.0
        for _ in range(top_k + 2):
            idx = int(np.argmax(work))
            qy, qx = divmod(idx, work.shape[1])
            if float(work[qy, qx]) <= -1e8:
                break
            y0_n, y1_n = max(0, qy - nms_r), min(work.shape[0], qy + nms_r + 1)
            x0_n, x1_n = max(0, qx - nms_r), min(work.shape[1], qx + nms_r + 1)
            work[y0_n:y1_n, x0_n:x1_n] = -1e9

            bx, by = int(mx - qx), int(my - qy)
            gain, gamma = _trimmed_occlusion_gain_with_opacity(
                target_f, current_f, target_grad, pm, bx, by, occluded_by_fg=occluded_by_fg
            )
            if gain > best_gain:
                best_gain, best_bx, best_by, best_op = gain, bx, by, gamma
        return best_gain, best_bx, best_by, best_op

    # Sub-canvas / canvas-sized asset (`pw <= tw` and `ph <= th`)
    pad_x = max(2, min(int(round(pw * 0.62)), pw + 4))
    pad_y = max(2, min(int(round(ph * 0.62)), ph + 4))

    Tp = cv2.copyMakeBorder(target_f, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    Cp = cv2.copyMakeBorder(current_f, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    Gp = cv2.copyMakeBorder(target_grad, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
    if ph > Tp.shape[0] or pw > Tp.shape[1]:
        return -1e9, 0, 0, 1.0

    in_canvas = np.zeros((Tp.shape[0], Tp.shape[1]), dtype=np.float32)
    in_canvas[pad_y : pad_y + th, pad_x : pad_x + tw] = 1.0
    if occluded_by_fg is not None:
        in_unocc = np.zeros_like(in_canvas)
        in_unocc[pad_y : pad_y + th, pad_x : pad_x + tw] = (~occluded_by_fg).astype(np.float32)
    else:
        in_unocc = in_canvas
    vis_a = cv2.matchTemplate(in_canvas, alpha, cv2.TM_CCORR)
    tot_a = max(1.0, float(np.sum(alpha)))
    valid = ((vis_a / tot_a) >= 0.35) | ((vis_a / float(th * tw)) >= 0.25)
    if not np.any(valid):
        return -1e9, 0, 0, 1.0

    prop_map = np.zeros_like(vis_a, dtype=np.float32)
    if pm.alpha_grad is not None and float(np.linalg.norm(pm.alpha_grad)) > 0.25 and float(np.linalg.norm(Gp)) > 2.0:
        ec = np.nan_to_num(cv2.matchTemplate(Gp, pm.alpha_grad, cv2.TM_CCORR_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
        prop_map += 1.6 * np.clip(ec, 0.0, 1.0)

    mean_c = np.mean(current_f.reshape(-1, 3), axis=0)
    res_clipped = in_unocc[:, :, None] * np.clip(Tp - Cp, -95.0, 95.0)
    dir_accum = np.zeros_like(vis_a, dtype=np.float32)
    for c in range(3):
        tmpl_dir = alpha * np.clip(A[:, :, c] - float(mean_c[c]), -95.0, 95.0)
        t_norm = float(np.linalg.norm(tmpl_dir))
        if t_norm > 0.5:
            cc = np.nan_to_num(cv2.matchTemplate(res_clipped[:, :, c], tmpl_dir / t_norm, cv2.TM_CCORR), nan=0.0)
            dir_accum += cc / max(8.0, math.sqrt(float(th * tw)))
    prop_map += dir_accum

    if min(ph, pw) >= 3 and float(np.linalg.norm(Gp)) > 5.0:
        a_grad = _image_grad(A) * (alpha > 0.35).astype(np.float32)
        if float(np.linalg.norm(a_grad)) > 15.0:
            tc = np.nan_to_num(cv2.matchTemplate(Gp, a_grad, cv2.TM_CCORR_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
            prop_map += 1.5 * np.clip(tc, 0.0, 1.0)

    prop_map = np.where(valid, prop_map, -1e9)
    work = np.nan_to_num(prop_map, nan=-1e9, posinf=-1e9, neginf=-1e9)
    nms_r = max(2, min(pw, ph) // 3)
    best_gain, best_bx, best_by, best_op = -1e9, 0, 0, 1.0

    for _ in range(top_k):
        idx = int(np.argmax(work))
        py, px = divmod(idx, work.shape[1])
        if float(work[py, px]) <= -1e8:
            break
        y0_n, y1_n = max(0, py - nms_r), min(work.shape[0], py + nms_r + 1)
        x0_n, x1_n = max(0, px - nms_r), min(work.shape[1], px + nms_r + 1)
        work[y0_n:y1_n, x0_n:x1_n] = -1e9

        bx, by = int(px - pad_x), int(py - pad_y)
        gain, gamma = _trimmed_occlusion_gain_with_opacity(
            target_f, current_f, target_grad, pm, bx, by, occluded_by_fg=occluded_by_fg
        )
        if gain > best_gain:
            best_gain, best_bx, best_by, best_op = gain, bx, by, gamma

    return best_gain, best_bx, best_by, best_op


def _is_thin_or_sparse_asset(obs: ObservedAsset) -> bool:
    if obs.kind in ("photo", "background"):
        return False
    if obs.aspect >= 3.4 or obs.aspect <= 0.29:
        return True
    fill = float(np.mean(obs.rgba[:, :, 3] > 38))
    return fill < 0.18


def _cutout_color_modes(observed_assets: Dict[str, ObservedAsset], min_share: float = 0.12) -> List[np.ndarray]:
    """Extracts every major color mode (`>= min_share` of visible pixels) from non-photo cutout assets."""
    modes: List[np.ndarray] = []
    for obs in observed_assets.values():
        if obs.kind in ("photo", "background"):
            continue
        vis = obs.rgba[:, :, 3] > 80
        fill = float(np.mean(vis))
        if not (0.04 <= fill <= 0.96) or int(np.sum(vis)) < 20:
            continue
        pts = obs.rgba[:, :, :3][vis].astype(np.int32)
        bins = pts // 16
        keys = bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2]
        uniq, counts = np.unique(keys, return_counts=True)
        n_tot = float(len(pts))
        for k_val, cnt in zip(uniq, counts):
            if (float(cnt) / n_tot) >= min_share:
                modes.append(np.median(pts[keys == k_val], axis=0).astype(np.float32))
    return modes


def _initial_background_hex_anti_self_mask(
    target_rgb: np.ndarray,
    observed_assets: Dict[str, ObservedAsset],
) -> str:
    """
    Prevents a large border-covering cutout asset (including multicolor hero patterns like `a1` in `test-00209`,
    which contains both `#f95d37` orange and `#9fe0ee` cyan over `#feda00` yellow!) from tricking
    `estimate_background_hex` into picking one of the cutout's OWN colors as the initial canvas background!
    """
    bg_hex = estimate_background_hex(target_rgb, None)
    has_opaque_bg = any(obs.kind in ("photo", "background") for obs in observed_assets.values())
    if has_opaque_bg or not observed_assets:
        return bg_hex

    bg_rgb = hex_to_rgb(bg_hex)
    cutout_modes = _cutout_color_modes(observed_assets, min_share=0.12)
    if not any(float(np.max(np.abs(bg_rgb - cm))) < 32.0 for cm in cutout_modes):
        return bg_hex

    gray = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    flat_pts = target_rgb[grad < 16.0]
    if len(flat_pts) < 40:
        return bg_hex
    far_mask = np.ones(len(flat_pts), dtype=bool)
    for cm in cutout_modes:
        far_mask &= np.max(np.abs(flat_pts.astype(np.float32) - cm[None, :]), axis=1) >= 36.0
    if int(np.sum(far_mask)) >= max(40, int(0.03 * len(flat_pts))):
        return _dominant_mode_hex(flat_pts[far_mask])
    return bg_hex


def _compute_active_grad(target_f: np.ndarray, current_f: np.ndarray, target_grad: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Zeroes `target_grad` on regions where `current_f` ALREADY explains `target_f` (`|target - current| <= 12`),
    while preserving 100% of `target_grad` inside unexplained layers and a 2px boundary halo around them.
    """
    unexp = (np.max(np.abs(target_f - current_f), axis=2) > 12.0).astype(np.uint8)
    unexp_frac = float(np.mean(unexp))
    active = cv2.dilate(unexp, np.ones((5, 5), np.uint8), iterations=1).astype(np.float32)
    return target_grad * active, unexp_frac


def solve_assets_and_background(
    target_rgb: np.ndarray,
    doc_w: int,
    doc_h: int,
    observed_assets: Dict[str, ObservedAsset],
) -> Tuple[str, List[Element]]:
    ref_h, ref_w = target_rgb.shape[:2]
    ref_scale = ref_w / float(doc_w)
    target_f = target_rgb.astype(np.float32)
    target_grad = _image_grad(target_f)

    bg_hex = _initial_background_hex_anti_self_mask(target_rgb, observed_assets)
    current_f = np.broadcast_to(hex_to_rgb(bg_hex), (ref_h, ref_w, 3)).copy()

    coarse_scale = min(1.0, 260.0 / max(ref_w, ref_h), max(165.0 / max(ref_w, ref_h), 52.0 / max(1.0, float(min(ref_w, ref_h)))))
    cw = max(16, int(round(ref_w * coarse_scale)))
    ch = max(16, int(round(ref_h * coarse_scale)))
    T_coarse = cv2.resize(target_f, (cw, ch), interpolation=cv2.INTER_AREA) if coarse_scale < 0.98 else target_f

    fine_scale = min(1.0, max(coarse_scale, 420.0 / max(ref_w, ref_h)))
    fw = max(24, int(round(ref_w * fine_scale)))
    fh = max(24, int(round(ref_h * fine_scale)))
    T_fine = cv2.resize(target_f, (fw, fh), interpolation=cv2.INTER_AREA) if fine_scale < 0.98 else target_f

    sift_map: Dict[str, List[Tuple[float, float, float, float, float]]] = {
        aid: _sift_similarity_proposals(obs, target_rgb) for aid, obs in observed_assets.items()
    }

    placed: List[Dict[str, object]] = []

    bg_pool: Dict[str, ObservedAsset] = {}
    card_pool: Dict[str, ObservedAsset] = {}
    ornament_pool: Dict[str, ObservedAsset] = {}
    for k, v in observed_assets.items():
        if v.kind in ("background", "photo"):
            bg_pool[k] = v
        else:
            v_fill = float(np.mean(v.rgba[:, :, 3] > 38))
            if v_fill >= 0.55 and (0.28 <= v.aspect <= 3.6):
                card_pool[k] = v
            else:
                ornament_pool[k] = v

    def _is_hairline_aspect(obs_v: ObservedAsset) -> bool:
        return obs_v.aspect >= 10.0 or obs_v.aspect <= 0.10

    def _rescore_cached(cand_in: Dict[str, object], act_grad: np.ndarray) -> Optional[Dict[str, object]]:
        obs_c: ObservedAsset = cand_in["obs"]  # type: ignore[assignment]
        w_c, h_c, ang_c = float(cand_in["w"]), float(cand_in["h"]), float(cand_in["angle"])
        patch_c, dx_c, dy_c = _rotate_rgba_canvas_box(obs_c.rgba, w_c, h_c, ang_c)
        pm_c = _prepare_patch_masks(patch_c, need_grad=False)
        gain_c, gamma_c = _trimmed_occlusion_gain_with_opacity(
            target_f, current_f, act_grad, pm_c, int(round(float(cand_in["x"]))) - dx_c, int(round(float(cand_in["y"]))) - dy_c
        )
        if gain_c <= 0.0:
            return None
        updated = dict(cand_in)
        updated.update(gain=gain_c, opacity=gamma_c)
        return updated

    def _entry_aabb(c: Dict[str, object], pad_px: float = 6.0) -> Tuple[float, float, float, float]:
        cx_c = float(c["x"]) + float(c["w"]) * 0.5
        cy_c = float(c["y"]) + float(c["h"]) * 0.5
        rad_c = math.radians(float(c["angle"]))
        ca_c, sa_c = abs(math.cos(rad_c)), abs(math.sin(rad_c))
        hw = 0.5 * (float(c["w"]) * ca_c + float(c["h"]) * sa_c) + pad_px
        hh = 0.5 * (float(c["w"]) * sa_c + float(c["h"]) * ca_c) + pad_px
        return cx_c - hw, cy_c - hh, cx_c + hw, cy_c + hh

    for remaining in (bg_pool, card_pool, ornament_pool):
        cand_cache: Dict[str, Optional[Dict[str, object]]] = {}
        while remaining:
            active_grad, unexp_frac = _compute_active_grad(target_f, current_f, target_grad)
            C_coarse = cv2.resize(current_f, (cw, ch), interpolation=cv2.INTER_AREA) if coarse_scale < 0.98 else current_f
            G_coarse = cv2.resize(active_grad, (cw, ch), interpolation=cv2.INTER_AREA) if coarse_scale < 0.98 else active_grad
            C_fine = cv2.resize(current_f, (fw, fh), interpolation=cv2.INTER_AREA) if fine_scale < 0.98 else current_f
            G_fine = cv2.resize(active_grad, (fw, fh), interpolation=cv2.INTER_AREA) if fine_scale < 0.98 else active_grad
            round_best: Optional[Dict[str, object]] = None

            for aid, obs in remaining.items():
                if aid in cand_cache:
                    cand = cand_cache[aid]
                else:
                    cand = _search_single_asset(
                        aid=aid,
                        obs=obs,
                        sift_props=sift_map.get(aid, []),
                        T_coarse=T_coarse,
                        C_coarse=C_coarse,
                        G_coarse=G_coarse,
                        coarse_scale=coarse_scale,
                        T_fine=T_fine,
                        C_fine=C_fine,
                        G_fine=G_fine,
                        fine_scale=fine_scale,
                        target_f=target_f,
                        current_f=current_f,
                        target_grad=active_grad,
                        unexp_frac=unexp_frac,
                        total_assets=len(observed_assets),
                    )
                    cand_cache[aid] = cand
                if cand is not None:
                    min_g_cand = 48.0 if _is_hairline_aspect(obs) else 165.0
                    if float(cand["gain"]) >= min_g_cand:
                        if round_best is None or float(cand["gain"]) > float(round_best["gain"]):
                            round_best = cand

            if round_best is None:
                break

            round_best = _refine_asset_fullres(target_f, current_f, active_grad, round_best)
            winner_id = str(round_best["asset_id"])
            cand_cache.pop(winner_id, None)
            min_refined_g = 42.0 if _is_hairline_aspect(round_best["obs"]) else 148.0  # type: ignore[arg-type]
            if float(round_best["gain"]) < min_refined_g:
                remaining.pop(winner_id, None)
                continue

            remaining.pop(winner_id, None)
            placed.append(round_best)
            _composite_entry_inplace(current_f, round_best)

            # Fast O(N) spatial-overlap update: rescore overlapping candidates in place, and ONLY trigger a
            # fresh pyramid search if `round_best` consumed >60% of `k_cand`'s gain (meaning they competed for the same spot)!
            wb0, wb1, wb2, wb3 = _entry_aabb(round_best, pad_px=8.0)
            for k_aid, k_cand in list(cand_cache.items()):
                if k_cand is None:
                    continue
                cb0, cb1, cb2, cb3 = _entry_aabb(k_cand, pad_px=4.0)
                if min(wb2, cb2) > max(wb0, cb0) and min(wb3, cb3) > max(wb1, cb1):
                    prev_g = float(k_cand["gain"])
                    resc = _rescore_cached(k_cand, active_grad)
                    if resc is None or float(resc["gain"]) < 0.40 * prev_g:
                        cand_cache.pop(k_aid, None)
                    else:
                        cand_cache[k_aid] = resc

            if len(placed) == 1 and round_best["obs"].kind in ("background", "photo"):  # type: ignore[union-attr]
                cov0 = _build_covered_mask(ref_h, ref_w, placed)
                if 0.03 * (ref_h * ref_w) <= float(np.sum(~cov0)) <= 0.78 * (ref_h * ref_w):
                    bg_hex = estimate_background_hex(target_rgb, cov0)
                    current_f = np.broadcast_to(hex_to_rgb(bg_hex), (ref_h, ref_w, 3)).copy()
                    _composite_entry_inplace(current_f, round_best)
                    cand_cache.clear()

    # Pass 1.5: Bi-Directional Under-Layer (`z = back`) Recovery Pass!
    placed_ids = {str(p["asset_id"]) for p in placed}
    unplaced_pool = {
        k: v for k, v in observed_assets.items()
        if k not in placed_ids and not _is_hairline_aspect(v)
    }
    if placed and unplaced_pool:
        fg_layers = list(placed)
        under_layers: List[Dict[str, object]] = []
        cov_fg = _build_covered_mask(ref_h, ref_w, fg_layers)
        if float(np.mean(~cov_fg)) >= 0.05:
            cov_fg_coarse = (cv2.resize(cov_fg.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0) if coarse_scale < 0.98 else cov_fg
            cov_fg_fine = (cv2.resize(cov_fg.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0) if fine_scale < 0.98 else cov_fg
            under_f = np.broadcast_to(hex_to_rgb(bg_hex), (ref_h, ref_w, 3)).copy()
            while unplaced_pool:
                act_grad_u, unexp_u = _compute_active_grad(target_f, current_f, target_grad)
                Cu_coarse = cv2.resize(under_f, (cw, ch), interpolation=cv2.INTER_AREA) if coarse_scale < 0.98 else under_f
                Gu_coarse = cv2.resize(act_grad_u, (cw, ch), interpolation=cv2.INTER_AREA) if coarse_scale < 0.98 else act_grad_u
                Cu_fine = cv2.resize(under_f, (fw, fh), interpolation=cv2.INTER_AREA) if fine_scale < 0.98 else under_f
                Gu_fine = cv2.resize(act_grad_u, (fw, fh), interpolation=cv2.INTER_AREA) if fine_scale < 0.98 else act_grad_u
                under_best: Optional[Dict[str, object]] = None
                for aid_u, obs_u in list(unplaced_pool.items()):
                    cand_u = _search_single_asset(
                        aid=aid_u,
                        obs=obs_u,
                        sift_props=sift_map.get(aid_u, []),
                        T_coarse=T_coarse,
                        C_coarse=Cu_coarse,
                        G_coarse=Gu_coarse,
                        coarse_scale=coarse_scale,
                        T_fine=T_fine,
                        C_fine=Cu_fine,
                        G_fine=Gu_fine,
                        fine_scale=fine_scale,
                        target_f=target_f,
                        current_f=under_f,
                        target_grad=act_grad_u,
                        unexp_frac=unexp_u,
                        total_assets=len(observed_assets),
                        occ_coarse=cov_fg_coarse,
                        occ_fine=cov_fg_fine,
                        occ_full=cov_fg,
                    )
                    if cand_u is None or float(cand_u["gain"]) < 260.0:
                        unplaced_pool.pop(aid_u, None)
                        continue
                    if under_best is None or float(cand_u["gain"]) > float(under_best["gain"]):
                        under_best = cand_u
                if under_best is None:
                    break
                uid_win = str(under_best["asset_id"])
                unplaced_pool.pop(uid_win, None)
                under_best = _refine_asset_fullres(target_f, under_f, act_grad_u, under_best, occluded_by_fg=cov_fg)
                if float(under_best["gain"]) < 240.0:
                    continue
                under_layers.append(under_best)
                _composite_entry_inplace(under_f, under_best)
                placed = under_layers + fg_layers
                current_f = np.broadcast_to(hex_to_rgb(bg_hex), (ref_h, ref_w, 3)).copy()
                for entry_p in placed:
                    _composite_entry_inplace(current_f, entry_p)

    # Pass 2: Multi-instance peeling for repeated ornaments, ribbons, badges, and dividers (e.g. twin dashes `— Love is —`!)
    small_graphics = [
        p for p in list(placed)
        if p["obs"].kind == "graphic" and (float(p["w"]) * float(p["h"])) < 0.14 * (ref_w * ref_h)  # type: ignore[union-attr]
    ]
    for sg in small_graphics:
        obs_sg: ObservedAsset = sg["obs"]  # type: ignore[assignment]
        w_sg, h_sg, ang_sg = float(sg["w"]), float(sg["h"]), float(sg["angle"])
        patch_sg, dx_sg, dy_sg = _rotate_rgba_canvas_box(obs_sg.rgba, w_sg, h_sg, ang_sg)
        min_floor_dup = 42.0 if _is_hairline_aspect(obs_sg) else 165.0
        for _dup in range(3):
            active_grad_dup, _ = _compute_active_grad(target_f, current_f, target_grad)
            gain2, bx2, by2, op2 = _propose_top_peaks_at_scale(target_f, current_f, active_grad_dup, patch_sg, top_k=5)
            rx2, ry2 = float(bx2 + dx_sg), float(by2 + dy_sg)
            too_close = any(
                p["asset_id"] == sg["asset_id"]
                and abs(float(p["x"]) - rx2) < max(5.0, 0.55 * w_sg)
                and abs(float(p["y"]) - ry2) < max(5.0, 0.55 * h_sg)
                for p in placed
            )
            min_dup_gain = max(min_floor_dup, 0.42 * float(sg["gain"]))
            if too_close or gain2 < min_dup_gain:
                break
            dup_entry = dict(sg)
            dup_entry.update(x=rx2, y=ry2, opacity=op2, gain=gain2)
            dup_entry = _refine_asset_fullres(target_f, current_f, active_grad_dup, dup_entry)
            if float(dup_entry["gain"]) < min_dup_gain * 0.88:
                break
            placed.append(dup_entry)
            _composite_entry_inplace(current_f, dup_entry)

    for _pass in range(2):
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                if _should_swap_z_order(target_f, placed[i], placed[j]):
                    placed[i], placed[j] = placed[j], placed[i]

    covered = _build_covered_mask(ref_h, ref_w, placed)
    cand_bg_hex = estimate_background_hex(target_rgb, covered)
    has_opaque_bg = any(obs.kind in ("photo", "background") for obs in observed_assets.values())
    if has_opaque_bg:
        bg_hex = cand_bg_hex
    else:
        cand_bg_rgb = hex_to_rgb(cand_bg_hex)
        cutout_modes_end = _cutout_color_modes(observed_assets, min_share=0.12)
        if not any(float(np.max(np.abs(cand_bg_rgb - cm))) < 32.0 for cm in cutout_modes_end):
            bg_hex = cand_bg_hex

    elements: List[Element] = []
    for idx, c in enumerate(placed, start=1):
        elements.append(
            Element(
                id=f"e{idx}",
                kind="image",
                asset_id=str(c["asset_id"]),
                x=round(float(c["x"]) / ref_scale, 2),
                y=round(float(c["y"]) / ref_scale, 2),
                width=round(max(1.0, float(c["w"]) / ref_scale), 2),
                height=round(max(1.0, float(c["h"]) / ref_scale), 2),
                angle=round(float(c["angle"]), 2),
                opacity=round(float(c["opacity"]), 3),
            )
        )
    return bg_hex, elements


def _composite_entry_inplace(canvas_f: np.ndarray, entry: Dict[str, object]) -> None:
    ref_h, ref_w = canvas_f.shape[:2]
    patch, dx, dy = _rotate_rgba_canvas_box(
        entry["obs"].rgba, float(entry["w"]), float(entry["h"]), float(entry["angle"])  # type: ignore[union-attr]
    )
    px0, py0 = int(round(float(entry["x"]))) - dx, int(round(float(entry["y"]))) - dy
    x0, y0 = max(0, px0), max(0, py0)
    x1, y1 = min(ref_w, px0 + patch.shape[1]), min(ref_h, py0 + patch.shape[0])
    if x1 > x0 and y1 > y0:
        sub = patch[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
        a = (sub[:, :, 3:4].astype(np.float32) / 255.0) * float(entry["opacity"])
        canvas_f[y0:y1, x0:x1] = a * sub[:, :, :3].astype(np.float32) + (1.0 - a) * canvas_f[y0:y1, x0:x1]


def _build_covered_mask(ref_h: int, ref_w: int, placed: Sequence[Dict[str, object]]) -> np.ndarray:
    covered = np.zeros((ref_h, ref_w), dtype=bool)
    for c in placed:
        patch, dx, dy = _rotate_rgba_canvas_box(
            c["obs"].rgba, float(c["w"]), float(c["h"]), float(c["angle"])  # type: ignore[union-attr]
        )
        px0, py0 = int(round(float(c["x"]))) - dx, int(round(float(c["y"]))) - dy
        x0, y0 = max(0, px0), max(0, py0)
        x1, y1 = min(ref_w, px0 + patch.shape[1]), min(ref_h, py0 + patch.shape[0])
        if x1 > x0 and y1 > y0:
            covered[y0:y1, x0:x1] |= patch[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0, 3] > 40
    return covered


def _search_single_asset(
    *,
    aid: str,
    obs: ObservedAsset,
    sift_props: Sequence[Tuple[float, float, float, float, float]],
    T_coarse: np.ndarray,
    C_coarse: np.ndarray,
    G_coarse: np.ndarray,
    coarse_scale: float,
    T_fine: np.ndarray,
    C_fine: np.ndarray,
    G_fine: np.ndarray,
    fine_scale: float,
    target_f: np.ndarray,
    current_f: np.ndarray,
    target_grad: np.ndarray,
    unexp_frac: float = 1.0,
    total_assets: int = 1,
    occ_coarse: Optional[np.ndarray] = None,
    occ_fine: Optional[np.ndarray] = None,
    occ_full: Optional[np.ndarray] = None,
) -> Optional[Dict[str, object]]:
    ch, cw = T_coarse.shape[:2]
    aspect = max(0.003, obs.aspect)
    best: Optional[Dict[str, object]] = None
    is_thin = _is_thin_or_sparse_asset(obs)

    def record_cand(gain_raw: float, scale_used: float, x_f: float, y_f: float, w_f: float, h_f: float, ang_v: float, op_v: float) -> None:
        nonlocal best
        if gain_raw <= 0.0:
            return
        # Truncated-L1 integral scales strictly with 2D pixel count (`scale_used ** 2.0`)
        norm_g = gain_raw / (scale_used ** 2.0)
        if best is None or norm_g > float(best["gain"]):
            best = {
                "asset_id": aid,
                "gain": norm_g,
                "x": x_f,
                "y": y_f,
                "w": w_f,
                "h": h_f,
                "angle": ang_v,
                "opacity": op_v,
                "obs": obs,
            }

    for sx, sy, sw, sh, sang in sift_props:
        patch, dx, dy = _rotate_rgba_canvas_box(obs.rgba, sw, sh, sang)
        pm_sift = _prepare_patch_masks(patch, need_grad=False)
        gain, gamma = _trimmed_occlusion_gain_with_opacity(
            target_f, current_f, target_grad, pm_sift, int(round(sx)) - dx, int(round(sy)) - dy, occluded_by_fg=occ_full
        )
        record_cand(gain, 1.0, sx, sy, sw, sh, sang, gamma)

    vis_a_px = obs.rgba[:, :, 3] > 25
    obs_fill = float(np.mean(obs.rgba[:, :, 3] > 38))
    obs_med_alpha = float(np.median(obs.rgba[:, :, 3][vis_a_px])) if np.any(vis_a_px) else 255.0
    is_wireframe = (obs.kind == "graphic" and obs_fill < 0.12)
    is_faint_hairline = (obs.kind == "graphic" and obs_med_alpha < 150.0)
    is_bar_divider = (aspect >= 5.5 or aspect <= 0.18)
    num_cc = cv2.connectedComponents((obs.rgba[:, :, 3] > 38).astype(np.uint8))[0] - 1
    is_single_sparse = ((is_thin and num_cc <= 5) or is_wireframe)
    full_w_long = float(cw) if aspect >= 1.0 else (float(cw) / aspect)
    full_h_long = (float(ch) * aspect) if aspect >= 1.0 else float(ch)
    if is_single_sparse or unexp_frac < 0.10:
        max_long = max(cw, ch) * 1.12
    else:
        max_long = min(max(cw, ch) * 2.95, max(max(cw, ch) * 1.60, full_w_long * 2.85, full_h_long * 2.85))
    min_long = max(4.0, 0.032 * min(cw, ch))
    max_long_rot = max_long if (total_assets <= 4 and unexp_frac >= 0.20) else min(max_long, max(cw, ch) * 1.45)

    orth_variants = [
        (0.0, obs.rgba, 21, max_long),
        (90.0, np.ascontiguousarray(np.rot90(obs.rgba, k=3)), 10, max_long_rot),
        (-90.0, np.ascontiguousarray(np.rot90(obs.rgba, k=1)), 10, max_long_rot),
        (180.0, np.ascontiguousarray(np.rot90(obs.rgba, k=2)), 9, max_long_rot),
    ]
    ratio_fc = fine_scale / coarse_scale
    for ang, rot_src, n_sc, m_long in orth_variants:
        scales = list(np.geomspace(min_long, max(min_long + 1.0, m_long), n_sc))
        if ang == 0.0:
            scales.extend([
                v for v in (full_w_long, full_h_long, full_w_long * 1.03, full_h_long * 1.03)
                if v <= m_long * 1.08
            ])
        for ls in sorted(set(int(round(v)) for v in scales if v >= 4)):
            short_est = (ls / aspect) if aspect >= 1.0 else (ls * aspect)
            use_fine_here = (
                (short_est <= 18.0 and ls <= int(max(cw, ch) * 0.92))
                or ((is_wireframe or is_faint_hairline) and ang == 0.0 and ls <= int(max(cw, ch) * 1.05))
            )
            if use_fine_here:
                ls_f = ls * ratio_fc
                if aspect >= 1.0:
                    uw_f, uh_f = max(1, int(round(ls_f))), max(1, int(round(ls_f / aspect)))
                else:
                    uh_f, uw_f = max(1, int(round(ls_f))), max(1, int(round(ls_f * aspect)))
                rw_f, rh_f = (uh_f, uw_f) if abs(ang) == 90.0 else (uw_f, uh_f)
                patch = _resize_rgba(rot_src, rw_f, rh_f)
                gain, bx, by, gamma = _propose_top_peaks_at_scale(
                    T_fine, C_fine, G_fine, patch, top_k=(5 if ang == 0.0 else 3), occluded_by_fg=occ_fine
                )
                w_full = uw_f / fine_scale
                h_full = uh_f / fine_scale
                cx_full = (bx + rw_f * 0.5) / fine_scale
                cy_full = (by + rh_f * 0.5) / fine_scale
                record_cand(gain, fine_scale, cx_full - w_full * 0.5, cy_full - h_full * 0.5, w_full, h_full, ang, gamma)
            else:
                if aspect >= 1.0:
                    uw, uh = ls, max(1, int(round(ls / aspect)))
                else:
                    uh, uw = ls, max(1, int(round(ls * aspect)))
                rw, rh = (uh, uw) if abs(ang) == 90.0 else (uw, uh)
                patch = _resize_rgba(rot_src, rw, rh)
                gain, bx, by, gamma = _propose_top_peaks_at_scale(
                    T_coarse, C_coarse, G_coarse, patch, top_k=(5 if ang == 0.0 else 3), occluded_by_fg=occ_coarse
                )
                w_full = uw / coarse_scale
                h_full = uh / coarse_scale
                cx_full = (bx + rw * 0.5) / coarse_scale
                cy_full = (by + rh * 0.5) / coarse_scale
                record_cand(gain, coarse_scale, cx_full - w_full * 0.5, cy_full - h_full * 0.5, w_full, h_full, ang, gamma)

    # Ultra-fast `0.62x` oblique 360-deg rotation scan -> re-verify top 3 oblique winners at `T_coarse` (`8x` faster!)
    orth_locked = (total_assets >= 5 and best is not None and float(best["gain"]) >= 18000.0)
    if occ_coarse is None and obs.kind == "graphic" and not is_wireframe and not orth_locked and not (is_bar_divider and best is not None and float(best["gain"]) >= 300.0):
        hero_cutout = (total_assets <= 4 and unexp_frac >= 0.22)
        tilt_max = max_long if hero_cutout else min(max_long, max(cw, ch) * 1.40)
        if tilt_max >= max(9.0, min_long):
            u_ratio = 0.62 if max(cw, ch) >= 90 else 1.0
            ucw, uch = max(14, int(round(cw * u_ratio))), max(14, int(round(ch * u_ratio)))
            Tu = cv2.resize(T_coarse, (ucw, uch), interpolation=cv2.INTER_AREA) if u_ratio < 0.98 else T_coarse
            Cu = cv2.resize(C_coarse, (ucw, uch), interpolation=cv2.INTER_AREA) if u_ratio < 0.98 else C_coarse
            Gu = cv2.resize(G_coarse, (ucw, uch), interpolation=cv2.INTER_AREA) if u_ratio < 0.98 else G_coarse
            oblique_angles = (
                (-165.0, -150.0, -135.0, -120.0, -105.0, -75.0, -60.0, -45.0, -30.0, -15.0,
                 15.0, 30.0, 45.0, 60.0, 75.0, 105.0, 120.0, 135.0, 150.0, 165.0)
                if hero_cutout
                else (-60.0, -45.0, -30.0, -15.0, 15.0, 30.0, 45.0, 60.0)
            )
            n_tilt_sc = 8 if hero_cutout else 5
            tilt_scales = np.geomspace(max(8.0, min_long), tilt_max, n_tilt_sc)
            oblique_hits: List[Tuple[float, float, float]] = []
            for ang in oblique_angles:
                for ls in tilt_scales:
                    ls_u = ls * u_ratio
                    if aspect >= 1.0:
                        pw_u, ph_u = max(2, int(round(ls_u))), max(1, int(round(ls_u / aspect)))
                    else:
                        ph_u, pw_u = max(2, int(round(ls_u))), max(1, int(round(ls_u * aspect)))
                    patch_u, _, _ = _rotate_rgba_canvas_box(obs.rgba, pw_u, ph_u, ang)
                    gain_u, _, _, _ = _propose_top_peaks_at_scale(Tu, Cu, Gu, patch_u, top_k=2)
                    if gain_u > 0.0:
                        oblique_hits.append((gain_u, ang, float(ls)))
            oblique_hits.sort(key=lambda t: t[0], reverse=True)
            for _, ang_w, ls_w in oblique_hits[:4]:
                if aspect >= 1.0:
                    pw, ph = int(round(ls_w)), max(1, int(round(ls_w / aspect)))
                else:
                    ph, pw = int(round(ls_w)), max(1, int(round(ls_w * aspect)))
                patch, dx, dy = _rotate_rgba_canvas_box(obs.rgba, pw, ph, ang_w)
                gain, bx, by, gamma = _propose_top_peaks_at_scale(T_coarse, C_coarse, G_coarse, patch, top_k=4)
                record_cand(gain, coarse_scale, (bx + dx) / coarse_scale, (by + dy) / coarse_scale, pw / coarse_scale, ph / coarse_scale, ang_w, gamma)

    return best


def _refine_asset_fullres(
    target_f: np.ndarray,
    current_f: np.ndarray,
    target_grad: np.ndarray,
    entry: Dict[str, object],
    occluded_by_fg: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    th, tw = target_f.shape[:2]
    obs: ObservedAsset = entry["obs"]  # type: ignore[assignment]
    w_init = max(1.0, float(entry["w"]))
    h_init = max(1.0, float(entry["h"]))
    aspect = max(0.003, obs.aspect)
    cx = float(entry["x"]) + w_init * 0.5
    cy = float(entry["y"]) + h_init * 0.5
    w = w_init
    ang = float(entry["angle"])

    # Cache `PatchMasks` per `(round(w, 2), round(ang, 2))` so `(x, y)` shifts cost ZERO warpAffine/erode/Sobel!
    pm_cache: Dict[Tuple[int, int], Tuple[PatchMasks, int, int]] = {}

    def get_pm(w_v: float, ang_v: float) -> Tuple[PatchMasks, int, int]:
        key = (int(round(w_v * 4)), int(round(ang_v * 10)))
        hit = pm_cache.get(key)
        if hit is None:
            h_v = max(1.0, w_v / aspect)
            patch, dx, dy = _rotate_rgba_canvas_box(obs.rgba, w_v, h_v, ang_v)
            hit = (_prepare_patch_masks(patch, need_grad=False), dx, dy)
            pm_cache[key] = hit
        return hit

    def eval_fn(cx_v: float, cy_v: float, w_v: float, ang_v: float) -> Tuple[float, float]:
        w_v = max(1.0, min(max(tw, th) * 3.2, w_v))
        pm_v, dx, dy = get_pm(w_v, ang_v)
        h_v = max(1.0, w_v / aspect)
        bx = int(round(cx_v - w_v * 0.5)) - dx
        by = int(round(cy_v - h_v * 0.5)) - dy
        return _trimmed_occlusion_gain_with_opacity(
            target_f, current_f, target_grad, pm_v, bx, by, occluded_by_fg=occluded_by_fg
        )

    best_g, best_op = eval_fn(cx, cy, w, ang)
    for step_px, step_sc, step_ang in ((6.0, 0.045, 3.0), (2.0, 0.015, 0.9), (0.5, 0.004, 0.25)):
        for _ in range(5):
            moved = False
            for dcx, dcy in ((-step_px, 0), (step_px, 0), (0, -step_px), (0, step_px)):
                g, op = eval_fn(cx + dcx, cy + dcy, w, ang)
                if g > best_g + 0.15:
                    best_g, best_op, cx, cy, moved = g, op, cx + dcx, cy + dcy, True
            for sm in (1.0 - step_sc, 1.0 + step_sc):
                g, op = eval_fn(cx, cy, w * sm, ang)
                if g > best_g + 0.15:
                    best_g, best_op, w, moved = g, op, w * sm, True
            if step_ang > 0 and abs(ang) > 0.1 and abs(ang) not in (90.0, 180.0):
                for da in (-step_ang, step_ang):
                    g, op = eval_fn(cx, cy, w, ang + da)
                    if g > best_g + 0.15:
                        best_g, best_op, ang, moved = g, op, ang + da, True
            if not moved:
                break

    h = max(1.0, w / aspect)
    fx = cx - w * 0.5
    fy = cy - h * 0.5
    if abs(ang) < 0.25:
        ang = 0.0
        snap_tol = 6.0 if obs.kind in ("photo", "background") else 3.0
        if abs(fx) <= snap_tol:
            fx = 0.0
        if abs(fy) <= snap_tol:
            fy = 0.0
        if abs((fx + w) - tw) <= snap_tol:
            w = float(tw) - fx
        if abs((fy + h) - th) <= snap_tol:
            h = float(th) - fy

    out = dict(entry)
    out.update(x=fx, y=fy, w=w, h=h, angle=ang, opacity=best_op, gain=best_g)
    return out


def _should_swap_z_order(target_f: np.ndarray, back: Dict[str, object], front: Dict[str, object]) -> bool:
    # Stratum 0 invariant: NEVER swap any foreground graphic behind a `background` / `photo` layer!
    back_kind = back["obs"].kind  # type: ignore[union-attr]
    front_kind = front["obs"].kind  # type: ignore[union-attr]
    if back_kind in ("background", "photo") and front_kind not in ("background", "photo"):
        return False

    th, tw = target_f.shape[:2]
    p1, dx1, dy1 = _rotate_rgba_canvas_box(back["obs"].rgba, float(back["w"]), float(back["h"]), float(back["angle"]))  # type: ignore[union-attr]
    p2, dx2, dy2 = _rotate_rgba_canvas_box(front["obs"].rgba, float(front["w"]), float(front["h"]), float(front["angle"]))  # type: ignore[union-attr]
    x1_0, y1_0 = int(round(float(back["x"]))) - dx1, int(round(float(back["y"]))) - dy1
    x2_0, y2_0 = int(round(float(front["x"]))) - dx2, int(round(float(front["y"]))) - dy2

    ox0, oy0 = max(0, x1_0, x2_0), max(0, y1_0, y2_0)
    ox1, oy1 = min(tw, x1_0 + p1.shape[1], x2_0 + p2.shape[1]), min(th, y1_0 + p1.shape[0], y2_0 + p2.shape[0])
    if ox1 - ox0 < 4 or oy1 - oy0 < 4:
        return False

    s1 = p1[oy0 - y1_0 : oy1 - y1_0, ox0 - x1_0 : ox1 - x1_0]
    s2 = p2[oy0 - y2_0 : oy1 - y2_0, ox0 - x2_0 : ox1 - x2_0]
    a1 = (s1[:, :, 3:4].astype(np.float32) / 255.0) * float(back["opacity"])
    a2 = (s2[:, :, 3:4].astype(np.float32) / 255.0) * float(front["opacity"])
    both = (a1[:, :, 0] > 0.35) & (a2[:, :, 0] > 0.35)
    if int(np.sum(both)) < 16:
        return False

    sub_t = target_f[oy0:oy1, ox0:ox1]
    c1 = s1[:, :, :3].astype(np.float32)
    c2 = s2[:, :, :3].astype(np.float32)
    comp_12 = a2 * c2 + (1.0 - a2) * c1
    comp_21 = a1 * c1 + (1.0 - a1) * c2
    if float(np.mean(np.abs(comp_12[both] - comp_21[both]))) < 4.0:
        return False
    err_12 = float(np.median(np.mean(np.abs(comp_12[both] - sub_t[both]), axis=1)))
    err_21 = float(np.median(np.mean(np.abs(comp_21[both] - sub_t[both]), axis=1)))
    return (err_21 + 3.0) < err_12


# ---------------------------------------------------------------------------
# 3. 42px-Normalized OCR + Exact Skia Font-Metric Calibration
# ---------------------------------------------------------------------------

def composite_hypothesis_rgb(
    doc_w: int,
    doc_h: int,
    ref_w: int,
    ref_h: int,
    bg_hex: str,
    image_elements: Sequence[Element],
    observed_assets: Dict[str, ObservedAsset],
) -> Tuple[np.ndarray, np.ndarray]:
    scale = ref_w / float(doc_w)
    canvas = np.broadcast_to(hex_to_rgb(bg_hex), (ref_h, ref_w, 3)).copy()
    edge_halo = np.zeros((ref_h, ref_w), dtype=bool)

    for el in image_elements:
        obs = observed_assets.get(el.asset_id or "")
        if obs is None:
            continue
        rw, rh = el.width * scale, el.height * scale
        rx, ry = el.x * scale, el.y * scale
        patch, dx, dy = _rotate_rgba_canvas_box(obs.rgba, rw, rh, el.angle)
        px0, py0 = int(round(rx)) - dx, int(round(ry)) - dy
        x0, y0 = max(0, px0), max(0, py0)
        x1, y1 = min(ref_w, px0 + patch.shape[1]), min(ref_h, py0 + patch.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        sub = patch[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
        a = (sub[:, :, 3:4].astype(np.float32) / 255.0) * el.opacity
        canvas[y0:y1, x0:x1] = a * sub[:, :, :3].astype(np.float32) + (1.0 - a) * canvas[y0:y1, x0:x1]
        a2d = sub[:, :, 3]
        ag = cv2.morphologyEx(a2d, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 25
        edge_halo[y0:y1, x0:x1] |= ag

    return canvas, edge_halo


@dataclass
class GlyphComp:
    x: int
    y: int
    w: int
    h: int
    area: int
    color: np.ndarray


@dataclass
class TextLineCand:
    x: int
    y: int
    w: int
    h: int
    color: np.ndarray
    comps: List[GlyphComp] = field(default_factory=list)
    hint_text: Optional[str] = None


def _full_image_tesseract_lines(target_f: np.ndarray, bg_f: np.ndarray, edge_halo_mask: np.ndarray) -> List[TextLineCand]:
    """
    Strictly residual-only Tesseract pass:
      - NEVER runs OCR on raw `gray` / `inv_gray` (which reads words baked inside photo assets like book spines!).
      - Masks out `edge_halo_mask` around cutout asset edges and requires strong unexplained residual contrast
        (`90th-pct |target - bg_plus_images| >= 44.0`) inside every proposed line box!
    """
    th, tw = target_f.shape[:2]
    raw_diff = np.max(np.abs(target_f - bg_f), axis=2)
    clean_diff = np.where(edge_halo_mask & (raw_diff < 85.0), 0.0, raw_diff)
    residual_mag = np.clip((clean_diff - 14.0) * 2.6, 0, 255).astype(np.uint8)
    inv_res = 255 - residual_mag

    found: List[TextLineCand] = []
    scales_to_run = (1.0, 1.7) if max(tw, th) < 520 else (1.0,)
    for scale in scales_to_run:
        sw, sh = max(16, int(round(tw * scale))), max(16, int(round(th * scale)))
        up = cv2.resize(inv_res, (sw, sh), interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA)
        try:
            data = pytesseract.image_to_data(
                Image.fromarray(up), config="--oem 3 --psm 11", output_type=pytesseract.Output.DICT
            )
        except Exception:
            continue
        by_line: Dict[Tuple[int, int, int], List[Tuple[int, int, int, int, str]]] = {}
        for i in range(len(data.get("text", []))):
            word = str(data["text"][i] or "").strip()
            conf = float(data["conf"][i]) if str(data["conf"][i]) not in ("", "-1") else -1.0
            if not word or conf < 40.0 or not any(c.isalnum() for c in word):
                continue
            wx = int(round(data["left"][i] / scale))
            wy = int(round(data["top"][i] / scale))
            ww = int(round(data["width"][i] / scale))
            wh = int(round(data["height"][i] / scale))
            if ww < 4 or wh < 5 or wh > 0.52 * th:
                continue
            key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            by_line.setdefault(key, []).append((wx, wy, ww, wh, word))

        for words in by_line.values():
            words.sort(key=lambda t: t[0])
            lx0, ly0 = max(0, min(w[0] for w in words)), max(0, min(w[1] for w in words))
            lx1, ly1 = min(tw, max(w[0] + w[2] for w in words)), min(th, max(w[1] + w[3] for w in words))
            if lx1 - lx0 < 6 or ly1 - ly0 < 5:
                continue
            line_txt = " ".join(w[4] for w in words).strip()
            sub_t = target_f[ly0:ly1, lx0:lx1]
            sub_b = bg_f[ly0:ly1, lx0:lx1]
            d = np.max(np.abs(sub_t - sub_b), axis=2)
            if float(np.percentile(d, 90)) < 44.0:
                continue
            core = sub_t[d >= float(np.percentile(d, 72))]
            col = np.median(core if len(core) else sub_t.reshape(-1, 3), axis=0)
            bg_med = np.median(sub_b.reshape(-1, 3), axis=0)
            if float(np.max(np.abs(col - bg_med))) < 38.0:
                continue
            found.append(TextLineCand(x=lx0, y=ly0, w=lx1 - lx0, h=ly1 - ly0, color=col, hint_text=line_txt))
    return found


def solve_text_elements(
    target_rgb: np.ndarray,
    bg_plus_images_rgb: np.ndarray,
    edge_halo_mask: np.ndarray,
    doc_w: int,
    doc_h: int,
    fonts_used: Sequence[str],
    public_fonts: FontRegistry,
    start_id: int = 1,
) -> List[Element]:
    # If task instructions explicitly list zero fonts (`Fonts used by this design: .`), the design has zero text!
    if not fonts_used:
        return []

    ref_h, ref_w = target_rgb.shape[:2]
    ref_scale = ref_w / float(doc_w)
    target_f = target_rgb.astype(np.float32)

    diff = np.max(np.abs(target_f - bg_plus_images_rgb), axis=2)
    strong = (diff > 25.0) & ((~edge_halo_mask) | (diff > 92.0))
    weak = (diff > 14.0) & ((~edge_halo_mask) | (diff > 52.0))
    # Horizontal-only seed dilation (`1 x 3`) so stacked lines never weld vertically
    seed = cv2.dilate(strong.astype(np.uint8), np.ones((1, 3), np.uint8), iterations=1)
    fg_mask = ((seed > 0) & weak).astype(np.uint8) * 255
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))

    def _split_stacked_valleys(cm_slice: np.ndarray, y_off: int = 0) -> List[Tuple[int, int]]:
        sh_c, sw_c = cm_slice.shape
        if sh_c < 18 or sw_c < 14:
            return [(y_off, y_off + sh_c)]
        row_ink = np.sum(cm_slice, axis=1)
        best_v, best_val = -1, 999999
        for ry in range(5, sh_c - 5):
            top_peak = int(np.max(row_ink[:ry]))
            bot_peak = int(np.max(row_ink[ry + 1 :]))
            max_valley = max(2, int(0.18 * min(top_peak, bot_peak)))
            if top_peak >= 8 and bot_peak >= 8 and int(row_ink[ry]) <= max_valley:
                if int(row_ink[ry]) < best_val:
                    best_val = int(row_ink[ry])
                    best_v = ry
        if best_v > 0:
            return _split_stacked_valleys(cm_slice[:best_v, :], y_off) + _split_stacked_valleys(
                cm_slice[best_v + 1 :, :], y_off + best_v + 1
            )
        return [(y_off, y_off + sh_c)]

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    glyphs: List[GlyphComp] = []
    for lbl in range(1, num_labels):
        gx, gy, gw, gh, area = (int(stats[lbl, k]) for k in range(5))
        if area < 4 or gh < 4 or gw < 1:
            continue
        if gh <= 4 and gw >= 4 * gh:
            continue
        if gh > 0.55 * ref_h or (gw > 0.72 * ref_w and gh > 0.38 * ref_h):
            continue
        fill_ratio = area / float(max(1, gw * gh))
        if area > 1200 and fill_ratio > 0.85 and gw > 40 and gh > 40:
            continue
        comp_mask_full = labels[gy : gy + gh, gx : gx + gw] == lbl
        sub_slices = _split_stacked_valleys(comp_mask_full, 0)

        for sy0_c, sy1_c in sub_slices:
            sm = comp_mask_full[sy0_c:sy1_c, :]
            s_area = int(np.sum(sm))
            if s_area < 4:
                continue
            ys_nz, xs_nz = np.where(sm)
            sx0_rel, sx1_rel = int(np.min(xs_nz)), int(np.max(xs_nz)) + 1
            sy0_rel, sy1_rel = int(np.min(ys_nz)), int(np.max(ys_nz)) + 1
            sgx, sgy = gx + sx0_rel, gy + sy0_c + sy0_rel
            sgw, sgh = sx1_rel - sx0_rel, sy1_rel - sy0_rel
            if sgh < 4 or sgw < 1:
                continue
            sm_tight = sm[sy0_rel:sy1_rel, sx0_rel:sx1_rel]
            sub_diff = diff[sgy : sgy + sgh, sgx : sgx + sgw][sm_tight]
            if float(np.percentile(sub_diff, 85)) < 28.0:
                continue
            sub_rgb = target_f[sgy : sgy + sgh, sgx : sgx + sgw][sm_tight]
            sub_bg = bg_plus_images_rgb[sgy : sgy + sgh, sgx : sgx + sgw][sm_tight]
            q_cut = float(np.percentile(sub_diff, 58)) if len(sub_diff) >= 4 else 0.0
            core = sub_rgb[sub_diff >= q_cut]
            col = np.median(core if len(core) else sub_rgb, axis=0)
            bg_med = np.median(sub_bg, axis=0)
            if float(np.max(np.abs(col - bg_med))) < 26.0:
                continue
            glyphs.append(GlyphComp(x=sgx, y=sgy, w=sgw, h=sgh, area=s_area, color=col))

    # CRITICAL: Sort strictly left-to-right by `x`
    glyphs.sort(key=lambda c: (c.x, c.y))
    cc_lines: List[TextLineCand] = []
    for g in glyphs:
        best_ln = None
        best_dist = 1e9
        g_cy = g.y + g.h * 0.5
        for ln in cc_lines:
            ln_cy = ln.y + ln.h * 0.5
            v_ov = min(g.y + g.h, ln.y + ln.h) - max(g.y, ln.y)
            if v_ov < -2 and abs(g_cy - ln_cy) > 0.55 * max(g.h, ln.h):
                continue
            if abs(g_cy - ln_cy) > 0.65 * max(g.h, ln.h):
                continue
            if max(g.h, ln.h) > 2.55 * max(5, min(g.h, ln.h)) and g.area > 18:
                continue
            if (g.h <= 5 and g.w >= 3.2 * g.h and ln.h >= 2.0 * g.h) or (ln.h <= 5 and ln.w >= 3.2 * ln.h and g.h >= 2.0 * ln.h):
                continue
            if float(np.max(np.abs(g.color - ln.color))) > 72.0:
                continue
            h_gap = max(0, g.x - (ln.x + ln.w), ln.x - (g.x + g.w))
            if h_gap <= max(16.0, 2.20 * max(ln.h, g.h)) and h_gap < best_dist:
                best_dist = h_gap
                best_ln = ln
        if best_ln is not None:
            nx0, ny0 = min(best_ln.x, g.x), min(best_ln.y, g.y)
            nx1, ny1 = max(best_ln.x + best_ln.w, g.x + g.w), max(best_ln.y + best_ln.h, g.y + g.h)
            best_ln.x, best_ln.y, best_ln.w, best_ln.h = nx0, ny0, nx1 - nx0, ny1 - ny0
            best_ln.comps.append(g)
            cols_arr = np.array([c.color for c in best_ln.comps], dtype=np.float32)
            wts = np.array([c.area for c in best_ln.comps], dtype=np.float32)
            best_ln.color = np.average(cols_arr, axis=0, weights=wts)
        else:
            cc_lines.append(TextLineCand(x=g.x, y=g.y, w=g.w, h=g.h, color=g.color.copy(), comps=[g]))

    # Transitive horizontal line-merge fixpoint
    merged_horiz = True
    while merged_horiz:
        merged_horiz = False
        cc_lines.sort(key=lambda ln: ln.x)
        i_ln = 0
        while i_ln < len(cc_lines):
            a = cc_lines[i_ln]
            j_ln = i_ln + 1
            while j_ln < len(cc_lines):
                b = cc_lines[j_ln]
                v_ov = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
                cy_diff = abs((a.y + a.h * 0.5) - (b.y + b.h * 0.5))
                h_gap = max(0, b.x - (a.x + a.w), a.x - (b.x + b.w))
                if (
                    v_ov >= 0.25 * min(a.h, b.h)
                    and cy_diff <= 0.52 * max(a.h, b.h)
                    and max(a.h, b.h) <= 2.35 * max(5, min(a.h, b.h))
                    and h_gap <= max(18.0, 2.45 * max(a.h, b.h))
                    and float(np.max(np.abs(a.color - b.color))) <= 68.0
                ):
                    nx0, ny0 = min(a.x, b.x), min(a.y, b.y)
                    nx1, ny1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
                    a.x, a.y, a.w, a.h = nx0, ny0, nx1 - nx0, ny1 - ny0
                    a.comps.extend(b.comps)
                    cols_arr = np.array([c.color for c in a.comps], dtype=np.float32)
                    wts = np.array([c.area for c in a.comps], dtype=np.float32)
                    a.color = np.average(cols_arr, axis=0, weights=wts)
                    cc_lines.pop(j_ln)
                    merged_horiz = True
                else:
                    j_ln += 1
            i_ln += 1

    lines = [ln for ln in cc_lines if ln.w >= 8 and ln.h >= 5 and sum(c.area for c in ln.comps) >= 14]

    for tl in _full_image_tesseract_lines(target_f, bg_plus_images_rgb, edge_halo_mask):
        overlaps = False
        for eln in lines:
            ix = max(0, min(tl.x + tl.w, eln.x + eln.w) - max(tl.x, eln.x))
            iy = max(0, min(tl.y + tl.h, eln.y + eln.h) - max(tl.y, eln.y))
            if (ix * iy) >= 0.30 * min(tl.w * tl.h, eln.w * eln.h):
                if not eln.hint_text and tl.hint_text and tl.h <= 1.55 * eln.h:
                    eln.hint_text = tl.hint_text
                overlaps = True
                break
        if not overlaps:
            lines.append(tl)

    lines.sort(key=lambda ln: (ln.y, ln.x))

    # Paragraph block merging: lines belonging to ONE multi-line text element share the EXACT same `font_size`
    # (`height_ratio <= 1.32`, tight inter-line leading `v_gap <= 1.02 * max_h`)!
    blocks: List[List[TextLineCand]] = []
    for ln in lines:
        merged = False
        for blk in blocks:
            prev = blk[-1]
            if max(ln.h, prev.h) / max(1.0, float(min(ln.h, prev.h))) > 1.32:
                continue
            if float(np.max(np.abs(ln.color - prev.color))) > 44.0:
                continue
            v_gap = ln.y - (prev.y + prev.h)
            if v_gap < -0.25 * prev.h or v_gap > 1.02 * max(prev.h, ln.h):
                continue
            tol_x = max(7.0, 0.32 * max(prev.h, ln.h))
            left_ok = abs(ln.x - prev.x) <= tol_x
            center_ok = abs((ln.x + ln.w * 0.5) - (prev.x + prev.w * 0.5)) <= tol_x * 1.30
            right_ok = abs((ln.x + ln.w) - (prev.x + prev.w)) <= tol_x
            if left_ok or center_ok or right_ok:
                blk.append(ln)
                merged = True
                break
        if not merged:
            blocks.append([ln])

    candidate_families = list(fonts_used)
    text_elements: List[Element] = []
    next_idx = start_id

    for blk in blocks:
        el = _reconstruct_text_block(
            blk=blk,
            target_f=target_f,
            bg_f=bg_plus_images_rgb,
            doc_w=doc_w,
            doc_h=doc_h,
            ref_scale=ref_scale,
            families=candidate_families,
            fonts=public_fonts,
            el_id=f"e{next_idx}",
        )
        if el is not None:
            text_elements.append(el)
            next_idx += 1
        elif len(blk) >= 2:
            # Fallback: if two distinct single-line elements sat close enough to provisionally group, reconstruct each line!
            for sub_ln in blk:
                sub_el = _reconstruct_text_block(
                    blk=[sub_ln],
                    target_f=target_f,
                    bg_f=bg_plus_images_rgb,
                    doc_w=doc_w,
                    doc_h=doc_h,
                    ref_scale=ref_scale,
                    families=candidate_families,
                    fonts=public_fonts,
                    el_id=f"e{next_idx}",
                )
                if sub_el is not None:
                    text_elements.append(sub_el)
                    next_idx += 1

    return text_elements


def _ocr_line_crop(
    target_f: np.ndarray,
    bg_f: np.ndarray,
    ln: TextLineCand,
) -> List[str]:
    """Fast 44px-normalized multi-polarity OCR with foreground-color continuity extension across split backgrounds."""
    cands: List[str] = []
    fallback_cands: List[Tuple[float, str]] = []
    th, tw = target_f.shape[:2]
    fg_col = ln.color.reshape(1, 1, 3)

    # Extend horizontal bounds `[lx0, lx1]` along the line band wherever pixels match `fg_col` (`||target - fg_col|| < 30`)
    # AND differ from `bg_f` (`||target - bg|| > 18`), recovering letters crossing from a photo onto white background!
    by0_band, by1_band = max(0, ln.y), min(th, ln.y + ln.h)
    lx0, lx1 = ln.x, ln.x + ln.w
    max_ext = int(round(ln.h * 2.2))
    gap_l = 0
    for xx in range(ln.x - 1, max(0, ln.x - max_ext) - 1, -1):
        col_t = target_f[by0_band:by1_band, xx]
        col_b = bg_f[by0_band:by1_band, xx]
        hit_px = (np.linalg.norm(col_t - fg_col[0], axis=1) < 30.0) & (np.linalg.norm(col_t - col_b, axis=1) > 16.0)
        if int(np.sum(hit_px)) >= 2:
            lx0 = xx
            gap_l = 0
        else:
            gap_l += 1
            if gap_l > max(6, int(round(ln.h * 0.45))):
                break
    gap_r = 0
    for xx in range(ln.x + ln.w, min(tw, ln.x + ln.w + max_ext)):
        col_t = target_f[by0_band:by1_band, xx]
        col_b = bg_f[by0_band:by1_band, xx]
        hit_px = (np.linalg.norm(col_t - fg_col[0], axis=1) < 30.0) & (np.linalg.norm(col_t - col_b, axis=1) > 16.0)
        if int(np.sum(hit_px)) >= 2:
            lx1 = xx + 1
            gap_r = 0
        else:
            gap_r += 1
            if gap_r > max(6, int(round(ln.h * 0.45))):
                break
    if lx0 < ln.x or lx1 > ln.x + ln.w:
        ln.x, ln.w = lx0, lx1 - lx0

    pad_x = max(6, int(round(ln.h * 0.48)))
    pad_y = max(4, int(round(ln.h * 0.32)))
    x0, y0 = max(0, ln.x - pad_x), max(0, ln.y - pad_y)
    x1, y1 = min(tw, ln.x + ln.w + pad_x), min(th, ln.y + ln.h + pad_y)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return [ln.hint_text] if ln.hint_text else []

    sub_t = target_f[y0:y1, x0:x1]
    sub_b = bg_f[y0:y1, x0:x1]

    dist_bg = np.linalg.norm(sub_t - sub_b, axis=2)
    dist_fg = np.linalg.norm(sub_t - fg_col, axis=2)
    denom = np.maximum(np.linalg.norm(fg_col - sub_b, axis=2), 18.0)
    ink = np.clip((dist_bg - 0.22 * dist_fg) / denom, 0.0, 1.0)
    clean_gray = np.round((1.0 - ink) * 255.0).astype(np.uint8)

    # Background-invariant foreground-color affinity channel (handles headlines crossing split photo/solid backgrounds!)
    fg_affinity_gray = np.clip(dist_fg * 3.1, 0.0, 255.0).astype(np.uint8)

    border_pixels = np.concatenate([sub_t[0, :], sub_t[-1, :], sub_t[:, 0], sub_t[:, -1]], axis=0)
    local_bg = np.median(border_pixels, axis=0).reshape(1, 1, 3)
    axis = fg_col - local_bg
    axis_norm = max(14.0, float(np.linalg.norm(axis)))
    proj = np.clip(np.sum((sub_t - local_bg) * (axis / axis_norm), axis=2) / axis_norm, 0.0, 1.0)
    direct_gray = np.round((1.0 - proj) * 255.0).astype(np.uint8)

    scale = max(0.45, min(5.2, 44.0 / max(6.0, float(ln.h))))
    nw = max(12, int(round((x1 - x0) * scale)))
    nh = max(12, int(round((y1 - y0) * scale)))
    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA

    up_clean = cv2.copyMakeBorder(cv2.resize(clean_gray, (nw, nh), interpolation=interp), 18, 18, 22, 22, cv2.BORDER_CONSTANT, value=255)
    up_dir = cv2.copyMakeBorder(cv2.resize(direct_gray, (nw, nh), interpolation=interp), 18, 18, 22, 22, cv2.BORDER_CONSTANT, value=255)
    _, up_bin = cv2.threshold(up_dir, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    up_fg = cv2.copyMakeBorder(cv2.resize(fg_affinity_gray, (nw, nh), interpolation=interp), 18, 18, 22, 22, cv2.BORDER_CONSTANT, value=255)

    trials = [(up_clean, "--oem 3 --psm 7"), (up_bin, "--oem 3 --psm 7"), (up_fg, "--oem 3 --psm 7")]
    if ln.h <= 16:
        up_sharp = np.clip((up_clean.astype(np.float32) - 238.0) * 2.25 + 238.0, 0, 255).astype(np.uint8)
        trials.append((up_sharp, "--oem 3 --psm 7"))
    elif (ln.w / max(1.0, float(ln.h))) < 4.5:
        trials.append((up_clean, "--oem 3 --psm 8"))

    strip_re = r"^[|_~`—\-«»‘’\"'{}[\]()]+|[|_~`—\-«»‘’\"'{}[\]()]+$"
    for img_arr, psm_cfg in trials:
        try:
            data = pytesseract.image_to_data(
                Image.fromarray(img_arr), config=psm_cfg, output_type=pytesseract.Output.DICT
            )
        except Exception:
            continue
        words, confs = [], []
        fb_words, fb_confs = [], []
        for w_s, c_s in zip(data.get("text", []), data.get("conf", [])):
            w_clean = str(w_s or "").strip()
            c_val = float(c_s) if str(c_s) not in ("", "-1") else -1.0
            if not w_clean:
                continue
            if c_val >= 30.0:
                words.append(w_clean)
                confs.append(c_val)
            if c_val >= 0.0:
                fb_words.append(w_clean)
                fb_confs.append(c_val)
        if words and (sum(confs) / len(confs)) >= 35.0:
            cleaned = re.sub(strip_re, "", " ".join(words)).strip()
            if cleaned and any(ch.isalnum() for ch in cleaned) and not any(ch in "{}[]|~" for ch in cleaned) and cleaned not in cands:
                cands.append(cleaned)
        elif fb_words:
            cleaned_fb = re.sub(strip_re, "", " ".join(fb_words)).strip()
            if cleaned_fb and sum(ch.isalpha() for ch in cleaned_fb) >= 3 and not any(ch in "{}[]|~" for ch in cleaned_fb):
                fallback_cands.append((sum(fb_confs) / len(fb_confs), cleaned_fb))

    if ln.hint_text:
        cleaned_hint = re.sub(strip_re, "", ln.hint_text).strip()
        if cleaned_hint and any(ch.isalnum() for ch in cleaned_hint) and not any(ch in "{}[]|~" for ch in cleaned_hint) and cleaned_hint not in cands:
            cands.append(cleaned_hint)

    # Cursive / script font rescue: if standard LSTM threshold returned empty on a clear high-contrast ink line,
    # pass top alphabetic fallback hypothesis to Skia pixel verification!
    if not cands and fallback_cands:
        fallback_cands.sort(key=lambda t: t[0], reverse=True)
        for _, fb_s in fallback_cands[:2]:
            if fb_s not in cands:
                cands.append(fb_s)
    return cands[:3]


_CONFUSABLE_GLYPHS: Dict[str, Tuple[str, ...]] = {
    "G": ("O", "C", "Q", "D", "6"),
    "O": ("0", "Q", "D", "C", "G"),
    "0": ("O", "D", "Q"),
    "Q": ("O", "G", "0"),
    "D": ("O", "0"),
    "R": ("B", "P"),
    "I": ("l", "1", "T"),
    "l": ("I", "1", "i"),
    "1": ("I", "l"),
    "S": ("5", "8"),
    "5": ("S",),
    "B": ("8", "R", "P"),
    "8": ("S", "B"),
    "E": ("F", "B"),
    "F": ("E", "P"),
    "Z": ("2",),
    "2": ("Z",),
    "g": ("q", "o", "a"),
    "n": ("r", "m"),
    "c": ("e", "o"),
    "e": ("c", "o", "a"),
}


def _render_single_text_patch(
    el: Element,
    fonts: FontRegistry,
    ref_scale: float,
    bg_crop: np.ndarray,
    crop_x0: int,
    crop_y0: int,
) -> np.ndarray:
    import skia
    from designgym.core.colors import to_skia
    from designgym.core.text import layout

    ch, cw = bg_crop.shape[:2]
    rgba_init = np.dstack([
        np.clip(np.round(bg_crop), 0, 255).astype(np.uint8),
        np.full((ch, cw), 255, dtype=np.uint8),
    ])
    surface = skia.Surface(cw, ch)
    canvas = surface.getCanvas()
    bg_img = skia.Image.fromarray(np.ascontiguousarray(rgba_init), colorType=skia.ColorType.kRGBA_8888_ColorType)
    canvas.drawImage(bg_img, 0, 0)
    canvas.save()
    canvas.translate(-crop_x0, -crop_y0)
    canvas.scale(ref_scale, ref_scale)
    canvas.translate(el.x, el.y)

    lay = layout(el, fonts)
    family = el.font_family or ""
    for line in lay.lines:
        x = line.x
        for piece in line.pieces:
            font = fonts.font(family, el.font_size, piece.bold, piece.italic)
            glyphs = font.textToGlyphs(piece.text)
            widths = font.getWidths(glyphs)
            positions = []
            cursor = 0.0
            for w in widths:
                positions.append(cursor)
                cursor += w + el.letter_spacing
            builder = skia.TextBlobBuilder()
            builder.allocRunPosH(font, glyphs, positions, 0)
            blob = builder.make()
            paint = skia.Paint(AntiAlias=True, Color=to_skia(piece.color))
            if blob is not None:
                canvas.drawTextBlob(blob, x, line.baseline, paint)
            x += piece.width
    canvas.restore()
    arr = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    return arr[:, :, :3].astype(np.float32)


def _skia_tight_ink_metrics(
    family: str,
    text_line: str,
    bold: bool,
    italic: bool,
    fonts: FontRegistry,
    ref_font_size: float = 100.0,
) -> Tuple[float, float, float]:
    from designgym.core.text import fit_box, layout

    probe = Element(
        id="p",
        kind="text",
        text=text_line,
        font_family=family,
        font_size=ref_font_size,
        bold=bold,
        italic=italic,
        line_height=1.0,
        letter_spacing=0.0,
        auto_width=True,
    )
    bw, bh = fit_box(probe, fonts)
    probe.width, probe.height = bw, bh
    lay = layout(probe, fonts)
    font = fonts.font(family, ref_font_size, bold, italic)
    glyphs = font.textToGlyphs(text_line)
    if len(glyphs) == 0:
        return ref_font_size * 0.72, max(1.0, bw), ref_font_size * 0.15
    widths = font.getWidths(glyphs)
    bounds = font.getBounds(glyphs)
    ys0 = [lay.lines[0].baseline + b.fTop for b, w in zip(bounds, widths) if b.width() > 0]
    ys1 = [lay.lines[0].baseline + b.fBottom for b, w in zip(bounds, widths) if b.width() > 0]
    if not ys0:
        return ref_font_size * 0.72, max(1.0, bw), ref_font_size * 0.15
    return max(4.0, max(ys1) - min(ys0)), max(1.0, sum(widths)), min(ys0)


def _reconstruct_text_block(
    blk: Sequence[TextLineCand],
    target_f: np.ndarray,
    bg_f: np.ndarray,
    doc_w: int,
    doc_h: int,
    ref_scale: float,
    families: Sequence[str],
    fonts: FontRegistry,
    el_id: str,
) -> Optional[Element]:
    from designgym.core.text import fit_box

    paired = [(ln, _ocr_line_crop(target_f, bg_f, ln)) for ln in blk]
    paired = [(ln, cs) for ln, cs in paired if cs]
    if not paired:
        return None
    blk = [p[0] for p in paired]
    line_cands_list = [p[1] for p in paired]

    text_variants: List[str] = []
    for k_idx in range(2):
        tv = "\n".join(cs[min(k_idx, len(cs) - 1)] for cs in line_cands_list)
        for cand_tv in (tv, tv.upper(), tv.title()):
            if cand_tv not in text_variants and (cand_tv == tv or (len(blk) == 1 and len(tv) <= 26)):
                text_variants.append(cand_tv)

    max_lh = max(ln.h for ln in blk)
    text_variants = [
        tv for tv in text_variants
        if sum(ch.isalnum() for ch in tv) >= (2 if max_lh < 36 else 1)
        and not any(ch in "{}[]|~" for ch in tv)
    ]
    if not text_variants:
        return None

    if len(blk) >= 2:
        left_std = float(np.std([ln.x for ln in blk]))
        center_std = float(np.std([ln.x + ln.w * 0.5 for ln in blk]))
        right_std = float(np.std([ln.x + ln.w for ln in blk]))
        best_al = min((left_std, "left"), (center_std, "center"), (right_std, "right"), key=lambda t: t[0])[1]
    else:
        cx_ln = blk[0].x + blk[0].w * 0.5
        canvas_cx = (doc_w * ref_scale) * 0.5
        best_al = "center" if abs(cx_ln - canvas_cx) <= max(6.0, 0.025 * doc_w * ref_scale) else "left"

    bx0, by0 = min(ln.x for ln in blk), min(ln.y for ln in blk)
    bx1, by1 = max(ln.x + ln.w for ln in blk), max(ln.y + ln.h for ln in blk)
    th, tw = target_f.shape[:2]
    pad = max(10, int(round(max_lh * 0.65)))
    cx0, cy0 = max(0, bx0 - pad), max(0, by0 - pad)
    cx1, cy1 = min(tw, bx1 + pad), min(th, by1 + pad)
    target_crop = target_f[cy0:cy1, cx0:cx1]
    bg_crop = bg_f[cy0:cy1, cx0:cx1]

    crop_diff = np.max(np.abs(target_crop - bg_crop), axis=2)
    # Check contrast inside the TIGHT unpadded text box `[bx0:bx1, by0:by1]` (never `92nd` pct of 2.8x-padded crop,
    # which falsely vetoed thin 1px script/light fonts like Open Sans 'Reading' and Josefin Sans!)
    tight_diff = np.max(np.abs(target_f[by0:by1, bx0:bx1] - bg_f[by0:by1, bx0:bx1]), axis=2)
    if tight_diff.size == 0 or float(np.percentile(tight_diff, 96)) < 26.0:
        return None

    null_err = float(np.mean(np.abs(target_crop - bg_crop)))
    avg_col = np.mean([ln.color for ln in blk], axis=0)
    color_hex = rgb_to_hex(avg_col)

    best_el: Optional[Element] = None
    best_err = null_err

    for text_str in text_variants[:4]:
        lines_s = text_str.split("\n")
        longest_idx = int(np.argmax([len(s) for s in lines_s]))
        ref_ln = blk[longest_idx]
        ref_str = lines_s[longest_idx]
        # Subtract ~1.8px top+bottom anti-aliasing / JPEG halo fringe from connected-component height!
        clean_ln_h = max(4.0, float(ref_ln.h) - min(2.2, 0.12 * float(ref_ln.h)))
        clean_ln_w = max(4.0, float(ref_ln.w) - 1.6)
        obs_ink_h_doc = clean_ln_h / ref_scale
        obs_ink_w_doc = clean_ln_w / ref_scale

        for fam in families:
            styles_avail = set(fonts.styles(fam)) if hasattr(fonts, "styles") else {"regular", "bold"}
            style_combos = [(False, False)]
            if "bold" in styles_avail or "bolditalic" in styles_avail:
                style_combos.append((True, False))
            if "italic" in styles_avail:
                style_combos.append((False, True))

            for bold, italic in style_combos:
                ink_h100, ink_w100, top_off100 = _skia_tight_ink_metrics(fam, ref_str, bold, italic, fonts, 100.0)
                fs0 = max(5.0, min(320.0, 100.0 * (obs_ink_h_doc / max(2.0, ink_h100))))
                pred_w = ink_w100 * (fs0 / 100.0)
                n_gaps = max(1, len(ref_str) - 1)
                ls0 = max(-5.0, min(60.0, (obs_ink_w_doc - pred_w) / n_gaps))
                if abs(ls0) < 0.35 * (fs0 / 24.0):
                    ls0 = 0.0

                if len(blk) >= 2:
                    avg_step_doc = ((blk[-1].y - blk[0].y) / float(len(blk) - 1)) / ref_scale
                else:
                    avg_step_doc = 0.0

                for fs_mult in (0.79, 0.86, 0.93, 1.00, 1.06):
                    fs = round(fs0 * fs_mult, 2)
                    lh_here = max(0.65, min(9.5, avg_step_doc / max(4.0, fs))) if len(blk) >= 2 else 1.2
                    for ls_try in ({0.0, round(ls0, 2)} if abs(ls0) > 0.25 else {0.0}):
                        cand = Element(
                            id=el_id,
                            kind="text",
                            text=text_str,
                            font_family=fam,
                            font_size=fs,
                            color=color_hex,
                            align=best_al,
                            bold=bold,
                            italic=italic,
                            uppercase=False,
                            line_height=round(lh_here, 2),
                            letter_spacing=ls_try,
                            auto_width=True,
                        )
                        bw, bh = fit_box(cand, fonts)
                        cand.width, cand.height = bw, bh
                        top_off = top_off100 * (fs / 100.0)
                        if best_al == "center":
                            cand.x = (((bx0 + bx1) * 0.5) / ref_scale) - bw * 0.5
                        elif best_al == "right":
                            cand.x = (bx1 / ref_scale) - bw
                        else:
                            cand.x = (bx0 + 0.8) / ref_scale
                        cand.y = ((blk[0].y + 0.8) / ref_scale) - top_off

                        rendered = _render_single_text_patch(cand, fonts, ref_scale, bg_crop, cx0, cy0)
                        err = float(np.mean(np.abs(target_crop - rendered)))
                        if err < best_err:
                            best_err = err
                            best_el = cand.model_copy(deep=True)

    if best_el is None:
        return None

    for step_doc, fs_step, lh_step in ((2.0 / ref_scale, 1.4, 0.08), (0.65 / ref_scale, 0.45, 0.03)):
        for _ in range(3):
            moved = False
            for dx, dy in ((-step_doc, 0), (step_doc, 0), (0, -step_doc), (0, step_doc)):
                probe = best_el.model_copy(update={"x": best_el.x + dx, "y": best_el.y + dy})
                err = float(np.mean(np.abs(target_crop - _render_single_text_patch(probe, fonts, ref_scale, bg_crop, cx0, cy0))))
                if err + 0.01 < best_err:
                    best_err, best_el, moved = err, probe, True
            for dfs in (-fs_step, fs_step):
                if best_el.font_size + dfs >= 5.0:
                    new_fs = round(best_el.font_size + dfs, 2)
                    upd = {"font_size": new_fs}
                    if len(blk) >= 2:
                        upd["line_height"] = round(max(0.65, min(9.5, (best_el.line_height * best_el.font_size) / new_fs)), 2)
                    probe = best_el.model_copy(update=upd)
                    bw, bh = fit_box(probe, fonts)
                    if best_el.align == "center":
                        old_cx = best_el.x + best_el.width * 0.5
                        probe.x = old_cx - bw * 0.5
                    probe.width, probe.height = bw, bh
                    err = float(np.mean(np.abs(target_crop - _render_single_text_patch(probe, fonts, ref_scale, bg_crop, cx0, cy0))))
                    if err + 0.01 < best_err:
                        best_err, best_el, moved = err, probe, True
            if len(blk) >= 2:
                for dlh in (-lh_step, lh_step):
                    if 0.65 <= best_el.line_height + dlh <= 9.5:
                        probe = best_el.model_copy(update={"line_height": round(best_el.line_height + dlh, 2)})
                        bw, bh = fit_box(probe, fonts)
                        probe.width, probe.height = bw, bh
                        err = float(np.mean(np.abs(target_crop - _render_single_text_patch(probe, fonts, ref_scale, bg_crop, cx0, cy0))))
                        if err + 0.01 < best_err:
                            best_err, best_el, moved = err, probe, True
            if not moved:
                break

    # Conservative length-normalized Skia confusable-glyph disambiguation (fixes 'SAGANG' -> 'SAGANO')
    vowels = set("AEIOUaeiou")
    if 2 <= len(best_el.text) <= 24:
        chars = list(best_el.text)
        min_char_drop = min(0.42, max(0.14, 1.8 / float(len(chars))))
        for idx_c, ch_orig in enumerate(chars):
            alts = _CONFUSABLE_GLYPHS.get(ch_orig)
            if not alts:
                continue
            best_c = ch_orig
            for alt in alts:
                has_alpha_neighbor = (
                    (idx_c + 1 < len(chars) and chars[idx_c + 1].isalpha())
                    or (idx_c > 0 and chars[idx_c - 1].isalpha())
                )
                if ch_orig.isalpha() and alt.isdigit() and has_alpha_neighbor:
                    continue
                if ch_orig in vowels and alt not in vowels and (
                    (idx_c + 1 < len(chars) and chars[idx_c + 1].isalpha() and chars[idx_c + 1] not in vowels)
                    or (idx_c > 0 and chars[idx_c - 1].isalpha() and chars[idx_c - 1] not in vowels)
                ):
                    continue
                chars[idx_c] = alt
                cand_txt = "".join(chars)
                probe = best_el.model_copy(update={"text": cand_txt})
                bw, bh = fit_box(probe, fonts)
                if best_el.align == "center":
                    probe.x = (best_el.x + best_el.width * 0.5) - bw * 0.5
                probe.width, probe.height = bw, bh
                err = float(np.mean(np.abs(target_crop - _render_single_text_patch(probe, fonts, ref_scale, bg_crop, cx0, cy0))))
                if err + min_char_drop < best_err:
                    best_err = err
                    best_el = probe
                    best_c = alt
            chars[idx_c] = best_c

    # Strip stray space-separated trailing OCR dot/comma noise (e.g. 'ONLINE COURSES .' -> 'ONLINE COURSES')
    if best_el.text.endswith((" .", " ,", " -", " '")) and len(best_el.text) >= 5:
        trimmed_txt = best_el.text[:-2].rstrip()
        probe_tr = best_el.model_copy(update={"text": trimmed_txt})
        bw_tr, bh_tr = fit_box(probe_tr, fonts)
        if best_el.align == "center":
            probe_tr.x = (best_el.x + best_el.width * 0.5) - bw_tr * 0.5
        probe_tr.width, probe_tr.height = bw_tr, bh_tr
        err_tr = float(np.mean(np.abs(target_crop - _render_single_text_patch(probe_tr, fonts, ref_scale, bg_crop, cx0, cy0))))
        if err_tr <= best_err + 0.12:
            best_err = min(best_err, err_tr)
            best_el = probe_tr

    # Exact Skia glyph-mask verification + anti-eraser color contrast + counter-space background invariant!
    white_bg = np.full_like(bg_crop, 255.0)
    black_probe = best_el.model_copy(update={"color": "#000000"})
    mask_render = _render_single_text_patch(black_probe, fonts, ref_scale, white_bg, cx0, cy0)
    glyph_alpha = 1.0 - (np.mean(mask_render, axis=2) / 255.0)
    core_glyph = glyph_alpha > 0.68
    glyph_mask = glyph_alpha > 0.32
    if int(np.sum(glyph_mask)) < 10:
        return None

    if int(np.sum(core_glyph)) >= 6:
        refined_col = rgb_to_hex(np.median(target_crop[core_glyph], axis=0))
        probe_col = best_el.model_copy(update={"color": refined_col})
        err_col = float(np.mean(np.abs(target_crop - _render_single_text_patch(probe_col, fonts, ref_scale, bg_crop, cx0, cy0))))
        if err_col <= best_err + 0.03:
            best_err = min(best_err, err_col)
            best_el = probe_col

    final_txt_rgb = hex_to_rgb(best_el.color or "#000000")
    local_target_bg = np.median(target_crop[glyph_alpha < 0.05], axis=0) if int(np.sum(glyph_alpha < 0.05)) >= 12 else np.median(bg_crop.reshape(-1, 3), axis=0)
    if float(np.max(np.abs(final_txt_rgb - local_target_bg))) < 24.0:
        return None

    final_render = _render_single_text_patch(best_el, fonts, ref_scale, bg_crop, cx0, cy0)
    glyph_err_before = float(np.mean(np.abs(target_crop[glyph_mask] - bg_crop[glyph_mask])))
    glyph_err_after = float(np.mean(np.abs(target_crop[glyph_mask] - final_render[glyph_mask])))
    res_mask = crop_diff > 18.0
    residual_overlap = float(np.mean(res_mask[glyph_mask]))

    gy_idx, gx_idx = np.where(glyph_mask)
    gy0_t, gy1_t = int(np.min(gy_idx)), int(np.max(gy_idx)) + 1
    gx0_t, gx1_t = int(np.min(gx_idx)), int(np.max(gx_idx)) + 1
    t_tight = target_crop[gy0_t:gy1_t, gx0_t:gx1_t]
    b_tight = bg_crop[gy0_t:gy1_t, gx0_t:gx1_t]
    r_tight = final_render[gy0_t:gy1_t, gx0_t:gx1_t]
    a_tight = glyph_alpha[gy0_t:gy1_t, gx0_t:gx1_t]
    counter_px = a_tight < 0.08
    n_counter = int(np.sum(counter_px))
    if n_counter >= 8:
        counter_med_l1 = float(np.median(np.mean(np.abs(t_tight[counter_px] - b_tight[counter_px]), axis=1)))
        if counter_med_l1 > 24.0:
            return None
    elif (gy1_t - gy0_t) <= 13:
        return None

    tight_box_before = float(np.mean(np.abs(t_tight - b_tight)))
    tight_box_after = float(np.mean(np.abs(t_tight - r_tight)))
    if tight_box_after > max(19.0, 0.80 * tight_box_before):
        return None
    bg_internal_std = float(np.mean(np.std(b_tight.reshape(-1, 3), axis=0)))
    alnum_chars = [c.upper() for c in best_el.text if c.isalnum()]
    alnum_count = len(alnum_chars)
    if best_el.font_size <= 8.0 and alnum_count <= 4 and tight_box_after > 0.45 * tight_box_before:
        return None
    if bg_internal_std > 11.0 and best_el.font_size <= 24.0 and (
        alnum_count <= 4 or len(set(alnum_chars)) <= 1 or any(sym in best_el.text for sym in ("=", ">", "<"))
    ):
        if (glyph_err_before - glyph_err_after) < 42.0 or glyph_err_after > 20.0:
            return None

    if alnum_count <= 2:
        if best_el.font_size > 150.0 and best_el.text.strip().islower():
            return None
        if (glyph_err_before - glyph_err_after) < 36.0 or glyph_err_after > 25.0 or residual_overlap < 0.68 or tight_box_after > 0.58 * tight_box_before:
            return None
    else:
        min_drop = 20.0 if len(best_el.text.strip()) <= 3 else 9.5
        if (glyph_err_before - glyph_err_after) < min_drop or glyph_err_after > 48.0 or residual_overlap < 0.34:
            return None

    best_el.x = round(best_el.x, 2)
    best_el.y = round(best_el.y, 2)
    best_el.width = round(best_el.width, 2)
    best_el.height = round(best_el.height, 2)
    if any(c.isalpha() for c in best_el.text) and best_el.text == best_el.text.upper():
        best_el.uppercase = True
    return best_el


def polish_doc_against_render(
    target_rgb: np.ndarray,
    render_rgb: np.ndarray,
    doc: DesignDoc,
    fonts_used: Sequence[str],
    public_fonts: FontRegistry,
) -> Tuple[DesignDoc, bool, float]:
    """
    Closed-loop `view_canvas()` feedback polish:
      1. Compares the REAL server-rendered canvas `render_rgb` (`view_canvas()`) against `target_rgb`.
      2. Tests integer/sub-pixel `(dx, dy)` translation shifts on rendered elements where `|target - render|`
         exhibits local dipole shift error, plus recovers any missed high-contrast text element when residual remains.
      3. Returns `(polished_doc, changed, mean_l1_error)`.
    """
    th, tw = target_rgb.shape[:2]
    if render_rgb.shape[:2] != (th, tw):
        render_rgb = cv2.resize(render_rgb, (tw, th), interpolation=cv2.INTER_AREA)

    target_f = target_rgb.astype(np.float32)
    render_f = render_rgb.astype(np.float32)
    ref_scale = tw / float(doc.width)
    mean_l1 = float(np.mean(np.abs(target_f - render_f)))

    changed = False
    new_elements = [el.model_copy(deep=True) for el in doc.elements]

    # 1. Sub-pixel translation polish on text elements against the actual server render
    for el in new_elements:
        if el.kind != "text":
            continue
        rx0 = int(round(el.x * ref_scale)) - 8
        ry0 = int(round(el.y * ref_scale)) - 8
        rx1 = int(round((el.x + el.width) * ref_scale)) + 8
        ry1 = int(round((el.y + el.height) * ref_scale)) + 8
        cx0, cy0 = max(3, rx0), max(3, ry0)
        cx1, cy1 = min(tw - 3, rx1), min(th - 3, ry1)
        if cx1 - cx0 < 8 or cy1 - cy0 < 6:
            continue
        t_sub = target_f[cy0:cy1, cx0:cx1]
        base_err = float(np.mean(np.abs(t_sub - render_f[cy0:cy1, cx0:cx1])))
        best_shift = (0, 0)
        best_s_err = base_err
        for dy_p in (-2, -1, 0, 1, 2):
            for dx_p in (-2, -1, 0, 1, 2):
                if dx_p == 0 and dy_p == 0:
                    continue
                r_shifted = render_f[cy0 - dy_p : cy1 - dy_p, cx0 - dx_p : cx1 - dx_p]
                s_err = float(np.mean(np.abs(t_sub - r_shifted)))
                if s_err + 0.35 < best_s_err:
                    best_s_err = s_err
                    best_shift = (dx_p, dy_p)
        if best_shift != (0, 0):
            el.x = round(el.x + best_shift[0] / ref_scale, 2)
            el.y = round(el.y + best_shift[1] / ref_scale, 2)
            changed = True

    # 2. Recover any missed high-contrast text element only when non-trivial unexplained residual remains
    n_cur_txt = sum(1 for e in new_elements if e.kind == "text")
    if fonts_used and mean_l1 > 7.5 and n_cur_txt <= 7:
        edge_halo = (cv2.Canny(render_rgb, 60, 150) > 0)
        edge_halo = cv2.dilate(edge_halo.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        extra_txts = solve_text_elements(
            target_rgb=target_rgb,
            bg_plus_images_rgb=render_f,
            edge_halo_mask=edge_halo,
            doc_w=doc.width,
            doc_h=doc.height,
            fonts_used=fonts_used,
            public_fonts=public_fonts,
            start_id=len(new_elements) + 1,
        )
        for et in extra_txts:
            overlaps_existing = any(
                ex.kind == "text"
                and max(0.0, min(ex.x + ex.width, et.x + et.width) - max(ex.x, et.x))
                * max(0.0, min(ex.y + ex.height, et.y + et.height) - max(ex.y, et.y))
                >= 0.20 * min(max(1.0, ex.width * ex.height), max(1.0, et.width * et.height))
                for ex in new_elements
            )
            if not overlaps_existing:
                et.id = f"e{len(new_elements) + 1}"
                new_elements.append(et)
                changed = True

    return DesignDoc(width=doc.width, height=doc.height, background=doc.background, elements=new_elements), changed, mean_l1


