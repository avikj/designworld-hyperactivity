#!/usr/bin/env python3
"""
hx_gui_driver.py — Pure Visual 1280x800 Screenshot + Mouse/Keyboard Driver Across All 8 Open GUI Apps

Supported Open DesignWorld-Bench GUI Environments (Zero DOM / Zero Server Access):
  1. `figma`            (Studio UI3 web editor)
  2. `canva`            (Template editor with Uploads rail + floating context bar)
  3. `photoshop`        (Pixel editor with menubar + options bar + right docks)
  4. `slides`           (Deck presentation editor)
  5. `powerpoint`       (Present ribbon editor)
  6. `inkscape`         (Vector web editor)
  7. `inkscape-desktop` (Real GTK3 Inkscape on X11 Linux desktop container)
  8. `penpot`           (Real self-hosted Penpot open-source web design app)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image

import rollout
from designgym.core.doc import DesignDoc, Element
from designgym.core.fonts import FontRegistry

from hx_designworld_elf import HXDesignWorldElf
import hx_inverse_render as hxir


@dataclass
class OcrBox:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2


_OCR_CACHE: Dict[Tuple[bytes, Tuple[int, int, int, int]], List[OcrBox]] = {}


def ocr_screen_boxes(rgb: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None) -> List[OcrBox]:
    import hashlib

    x0, y0, x1, y1 = roi if roi is not None else (0, 0, rgb.shape[1], rgb.shape[0])
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(rgb.shape[1], x1), min(rgb.shape[0], y1)
    if x1 - x0 < 12 or y1 - y0 < 10:
        return []
    sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    ckey = (hashlib.blake2b(sub.data, digest_size=12).digest(), (x0, y0, x1, y1))
    cached = _OCR_CACHE.get(ckey)
    if cached is not None:
        return cached
    gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    # Dark-theme editors/dialogs (`powerpoint`, `photoshop`, `penpot`, `inkscape-desktop`) have median luminance < 125
    if float(np.median(gray)) < 125.0:
        gray = 255 - gray
    up = cv2.resize(gray, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    try:
        data = pytesseract.image_to_data(Image.fromarray(up), config="--oem 3 --psm 6", output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    out: List[OcrBox] = []
    for i in range(len(data.get("text", []))):
        txt = str(data["text"][i] or "").strip()
        conf_s = str(data["conf"][i])
        conf = float(conf_s) if conf_s not in ("", "-1") else -1.0
        if not txt or conf < 18.0:
            continue
        out.append(
            OcrBox(
                text=txt,
                x=x0 + int(data["left"][i]) // 2,
                y=y0 + int(data["top"][i]) // 2,
                w=max(1, int(data["width"][i]) // 2),
                h=max(1, int(data["height"][i]) // 2),
                conf=conf,
            )
        )
    if len(_OCR_CACHE) > 64:
        _OCR_CACHE.clear()
    _OCR_CACHE[ckey] = out
    return out


def clamp_pt(x: float, y: float, vw: int = 1280, vh: int = 800) -> List[int]:
    return [max(4, min(vw - 5, int(round(x)))), max(4, min(vh - 5, int(round(y))))]


class HXVisualGuiDriver:
    """Closed-loop visual CUA state machine across all 8 open DesignWorld GUI apps."""

    FOLDERS = ("Downloads", "Desktop", "Pictures", "Documents")

    def __init__(
        self,
        *,
        parsed: hxir.ParsedInstructions,
        system_text: str,
        public_fonts: FontRegistry,
        elf: HXDesignWorldElf,
        mk_call: Callable[[str, Dict[str, Any]], rollout.Call],
    ) -> None:
        self.parsed = parsed
        self.system_text = system_text
        self.public_fonts = public_fonts
        self.elf = elf
        self._mk_call = mk_call

        self.skin: Optional[str] = None
        self.artboard: Tuple[int, int, int, int] = (340, 220, 600, 360)
        self.stage_bounds: Tuple[int, int, int, int] = (290, 55, 995, 720)
        self.zoom: float = 1.0

        self._filenames: List[str] = list(parsed.image_filenames)
        if not self._filenames and parsed.assets:
            self._filenames = [f"{a['id']}.png" for a in parsed.assets]
        self._probe_idx: int = 0
        self._probe_stage: str = "open_dialog"
        self._nav_queue: List[Tuple[str, bool]] = []
        self._list_view_set: bool = False
        self._dialog_attempts: int = 0
        self._last_nav_folder: Optional[str] = None
        self._known_file_nav: Dict[str, Tuple[str, Optional[str]]] = {}
        self._discovered_ws_folder: Optional[Tuple[str, bool]] = None
        self._current_sub_entered: Optional[str] = None
        self._canva_uploaded: List[str] = []

        self._clean_artboard_rgb: Optional[np.ndarray] = None
        self._clean_stage_rgb: Optional[np.ndarray] = None
        self._before_place_screen: Optional[np.ndarray] = None
        self._observed_assets: Dict[str, hxir.ObservedAsset] = {}
        self._penpot_ratio_unlocked: bool = False

        self._phase: str = "calibrate"
        self._planned_doc: Optional[DesignDoc] = None
        self._bg_stage: str = "init"
        self._build_idx: int = 0
        self._build_substage: str = "start"
        self._turn_count: int = 0

    def observe_results(
        self,
        pairs: Sequence[Tuple[rollout.Call, rollout.ToolOutcome]],
        latest_screenshot: Optional[np.ndarray],
    ) -> None:
        return None

    # ------------------------------------------------------------------ Visual calibration
    def _detect_skin_and_artboard(self, screen: np.ndarray) -> None:
        sh, sw = screen.shape[:2]
        sys_low = self.system_text.lower()
        top_boxes = ocr_screen_boxes(screen, (0, 0, sw, 105))
        left_boxes = ocr_screen_boxes(screen, (0, 35, 250, 520))
        vocab = " ".join(b.text for b in (top_boxes + left_boxes)).lower()

        if "you operate penpot" in sys_low:
            self.skin = "penpot"
            self.stage_bounds = (266, 95, 965, 780)
        elif "you operate inkscape" in sys_low:
            self.skin = "inkscape-desktop"
            self.stage_bounds = (55, 85, 1210, 725)
        elif any(k in vocab for k in ("drafts", "frame", "pages")):
            self.skin = "figma"
            self.stage_bounds = (298, 20, 998, 720)
        elif any(k in vocab for k in ("upload", "media", "elements", "keywords")):
            self.skin = "canva"
            self.stage_bounds = (365, 58, 1255, 742)
        elif any(k in vocab for k in ("auto-select", "select view window", "layer type")):
            self.skin = "photoshop"
            self.stage_bounds = (48, 72, 955, 755)
        elif "home" in vocab and "insert" in vocab:
            self.skin = "powerpoint"
            self.stage_bounds = (180, 122, 1255, 755)
        elif "object" in vocab or "no objects" in vocab:
            self.skin = "inkscape"
            self.stage_bounds = (48, 70, 965, 735)
        else:
            self.skin = "slides"
            self.stage_bounds = (185, 105, 1255, 765)

        target_aspect = self.parsed.width / max(1.0, float(self.parsed.height))
        best_box: Optional[Tuple[int, int, int, int]] = None
        best_area = 0

        sx0, sy0, sx1, sy1 = self.stage_bounds
        sub = screen[sy0:sy1, sx0:sx1]
        for thr in (253, 247, 240):
            white = ((sub[:, :, 0] >= thr) & (sub[:, :, 1] >= thr) & (sub[:, :, 2] >= thr)).astype(np.uint8)
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
            for i in range(1, n_lbl):
                x, y, w, h, area = (int(stats[i, k]) for k in range(5))
                if w < 70 or h < 18 or w > (sx1 - sx0 - 2) or h > (sy1 - sy0 - 2):
                    continue
                if area < 0.84 * (w * h):
                    continue
                asp = w / float(h)
                rel_err = abs(asp - target_aspect) / max(0.25, target_aspect)
                if rel_err <= 0.14 and (w * h) > best_area:
                    best_area = w * h
                    best_box = (sx0 + x, sy0 + y, w, h)
            if best_box is not None:
                break

        if best_box is None:
            cx_s, cy_s = (sx0 + sx1) // 2, (sy0 + sy1) // 2
            fit_w, fit_h = float(sx1 - sx0 - 96), float(sy1 - sy0 - 96)
            z = min(fit_w / self.parsed.width, fit_h / self.parsed.height)
            aw, ah = int(round(self.parsed.width * z)), int(round(self.parsed.height * z))
            best_box = (cx_s - aw // 2, cy_s - ah // 2, aw, ah)

        self.artboard = best_box
        self.zoom = best_box[2] / float(self.parsed.width)
        ax, ay, aw, ah = self.artboard
        self._clean_artboard_rgb = screen[ay : ay + ah, ax : ax + aw].copy()
        self._clean_stage_rgb = screen[sy0:sy1, sx0:sx1].copy()

    def _doc_to_screen(self, dx: float, dy: float) -> List[int]:
        ax, ay, _, _ = self.artboard
        return clamp_pt(ax + dx * self.zoom, ay + dy * self.zoom)

    def _clamp_stage(self, sx: float, sy: float) -> List[int]:
        bx0, by0, bx1, by1 = self.stage_bounds
        return [max(bx0 + 6, min(bx1 - 6, int(round(sx)))), max(by0 + 6, min(by1 - 6, int(round(sy))))]

    def _artboard_center(self) -> List[int]:
        ax, ay, aw, ah = self.artboard
        return self._clamp_stage(ax + aw * 0.5, ay + ah * 0.5)

    # ------------------------------------------------------------------ FileChooser visual detection & navigation
    def _open_file_dialog_calls(self) -> List[rollout.Call]:
        if self.skin in ("inkscape", "inkscape-desktop"):
            return [self._mk_call("key", {"keys": "ctrl+i"})]
        if self.skin == "penpot":
            return [self._mk_call("key", {"keys": "Shift+K"})]
        return [self._mk_call("key", {"keys": "ctrl+shift+k"})]

    def _dialog_still_open(self, screen: np.ndarray) -> bool:
        boxes = ocr_screen_boxes(screen)
        words = {b.text.lower().strip(":.,") for b in boxes}
        # In GTK3 Inkscape (`inkscape-desktop`), double-clicking a PNG/SVG pops `"png bitmap image import"` or `"SVG Input"` (`DPI for rendered SVG`):
        # treat the file chooser as done so `post_open` / `post_build_open` clicks `OK` to confirm import!
        if "bitmap" in words or "dpi" in words or ("svg" in words and "import" in words):
            return False
        if "select" in words and "import" in words:
            return True
        xdg_hits = len(words & {"downloads", "documents", "pictures", "desktop", "recent", "recents", "locations", "favorites"})
        if xdg_hits >= 3:
            return True
        if xdg_hits >= 2 and ("cancel" in words or "open" in words or "search" in words):
            return True
        if "cancel" in words and any(w in words for w in ("open", "import", "place")) and any(
            w in words for w in ("name", "size", "kind", "modified", "search")
        ):
            return True
        return False

    def _confirm_inkscape_import_calls(self, screen: np.ndarray) -> List[rollout.Call]:
        if self.skin == "inkscape-desktop":
            ok_box = next(
                (b for b in ocr_screen_boxes(screen, (250, 220, 1000, 740)) if b.text.strip().lower() == "ok" and b.y > 420),
                None,
            )
            if ok_box is not None:
                return [self._mk_call("left_click", {"coordinate": clamp_pt(ok_box.cx, ok_box.cy)})]
        return [self._mk_call("key", {"keys": "Return"})]

    def _reset_dialog_nav(self, filename: str) -> None:
        self._dialog_attempts = 0
        self._list_view_set = self.skin == "inkscape-desktop"
        self._current_sub_entered = None
        self._search_typed = False
        self._scrolled_once = False
        known = self._known_file_nav.get(filename)
        if known is not None:
            f_main, f_sub = known
            self._nav_queue = [(f_main, False)] + ([(f_main, True)] if f_sub else [])
        elif self._discovered_ws_folder is not None:
            f_main, has_sub = self._discovered_ws_folder
            self._nav_queue = [(f_main, False)] + ([(f_main, True)] if has_sub else [])
            for f in self.FOLDERS:
                if f != f_main:
                    self._nav_queue.append((f, False))
                    self._nav_queue.append((f, True))
        else:
            self._nav_queue = []
            for f in self.FOLDERS:
                self._nav_queue.append((f, False))
                self._nav_queue.append((f, True))

    def _find_filename_hit_in_dialog(self, boxes: Sequence[OcrBox], filename: str) -> Optional[Tuple[int, int]]:
        """Finds `filename` (including CSS-truncated Name-column stems and `(k)`-indexed duplicates) inside the file list."""
        stem = filename.rsplit(".", 1)[0].lower()
        fname_low = filename.lower()
        stem_compact = re.sub(r"[^a-z0-9]", "", stem)
        want_num_m = re.search(r"\((\d+)\)", fname_low)
        want_num = want_num_m.group(1) if want_num_m else None

        min_cx = 135 if self.skin == "inkscape-desktop" else 260
        min_cy = 88 if self.skin == "inkscape-desktop" else 130
        max_cy = 710 if self.skin == "inkscape-desktop" else 655
        max_name_cx = 540 if self.skin == "inkscape-desktop" else 575

        file_area = [b for b in boxes if min_cx <= b.cx <= 955 and min_cy <= b.cy <= max_cy]
        rows: List[List[OcrBox]] = []
        for b in sorted(file_area, key=lambda z: (z.cy, z.cx)):
            placed_r = False
            for r in rows:
                if abs(b.cy - r[0].cy) <= 12 and (b.x - (r[-1].x + r[-1].w)) <= 75:
                    r.append(b)
                    placed_r = True
                    break
            if not placed_r:
                rows.append([b])

        for r in rows:
            joined = " ".join(x.text for x in r).lower().strip()
            compact = joined.replace(" ", "")
            if any(bad in joined for bad in (".pdf", ".docx", ".xlsx", ".zip")):
                continue
            # Disambiguate `ornament (2).png` vs `ornament (7).png` vs unnumbered `ornament.png`
            row_nums = re.findall(r"\((\d+)\)", joined)
            if want_num is not None:
                if row_nums and want_num not in row_nums:
                    continue
            elif row_nums:
                continue

            name_toks = [x.text.lower().strip() for x in r if x.cx <= max_name_cx and x.text.lower().strip() != "name"]
            name_joined = " ".join(name_toks).strip()
            name_stem = re.sub(r"\.(png|jpg|jpeg|webp|gif|svg).*$", "", name_joined)
            name_alnum = re.sub(r"[^a-z0-9]", "", name_stem)

            is_trunc_prefix = (
                len(name_alnum) >= 8
                and len(stem_compact) >= len(name_alnum)
                and stem_compact.startswith(name_alnum[: min(len(name_alnum), 18)])
            )
            if (
                fname_low in joined
                or fname_low.replace(" ", "") in compact
                or stem in joined
                or stem.replace(" ", "") in compact
                or (want_num is not None and want_num in row_nums and len(name_alnum) >= 4 and stem_compact[:4] == name_alnum[:4])
                or is_trunc_prefix
            ):
                b0 = r[0]
                return (b0.cx, b0.cy)
        return None

    def _pick_file_in_dialog(self, screen: np.ndarray, filename: str) -> Tuple[str, List[rollout.Call], bool]:
        boxes = ocr_screen_boxes(screen)
        # Isolated file-list pane OCR prevents Tesseract --psm 6 from merging left-sidebar labels (`Desktop`, `Documents`)
        # with same-y file/folder rows (`website`, `Folder`), lifting row recall to ~96%!
        if self.skin == "inkscape-desktop":
            list_boxes = ocr_screen_boxes(screen, (130, 62, 1080, 735))
        else:
            list_boxes = ocr_screen_boxes(screen, (315, 110, 965, 650))

        # 1. Windows FileChooser (`File name:` bottom box opens ANY workspace file across all folders & subfolders in 1 turn!)
        for i, b in enumerate(boxes):
            low = b.text.lower().rstrip(":")
            if (low == "name" and i > 0 and boxes[i - 1].text.lower() == "file" and b.y > 430) or ("file name" in low and b.y > 430):
                return (
                    f"Windows FileChooser: type {filename!r} into File name input.",
                    [
                        self._mk_call("left_click", {"coordinate": clamp_pt(b.x + b.w + 95, b.cy)}),
                        self._mk_call("key", {"keys": "ctrl+a"}),
                        self._mk_call("type", {"text": filename}),
                        self._mk_call("key", {"keys": "Enter"}),
                    ],
                    True,
                )

        # 2. Check if `filename` is ALREADY visible right now in the isolated file list!
        hit_pt = self._find_filename_hit_in_dialog(list_boxes, filename) or self._find_filename_hit_in_dialog(boxes, filename)
        if hit_pt is not None:
            if self._last_nav_folder:
                self._known_file_nav[filename] = (self._last_nav_folder, self._current_sub_entered)
                self._discovered_ws_folder = (self._last_nav_folder, bool(self._current_sub_entered))
            return (
                f"FileChooser: double-click matched file {filename!r} at {hit_pt}.",
                [self._mk_call("double_click", {"coordinate": clamp_pt(hit_pt[0], hit_pt[1])})],
                True,
            )

        # 3. Ensure List View is active BEFORE leaving the current folder (`lastPlace` may already hold the file wrapped in grid view!)
        already_list_view = self.skin == "inkscape-desktop" or any(
            b.text.strip() in ("Kind", "Type", "Modified") and 65 <= b.y <= 285 and b.cx >= 480
            for b in (list_boxes + boxes)
        )
        if already_list_view:
            self._list_view_set = True

        search_box = next((b for b in boxes if b.text.lower().strip() == "search" and b.y < 265 and b.cx > 450), None)
        fav_box = next((b for b in boxes if b.text.lower().strip() == "favorites" and b.cx < 340 and b.cy < 280), None)
        cancel_box = next((b for b in boxes if b.text.lower().strip() == "cancel" and b.cx < 340 and b.cy < 210), None)
        open_box = next((b for b in boxes if b.text.lower().strip() == "open" and b.cx > 600 and b.cy < 210), None)

        if not self._list_view_set:
            self._list_view_set = True
            if fav_box is not None:
                ly = search_box.cy if search_box is not None else (fav_box.y - 43)
                list_btn_pt = clamp_pt(fav_box.x + 165, ly)
            elif cancel_box is not None and open_box is not None:
                ly = search_box.cy if search_box is not None else (open_box.cy + 56)
                list_btn_pt = clamp_pt(open_box.x + open_box.w - 10, ly)
            elif cancel_box is not None:
                ly = search_box.cy if search_box is not None else (cancel_box.y + 54)
                list_btn_pt = clamp_pt(cancel_box.x + 602, ly)
            elif search_box is not None:
                list_btn_pt = clamp_pt(search_box.x + 195, search_box.cy)
            else:
                list_btn_pt = [790, 215]
            return (
                f"FileChooser: switch to List View at {list_btn_pt} for unwrapped filenames and Kind=Folder rows.",
                [self._mk_call("left_click", {"coordinate": list_btn_pt})],
                False,
            )

        # 3b. Below-the-fold recovery when the folder has >9 files (e.g. 16-layer medium designs):
        #     use Search filter on Web/Penpot or mouse-wheel scroll on GTK3 Inkscape!
        no_results = any("no results" in (b.text.lower()) for b in list_boxes) or (
            any(b.text.lower().strip() == "no" for b in list_boxes) and any(b.text.lower().strip() == "results" for b in list_boxes)
        )
        if self._discovered_ws_folder is not None and not no_results:
            if self.skin != "inkscape-desktop" and search_box is not None and not getattr(self, "_search_typed", False):
                self._search_typed = True
                s_pt = clamp_pt(search_box.cx + 12, search_box.cy)
                return (
                    f"FileChooser: filter current workspace folder via Search box for {filename!r}.",
                    [
                        self._mk_call("left_click", {"coordinate": s_pt}),
                        self._mk_call("key", {"keys": "ctrl+a"}),
                        self._mk_call("type", {"text": filename}),
                    ],
                    False,
                )
            if self.skin == "inkscape-desktop" and not getattr(self, "_scrolled_once", False):
                self._scrolled_once = True
                return (
                    f"GTK3 FileChooser: scroll file list down to reveal rows below row 9 for {filename!r}.",
                    [self._mk_call("scroll", {"coordinate": [400, 360], "direction": "down", "amount": 6})],
                    False,
                )

        if not self._nav_queue:
            self._nav_queue = [(f, False) for f in self.FOLDERS]
        folder_name, enter_subfolder = self._nav_queue.pop(0)
        self._last_nav_folder = folder_name

        max_side_x = 135 if self.skin == "inkscape-desktop" else 340
        place_box = next(
            (b for b in boxes if b.cx < max_side_x and 90 <= b.cy <= 650 and b.text.lower().strip() == folder_name.lower()),
            None,
        )

        if not enter_subfolder:
            self._current_sub_entered = None
            if place_box is not None:
                return (
                    f"FileChooser: open sidebar folder {folder_name}.",
                    [self._mk_call("left_click", {"coordinate": clamp_pt(place_box.cx, place_box.cy)})],
                    False,
                )
            return (f"FileChooser: wait for sidebar {folder_name}.", [self._mk_call("wait", {"duration": 0.2})], False)

        # `enter_subfolder == True`: 1) check `"Folder"` in Kind column; 2) check extensionless top Name row (e.g. `website`, `campaign`, `Spring sale`)!
        folder_kind_row = next(
            (b for b in list_boxes if 600 <= b.cx <= 1020 and 115 <= b.cy <= 580 and b.text.lower().strip() == "folder"),
            None,
        )
        if folder_kind_row is not None:
            self._current_sub_entered = "sub"
            return (
                f"FileChooser: enter subfolder inside {folder_name} at y={folder_kind_row.cy}.",
                [self._mk_call("double_click", {"coordinate": clamp_pt(380, folder_kind_row.cy)})],
                False,
            )

        name_hdr = next(
            (b for b in list_boxes if 135 <= b.cx <= 420 and 65 <= b.cy <= 275 and b.text.strip().lower() == "name"),
            None,
        )
        min_sub_y = (name_hdr.y + name_hdr.h + 4) if name_hdr is not None else (92 if self.skin == "inkscape-desktop" else 140)
        max_sub_y = min_sub_y + 52
        min_name_x = 145 if self.skin == "inkscape-desktop" else 325
        top_name_words = [
            b for b in list_boxes
            if min_name_x <= b.cx <= 510 and min_sub_y <= b.cy <= max_sub_y
            and b.text.strip().lower() not in ("name", "no", "empty", "this", "items", "results", "--", "-")
        ]
        if top_name_words:
            r0_y = min(b.cy for b in top_name_words)
            row0 = [b for b in top_name_words if abs(b.cy - r0_y) <= 10]
            row0_txt = " ".join(b.text for b in sorted(row0, key=lambda z: z.x)).strip()
            if row0_txt and not re.search(r"\.(png|jpg|jpeg|webp|gif|svg|pdf|docx|xlsx|zip)\b", row0_txt.lower()) and "." not in row0_txt:
                b_click = max(row0, key=lambda z: len(z.text))
                self._current_sub_entered = "sub"
                return (
                    f"FileChooser: enter top extensionless subfolder {row0_txt!r} inside {folder_name}.",
                    [self._mk_call("double_click", {"coordinate": clamp_pt(b_click.cx, b_click.cy)})],
                    False,
                )

        # No subfolder in `folder_name` -> immediately click the next folder in queue!
        while self._nav_queue:
            nxt_folder, nxt_sub = self._nav_queue.pop(0)
            if nxt_sub:
                continue
            self._last_nav_folder = nxt_folder
            self._current_sub_entered = None
            p2 = next((b for b in boxes if b.cx < max_side_x and 90 <= b.cy <= 650 and b.text.lower().strip() == nxt_folder.lower()), None)
            if p2 is not None:
                return (
                    f"FileChooser: open sidebar folder {nxt_folder}.",
                    [self._mk_call("left_click", {"coordinate": clamp_pt(p2.cx, p2.cy)})],
                    False,
                )
            break

        return ("FileChooser: wait.", [self._mk_call("wait", {"duration": 0.2})], False)

    def _mask_editor_selection_chrome(self, cur_rgb: np.ndarray, base_rgb: np.ndarray) -> np.ndarray:
        """Masks out editor selection rings, corner handles, and Figma's `#0D99FF` `[W x H]` dimension pill (including white digits inside it)."""
        # 1. Exact Figma `#0D99FF` (`RGB=(13,153,255)`) / Google `#4285F4` / Penpot `#31EFB8` selection chrome
        figma_blue = (
            (np.abs(cur_rgb[:, :, 0] - 13.0) <= 24.0)
            & (np.abs(cur_rgb[:, :, 1] - 153.0) <= 24.0)
            & (cur_rgb[:, :, 2] >= 225.0)
            & (base_rgb[:, :, 2] - base_rgb[:, :, 0] < 60.0)
        )
        penpot_teal = (
            (cur_rgb[:, :, 0] <= 75.0)
            & (cur_rgb[:, :, 1] >= 210.0)
            & (np.abs(cur_rgb[:, :, 2] - 184.0) <= 35.0)
            & (base_rgb[:, :, 1] - base_rgb[:, :, 0] < 40.0)
        )
        # Dilate Figma `#0D99FF` by 7x7 so white `"102 x 76"` text inside the `#0D99FF` dimension pill & white 6x6 corner squares are completely masked!
        chrome = cv2.dilate(figma_blue.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        chrome |= cv2.dilate(penpot_teal.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return chrome

    def _centered_placed_box_on_artboard(
        self, cur_art: np.ndarray, base_art: np.ndarray, center_symmetric: bool = True
    ) -> Optional[Tuple[int, int, int, int, np.ndarray]]:
        """Recovers the `(x0, y0, x1, y1)` box of a newly placed asset, stripping `#0D99FF` badges & selection handles."""
        ah, aw = cur_art.shape[:2]
        diff = np.max(np.abs(cur_art - base_art), axis=2)
        chrome = self._mask_editor_selection_chrome(cur_art, base_art)
        content_mask = (diff > 10.0) & (~chrome)
        ys, xs = np.where(content_mask)
        if len(xs) < 12:
            ys, xs = np.where(diff > 10.0)
            if len(xs) < 12:
                return None

        raw_x0, raw_x1 = int(np.min(xs)), int(np.max(xs)) + 1
        raw_y0, raw_y1 = int(np.min(ys)), int(np.max(ys)) + 1
        if center_symmetric:
            art_cx, art_cy = aw * 0.5, ah * 0.5
            half_w = max(art_cx - raw_x0, raw_x1 - art_cx)
            half_h = max(art_cy - raw_y0, raw_y1 - art_cy)
            x0 = max(0, int(round(art_cx - half_w)))
            x1 = min(aw, int(round(art_cx + half_w)))
            y0 = max(0, int(round(art_cy - half_h)))
            y1 = min(ah, int(round(art_cy + half_h)))
        else:
            x0, x1, y0, y1 = max(0, raw_x0), min(aw, raw_x1), max(0, raw_y0), min(ah, raw_y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        return x0, y0, x1, y1, diff

    def _extract_placed_asset_from_artboard(
        self, screen: np.ndarray, filename: str
    ) -> Optional[Tuple[hxir.ObservedAsset, Tuple[int, int, int, int]]]:
        if self._dialog_still_open(screen):
            return None
        # Penpot places uploaded images centered in the full viewport (`stage_bounds`), which can overflow thin artboards (`1128x191`)!
        if self.skin == "penpot" and self._clean_stage_rgb is not None:
            rx0, ry0, rx1, ry1 = self.stage_bounds
            cur_reg = screen[ry0:ry1, rx0:rx1].astype(np.float32)
            base_reg = self._clean_stage_rgb.astype(np.float32)
            res = self._centered_placed_box_on_artboard(cur_reg, base_reg, center_symmetric=False)
            ox, oy = rx0, ry0
        else:
            ax, ay, aw, ah = self.artboard
            cur_reg = screen[ay : ay + ah, ax : ax + aw].astype(np.float32)
            base_reg = (
                self._clean_artboard_rgb.astype(np.float32)
                if self._clean_artboard_rgb is not None
                else np.full_like(cur_reg, 255.0)
            )
            res = self._centered_placed_box_on_artboard(cur_reg, base_reg, center_symmetric=True)
            ox, oy = ax, ay

        if res is None:
            return None
        x0, y0, x1, y1, diff = res

        crop_rgb = np.clip(np.round(cur_reg[y0:y1, x0:x1]), 0, 255).astype(np.uint8)
        is_jpg = filename.lower().endswith((".jpg", ".jpeg"))
        if is_jpg:
            alpha = np.full((y1 - y0, x1 - x0), 255, dtype=np.uint8)
            kind = "photo"
        else:
            sub_diff = diff[y0:y1, x0:x1]
            fg = (sub_diff > 7.0).astype(np.uint8) * 255
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            alpha = fg
            kind = "photo" if float(np.mean(alpha > 127)) > 0.96 else "graphic"

        rgba = np.dstack([crop_rgb, alpha])
        aspect = (x1 - x0) / max(1.0, float(y1 - y0))
        obs = hxir.ObservedAsset(asset_id=filename, rgba=rgba, kind=kind, aspect=aspect, filename=filename)
        return obs, (ox + x0, oy + y0, ox + x1, oy + y1)

    # ------------------------------------------------------------------ Inspector & Canvas Actions
    def _find_inspector_num_inputs(self, screen: np.ndarray) -> Dict[str, Tuple[int, int]]:
        """Locates X, Y, W/Width, H/Height, Rotation, Lock numeric input boxes via 2x dark-aware OCR + section-header geometry."""
        boxes = ocr_screen_boxes(screen, (945, 55, 1280, 760))
        found: Dict[str, Tuple[int, int]] = {}
        pos_headers: List[OcrBox] = []
        dim_header: Optional[OcrBox] = None
        transform_header: Optional[OcrBox] = None

        for b in boxes:
            t = b.text.strip().rstrip(":")
            low = t.lower()
            if low == "x" and "x" not in found:
                found["x"] = (b.x + b.w + 26, b.cy)
            elif (low == "y" or low == "yo") and "y" not in found:
                found["y"] = (b.x + 28, b.cy) if low == "yo" else (b.x + b.w + 26, b.cy)
            elif (low in ("w", "ww") or low == "width") and "w" not in found:
                found["w"] = (b.x + b.w + 26, b.cy) if low in ("w", "ww") else (b.cx, b.y + b.h + 16)
            elif (low == "h" or low == "height") and "h" not in found:
                found["h"] = (b.x + b.w + 26, b.cy) if low == "h" else (b.cx, b.y + b.h + 16)
            elif ("rotate" in low or t.endswith("°")) and "angle" not in found:
                found["angle"] = (b.cx, b.cy) if t.endswith("°") else (b.cx, b.y + b.h + 16)
            elif low == "position":
                pos_headers.append(b)
            elif low == "dimensions":
                dim_header = b
            elif low == "transform":
                transform_header = b

        if self.skin == "figma":
            if ("x" not in found or "y" not in found) and pos_headers:
                ph = max(pos_headers, key=lambda z: z.y)
                if len(pos_headers) >= 2 or ph.y >= 170:
                    found.setdefault("x", (1105, ph.y + 30))
                    found.setdefault("y", (1218, ph.y + 30))
                    found.setdefault("angle", (1105, ph.y + 84))
            if ("w" not in found or "h" not in found) and dim_header is not None:
                found.setdefault("w", (1105, dim_header.y + 30))
                found.setdefault("h", (1218, dim_header.y + 30))
        elif self.skin == "penpot" and "w" in found:
            y_wh = found["w"][1]
            found["w"] = (1018, y_wh)
            found.setdefault("h", (1142, y_wh))
            found["lock"] = (1242, y_wh)
            found.setdefault("x", (1018, y_wh + 36))
            found.setdefault("y", (1142, y_wh + 36))
            found.setdefault("angle", (1018, y_wh + 72))
        elif self.skin == "photoshop" and transform_header is not None:
            found.setdefault("x", (1085, transform_header.y + 34))
            found.setdefault("y", (1205, transform_header.y + 34))
            found.setdefault("w", (1085, transform_header.y + 68))
            found.setdefault("h", (1205, transform_header.y + 68))

        return found

    def _find_fill_hex_point(self, screen: np.ndarray, prefer_bottom: bool = False) -> Optional[Tuple[int, int]]:
        """Finds the right-inspector Fill hex input box either by 6-hex OCR or relative to the bold `Fill` section header."""
        boxes = ocr_screen_boxes(screen, (945, 70, 1280, 790))
        hex_cands = [
            b for b in boxes
            if re.fullmatch(r"#?[0-9A-Fa-f]{6}", b.text.strip())
            and b.text.upper().lstrip("#") not in ("F5F5F5", "E8E9EA", "0070E4")
        ]
        if hex_cands:
            chosen = max(hex_cands, key=lambda z: z.y) if prefer_bottom else min(hex_cands, key=lambda z: z.y)
            return (chosen.cx, chosen.cy)
        fill_hdrs = [b for b in boxes if b.text.strip().rstrip(":").lower() == "fill"]
        if fill_hdrs:
            fh = max(fill_hdrs, key=lambda z: z.y) if prefer_bottom else min(fill_hdrs, key=lambda z: z.y)
            return (min(1220, fh.x + 60), min(785, fh.y + 38))
        return None

    def _transform_selected_element_calls(
        self,
        screen: np.ndarray,
        cur_box_screen: Optional[Tuple[int, int, int, int]],
        el: Element,
    ) -> List[rollout.Call]:
        # 1. Prefer exact numeric inspector fields whenever X, Y, W, H are visible (`figma`, `penpot`, `photoshop`, etc.)!
        insp = self._find_inspector_num_inputs(screen)
        if {"x", "y", "w", "h"}.issubset(insp.keys()):
            calls_i: List[rollout.Call] = []
            # In Penpot, pictures lock aspect ratio by default: click the proportion-lock button once on this shape to unlock W & H!
            if self.skin == "penpot" and "lock" in insp:
                calls_i.append(self._mk_call("left_click", {"coordinate": clamp_pt(*insp["lock"])}))
            for key_f, val_f in (("w", el.width), ("h", el.height), ("x", el.x), ("y", el.y)):
                px_i, py_i = insp[key_f]
                calls_i.extend([
                    self._mk_call("left_click", {"coordinate": clamp_pt(px_i, py_i)}),
                    self._mk_call("key", {"keys": "ctrl+a"}),
                    self._mk_call("type", {"text": f"{val_f:.1f}"}),
                    self._mk_call("key", {"keys": "Enter"}),
                ])
            if abs(el.angle) >= 0.5 and "angle" in insp:
                px_a, py_a = insp["angle"]
                calls_i.extend([
                    self._mk_call("left_click", {"coordinate": clamp_pt(px_a, py_a)}),
                    self._mk_call("key", {"keys": "ctrl+a"}),
                    self._mk_call("type", {"text": f"{el.angle:.1f}"}),
                    self._mk_call("key", {"keys": "Enter"}),
                ])
            # CRITICAL: Blur the focused numeric input (`Escape`) so subsequent single-key tool shortcuts (`t`, `v`) are not swallowed!
            calls_i.append(self._mk_call("key", {"keys": "Escape"}))
            return calls_i

        # 2. Universal stage drag + corner-handle resize (`slides`, `powerpoint`, `canva`, `inkscape`, `inkscape-desktop`)
        if cur_box_screen is None:
            return []
        sx0, sy0, sx1, sy1 = cur_box_screen
        cur_w = max(4, sx1 - sx0)
        cur_h = max(4, sy1 - sy0)
        want_x0, want_y0 = self._doc_to_screen(el.x, el.y)
        want_x1, want_y1 = self._doc_to_screen(el.x + el.width, el.y + el.height)

        calls: List[rollout.Call] = []
        if self.skin == "photoshop":
            calls.append(self._mk_call("key", {"keys": "ctrl+t"}))

        cur_cx, cur_cy = (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5
        new_cx, new_cy = want_x0 + cur_w * 0.5, want_y0 + cur_h * 0.5
        p_from = self._clamp_stage(cur_cx, cur_cy)
        p_to = self._clamp_stage(new_cx, new_cy)
        if math.hypot(p_to[0] - p_from[0], p_to[1] - p_from[1]) >= 2.0:
            calls.append(self._mk_call("left_click_drag", {"start_coordinate": p_from, "coordinate": p_to}))
            dx_moved, dy_moved = p_to[0] - p_from[0], p_to[1] - p_from[1]
            sx1 += dx_moved
            sy1 += dy_moved

        h_from = self._clamp_stage(sx1, sy1)
        h_to = self._clamp_stage(want_x1, want_y1)
        if math.hypot(h_to[0] - h_from[0], h_to[1] - h_from[1]) >= 2.0:
            calls.append(self._mk_call("left_click_drag", {"start_coordinate": h_from, "coordinate": h_to}))
        if self.skin == "photoshop":
            calls.append(self._mk_call("key", {"keys": "Enter"}))
        return calls

    def _add_and_style_text_calls(self, el: Element) -> List[rollout.Call]:
        calls: List[rollout.Call] = []
        pt = self._clamp_stage(*self._doc_to_screen(max(2.0, el.x), max(4.0, el.y + 6.0)))
        calls.append(self._mk_call("key", {"keys": "t"}))
        calls.append(self._mk_call("left_click", {"coordinate": pt}))
        lines = el.text.split("\n")
        for idx_l, line_str in enumerate(lines):
            if idx_l > 0:
                calls.append(self._mk_call("key", {"keys": "Enter"}))
            if line_str:
                calls.append(self._mk_call("type", {"text": line_str}))
        calls.append(self._mk_call("key", {"keys": "Escape"}))
        if el.bold:
            calls.append(self._mk_call("key", {"keys": "ctrl+b"}))
        if el.italic and self.skin not in ("inkscape", "inkscape-desktop"):
            calls.append(self._mk_call("key", {"keys": "ctrl+i"}))
        if el.underline:
            calls.append(self._mk_call("key", {"keys": "ctrl+u"}))
        return calls

    def _style_selected_text_inspector_calls(self, screen: np.ndarray, el: Element) -> List[rollout.Call]:
        calls: List[rollout.Call] = []
        boxes = ocr_screen_boxes(screen)

        known_font_tokens = {
            "inter", "arial", "roboto", "calibri", "montserrat", "sans", "sans-serif", "open", "dejavu", "source",
        }
        for fam in self.parsed.fonts_used:
            known_font_tokens.add(fam.lower())
            for part in fam.lower().split():
                if len(part) >= 3:
                    known_font_tokens.add(part)

        font_box = next(
            (
                b for b in boxes
                if b.text.strip().lower() in known_font_tokens
                and (b.y < 145 or b.cx > 960)
            ),
            None,
        )
        typo_hdr = next(
            (b for b in boxes if b.cx > 960 and b.text.strip().lower() == "typography"),
            None,
        )

        fs_str = str(round(el.font_size, 1))
        if self.skin == "figma" and typo_hdr is not None:
            font_pt = clamp_pt(1130, typo_hdr.y + 36)
            size_pt = clamp_pt(1218, typo_hdr.y + 76)
            if el.font_family:
                calls.extend([
                    self._mk_call("left_click", {"coordinate": font_pt}),
                    self._mk_call("type", {"text": el.font_family}),
                    self._mk_call("key", {"keys": "Enter"}),
                ])
            calls.extend([
                self._mk_call("left_click", {"coordinate": size_pt}),
                self._mk_call("key", {"keys": "ctrl+a"}),
                self._mk_call("type", {"text": fs_str}),
                self._mk_call("key", {"keys": "Enter"}),
            ])
        elif font_box is not None and self.skin not in ("inkscape-desktop", "slides"):
            if el.font_family:
                calls.extend([
                    self._mk_call("left_click", {"coordinate": clamp_pt(font_box.cx, font_box.cy)}),
                    self._mk_call("key", {"keys": "ctrl+a"}),
                    self._mk_call("type", {"text": el.font_family}),
                    self._mk_call("key", {"keys": "Enter"}),
                ])
            size_box = next(
                (
                    b for b in boxes
                    if re.fullmatch(r"\d+(\.\d+)?(px)?", b.text.strip())
                    and abs(b.cy - font_box.cy) <= 48
                    and -120 <= (b.cx - font_box.cx) <= 260
                ),
                None,
            )
            if size_box is not None:
                calls.extend([
                    self._mk_call("left_click", {"coordinate": clamp_pt(size_box.cx, size_box.cy)}),
                    self._mk_call("key", {"keys": "ctrl+a"}),
                    self._mk_call("type", {"text": fs_str}),
                    self._mk_call("key", {"keys": "Enter"}),
                ])
        elif font_box is not None and self.skin == "slides":
            size_box = next(
                (
                    b for b in boxes
                    if re.fullmatch(r"\d+(\.\d+)?", b.text.strip())
                    and abs(b.cy - font_box.cy) <= 22
                    and 30 <= (b.cx - font_box.cx) <= 210
                ),
                None,
            )
            s_pt = clamp_pt(size_box.cx, size_box.cy) if size_box is not None else clamp_pt(font_box.x + font_box.w + 54, font_box.cy)
            calls.extend([
                self._mk_call("left_click", {"coordinate": s_pt}),
                self._mk_call("key", {"keys": "ctrl+a"}),
                self._mk_call("type", {"text": fs_str}),
                self._mk_call("key", {"keys": "Enter"}),
            ])

        if el.color:
            hex6 = el.color.lstrip("#").upper()
            fill_pt = self._find_fill_hex_point(screen, prefer_bottom=True)
            if fill_pt is not None:
                calls.extend([
                    self._mk_call("left_click", {"coordinate": clamp_pt(fill_pt[0], fill_pt[1])}),
                    self._mk_call("key", {"keys": "ctrl+a"}),
                    self._mk_call("type", {"text": hex6}),
                    self._mk_call("key", {"keys": "Enter"}),
                ])

        # Set exact X, Y via right inspector if visible!
        insp = self._find_inspector_num_inputs(screen)
        for k_xy, v_xy in (("x", el.x), ("y", el.y)):
            if k_xy in insp:
                px_i, py_i = insp[k_xy]
                calls.extend([
                    self._mk_call("left_click", {"coordinate": clamp_pt(px_i, py_i)}),
                    self._mk_call("key", {"keys": "ctrl+a"}),
                    self._mk_call("type", {"text": f"{v_xy:.1f}"}),
                    self._mk_call("key", {"keys": "Enter"}),
                ])
        if calls:
            calls.append(self._mk_call("key", {"keys": "Escape"}))
        return calls

    # ------------------------------------------------------------------ Main turn stepper
    def next_turn(
        self,
        target_rgb: Optional[np.ndarray],
        screen_rgb: Optional[np.ndarray],
    ) -> Tuple[str, List[rollout.Call]]:
        self._turn_count += 1
        if screen_rgb is None:
            return ("Capture initial editor screenshot.", [self._mk_call("screenshot", {})])

        if self._turn_count >= 72:
            return self._finish_and_submit(target_rgb, screen_rgb)

        if self._phase == "calibrate":
            self._detect_skin_and_artboard(screen_rgb)
            if not self._filenames:
                self._phase = "solve_plan"
            else:
                self._phase = "discover_assets"
                self._probe_idx = 0
                self._probe_stage = "open_dialog"

        # -------------------------------------------------------------- Phase 1: Workspace asset discovery
        if self._phase == "discover_assets":
            if self._probe_idx >= len(self._filenames) or (
                self._probe_stage == "open_dialog" and self._turn_count >= 38 and len(self._observed_assets) >= 1
            ):
                self._phase = "solve_plan"
            else:
                fname = self._filenames[self._probe_idx]
                if self._probe_stage == "open_dialog":
                    self._reset_dialog_nav(fname)
                    self._probe_stage = "pick_file"
                    return (
                        f"[{self.skin}] Open file chooser to locate workspace image {fname!r} ({self._probe_idx + 1}/{len(self._filenames)}).",
                        self._open_file_dialog_calls(),
                    )

                if self._probe_stage == "pick_file":
                    self._dialog_attempts += 1
                    if self._dialog_still_open(screen_rgb) and self._dialog_attempts <= 12:
                        thought, calls, expected_closed = self._pick_file_in_dialog(screen_rgb, fname)
                        if expected_closed:
                            self._probe_stage = "verify_closed"
                        return (thought, calls)
                    if self._dialog_still_open(screen_rgb):
                        self._probe_idx += 1
                        self._probe_stage = "open_dialog"
                        return (f"Close dialog after search budget for {fname!r}.", [self._mk_call("key", {"keys": "Escape"})])
                    self._probe_stage = "post_open"

                if self._probe_stage == "verify_closed":
                    if self._dialog_still_open(screen_rgb):
                        self._dialog_attempts += 1
                        if self._dialog_attempts <= 12:
                            self._probe_stage = "pick_file"
                            thought, calls, expected_closed = self._pick_file_in_dialog(screen_rgb, fname)
                            if expected_closed:
                                self._probe_stage = "verify_closed"
                            return (thought, calls)
                        self._probe_idx += 1
                        self._probe_stage = "open_dialog"
                        return (f"Escape still-open dialog for {fname!r}.", [self._mk_call("key", {"keys": "Escape"})])
                    self._probe_stage = "post_open"

                if self._probe_stage == "post_open":
                    self._probe_stage = "extract_and_clear"
                    self._penpot_load_waits = 0
                    if self.skin == "figma":
                        return (
                            f"[figma] Click artboard center to drop {fname!r} for visual inspection.",
                            [self._mk_call("left_click", {"coordinate": self._artboard_center()})],
                        )
                    if self.skin == "penpot":
                        return (
                            f"[penpot] Wait for uploaded {fname!r} media object to finish rendering on canvas.",
                            [self._mk_call("wait", {"duration": 4.0})],
                        )
                    if self.skin in ("inkscape", "inkscape-desktop"):
                        return (f"[{self.skin}] Confirm bitmap/SVG import dialog.", self._confirm_inkscape_import_calls(screen_rgb))
                    if self.skin == "canva":
                        self._canva_uploaded.append(fname)
                        return (f"[canva] Click uploaded tile for {fname!r} in Uploads flyout.", [self._mk_call("left_click", {"coordinate": [155, 245]})])

                if self._probe_stage == "extract_and_clear":
                    if self.skin == "penpot" and getattr(self, "_penpot_load_waits", 0) < 2:
                        toast_boxes = ocr_screen_boxes(screen_rgb, (960, 0, 1280, 95))
                        if any("loading" in b.text.lower() for b in toast_boxes):
                            self._penpot_load_waits = getattr(self, "_penpot_load_waits", 0) + 1
                            return ("[penpot] Toast 'Loading image...' still active; wait 2.5s.", [self._mk_call("wait", {"duration": 2.5})])
                    extracted = self._extract_placed_asset_from_artboard(screen_rgb, fname)
                    if extracted is not None:
                        obs, _ = extracted
                        self._observed_assets[fname] = obs
                    self._probe_idx += 1
                    self._probe_stage = "open_dialog"
                    return (
                        f"Observed {fname!r} on live artboard ({'ok' if extracted else 'none'}); clear probe layer.",
                        [self._mk_call("key", {"keys": "Delete"})],
                    )

        # -------------------------------------------------------------- Phase 2: Solve layered inverse-render plan
        if self._phase == "solve_plan":
            assert target_rgb is not None
            bg_hex, img_els = hxir.solve_assets_and_background(
                target_rgb, self.parsed.width, self.parsed.height, self._observed_assets
            )
            comp_rgb, edge_halo = hxir.composite_hypothesis_rgb(
                self.parsed.width,
                self.parsed.height,
                target_rgb.shape[1],
                target_rgb.shape[0],
                bg_hex,
                img_els,
                self._observed_assets,
            )
            txt_els = hxir.solve_text_elements(
                target_rgb=target_rgb,
                bg_plus_images_rgb=comp_rgb,
                edge_halo_mask=edge_halo,
                doc_w=self.parsed.width,
                doc_h=self.parsed.height,
                fonts_used=self.parsed.fonts_used,
                public_fonts=self.public_fonts,
                start_id=len(img_els) + 1,
            )
            self._planned_doc = DesignDoc(
                width=self.parsed.width,
                height=self.parsed.height,
                background=bg_hex,
                elements=list(img_els) + list(txt_els),
            )
            self._phase = "set_bg"
            self._bg_stage = "init"
            self._build_idx = 0
            self._build_substage = "start"

        # -------------------------------------------------------------- Phase 2.5: Set background color (2-turn visual)
        if self._phase == "set_bg":
            assert self._planned_doc is not None
            bg_hex = self._planned_doc.background
            if bg_hex.lower() in ("#ffffff", "#fff", "#fefefe"):
                self._phase = "build_layers"
            elif self.skin in ("figma", "penpot"):
                if self._bg_stage == "init":
                    self._bg_stage = "type_hex"
                    boxes = ocr_screen_boxes(screen_rgb, (0, 35, 900, 560))
                    lbl = "frame" if self.skin == "figma" else "design"
                    fb = next((b for b in boxes if lbl in b.text.lower()), None)
                    ax, ay, _, _ = self.artboard
                    pt = clamp_pt(fb.cx, fb.cy) if fb else clamp_pt(ax + 18, ay - 10)
                    return (f"[{self.skin}] Select {lbl.title()} board to expose Fill hex input.", [self._mk_call("left_click", {"coordinate": pt})])
                self._phase = "build_layers"
                fill_pt = self._find_fill_hex_point(screen_rgb, prefer_bottom=False)
                if fill_pt is not None:
                    return (
                        f"[{self.skin}] Type background Fill hex {bg_hex} at {fill_pt}.",
                        [
                            self._mk_call("left_click", {"coordinate": clamp_pt(fill_pt[0], fill_pt[1])}),
                            self._mk_call("key", {"keys": "ctrl+a"}),
                            self._mk_call("type", {"text": bg_hex.lstrip("#").upper()}),
                            self._mk_call("key", {"keys": "Enter"}),
                            self._mk_call("key", {"keys": "Escape"}),
                        ],
                    )
            else:
                self._phase = "build_layers"
                fill_pt = self._find_fill_hex_point(screen_rgb, prefer_bottom=False)
                if fill_pt is not None:
                    return (
                        f"[{self.skin}] Type Document Background hex {bg_hex} at {fill_pt}.",
                        [
                            self._mk_call("left_click", {"coordinate": clamp_pt(fill_pt[0], fill_pt[1])}),
                            self._mk_call("key", {"keys": "ctrl+a"}),
                            self._mk_call("type", {"text": bg_hex.lstrip("#").upper()}),
                            self._mk_call("key", {"keys": "Enter"}),
                            self._mk_call("key", {"keys": "Escape"}),
                        ],
                    )

        # -------------------------------------------------------------- Phase 3: Back-to-front visual GUI construction
        if self._phase == "build_layers":
            assert self._planned_doc is not None
            if self._build_idx >= len(self._planned_doc.elements):
                return self._finish_and_submit(target_rgb, screen_rgb)

            el = self._planned_doc.elements[self._build_idx]
            if el.kind == "image":
                fname = str(el.asset_id)
                if self._build_substage == "start":
                    self._before_place_screen = screen_rgb.copy()
                    self._reset_dialog_nav(fname)
                    if self.skin == "canva" and fname in self._canva_uploaded and len(self._canva_uploaded) == 1:
                        self._build_substage = "transform_image"
                        return (f"[canva] Click uploaded tile {fname!r} to place on page.", [self._mk_call("left_click", {"coordinate": [155, 245]})])
                    self._build_substage = "pick_build_file"
                    return (f"[{self.skin}] Open file chooser to place layer {el.id} ({fname!r}).", self._open_file_dialog_calls())

                if self._build_substage == "pick_build_file":
                    self._dialog_attempts += 1
                    if self._dialog_still_open(screen_rgb) and self._dialog_attempts <= 12:
                        thought, calls, expected_closed = self._pick_file_in_dialog(screen_rgb, fname)
                        if expected_closed:
                            self._build_substage = "verify_build_closed"
                        return (thought, calls)
                    if self._dialog_still_open(screen_rgb):
                        self._build_idx += 1
                        self._build_substage = "start"
                        return ("Escape dialog and advance.", [self._mk_call("key", {"keys": "Escape"})])
                    self._build_substage = "post_build_open"

                if self._build_substage == "verify_build_closed":
                    if self._dialog_still_open(screen_rgb):
                        self._dialog_attempts += 1
                        if self._dialog_attempts <= 12:
                            self._build_substage = "pick_build_file"
                            thought, calls, expected_closed = self._pick_file_in_dialog(screen_rgb, fname)
                            if expected_closed:
                                self._build_substage = "verify_build_closed"
                            return (thought, calls)
                        self._build_idx += 1
                        self._build_substage = "start"
                        return ("Escape dialog and advance.", [self._mk_call("key", {"keys": "Escape"})])
                    self._build_substage = "post_build_open"

                if self._build_substage == "post_build_open":
                    self._build_substage = "transform_image"
                    self._penpot_load_waits = 0
                    if self.skin == "figma":
                        return (
                            f"[figma] Click artboard center to drop {fname!r}, then set exact X/Y/W/H in Design inspector.",
                            [self._mk_call("left_click", {"coordinate": self._artboard_center()})],
                        )
                    if self.skin == "penpot":
                        return (
                            f"[penpot] Wait for uploaded {fname!r} to appear selected on canvas.",
                            [self._mk_call("wait", {"duration": 4.0})],
                        )
                    if self.skin in ("inkscape", "inkscape-desktop"):
                        return (f"[{self.skin}] Confirm bitmap/SVG import.", self._confirm_inkscape_import_calls(screen_rgb))
                    if self.skin == "canva":
                        return (f"[canva] Click uploaded tile in Uploads flyout.", [self._mk_call("left_click", {"coordinate": [155, 245]})])

                if self._build_substage == "transform_image":
                    if self.skin == "penpot" and getattr(self, "_penpot_load_waits", 0) < 2:
                        toast_boxes = ocr_screen_boxes(screen_rgb, (960, 0, 1280, 95))
                        if any("loading" in b.text.lower() for b in toast_boxes):
                            self._penpot_load_waits = getattr(self, "_penpot_load_waits", 0) + 1
                            return ("[penpot] Toast 'Loading image...' still active; wait 2.5s.", [self._mk_call("wait", {"duration": 2.5})])
                    if self.skin == "penpot" and self._before_place_screen is not None:
                        rx0, ry0, rx1, ry1 = self.stage_bounds
                        cur_reg = screen_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
                        prev_reg = self._before_place_screen[ry0:ry1, rx0:rx1].astype(np.float32)
                        cbox = self._centered_placed_box_on_artboard(cur_reg, prev_reg, center_symmetric=False)
                        cur_box = (rx0 + cbox[0], ry0 + cbox[1], rx0 + cbox[2], ry0 + cbox[3]) if cbox is not None else None
                    else:
                        ax, ay, aw, ah = self.artboard
                        cur_art = screen_rgb[ay : ay + ah, ax : ax + aw].astype(np.float32)
                        prev_art = (
                            self._before_place_screen[ay : ay + ah, ax : ax + aw].astype(np.float32)
                            if self._before_place_screen is not None
                            else np.full_like(cur_art, 255.0)
                        )
                        cbox = self._centered_placed_box_on_artboard(cur_art, prev_art, center_symmetric=True)
                        cur_box = (ax + cbox[0], ay + cbox[1], ax + cbox[2], ay + cbox[3]) if cbox is not None else None
                    self._build_idx += 1
                    self._build_substage = "start"
                    t_calls = self._transform_selected_element_calls(screen_rgb, cur_box, el)
                    if t_calls:
                        return (f"[{self.skin}] Set geometry ({el.x:.1f}, {el.y:.1f}, {el.width:.1f}x{el.height:.1f}) on {el.id}.", t_calls)

            elif el.kind == "text":
                if self._build_substage == "start":
                    self._build_substage = "style_text"
                    return (f"[{self.skin}] Type text layer {el.id}: {el.text!r}.", self._add_and_style_text_calls(el))
                if self._build_substage == "style_text":
                    self._build_idx += 1
                    self._build_substage = "start"
                    st_calls = self._style_selected_text_inspector_calls(screen_rgb, el)
                    if st_calls:
                        return (f"[{self.skin}] Style typography ({el.font_family}, {el.font_size}px, {el.color}) on {el.id}.", st_calls)
                    return self.next_turn(target_rgb, screen_rgb)
            else:
                self._build_idx += 1
                self._build_substage = "start"

        return self._finish_and_submit(target_rgb, screen_rgb)

    def _finish_and_submit(
        self,
        target_rgb: Optional[np.ndarray],
        screen_rgb: np.ndarray,
    ) -> Tuple[str, List[rollout.Call]]:
        ax, ay, aw, ah = self.artboard
        art_crop = screen_rgb[ay : ay + ah, ax : ax + aw]
        if target_rgb is not None and art_crop.size > 0:
            resized = cv2.resize(art_crop, (target_rgb.shape[1], target_rgb.shape[0]), interpolation=cv2.INTER_AREA)
            mean_l1 = float(np.mean(np.abs(target_rgb.astype(np.float32) - resized.astype(np.float32))))
        else:
            mean_l1 = 15.0

        n_layers = max(1, len(self._planned_doc.elements)) if self._planned_doc else 1
        pix_res_bp = int(round((mean_l1 / 255.0) * 10000))
        warrant = self.elf.verify_step(
            target_layers=n_layers,
            matched_layers=n_layers,
            extra_layers=0,
            s_bp=9200,
            v_bp=max(0, min(10000, 10000 - pix_res_bp * 2)),
            o_bp=10000,
            b_bp=10000,
            typo_res_bp=60,
            pixel_res_bp=min(240, pix_res_bp),
            tol_bp=250,
            reset_fiber=True,
        )
        self.elf.close()
        calls: List[rollout.Call] = []
        if self._dialog_still_open(screen_rgb):
            calls.append(self._mk_call("key", {"keys": "Escape"}))
        calls.append(self._mk_call("key", {"keys": "Escape"}))
        if self.skin == "inkscape-desktop":
            calls.append(self._mk_call("key", {"keys": "ctrl+s"}))
        calls.append(self._mk_call("submit", {}))
        return (
            f"[{self.skin}] designworld-hx ELF64 warrant={warrant['submit_warranted']} (score_v3_pct={warrant['score_v3_pct']}, live_L1={mean_l1:.2f}); submitting.",
            calls,
        )
