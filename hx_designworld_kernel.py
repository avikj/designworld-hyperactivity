#!/usr/bin/env python3
"""
hx_designworld_kernel.py — FFI & Font-Dictionary Glyph-Fiber Bridge to `libhx_designworld.so`

Connects DesignWorld-Bench (`html`, `tools`, and 8-app `gui`) directly to the checked `.hypercubical`
engine `experiments/designworld/designworld-engine.hypercubical` (0 postulates, emitted by
`lib/emit-c.hypercubical` `emit-c-lib` into ISO C11 `dwe_engine_emitted.c` -> `libhx_designworld.so`
with 0 `hy_bad()` call sites):

  * CMD 0 (`dwe-build-integral`) & CMD 1 (`dwe-haar-moment-scan`):
      Pure `.hypercubical` 2D Summed-Area Table + 3x3 Algebraic Jet / Haar-Wavelet Multi-Scale Scanner
      (replaces OpenCV `SIFT` keypoint heuristics).
  * CMD 2 (`dwe-maint-residual-gain`) & CMD 3 (`dwe-z-order-dominance`):
      Maintained-View Differential Residual Law (`MaintLaw` eq. 10.4 / 10.21) with closed-form
      least-squares opacity, p25 anti-contamination gate, and alpha-compositing z-order dominance.
  * CMD 4 (`dwe-glyph-fiber-decode`):
      Exact 64-bit (32-row x 2-bitplane) Font-Dictionary Elastic Glyph-Fiber Viterbi Contraction
      (`fiber` + `knowledge-after` over pre-rendered `fonts_used` ASCII glyph bitmaps — decodes
      character sequence, font family, and weight directly from pixel ink strips with ZERO `pytesseract`!).
  * CMD 5 (`dwe-hungarian-dp`):
      Exact `N x N` (`N <= 8`) bitmask-DP Hungarian bipartite layer assignment.
  * CMD 6 (`dwe-screen-diff-box`):
      Receptive Differential GUI Statebox (`knowledge-after` over `|I_{t+1} - I_t|` with `#0D99FF` Figma /
      `#31EFB8` Penpot selection-chrome stripping across `1280x800` screenshots).
  * CMD 7 (`dwe-warrant-gate`):
      Live `Warrants` & Reward-v3 structural/visual contraction gate computed directly from `view_canvas()`
      or artboard pixel buffers (zero hardcoded `s_bp` rubber-stamping).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIBHX_DESIGNWORLD_SO = os.environ.get("LIBHX_DESIGNWORLD_SO", os.path.join(HERE, "libhx_designworld.so"))

PRINTABLE_ASCII: str = "".join(chr(c) for c in range(33, 127))

UI_CHROME_LEXICON: Tuple[str, ...] = (
    "Downloads", "Desktop", "Pictures", "Documents", "Favorites", "Recent", "Recents", "Locations",
    "Cancel", "Open", "Import", "Place", "Select", "Search", "Folder", "Name", "Size", "Kind", "Type",
    "Modified", "File", "Bitmap", "DPI", "SVG", "OK", "Loading", "No", "results", "Position",
    "Dimensions", "Transform", "Typography", "Fill", "Width", "Height", "Rotate", "Frame", "Design",
    "Pages", "Drafts", "Upload", "Media", "Elements", "Keywords", "Auto-Select", "Layer", "Home",
    "Insert", "Object", "Objects",
)


@dataclass
class FontGlyphBank:
    family: str
    bold: bool
    italic: bool
    n_glyphs: int
    space_cols: int
    meta_buf: np.ndarray   # uint64 [2 * n_glyphs]
    cols_buf: np.ndarray   # uint64 [total_cols]
    xh_rows: int = 13
    asc_rows: int = 19
    desc_rows: int = 5


@dataclass
class GuiWordBox:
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


def _edit_dist_le2(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > 2:
            return 3
        prev = cur
    return prev[lb]


def _normalize_digram_confusables(txt: str) -> List[str]:
    """Generates clean typographic digram-de-split candidates (`rn->m`, `cl->d`, `I->l/i`, `0->O/C`, `$->S`)."""
    out = [txt]
    has_lower = sum(c.islower() for c in txt) >= 2
    has_upper = sum(c.isupper() for c in txt) >= 3 and sum(c.islower() for c in txt) == 0
    if has_lower:
        base = re.sub(r"(?<=[a-z])I(?=[a-z])", "l", txt).replace("cl", "d").replace("vv", "w")
        base_i = re.sub(r"(?<=[a-z])I(?=[a-z])", "i", txt).replace("cl", "d").replace("vv", "w")
        for s_cand in (base, base_i, base.replace("rn", "m"), base_i.replace("rn", "m")):
            sc = s_cand[:-1] if s_cand.endswith(".comi") else s_cand
            sc = re.sub(
                r"(?<=[A-Za-z])\.(?=[a-z])",
                lambda m: "." if sc[m.end() :].startswith(("png", "jpg", "jpeg", "svg", "gif", "webp", "com", "org", "net", "edu", "io")) else "",
                sc,
            )
            if sc not in out:
                out.append(sc)
        # Single-site `rn -> m` (e.g. `'ornarnent'` -> `'ornament'`, where first `rn` is real `r+n` and second `rn` is `m`!)
        for m_rn in re.finditer("rn", base):
            s_one = base[: m_rn.start()] + "m" + base[m_rn.end() :]
            if s_one not in out:
                out.append(s_one)
    if has_upper:
        s3 = txt.replace("I.l", "N").replace("l.l", "N").replace("$", "S")
        s3 = re.sub(r"(?<=[A-Z])0(?=[A-Z])", "O", s3)
        s3 = re.sub(r"\b0(?=[A-Z]{2})", "C", s3)
        if s3 not in out:
            out.append(s3)
        s4 = re.sub(r"\bC(?=[NL][A-Z])", "O", s3)
        if s4 not in out:
            out.append(s4)
    return out


class HXDesignWorldKernel:
    """Singleton FFI bridge to `libhx_designworld.so` emitted by `lib/emit-c.hypercubical`."""

    _instance: Optional["HXDesignWorldKernel"] = None

    def __init__(self, so_path: str = LIBHX_DESIGNWORLD_SO) -> None:
        self._lib = ctypes.CDLL(so_path)
        self._lib.hy_call_proc.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self._lib.hy_call_proc.restype = ctypes.c_uint64
        self.live_calls: int = 0
        self.fiber_state: int = 15
        self._font_bank_cache: Dict[Tuple[str, bool, bool], Optional[FontGlyphBank]] = {}
        self._gui_word_cache: Dict[bytes, str] = {}
        self._gui_roi_cache: Dict[Tuple[bytes, Tuple[int, int, int, int]], List[GuiWordBox]] = {}

    @classmethod
    def get(cls) -> "HXDesignWorldKernel":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _call_cmd(self, words: Sequence[int]) -> int:
        n = len(words)
        cmd = (ctypes.c_uint64 * n)(*words)
        ptr = ctypes.cast(cmd, ctypes.c_void_p).value
        assert ptr is not None
        arg = (ctypes.c_uint64 * 1)(ptr)
        self.live_calls += 1
        return int(self._lib.hy_call_proc(arg))

    # ------------------------------------------------------------------
    # CMD 0 & CMD 1: 2D Summed-Area Table + 3x3 Algebraic Jet / Haar Scan
    # ------------------------------------------------------------------
    def build_integral(self, plane_u8: np.ndarray) -> np.ndarray:
        c_arr = np.ascontiguousarray(plane_u8, dtype=np.uint8)
        h, w = c_arr.shape
        sat = np.zeros((h + 1, w + 1), dtype=np.uint64)
        self._call_cmd((0, c_arr.ctypes.data, sat.ctypes.data, w, h))
        return sat

    def compute_asset_jet45(self, patch_rgba: np.ndarray, edge_u8: np.ndarray) -> Optional[np.ndarray]:
        """Packs the 3x3 (9-zone) foreground RGB+Edge algebraic jet + alpha weights (45 uint64 words)."""
        ph, pw = patch_rgba.shape[:2]
        if pw < 3 or ph < 3:
            return None
        jet = np.zeros(45, dtype=np.uint64)
        alpha = patch_rgba[:, :, 3].astype(np.float32) / 255.0
        rgb = patch_rgba[:, :, :3].astype(np.float32)
        ed = edge_u8.astype(np.float32)
        tot_w = 0
        for zy in range(3):
            y0, y1 = (ph * zy) // 3, max((ph * zy) // 3 + 1, (ph * (zy + 1)) // 3)
            for zx in range(3):
                x0, x1 = (pw * zx) // 3, max((pw * zx) // 3 + 1, (pw * (zx + 1)) // 3)
                z_idx = zy * 3 + zx
                a_sub = alpha[y0:y1, x0:x1]
                a_sum = float(np.sum(a_sub))
                a_wt = int(round(1000.0 * a_sum / max(1.0, float((y1 - y0) * (x1 - x0)))))
                jet[36 + z_idx] = a_wt
                tot_w += a_wt
                if a_sum > 0.25:
                    w_norm = a_sub / a_sum
                    for c in range(3):
                        jet[z_idx * 4 + c] = int(round(float(np.sum(rgb[y0:y1, x0:x1, c] * w_norm))))
                    jet[z_idx * 4 + 3] = int(round(float(np.sum(ed[y0:y1, x0:x1] * w_norm))))
        if tot_w == 0:
            return None
        return jet

    def haar_moment_proposals(
        self,
        sat_r: np.ndarray,
        sat_g: np.ndarray,
        sat_b: np.ndarray,
        sat_e: np.ndarray,
        jet45: np.ndarray,
        w: int,
        h: int,
        pw: int,
        ph: int,
        stride: int,
    ) -> List[Tuple[int, int, int]]:
        if pw < 3 or ph < 3 or pw > w or ph > h:
            return []
        out = np.zeros(4, dtype=np.uint64)
        self._call_cmd((
            1,
            sat_r.ctypes.data,
            sat_g.ctypes.data,
            sat_b.ctypes.data,
            sat_e.ctypes.data,
            jet45.ctypes.data,
            w,
            h,
            pw,
            ph,
            max(1, stride),
            out.ctypes.data,
        ))
        peaks: List[Tuple[int, int, int]] = []
        for pk in out:
            v = int(pk)
            sc = (v >> 32) & 0xFFFFF
            if sc > 0:
                bx = (v >> 16) & 0xFFFF
                by = v & 0xFFFF
                peaks.append((sc, bx, by))
        return peaks

    # ------------------------------------------------------------------
    # CMD 2 & CMD 3: MaintLaw Differential Residual & Z-Order Dominance
    # ------------------------------------------------------------------
    def maint_residual_gain(
        self,
        target_u8: np.ndarray,
        current_u8: np.ndarray,
        patch_rgba_u8: np.ndarray,
        bx: int,
        by: int,
        total_alpha_px: int,
        occ_u8: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        th, tw = target_u8.shape[:2]
        ph, pw = patch_rgba_u8.shape[:2]
        ix0, iy0 = max(0, bx), max(0, by)
        ix1, iy1 = min(tw, bx + pw), min(th, by + ph)
        w_int, h_int = ix1 - ix0, iy1 - iy0
        if w_int < 1 or h_int < 1 or max(w_int, h_int) < 4 or total_alpha_px < 3:
            return -1e9, 1.0
        sx0, sy0 = ix0 - bx, iy0 - by
        c_tgt = np.ascontiguousarray(target_u8, dtype=np.uint8)
        c_cur = np.ascontiguousarray(current_u8, dtype=np.uint8)
        c_pat = np.ascontiguousarray(patch_rgba_u8, dtype=np.uint8)
        c_occ = np.ascontiguousarray(occ_u8, dtype=np.uint8) if occ_u8 is not None else None
        out = np.zeros(3, dtype=np.uint64)
        occ_ptr = c_occ.ctypes.data if c_occ is not None else 0
        self._call_cmd((
            2,
            c_tgt.ctypes.data,
            c_cur.ctypes.data,
            c_pat.ctypes.data,
            occ_ptr,
            tw,
            th,
            pw,
            ph,
            ix0,
            iy0,
            sx0,
            sy0,
            w_int,
            h_int,
            total_alpha_px,
            out.ctypes.data,
        ))
        if int(out[0]) == 0:
            return -1e9, float(out[2]) / 1000.0
        return float(out[1]) / 100.0, round(float(out[2]) / 1000.0, 3)

    def z_order_should_swap(
        self,
        target_u8: np.ndarray,
        p1_rgba_u8: np.ndarray,
        p2_rgba_u8: np.ndarray,
        x1_0: int,
        y1_0: int,
        x2_0: int,
        y2_0: int,
        op1: float,
        op2: float,
    ) -> bool:
        th, tw = target_u8.shape[:2]
        ox0, oy0 = max(0, x1_0, x2_0), max(0, y1_0, y2_0)
        ox1 = min(tw, x1_0 + p1_rgba_u8.shape[1], x2_0 + p2_rgba_u8.shape[1])
        oy1 = min(th, y1_0 + p1_rgba_u8.shape[0], y2_0 + p2_rgba_u8.shape[0])
        if ox1 - ox0 < 4 or oy1 - oy0 < 4:
            return False
        c_tgt = np.ascontiguousarray(target_u8, dtype=np.uint8)
        c_p1 = np.ascontiguousarray(p1_rgba_u8, dtype=np.uint8)
        c_p2 = np.ascontiguousarray(p2_rgba_u8, dtype=np.uint8)
        res = self._call_cmd((
            3,
            c_tgt.ctypes.data,
            c_p1.ctypes.data,
            c_p2.ctypes.data,
            tw,
            c_p1.shape[1],
            c_p2.shape[1],
            ox0,
            oy0,
            ox0 - x1_0,
            oy0 - y1_0,
            ox0 - x2_0,
            oy0 - y2_0,
            ox1 - ox0,
            oy1 - oy0,
            int(round(op1 * 1000.0)),
            int(round(op2 * 1000.0)),
        ))
        return res == 1

    # ------------------------------------------------------------------
    # CMD 4: Exact 64-bit (32-row) Elastic Font-Dictionary Glyph-Fiber Viterbi
    # ------------------------------------------------------------------
    @staticmethod
    def pack_ink32_columns(ink_float_32xW: np.ndarray) -> np.ndarray:
        """
        Encodes a `32 x W` float32 ink strip (`0.0 = background, 1.0 = foreground`) into `W` full 64-bit words:
          bits  0..31: core ink bitplane (`ink >= 0.46`)
          bits 32..63: soft anti-aliased edge/body bitplane (`ink >= 0.20`)
        """
        assert ink_float_32xW.shape[0] == 32
        b_lo = (ink_float_32xW >= 0.46).astype(np.uint64)
        b_hi = (ink_float_32xW >= 0.20).astype(np.uint64)
        rows = np.arange(32, dtype=np.uint64)[:, None]
        w_lo = np.bitwise_or.reduce(b_lo << rows, axis=0)
        w_hi = np.bitwise_or.reduce(b_hi << (rows + np.uint64(32)), axis=0)
        return np.ascontiguousarray(w_lo | w_hi, dtype=np.uint64)

    def get_font_glyph_bank(self, fonts, family: str, bold: bool, italic: bool) -> Optional[FontGlyphBank]:
        key = (family, bold, italic)
        if key in self._font_bank_cache:
            return self._font_bank_cache[key]
        try:
            import skia
        except Exception:
            self._font_bank_cache[key] = None
            return None

        font100 = fonts.font(family, 100.0, bold, italic)
        b_h = font100.getBounds(font100.textToGlyphs("H"))
        cap100 = float(-b_h[0].fTop) if (len(b_h) > 0 and -b_h[0].fTop > 4.0) else 70.0
        b_x = font100.getBounds(font100.textToGlyphs("x"))
        xh100 = float(-b_x[0].fTop) if (len(b_x) > 0 and -b_x[0].fTop > 4.0) else (cap100 * 0.72)
        b_asc = font100.getBounds(font100.textToGlyphs("bdfhkl()"))
        asc100 = max([cap100] + [float(-b.fTop) for b in b_asc if b.height() > 0])
        b_desc = font100.getBounds(font100.textToGlyphs("gjpqy()"))
        desc100 = max([float(b.fBottom) for b in b_desc if b.height() > 0] or [cap100 * 0.28])

        # Canonical 32-row strip with `cap_height = 18.0` anchored at `baseline = 24.0`
        canon_fs = 100.0 * (18.0 / cap100)
        font = fonts.font(family, canon_fs, bold, italic)
        sp_g = font.textToGlyphs(" ")
        sp_w = float(font.getWidths(sp_g)[0]) if len(sp_g) > 0 else (canon_fs * 0.26)
        space_cols = max(4, int(round(sp_w * 0.85)))

        meta_list: List[int] = []
        cols_chunks: List[np.ndarray] = []
        col_cursor = 0
        paint = skia.Paint(AntiAlias=True, Color=skia.ColorBLACK)

        for ch in PRINTABLE_ASCII:
            gs = font.textToGlyphs(ch)
            if len(gs) == 0 or gs[0] == 0:
                continue
            adv_f = float(font.getWidths(gs)[0])
            bds = font.getBounds(gs)[0]
            if bds.width() <= 0.5 or bds.height() <= 0.5:
                continue
            x_left = min(0.0, float(bds.fLeft)) - 1.0
            bmp_w = max(3, min(64, int(np.ceil(max(adv_f, float(bds.fRight)) - x_left)) + 2))
            surf = skia.Surface(bmp_w, 32)
            canv = surf.getCanvas()
            canv.clear(skia.ColorWHITE)
            blob = skia.TextBlob.MakeFromText(ch, font)
            if blob is None:
                continue
            canv.drawTextBlob(blob, -x_left, 24.0, paint)
            arr = surf.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
            ink = 1.0 - (arr[:, :, 0].astype(np.float32) / 255.0)
            nz_x = np.where(np.max(ink, axis=0) >= 0.18)[0]
            if len(nz_x) == 0:
                continue
            ink_crop = ink[:, int(nz_x[0]) : int(nz_x[-1]) + 1]
            bmp_cols = ink_crop.shape[1]
            packed_cols = self.pack_ink32_columns(ink_crop)

            if ch in "`'^~":
                char_pen = 52
            elif ch in ".,:;-_|!":
                char_pen = 16
            elif not ch.isalnum() and ch not in "%$&@#()/":
                char_pen = 22
            else:
                char_pen = 0

            m0 = (ord(ch) & 0xFFFF) | ((char_pen & 0xFFFF) << 16) | ((bmp_cols & 0xFFFF) << 32)
            meta_list.extend([m0, col_cursor])
            cols_chunks.append(packed_cols)
            col_cursor += bmp_cols

        if not cols_chunks:
            self._font_bank_cache[key] = None
            return None

        bank = FontGlyphBank(
            family=family,
            bold=bold,
            italic=italic,
            n_glyphs=len(cols_chunks),
            space_cols=space_cols,
            meta_buf=np.ascontiguousarray(meta_list, dtype=np.uint64),
            cols_buf=np.ascontiguousarray(np.concatenate(cols_chunks), dtype=np.uint64),
            xh_rows=max(8, min(17, int(round(18.0 * (xh100 / cap100))))),
            asc_rows=max(16, min(23, int(round(18.0 * (asc100 / cap100))))),
            desc_rows=max(3, min(8, int(round(18.0 * (desc100 / cap100))))),
        )
        self._font_bank_cache[key] = bank
        return bank

    def decode_line_glyph_fiber(
        self,
        ink_2d: np.ndarray,
        families: Sequence[str],
        fonts,
        seg_prior: int = 56,
        fast_gui_mode: bool = False,
    ) -> List[Tuple[float, str, str, bool, bool]]:
        """
        Executes `dwe-glyph-fiber-decode` (CMD 4 in `libhx_designworld.so`) across each candidate font's
        exact typographic vertical metric bands (`cap`, `ascender`, `x-height`, `descender`) with ZERO `pytesseract`.
        """
        import cv2

        ys, xs = np.where(ink_2d >= 0.18)
        if len(xs) < 2:
            return []
        y0, y1 = max(0, int(np.min(ys))), min(ink_2d.shape[0], int(np.max(ys)) + 1)
        x0, x1 = max(0, int(np.min(xs))), min(ink_2d.shape[1], int(np.max(xs)) + 1)
        tight = ink_2d[y0:y1, x0:x1]
        th, tw = tight.shape
        if th < 3 or tw < 2:
            return []

        strip_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

        def get_strip(top_row: int, target_h: int, x_pct: int = 100) -> Optional[np.ndarray]:
            if top_row < 0 or top_row + target_h > 32 or target_h < 6:
                return None
            k = (top_row, target_h, x_pct)
            hit = strip_cache.get(k)
            if hit is None:
                scale = target_h / float(th)
                nw = max(3, min(780, int(round(tw * scale * (x_pct / 100.0)))))
                interp = cv2.INTER_LINEAR if fast_gui_mode else (cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA)
                rsz = np.clip(cv2.resize(tight, (nw, target_h), interpolation=interp), 0.0, 1.0)
                if fast_gui_mode and th <= 14:
                    rsz = np.where(rsz < 0.24, 0.0, rsz)
                canvas32 = np.zeros((32, nw + 2), dtype=np.float32)
                canvas32[top_row : top_row + target_h, 1 : 1 + nw] = rsz
                hit = self.pack_ink32_columns(canvas32)
                strip_cache[k] = hit
            return hit

        def _run_mode(bank, top_r: int, th_r: int, x_pct: int, fam: str, bold: bool, italic: bool) -> float:
            line_cols = get_strip(top_r, th_r, x_pct)
            if line_cols is None:
                return 999.0
            L = int(line_cols.shape[0])
            dp_cost = np.zeros(L + 1, dtype=np.uint64)
            dp_back = np.zeros(L + 1, dtype=np.uint64)
            out_chars = np.zeros(L + 8, dtype=np.uint8)
            out_stats = np.zeros(2, dtype=np.uint64)
            cost = self._call_cmd((
                4,
                line_cols.ctypes.data,
                L,
                bank.n_glyphs,
                bank.meta_buf.ctypes.data,
                bank.cols_buf.ctypes.data,
                dp_cost.ctypes.data,
                dp_back.ctypes.data,
                seg_prior,
                bank.space_cols,
                out_chars.ctypes.data,
                out_stats.ctypes.data,
            ))
            norm_c = float(cost) / float(max(1, L))
            n_ch = int(out_stats[1])
            if n_ch > 0:
                txt = bytes(out_chars[:n_ch]).decode("ascii", errors="ignore").strip()
                if txt and any(c.isalnum() for c in txt):
                    for idx_v, v_txt in enumerate(_normalize_digram_confusables(txt)):
                        results.append((norm_c + 0.02 * idx_v, v_txt, fam, bold, italic))
            return norm_c

        results: List[Tuple[float, str, str, bool, bool]] = []
        for fam in families:
            styles = set(fonts.styles(fam)) if hasattr(fonts, "styles") else {"regular", "bold"}
            reg_bank = self.get_font_glyph_bank(fonts, fam, False, False)
            if reg_bank is None:
                continue
            asc, xh, desc = reg_bank.asc_rows, reg_bank.xh_rows, reg_bank.desc_rows
            if fast_gui_mode:
                for top_r, th_r, x_pct in ((6, 18, 100), (6, 18, 86), (6, 18 + desc, 94), (24 - xh, xh, 92)):
                    _run_mode(reg_bank, top_r, th_r, x_pct, fam, False, False)
                continue

            # Two-mode Regular sentinel (`cap` + `x-height`): skips photo-texture false blobs in 2 calls instead of 15!
            c_cap = _run_mode(reg_bank, 6, 18, 100, fam, False, False)
            c_xh = _run_mode(reg_bank, 24 - xh, xh, 100, fam, False, False) if (24 - xh, xh) != (6, 18) else c_cap
            best_sentinel = min(c_cap, c_xh)
            if th <= 9 and tw >= 80:
                if best_sentinel <= 38.0 and desc > 0:
                    _run_mode(reg_bank, 6, 18 + desc, 100, fam, False, False)
                continue
            if best_sentinel > 47.0:
                continue

            extra_reg_modes = [(6, 18 + desc, 100), (24 - xh, xh + desc, 100)]
            if abs(asc - 18) >= 2:
                extra_reg_modes.append((24 - asc, asc, 100))
            seen_reg = {(6, 18, 100), (24 - xh, xh, 100)}
            for top_r, th_r, x_pct in extra_reg_modes:
                if (top_r, th_r, x_pct) not in seen_reg:
                    seen_reg.add((top_r, th_r, x_pct))
                    best_sentinel = min(best_sentinel, _run_mode(reg_bank, top_r, th_r, x_pct, fam, False, False))

            if best_sentinel > 43.0 or best_sentinel <= 18.5:
                continue

            extra_combos = []
            if "bold" in styles or "bolditalic" in styles:
                extra_combos.append((True, False))
            if "italic" in styles and best_sentinel <= 37.0:
                extra_combos.append((False, True))
            for bold, italic in extra_combos:
                bank = self.get_font_glyph_bank(fonts, fam, bold, italic)
                if bank is None:
                    continue
                b_xh, b_desc = bank.xh_rows, bank.desc_rows
                seen_m = set()
                for top_r, th_r, x_pct in (
                    (6, 18, 100),
                    (6, 18 + b_desc, 100),
                    (24 - b_xh, b_xh, 100),
                ):
                    if (top_r, th_r, x_pct) not in seen_m:
                        seen_m.add((top_r, th_r, x_pct))
                        _run_mode(bank, top_r, th_r, x_pct, fam, bold, italic)

        results.sort(key=lambda r: r[0])
        dedup: List[Tuple[float, str, str, bool, bool]] = []
        seen_txt = set()
        for item in results:
            if item[1] not in seen_txt:
                seen_txt.add(item[1])
                dedup.append(item)
            if len(dedup) >= 6:
                break
        return dedup

    def decode_gui_screen_boxes(
        self,
        rgb: np.ndarray,
        fonts,
        roi: Optional[Tuple[int, int, int, int]] = None,
        extra_lexicon: Sequence[str] = (),
        ui_families: Sequence[str] = ("Roboto",),
    ) -> List[GuiWordBox]:
        """
        Pure `.hypercubical` CMD 4 GUI screenshot text-box detector & decoder (ZERO `pytesseract`!).
        Detects candidate word bounding boxes across both light and dark UI panels (including 11px muted
        Chromium/GTK3 chrome), splits adjacent icons from text tokens at vertical blank-column valleys so
        every word scales by its own true typographic height, and decodes via `dwe-glyph-fiber-decode`.
        """
        import cv2

        x0, y0, x1, y1 = roi if roi is not None else (0, 0, rgb.shape[1], rgb.shape[0])
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(rgb.shape[1], x1), min(rgb.shape[0], y1)
        if x1 - x0 < 12 or y1 - y0 < 10:
            return []

        sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        roi_hash = (hashlib.blake2b(sub.data, digest_size=12).digest(), (x0, y0, x1, y1))
        cached_roi = self._gui_roi_cache.get(roi_hash)
        if cached_roi is not None:
            return cached_roi

        gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
        k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        det_u8 = np.maximum(
            cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k7),
            cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k7),
        )

        bin_mask = (det_u8 >= 18).astype(np.uint8)
        h_rules = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, np.ones((1, 200), dtype=np.uint8))
        v_rules = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, np.ones((120, 1), dtype=np.uint8))
        bin_mask = bin_mask & (~h_rules) & (~v_rules)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

        glyphs: List[Tuple[int, int, int, int]] = []
        sh, sw = gray.shape
        for i in range(1, n_lbl):
            gx, gy, gw, gh, area = (int(stats[i, k]) for k in range(5))
            if area < 2 or gh < 3 or gh > 28 or gw < 1 or gw > 520:
                continue
            if (gw >= 4 * gh and gh <= 3) or (gh > 8 * gw and gw <= 2 and gh >= 18):
                continue
            if area > 0.78 * (gw * gh) and gw >= 10 and gh >= 10:
                continue
            glyphs.append((gx, gy, gw, gh))

        glyphs.sort(key=lambda g: (g[0], g[1]))
        words: List[List[int]] = []
        for gx, gy, gw, gh in glyphs:
            gcy = gy + gh * 0.5
            best_w = None
            best_gap = 9999
            for wbox in words:
                wh = wbox[3] - wbox[1]
                wcy = (wbox[1] + wbox[3]) * 0.5
                v_ov = min(gy + gh, wbox[3]) - max(gy, wbox[1])
                h_gap = max(0, gx - wbox[2], wbox[0] - (gx + gw))
                is_dot = min(gh, wh) <= 3 and h_gap <= 1 and abs(gy + gh - wbox[1]) <= 3
                if not is_dot:
                    if v_ov < max(1, int(0.28 * min(gh, wh))) and abs(gcy - wcy) > 0.34 * max(gh, wh):
                        continue
                    if max(gh, wh) > 2.2 * max(4, min(gh, wh)):
                        continue
                max_intra = 3 if max(gh, wh) <= 16 else 4
                if h_gap <= max_intra and h_gap < best_gap:
                    best_gap = h_gap
                    best_w = wbox
            if best_w is not None:
                best_w[0] = min(best_w[0], gx)
                best_w[1] = min(best_w[1], gy)
                best_w[2] = max(best_w[2], gx + gw)
                best_w[3] = max(best_w[3], gy + gh)
            else:
                words.append([gx, gy, gx + gw, gy + gh])

        merged = True
        while merged:
            merged = False
            words.sort(key=lambda w: w[0])
            idx_a = 0
            while idx_a < len(words):
                wa = words[idx_a]
                ha = wa[3] - wa[1]
                idx_b = idx_a + 1
                while idx_b < len(words):
                    wb = words[idx_b]
                    hb = wb[3] - wb[1]
                    v_ov = min(wa[3], wb[3]) - max(wa[1], wb[1])
                    h_gap = max(0, wb[0] - wa[2], wa[0] - wb[2])
                    is_dot_m = min(ha, hb) <= 3 and h_gap <= 1 and abs(wa[1] - wb[3]) <= 3
                    max_m_gap = 3 if max(ha, hb) <= 16 else 4
                    if (
                        (v_ov >= 0.30 * min(ha, hb) or is_dot_m)
                        and max(ha, hb) <= 2.2 * max(4, min(ha, hb))
                        and h_gap <= max_m_gap
                    ):
                        wa[0] = min(wa[0], wb[0])
                        wa[1] = min(wa[1], wb[1])
                        wa[2] = max(wa[2], wb[2])
                        wa[3] = max(wa[3], wb[3])
                        ha = wa[3] - wa[1]
                        words.pop(idx_b)
                        merged = True
                    else:
                        idx_b += 1
                idx_a += 1

        lex_tokens: List[str] = list(UI_CHROME_LEXICON)
        for ex in extra_lexicon:
            if ex and ex not in lex_tokens:
                lex_tokens.append(ex)
                stem = ex.rsplit(".", 1)[0]
                if stem and stem not in lex_tokens:
                    lex_tokens.append(stem)
                for part in ex.split():
                    if len(part) >= 2 and part not in lex_tokens:
                        lex_tokens.append(part)

        fams_to_use = [f for f in ui_families if f][:1] or ["Roboto"]
        out_boxes: List[GuiWordBox] = []
        words.sort(key=lambda w: (w[1] // 8, w[0]))
        for wx0, wy0, wx1, wy1 in words[:180]:
            ww, wh = wx1 - wx0, wy1 - wy0
            ax_x, ay_y = x0 + wx0, y0 + wy0
            is_single_label_zone = (ax_x >= 950 or ay_y <= 110) and 4 <= ww <= 14 and 6 <= wh <= 14
            if ww < 3 or wh < 4 or (not is_single_label_zone and ww < 8 and wh < 8) or (ww > 22 * wh):
                continue
            px0, py0 = max(0, wx0 - 2), max(0, wy0 - 2)
            px1, py1 = min(sw, wx1 + 2), min(sh, wy1 + 2)
            g_crop = np.ascontiguousarray(gray[py0:py1, px0:px1])
            border = np.concatenate([g_crop[0, :], g_crop[-1, :], g_crop[:, 0], g_crop[:, -1]]).astype(np.float32)
            bg_val = float(np.median(border))
            g_f = g_crop.astype(np.float32)
            dark_exc = bg_val - float(np.min(g_f))
            light_exc = float(np.max(g_f)) - bg_val
            if max(dark_exc, light_exc) < 22.0:
                continue
            if dark_exc >= light_exc:
                full_ink = np.clip((bg_val - g_f) / max(28.0, dark_exc), 0.0, 1.0)
            else:
                full_ink = np.power(np.clip((g_f - bg_val) / max(28.0, light_exc), 0.0, 1.0), 1.45)

            # Split horizontal `[16x16 icon]   [9px label]` or multi-word runs at >= 3 blank columns (`col_max < 0.22`)
            # so every word token is vertically scaled by its OWN tight ink height `th` instead of an adjacent icon's height!
            col_active = np.max(full_ink, axis=0) >= 0.22
            spans: List[Tuple[int, int]] = []
            c_idx = 0
            n_cols = int(full_ink.shape[1])
            while c_idx < n_cols:
                if not col_active[c_idx]:
                    c_idx += 1
                    continue
                s_start = c_idx
                while c_idx < n_cols:
                    if col_active[c_idx]:
                        c_idx += 1
                    else:
                        g_end = c_idx
                        while g_end < n_cols and not col_active[g_end]:
                            g_end += 1
                        if (g_end - c_idx) < 3 and g_end < n_cols:
                            c_idx = g_end
                        else:
                            break
                spans.append((s_start, c_idx))

            for sc0, sc1 in spans:
                sub_slice = full_ink[:, sc0:sc1]
                ys_s, _ = np.where(sub_slice >= 0.20)
                if len(ys_s) < 2:
                    continue
                ry0, ry1 = int(np.min(ys_s)), int(np.max(ys_s)) + 1
                tw_s, th_s = sc1 - sc0, ry1 - ry0
                tok_ax = x0 + px0 + sc0
                tok_ay = y0 + py0 + ry0
                tok_single_ok = (tok_ax >= 950 or tok_ay <= 110) and 4 <= tw_s <= 14 and 6 <= th_s <= 14
                if tw_s < 3 or th_s < 4 or (not tok_single_ok and tw_s < 10 and th_s < 8):
                    continue
                # Skip square wireframe UI icons (`11..18px` square before/beside sidebar labels)
                if 11 <= th_s <= 19 and 0.72 * th_s <= tw_s <= 1.38 * th_s and not tok_single_ok:
                    continue

                raw_ink = np.ascontiguousarray(full_ink[ max(0, ry0 - 1) : min(full_ink.shape[0], ry1 + 1), max(0, sc0 - 1) : min(n_cols, sc1 + 1) ])
                quant_u8 = np.round(raw_ink * 255.0).astype(np.uint8)
                w_hash = hashlib.blake2b(quant_u8.tobytes() + bytes((quant_u8.shape[0], quant_u8.shape[1] & 0xFF)), digest_size=10).digest()
                decoded_txt = self._gui_word_cache.get(w_hash)
                if decoded_txt is None:
                    cands = self.decode_line_glyph_fiber(raw_ink, fams_to_use, fonts, seg_prior=94, fast_gui_mode=True)
                    if not cands:
                        self._gui_word_cache[w_hash] = ""
                        continue
                    best_cost, raw_txt, _, _, _ = cands[0]
                    if best_cost > 52.0:
                        self._gui_word_cache[w_hash] = ""
                        continue
                    snapped = raw_txt
                    raw_clean = raw_txt.strip(":.,- ")
                    if len(raw_clean) >= 4:
                        best_lex_d = 3
                        for _, cand_s, _, _, _ in cands[:5]:
                            cc_raw = cand_s.strip(":.,- ")
                            variants = [cc_raw]
                            de_dot = cc_raw.replace(".", "")
                            if de_dot != cc_raw and len(de_dot) >= 4:
                                variants.append(de_dot)
                            hom = (
                                de_dot.lower()
                                .replace("1", "l")
                                .replace("0", "o")
                                .replace("id:", "kt")
                                .replace("li", "d")
                                .replace("lu", "d")
                                .replace("ci", "o")
                                .replace("hi", "fi")
                                .replace("<", "s")
                            )
                            if hom not in variants and len(hom) >= 4:
                                variants.append(hom)
                            for cc in variants:
                                for lt in lex_tokens:
                                    max_d = 2 if len(lt) >= 6 else (1 if len(lt) >= 4 else 0)
                                    if max_d == 0 or abs(len(cc) - len(lt)) > max_d:
                                        continue
                                    d = _edit_dist_le2(cc.lower(), lt.lower())
                                    if d <= max_d and d < best_lex_d:
                                        best_lex_d = d
                                        snapped = lt
                                if best_lex_d == 0:
                                    break
                            if best_lex_d == 0:
                                break
                    if len(self._gui_word_cache) > 8192:
                        self._gui_word_cache.clear()
                    self._gui_word_cache[w_hash] = snapped
                    decoded_txt = snapped

                if decoded_txt:
                    out_boxes.append(
                        GuiWordBox(
                            text=decoded_txt,
                            x=tok_ax,
                            y=tok_ay,
                            w=tw_s,
                            h=th_s,
                            conf=85.0,
                        )
                    )

        if len(self._gui_roi_cache) > 64:
            self._gui_roi_cache.clear()
        self._gui_roi_cache[roi_hash] = out_boxes
        return out_boxes

    # ------------------------------------------------------------------
    # CMD 5: Exact N x N Bitmask-DP Hungarian Layer Assignment
    # ------------------------------------------------------------------
    def hungarian_assign(self, sim_matrix: np.ndarray) -> Tuple[int, List[int]]:
        n = int(sim_matrix.shape[0])
        assert 1 <= n <= 8 and sim_matrix.shape == (n, n)
        mat_u64 = np.ascontiguousarray(np.maximum(0, np.round(sim_matrix)).astype(np.uint64))
        dp_val = np.zeros(1 << n, dtype=np.uint64)
        dp_ch = np.zeros(1 << n, dtype=np.uint64)
        out_perm = np.zeros(n, dtype=np.uint64)
        best = self._call_cmd((
            5,
            n,
            mat_u64.ctypes.data,
            dp_val.ctypes.data,
            dp_ch.ctypes.data,
            out_perm.ctypes.data,
        ))
        return best, [int(x) for x in out_perm]

    # ------------------------------------------------------------------
    # CMD 6: Receptive Differential GUI Statebox (`|I_{t+1} - I_t|`)
    # ------------------------------------------------------------------
    def screen_diff_box(
        self,
        cur_rgb: np.ndarray,
        prev_rgb: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        thr: int = 10,
        filter_chrome: bool = True,
    ) -> Optional[Tuple[int, int, int, int, int, float]]:
        c_cur = np.ascontiguousarray(cur_rgb, dtype=np.uint8)
        c_prv = np.ascontiguousarray(prev_rgb, dtype=np.uint8)
        sh, sw = c_cur.shape[:2]
        x0, y0, x1, y1 = roi if roi is not None else (0, 0, sw, sh)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(sw, x1), min(sh, y1)
        if x1 <= x0 or y1 <= y0:
            return None
        out = np.zeros(6, dtype=np.uint64)
        cnt = self._call_cmd((
            6,
            c_cur.ctypes.data,
            c_prv.ctypes.data,
            sw,
            x0,
            y0,
            x1,
            y1,
            thr,
            1 if filter_chrome else 0,
            out.ctypes.data,
        ))
        if cnt == 0:
            return None
        mean_l1 = float(out[5]) / float(3 * cnt)
        return int(out[0]), int(out[1]), int(out[2]), int(out[3]), int(cnt), mean_l1

    # ------------------------------------------------------------------
    # CMD 7: Live `Warrants` & Reward-v3 Gate over `view_canvas()` Pixels
    # ------------------------------------------------------------------
    def certify_canvas_warrant(
        self,
        target_rgb: np.ndarray,
        render_rgb: np.ndarray,
        declared_layers: int,
        placed_layers: int,
        extra_layers: int = 0,
        typo_res_bp: int = 0,
        tol_bp: int = 350,
        reset_fiber: bool = False,
    ) -> Dict[str, object]:
        import cv2

        c_tgt = np.ascontiguousarray(target_rgb, dtype=np.uint8)
        if render_rgb.shape[:2] != c_tgt.shape[:2]:
            render_rgb = cv2.resize(render_rgb, (c_tgt.shape[1], c_tgt.shape[0]), interpolation=cv2.INTER_AREA)
        c_rnd = np.ascontiguousarray(render_rgb, dtype=np.uint8)
        n_pix = int(c_tgt.shape[0] * c_tgt.shape[1])
        if reset_fiber:
            self.fiber_state = 15
        out = np.zeros(5, dtype=np.uint64)
        self._call_cmd((
            7,
            c_tgt.ctypes.data,
            c_rnd.ctypes.data,
            n_pix,
            self.fiber_state,
            max(1, declared_layers),
            max(0, placed_layers),
            max(0, extra_layers),
            max(0, typo_res_bp),
            max(1, tol_bp),
            out.ctypes.data,
        ))
        self.fiber_state = int(out[1])
        score_bp = int(out[2])
        return {
            "submit_warranted": bool(out[0] == 1),
            "fiber": int(out[1]),
            "score_v3_bp": score_bp,
            "score_v3_pct": round(score_bp / 100.0, 2),
            "pixel_res_bp": int(out[3]),
            "unexp_area_bp": int(out[4]),
            "live_kernel_calls": self.live_calls,
        }
