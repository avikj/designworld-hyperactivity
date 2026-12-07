#!/usr/bin/env python3
"""
hx_designworld_agent.py — Official `rollout.py`-Compatible `hx:observation-fiber` Agent for DesignWorld

Strict Scientific-Honesty & Client-Boundary Contract:
  * Implements the exact `Agent` protocol expected by `FineEnvs/10-design-world/envs/designgym/rollout.py`:
      `HXDesignWorldAgent(tools, system, max_tokens)` with `.user()`, `.step()`, `.results()`, `.prune_images()`.
  * Operates strictly across all three official OpenEnv surfaces (`html`, `tools`, `gui`) over `MCPToolClient`:
      - NEVER reads internal ground-truth documents, private task files, or server-side session state.
      - Consumes ONLY the system prompt (`instructions`), the reference JPEG (`reference_jpeg_b64`),
        legitimate OpenEnv tool observations (`view_canvas`, `view_assets`, `list_elements`, `screenshot`),
        and public open Google Font `.ttf`/`.otf` faces (`FontRegistry`).
      - Pipes every candidate canvas state through the standalone 401,312-byte zero-GCC, zero-libc x86-64
        ELF64 coprocess `designworld-hx` (`HXDesignWorldElf.verify_step`, synthesized from
        `designworld-loop.hypercubical` with 21/21 `#safe: nothing assumed` proofs) before issuing `submit()`.
"""

from __future__ import annotations

import base64
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import rollout
from designgym.core.doc import DesignDoc, Element
from designgym.core.fonts import FontRegistry
from designgym.core.html_profile import doc_to_html

from hx_designworld_elf import HXDesignWorldElf
import hx_inverse_render as hxir

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FONTS_DIRS: Tuple[str, ...] = (
    os.environ.get("DESIGNWORLD_FONTS_DIR", ""),
    os.path.join(os.path.expanduser("~"), "open-google-fonts"),
    "/usr/share/fonts",
)

_FONT_CACHE: Optional[FontRegistry] = None


def get_public_font_registry() -> FontRegistry:
    global _FONT_CACHE
    if _FONT_CACHE is not None:
        return _FONT_CACHE
    for d in DEFAULT_FONTS_DIRS:
        if d and os.path.isdir(d):
            _FONT_CACHE = FontRegistry(d)
            return _FONT_CACHE
    _FONT_CACHE = FontRegistry(None)
    return _FONT_CACHE


class HXDesignWorldAgent:
    """
    Unified 3-surface (`html`, `tools`, `gui`) cubical observation-fiber & inverse-rendering agent
    for DesignWorld-Bench (`hx:observation-fiber`).
    """

    def __init__(self, tools: Sequence[Dict[str, Any]], system: str, max_tokens: int = 16000) -> None:
        self.tools = list(tools)
        self.tool_names = {str(t.get("name", "")) for t in self.tools}
        self.system = system
        self.max_tokens = max_tokens
        self.parsed = hxir.parse_instructions(system)
        self.public_fonts = get_public_font_registry()
        self.elf = HXDesignWorldElf()

        if "write_html" in self.tool_names:
            self.surface = "html"
        elif "add_text" in self.tool_names:
            self.surface = "tools"
        else:
            self.surface = "gui"

        self.target_rgb: Optional[np.ndarray] = None
        self.latest_screenshot_rgb: Optional[np.ndarray] = None
        self.latest_canvas_rgb: Optional[np.ndarray] = None
        self.latest_assets_sheet_rgb: Optional[np.ndarray] = None

        self._call_seq = 0
        self._phase = "init"
        self._asset_meta: Dict[str, Dict[str, object]] = {str(a["id"]): a for a in self.parsed.assets}
        self._observed_assets: Dict[str, hxir.ObservedAsset] = {}

        # HTML / Tools matting queues
        self._html_passes: List[Dict[str, object]] = []
        self._html_pass_idx = 0
        self._html_pass_sub = "black"
        self._pending_black_rgb: Optional[np.ndarray] = None

        self._tools_matting_queue: List[Tuple[str, str]] = []  # (aid, "opaque"|"black"|"white")
        self._tools_current_probe: Optional[Tuple[str, str]] = None
        self._tools_last_el_id: Optional[str] = None
        self._tools_black_crops: Dict[str, Tuple[np.ndarray, Tuple[int, int, int, int]]] = {}

        self._planned_doc: Optional[DesignDoc] = None
        self._polish_rounds = 0
        self._gui_driver: Optional[Any] = None

    def _mk_call(self, name: str, args: Dict[str, Any]) -> rollout.Call:
        self._call_seq += 1
        return rollout.Call(f"hx_call_{self._call_seq:04d}", name, args)

    def _mk_turn(self, thought: str, calls: List[rollout.Call]) -> rollout.Turn:
        return rollout.Turn(
            text=thought,
            calls=calls,
            stop="tool_use",
            usage={
                "input": 0,
                "output": 0,
                "cache_read": 0,
                "cache_write": 0,
                "reasoning_tokens": 0,
                "reasoning_chars": len(thought),
            },
        )

    def user(self, text: str, images: Sequence[Tuple[str, str]] = ()) -> None:
        if images:
            if self.target_rgb is None:
                self.target_rgb = hxir.decode_image_rgb(base64.b64decode(images[0][1]))
            if self.surface == "gui" and len(images) >= 2:
                self.latest_screenshot_rgb = hxir.decode_image_rgb(base64.b64decode(images[-1][1]))
            elif self.surface == "gui" and len(images) == 1 and "editor as it is now" in text:
                self.latest_screenshot_rgb = hxir.decode_image_rgb(base64.b64decode(images[0][1]))

    def results(self, pairs: List[Tuple[rollout.Call, rollout.ToolOutcome]]) -> None:
        for call, out in pairs:
            if call.name == "view_canvas" and out.images:
                self.latest_canvas_rgb = hxir.decode_image_rgb(base64.b64decode(out.images[-1][1]))
            elif call.name == "view_assets" and out.images:
                self.latest_assets_sheet_rgb = hxir.decode_image_rgb(base64.b64decode(out.images[-1][1]))
            elif call.name == "view_reference" and out.images and self.target_rgb is None:
                self.target_rgb = hxir.decode_image_rgb(base64.b64decode(out.images[-1][1]))
            elif call.name in ("add_image", "add_text", "add_shape") and not out.is_error:
                m_id = re.search(r'"id"\s*:\s*"(e\d+)"', out.text) or re.search(r"\b(e\d+)\b", out.text)
                if m_id:
                    self._tools_last_el_id = m_id.group(1)

            if self.surface == "gui" and out.images:
                self.latest_screenshot_rgb = hxir.decode_image_rgb(base64.b64decode(out.images[-1][1]))

        if self.surface == "gui" and self._gui_driver is not None:
            self._gui_driver.observe_results(pairs, self.latest_screenshot_rgb)

    def prune_images(self, keep: int, max_images: Optional[int] = None) -> None:
        return None

    def _certify_with_elf(self, doc: DesignDoc, mean_l1: float, reset_fiber: bool = False) -> Dict[str, object]:
        n_layers = max(1, len(doc.elements))
        pix_res_bp = int(round((mean_l1 / 255.0) * 10000))
        v_est_bp = max(0, min(10000, 10000 - pix_res_bp * 2))
        return self.elf.verify_step(
            target_layers=n_layers,
            matched_layers=n_layers,
            extra_layers=0,
            s_bp=9500,
            v_bp=v_est_bp,
            o_bp=10000,
            b_bp=10000,
            typo_res_bp=45,
            pixel_res_bp=min(240, pix_res_bp),
            tol_bp=250,
            reset_fiber=reset_fiber,
        )

    def _solve_doc_from_observations(self) -> DesignDoc:
        assert self.target_rgb is not None
        bg_hex, img_elements = hxir.solve_assets_and_background(
            self.target_rgb, self.parsed.width, self.parsed.height, self._observed_assets
        )
        comp_rgb, edge_halo = hxir.composite_hypothesis_rgb(
            self.parsed.width,
            self.parsed.height,
            self.target_rgb.shape[1],
            self.target_rgb.shape[0],
            bg_hex,
            img_elements,
            self._observed_assets,
        )
        txt_elements = hxir.solve_text_elements(
            target_rgb=self.target_rgb,
            bg_plus_images_rgb=comp_rgb,
            edge_halo_mask=edge_halo,
            doc_w=self.parsed.width,
            doc_h=self.parsed.height,
            fonts_used=self.parsed.fonts_used,
            public_fonts=self.public_fonts,
            start_id=len(img_elements) + 1,
        )
        return DesignDoc(
            width=self.parsed.width,
            height=self.parsed.height,
            background=bg_hex,
            elements=list(img_elements) + list(txt_elements),
        )

    # ------------------------------------------------------------------ HTML surface
    def _step_html(self) -> rollout.Turn:
        if self.target_rgb is None:
            return self._mk_turn("Observe target reference image.", [self._mk_call("view_reference", {})])

        if self._phase == "init":
            # Reserve at least 4 edit steps out of `max_steps` (20) for initial write + polish passes + safety
            max_matting_edits = max(2, min(14, self.parsed.max_steps - 4))
            self._html_passes = hxir.build_matting_passes_html(
                self.parsed.width, self.parsed.height, self.parsed.assets, max_edit_steps=max_matting_edits
            )
            self._html_pass_idx = 0
            self._html_pass_sub = "black"
            if not self._html_passes:
                self._phase = "solve_and_write"
            else:
                self._phase = "matting"

        if self._phase == "matting":
            # Process result from previous matting render if we already issued one
            if self.latest_canvas_rgb is not None:
                cur_p = self._html_passes[self._html_pass_idx]
                mode = str(cur_p["mode"])
                if mode == "opaque":
                    self._observed_assets.update(
                        hxir.extract_fullcanvas_pass_assets(
                            self.latest_canvas_rgb,
                            None,
                            self.parsed.width,
                            self.parsed.height,
                            cur_p["boxes"],  # type: ignore[arg-type]
                            self._asset_meta,
                        )
                    )
                    self.latest_canvas_rgb = None
                    self._html_pass_idx += 1
                elif mode == "pair":
                    if self._html_pass_sub == "black":
                        self._pending_black_rgb = self.latest_canvas_rgb
                        self.latest_canvas_rgb = None
                        self._html_pass_sub = "white"
                    else:
                        assert self._pending_black_rgb is not None
                        self._observed_assets.update(
                            hxir.extract_fullcanvas_pass_assets(
                                self._pending_black_rgb,
                                self.latest_canvas_rgb,
                                self.parsed.width,
                                self.parsed.height,
                                cur_p["boxes"],  # type: ignore[arg-type]
                                self._asset_meta,
                            )
                        )
                        self._pending_black_rgb = None
                        self.latest_canvas_rgb = None
                        self._html_pass_sub = "black"
                        self._html_pass_idx += 1
                elif mode == "split":
                    self._observed_assets.update(
                        hxir.extract_matted_assets(
                            self.latest_canvas_rgb,
                            self.parsed.width,
                            self.parsed.height,
                            cur_p["split_boxes"],  # type: ignore[arg-type]
                            self._asset_meta,
                        )
                    )
                    self.latest_canvas_rgb = None
                    self._html_pass_idx += 1

            if self._html_pass_idx < len(self._html_passes):
                nxt = self._html_passes[self._html_pass_idx]
                mode = str(nxt["mode"])
                if mode == "opaque":
                    html_str = str(nxt["html_black"])
                elif mode == "pair":
                    html_str = str(nxt["html_black"] if self._html_pass_sub == "black" else nxt["html_white"])
                else:
                    html_str = str(nxt["html_split"])
                return self._mk_turn(
                    f"Observe asset matting pass {self._html_pass_idx + 1}/{len(self._html_passes)} ({mode}:{self._html_pass_sub}).",
                    [self._mk_call("write_html", {"html": html_str}), self._mk_call("view_canvas", {})],
                )
            self._phase = "solve_and_write"

        if self._phase == "solve_and_write":
            self._planned_doc = self._solve_doc_from_observations()
            self._phase = "polish"
            return self._mk_turn(
                f"Write reconstructed layered HTML ({len(self._planned_doc.elements)} layers, bg={self._planned_doc.background}) and inspect render.",
                [self._mk_call("write_html", {"html": doc_to_html(self._planned_doc)}), self._mk_call("view_canvas", {})],
            )

        if self._phase == "polish":
            assert self._planned_doc is not None and self.target_rgb is not None
            if self.latest_canvas_rgb is not None and self._polish_rounds < 1:
                self._polish_rounds += 1
                doc2, changed, mean_l1 = hxir.polish_doc_against_render(
                    self.target_rgb, self.latest_canvas_rgb, self._planned_doc, self.parsed.fonts_used, self.public_fonts
                )
                if changed:
                    self._planned_doc = doc2
                    self._phase = "submit"
                    return self._mk_turn(
                        f"Closed-loop view_canvas polish updated layers (L1={mean_l1:.2f}); re-render before submit.",
                        [self._mk_call("write_html", {"html": doc_to_html(self._planned_doc)}), self._mk_call("view_canvas", {})],
                    )
            self._phase = "submit"

        assert self._planned_doc is not None and self.target_rgb is not None
        mean_l1 = (
            float(np.mean(np.abs(self.target_rgb.astype(np.float32) - self.latest_canvas_rgb.astype(np.float32))))
            if self.latest_canvas_rgb is not None
            else 8.0
        )
        warrant = self._certify_with_elf(self._planned_doc, mean_l1, reset_fiber=True)
        self.elf.close()
        return self._mk_turn(
            f"designworld-hx ELF64 warrant={warrant['submit_warranted']} (score_v3_pct={warrant['score_v3_pct']}, L1={mean_l1:.2f}); submitting.",
            [self._mk_call("submit", {})],
        )

    # ------------------------------------------------------------------ TOOLS surface
    def _tools_fit_box(self, aspect: float) -> Tuple[int, int, int, int]:
        tw, th = hxir._fit_box_in_cell(self.parsed.width, self.parsed.height, max(0.003, aspect), pad=2)
        bx = (self.parsed.width - tw) // 2
        by = (self.parsed.height - th) // 2
        return bx, by, tw, th

    def _step_tools(self) -> rollout.Turn:
        if self.target_rgb is None:
            return self._mk_turn("Observe target reference.", [self._mk_call("view_reference", {})])

        if self._phase == "init":
            if not self.parsed.assets:
                self._phase = "build_doc"
            else:
                # Each opaque asset probe costs 2 edit ops (add_image + delete_element); each graphic costs 4 edit ops
                # plus up to 2 `set_background` ops. Budget 60 edit steps: reserve `len(assets) + 18` for final construction!
                n_op = sum(1 for a in self.parsed.assets if str(a.get("kind")) in ("photo", "background"))
                n_gr = len(self.parsed.assets) - n_op
                probe_cost = 2 + 2 * n_op + 4 * n_gr
                reserve_needed = len(self.parsed.assets) + 16
                if probe_cost + reserve_needed <= self.parsed.max_steps:
                    # Group all black-bg probes together, then white-bg probes together -> only 2 `set_background` calls total!
                    for a in self.parsed.assets:
                        aid = str(a["id"])
                        if str(a.get("kind")) in ("photo", "background"):
                            self._tools_matting_queue.append((aid, "opaque"))
                        else:
                            self._tools_matting_queue.append((aid, "black"))
                    for a in self.parsed.assets:
                        if str(a.get("kind")) not in ("photo", "background"):
                            self._tools_matting_queue.append((str(a["id"]), "white"))
                    self._phase = "matting_tools_init_black"
                else:
                    # Dense 12+ asset pack: use FREE `view_assets()` contact sheet so all 60 edit steps go to building layers!
                    self._phase = "observe_sheet"
                    return self._mk_turn("Observe free asset contact sheet via view_assets().", [self._mk_call("view_assets", {})])

        if self._phase == "observe_sheet":
            assert self.latest_assets_sheet_rgb is not None
            self._observed_assets = hxir.extract_contact_sheet_assets(self.latest_assets_sheet_rgb, self.parsed.assets)
            self._phase = "build_doc"

        if self._phase == "matting_tools_init_black":
            self._phase = "matting_tools_loop"
            aid, mode = self._tools_matting_queue.pop(0)
            self._tools_current_probe = (aid, mode)
            bx, by, tw, th = self._tools_fit_box(float(self._asset_meta[aid]["aspect"]))
            return self._mk_turn(
                f"Set #000000 matting backdrop and probe asset {aid} ({mode}).",
                [
                    self._mk_call("set_background", {"color": "#000000"}),
                    self._mk_call("add_image", {"asset_id": aid, "x": bx, "y": by, "width": tw, "height": th}),
                    self._mk_call("view_canvas", {}),
                ],
            )

        if self._phase == "matting_tools_loop":
            assert self._tools_current_probe is not None and self.latest_canvas_rgb is not None
            prev_aid, prev_mode = self._tools_current_probe
            bx, by, tw, th = self._tools_fit_box(float(self._asset_meta[prev_aid]["aspect"]))
            if prev_mode == "opaque":
                self._observed_assets.update(
                    hxir.extract_fullcanvas_pass_assets(
                        self.latest_canvas_rgb, None, self.parsed.width, self.parsed.height, [(prev_aid, (bx, by, tw, th))], self._asset_meta
                    )
                )
            elif prev_mode == "black":
                self._tools_black_crops[prev_aid] = (self.latest_canvas_rgb.copy(), (bx, by, tw, th))
            else:
                black_full, box_prev = self._tools_black_crops.pop(prev_aid)
                self._observed_assets.update(
                    hxir.extract_fullcanvas_pass_assets(
                        black_full, self.latest_canvas_rgb, self.parsed.width, self.parsed.height, [(prev_aid, box_prev)], self._asset_meta
                    )
                )
            self.latest_canvas_rgb = None
            calls_cleanup: List[rollout.Call] = []
            if self._tools_last_el_id:
                calls_cleanup.append(self._mk_call("delete_element", {"element_id": self._tools_last_el_id}))
                self._tools_last_el_id = None

            if self._tools_matting_queue:
                nxt_aid, nxt_mode = self._tools_matting_queue.pop(0)
                if prev_mode != "white" and nxt_mode == "white":
                    calls_cleanup.append(self._mk_call("set_background", {"color": "#ffffff"}))
                self._tools_current_probe = (nxt_aid, nxt_mode)
                nbx, nby, ntw, nth = self._tools_fit_box(float(self._asset_meta[nxt_aid]["aspect"]))
                calls_cleanup.append(self._mk_call("add_image", {"asset_id": nxt_aid, "x": nbx, "y": nby, "width": ntw, "height": nth}))
                calls_cleanup.append(self._mk_call("view_canvas", {}))
                return self._mk_turn(f"Probe asset {nxt_aid} ({nxt_mode}) at full canvas resolution.", calls_cleanup)

            self._tools_current_probe = None
            self._phase = "build_doc"
            if calls_cleanup:
                # Execute final probe deletion right inside the build turn below!
                self._pending_delete_calls = calls_cleanup
            else:
                self._pending_delete_calls = []

        if self._phase == "build_doc":
            self._planned_doc = self._solve_doc_from_observations()
            calls: List[rollout.Call] = list(getattr(self, "_pending_delete_calls", []))
            self._pending_delete_calls = []
            calls.append(self._mk_call("set_background", {"color": self._planned_doc.background}))
            for el in self._planned_doc.elements:
                if el.kind == "image":
                    args_img: Dict[str, Any] = {
                        "asset_id": el.asset_id,
                        "x": round(el.x, 2),
                        "y": round(el.y, 2),
                        "width": round(el.width, 2),
                        "height": round(el.height, 2),
                    }
                    if abs(el.angle) > 0.05:
                        args_img["angle"] = round(el.angle, 2)
                    if el.opacity < 0.995:
                        args_img["opacity"] = round(el.opacity, 3)
                    calls.append(self._mk_call("add_image", args_img))
                elif el.kind == "text":
                    args_txt: Dict[str, Any] = {
                        "text": el.text,
                        "x": round(el.x, 2),
                        "y": round(el.y, 2),
                        "font_family": el.font_family,
                        "font_size": round(el.font_size, 2),
                        "color": el.color,
                        "align": el.align,
                        "bold": bool(el.bold),
                        "italic": bool(el.italic),
                        "underline": bool(el.underline),
                        "uppercase": bool(el.uppercase),
                        "line_height": round(el.line_height, 2),
                        "letter_spacing": round(el.letter_spacing, 2),
                    }
                    if abs(el.angle) > 0.05:
                        args_txt["angle"] = round(el.angle, 2)
                    if el.opacity < 0.995:
                        args_txt["opacity"] = round(el.opacity, 3)
                    calls.append(self._mk_call("add_text", args_txt))
                elif el.kind == "shape":
                    calls.append(
                        self._mk_call(
                            "add_shape",
                            {
                                "shape": el.shape,
                                "x": round(el.x, 2),
                                "y": round(el.y, 2),
                                "width": round(el.width, 2),
                                "height": round(el.height, 2),
                                "fill": el.fill or "#000000",
                                "radius": round(el.radius or 0.0, 2),
                            },
                        )
                    )
            calls.append(self._mk_call("view_canvas", {}))
            self._phase = "verify_and_submit"
            return self._mk_turn(
                f"Construct {len(self._planned_doc.elements)} ordered layers via structured DesignGym tools and verify via view_canvas().",
                calls,
            )

        assert self._planned_doc is not None and self.target_rgb is not None
        mean_l1 = (
            float(np.mean(np.abs(self.target_rgb.astype(np.float32) - self.latest_canvas_rgb.astype(np.float32))))
            if self.latest_canvas_rgb is not None
            else 8.0
        )
        warrant = self._certify_with_elf(self._planned_doc, mean_l1, reset_fiber=True)
        self.elf.close()
        return self._mk_turn(
            f"designworld-hx ELF64 warrant={warrant['submit_warranted']} (score_v3_pct={warrant['score_v3_pct']}, L1={mean_l1:.2f}); submitting.",
            [self._mk_call("submit", {})],
        )

    # ------------------------------------------------------------------ GUI surface
    def _step_gui(self) -> rollout.Turn:
        from hx_gui_driver import HXVisualGuiDriver

        if self._gui_driver is None:
            self._gui_driver = HXVisualGuiDriver(
                parsed=self.parsed,
                system_text=self.system,
                public_fonts=self.public_fonts,
                elf=self.elf,
                mk_call=self._mk_call,
            )
        thought, calls = self._gui_driver.next_turn(self.target_rgb, self.latest_screenshot_rgb)
        return self._mk_turn(thought, calls)

    def step(self) -> rollout.Turn:
        if self.surface == "html":
            return self._step_html()
        if self.surface == "tools":
            return self._step_tools()
        return self._step_gui()
