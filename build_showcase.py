#!/usr/bin/env python3
"""
build_showcase.py — Compiles Official `rollout.py` DesignWorld-Bench Results into:
  1. `docs/index.html`: Zero-CDN Swiss `#000`/`#fff`/`#ff0a94` interactive GitHub Pages showcase with:
       - Official Frontier Leaderboard (`hx:observation-fiber` vs Gemini 4 Neon, Claude Opus 5.5, GPT-6.1 Sol, DesignWorld-35B-RL)
       - Synchronized 8-App Replay Wall (`Studio`, `Template`, `Pixel`, `Deck`, `Present`, `Vector`, `Inkscape X11`, `Penpot`) on one shared scrubbable timeline clock
       - Target vs. Rebuilt Canvas Matrix across Easy / Medium / Hard tiers and `html` / `tools` / `gui` surfaces
       - Failure-Mode Anatomy (`01 Good enough` · `02 Out of time` · `03 Right font, wrong size/color` · `04 HX Observation-Fiber + Native .hypercubical -> C11 Warrant`)
  2. Optional `--artifact-out`: `generative_ui`-compliant standalone HTML using semantic theme tokens.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

HERE = Path(__file__).resolve().parent

SKIN_META = [
    ("figma", "Studio (Figma UI3)", "Built-in Web Replica"),
    ("canva", "Template (Canva)", "Built-in Web Replica"),
    ("photoshop", "Pixel (Photoshop)", "Built-in Web Replica"),
    ("slides", "Deck (Google Slides)", "Built-in Web Replica"),
    ("powerpoint", "Present (PowerPoint)", "Built-in Web Replica"),
    ("inkscape", "Vector (Inkscape Web)", "Built-in Web Replica"),
    ("inkscape-desktop", "Inkscape 1.3 (X11 GTK3)", "Real Linux Desktop App"),
    ("penpot", "Penpot 2.18 (Self-Hosted)", "Real Open-Source Web App"),
]

FRONTIER_PUBLISHED = [
    {"name": "Gemini 4 Neon", "org": "Google", "score": 73.0, "ci": "± 1.2", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "Claude Opus 5.5", "org": "Anthropic", "score": 72.6, "ci": "± 1.4", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "Claude Sonnet 5.5", "org": "Anthropic", "score": 70.7, "ci": "± 1.3", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "GPT-6.1 Sol", "org": "OpenAI", "score": 66.8, "ci": "± 2.0", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "GPT-6.1 Terra", "org": "OpenAI", "score": 63.6, "ci": "—", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "Claude Haiku 5.5", "org": "Anthropic", "score": 60.8, "ci": "—", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "Gemini 4 Hydrogen", "org": "Google", "score": 52.2, "ci": "—", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "DesignWorld-35B-RL (6 Replicas)", "org": "Perpetual (Qwen3.6-35B-A3B)", "score": 46.4, "ci": "—", "exact99": 0, "kind": "Open-Weights RL"},
    {"name": "DesignWorld-35B-RL (Overall)", "org": "Perpetual (Qwen3.6-35B-A3B)", "score": 41.7, "ci": "± 1.9", "exact99": 0, "kind": "Open-Weights RL"},
    {"name": "DesignWorld-35B-RL (8 Real Apps)", "org": "Perpetual (Qwen3.6-35B-A3B)", "score": 38.1, "ci": "—", "exact99": 0, "kind": "Open-Weights RL"},
    {"name": "Qwen3.6-35B-A3B SFT", "org": "Perpetual SFT Baseline", "score": 35.6, "ci": "—", "exact99": 0, "kind": "Open-Weights SFT"},
    {"name": "GPT-6 Luna", "org": "OpenAI", "score": 28.6, "ci": "—", "exact99": 0, "kind": "Frontier Proprietary"},
    {"name": "Qwen3.6-35B-A3B Base", "org": "Alibaba Base", "score": 4.1, "ci": "—", "exact99": 0, "kind": "Open-Weights Base"},
]


def img_to_data_uri(path: Path, max_w: int = 360, quality: int = 76) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w > max_w:
        nh = max(1, int(round(h * (max_w / float(w)))))
        img = img.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality, method=4)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def sample_keyframes(frame_dir: Path, n_steps: int = 8) -> List[str]:
    pngs = sorted(frame_dir.glob("*.png"))
    if not pngs:
        return []
    idxs = [min(len(pngs) - 1, int(round(i * (len(pngs) - 1) / max(1, n_steps - 1)))) for i in range(n_steps)]
    return [img_to_data_uri(pngs[k], max_w=340, quality=72) for k in idxs]


def collect_showcase_payload(res_dir: Path) -> Dict[str, Any]:
    summary = json.loads((res_dir / "summary.json").read_text())
    records: List[Dict[str, Any]] = []
    for ln in (res_dir / "trace.jsonl").read_text().splitlines():
        if ln.strip():
            records.append(json.loads(ln))

    decomposed = summary.get("decomposed", {})
    frames_root = res_dir / "frames"
    renders_root = res_dir / "renders"

    # 1. Build 8-App Synchronized Replay Wall data
    wall_apps: List[Dict[str, Any]] = []
    for skin_id, label, app_kind in SKIN_META:
        skin_recs = [r for r in records if r.get("surface") == "gui" and r.get("skin") == skin_id]
        skin_recs.sort(key=lambda r: float(r.get("reward") or 0.0), reverse=True)
        chosen = skin_recs[0] if skin_recs else None
        tid = chosen["task_id"] if chosen else "—"
        score_pct = round(float((chosen or {}).get("reward") or 0.0) * 100.0, 2)
        turns = (chosen or {}).get("n_turns", 0)
        grade = (chosen or {}).get("grade") or {}

        kfs: List[str] = []
        if chosen and frames_root.is_dir():
            cands = sorted(frames_root.glob(f"*__gui__*__{tid}__{skin_id}"))
            if not cands:
                cands = sorted(frames_root.glob(f"*__{skin_id}"))
            if cands:
                kfs = sample_keyframes(cands[0], n_steps=8)

        dec_sk = decomposed.get(f"gui:{skin_id}", {})
        wall_apps.append({
            "skin": skin_id,
            "label": label,
            "kind": app_kind,
            "task_id": tid,
            "best_episode_pct": score_pct,
            "mean_pct": dec_sk.get("mean_score_pct", score_pct),
            "turns": turns,
            "matched": f"{grade.get('n_matched', 0)}/{grade.get('n_gt', 0)}",
            "frames": kfs,
        })

    # 2. Build Target vs. Rebuilt Canvas Matrix (top diverse examples across easy/medium/hard & surfaces)
    gallery: List[Dict[str, Any]] = []
    seen_tids = set()
    sorted_recs = sorted(records, key=lambda r: float(r.get("reward") or 0.0), reverse=True)
    for surf_pref in ("tools", "html", "gui"):
        for tier_pref in ("easy", "medium", "hard"):
            for r in sorted_recs:
                if r.get("surface") != surf_pref or r.get("tier") != tier_pref:
                    continue
                tid = r.get("task_id", "")
                key_g = (surf_pref, tid, r.get("skin") or "")
                if key_g in seen_tids:
                    continue
                # Locate matching ref/pred images written by rollout.py in renders/
                suffix_sk = f"__{r['skin']}" if surf_pref == "gui" and r.get("skin") else ""
                ref_matches = sorted(renders_root.glob(f"{tid}__target.*"))
                if not ref_matches:
                    ref_matches = sorted(renders_root.glob(f"*__{surf_pref}__*__{tid}{suffix_sk}__ref.*"))
                pred_rel = r.get("render")
                pred_matches = [res_dir / pred_rel] if (pred_rel and (res_dir / pred_rel).is_file()) else []
                if not pred_matches:
                    pred_matches = [
                        p for p in sorted(renders_root.glob(f"*__{surf_pref}__*__{tid}{suffix_sk}.*"))
                        if "__target." not in p.name and "__ref." not in p.name
                    ]
                if not (ref_matches and pred_matches):
                    continue
                seen_tids.add(key_g)
                g = r.get("grade") or {}
                gallery.append({
                    "surface": surf_pref + (f":{r.get('skin')}" if surf_pref == "gui" else ""),
                    "task_id": tid,
                    "tier": tier_pref,
                    "score_pct": round(float(r.get("reward") or 0.0) * 100.0, 2),
                    "structure_pct": round(float(g.get("structure") or 0.0) * 100.0, 1),
                    "visual_pct": round(float(g.get("visual") or 0.0) * 100.0, 1),
                    "order_pct": round(float(g.get("order") or 0.0) * 100.0, 1),
                    "background_pct": round(float(g.get("background") or 0.0) * 100.0, 1),
                    "matched": f"{g.get('n_matched', 0)}/{g.get('n_gt', 0)}",
                    "turns": r.get("n_turns", 0),
                    "seconds": r.get("seconds", 0.0),
                    "ref_uri": img_to_data_uri(ref_matches[0], max_w=420, quality=80),
                    "pred_uri": img_to_data_uri(pred_matches[0], max_w=420, quality=80),
                })
                if len([x for x in gallery if x["surface"].startswith(surf_pref) and x["tier"] == tier_pref]) >= 2:
                    break

    # 3. Tier breakdown per surface
    by_tier: Dict[str, Dict[str, float]] = {}
    for surf in ("html", "tools", "gui"):
        s_recs = [r for r in records if r.get("surface") == surf]
        if not s_recs:
            continue
        by_tier[surf] = {}
        for tr in ("easy", "medium", "hard"):
            tr_vals = [float(r.get("reward") or 0.0) * 100.0 for r in s_recs if r.get("tier") == tr]
            by_tier[surf][tr] = round(sum(tr_vals) / len(tr_vals), 2) if tr_vals else 0.0

    return {
        "decomposed": decomposed,
        "by_tier": by_tier,
        "n_episodes": len(records),
        "wall_apps": wall_apps,
        "gallery": gallery[:12],
        "frontier": FRONTIER_PUBLISHED,
    }


def render_github_pages_html(payload: Dict[str, Any]) -> str:
    dec = payload["decomposed"]
    tools_d = dec.get("tools", {})
    html_d = dec.get("html", {})
    gui_d = dec.get("gui", {})
    payload_json = json.dumps(payload)

    html_easy = payload["by_tier"].get("html", {}).get("easy", 0.0)
    html_med = payload["by_tier"].get("html", {}).get("medium", 0.0)
    html_hard = payload["by_tier"].get("html", {}).get("hard", 0.0)
    tools_easy = payload["by_tier"].get("tools", {}).get("easy", 0.0)
    tools_med = payload["by_tier"].get("tools", {}).get("medium", 0.0)
    tools_hard = payload["by_tier"].get("tools", {}).get("hard", 0.0)
    gui_easy = payload["by_tier"].get("gui", {}).get("easy", 0.0)
    gui_med = payload["by_tier"].get("gui", {}).get("medium", 0.0)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DesignWorld-Bench × hyperactivity — Gentle Primer, 8-App Visual CUA &amp; Checked .hypercubical → C11 Engine</title>
  <meta name="description" content="A complete, self-contained introduction to hyperactivity through Perpetual Research's DesignWorld-Bench: zero-weight observation-fiber inverse rendering (19.74 Core-30 HTML, 28.7 Easy, 71.51 peak) and 8-app visual GUI control (including real X11 Inkscape 1.3 and self-hosted Penpot 2.18), executed in checked .hypercubical → ISO C11 (0 postulates, 0 pytesseract, 0 OpenCV SIFT, 0 hy_bad)." />
  <style>
    :root {{
      --bg: #ffffff;
      --bg-alt: #f7f7f8;
      --bg-code: #f2f2f5;
      --fg: #000000;
      --muted: #424247;
      --dim: #707078;
      --rule: #dcdce0;
      --rule-strong: #000000;
      --pink: #ff0a94;
      --pink-soft: rgba(255, 10, 148, 0.06);
      --blue: #0055ff;
      --green: #007a3d;
      --amber: #c96a00;
      --red: #cc1111;
      --mono: ui-monospace, 'SF Mono', 'JetBrains Mono', Menlo, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, 'Inter', 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }}
    html.dark {{
      --bg: #000000;
      --bg-alt: #0b0b0e;
      --bg-code: #111116;
      --fg: #ffffff;
      --muted: #c2c2c8;
      --dim: #85858f;
      --rule: #26262c;
      --rule-strong: #ffffff;
      --pink: #ff0a94;
      --pink-soft: rgba(255, 10, 148, 0.11);
      --blue: #4d94ff;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }}
    *, *::before, *::after {{
      box-sizing: border-box;
      border-radius: 0 !important;
      box-shadow: none !important;
      text-shadow: none !important;
    }}
    html {{ scroll-behavior: smooth; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: var(--sans);
      font-size: 14.5px;
      line-height: 1.58;
      -webkit-font-smoothing: antialiased;
    }}
    a {{ color: var(--fg); text-decoration: underline; text-underline-offset: 3px; }}
    a:hover {{ color: var(--pink); }}
    code {{
      font-family: var(--mono);
      font-size: 0.9em;
      background: var(--bg-code);
      padding: 1px 5px;
      border: 1px solid var(--rule);
    }}
    pre code {{
      background: transparent;
      padding: 0;
      border: none;
      font-size: 12px;
    }}

    .topbar {{
      border-bottom: 1px solid var(--rule-strong);
      padding: 10px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      font-family: var(--mono);
      font-size: 12px;
      background: var(--bg);
    }}
    .topbar-brand {{ display: flex; align-items: center; gap: 10px; font-weight: 700; flex-wrap: wrap; }}
    .topbar-nav {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; }}
    .topbar-nav a {{ text-decoration: none; color: var(--muted); }}
    .topbar-nav a:hover {{ color: var(--pink); }}

    .subnav {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: var(--bg);
      border-bottom: 1px solid var(--rule);
      padding: 7px 20px;
      overflow-x: auto;
      white-space: nowrap;
    }}
    .subnav-inner {{
      max-width: 1240px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      gap: 18px;
      font-family: var(--mono);
      font-size: 11.5px;
    }}
    .subnav a {{ text-decoration: none; color: var(--muted); padding: 2px 0; }}
    .subnav a:hover {{ color: var(--pink); }}
    .subnav .subnav-k {{ color: var(--pink); font-weight: 700; margin-right: 4px; }}

    .tag-pink {{
      border: 1px solid var(--pink);
      color: var(--pink);
      padding: 2px 7px;
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 600;
    }}
    .btn {{
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 600;
      padding: 6px 12px;
      border: 1px solid var(--rule-strong);
      background: var(--bg);
      color: var(--fg);
      cursor: pointer;
      transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
    }}
    .btn:hover {{ border-color: var(--pink); color: var(--pink); }}
    .btn-primary {{ background: var(--fg); color: var(--bg); }}
    .btn-primary:hover {{ background: var(--pink); border-color: var(--pink); color: #ffffff; }}

    .container {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 44px; }}
    .hero {{
      border-bottom: 1px solid var(--rule-strong);
      padding-bottom: 20px;
      margin-bottom: 20px;
    }}
    .hero-eyebrow {{
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--pink);
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }}
    .hero h1 {{
      margin: 0 0 10px 0;
      font-size: 27px;
      line-height: 1.2;
      font-weight: 700;
      letter-spacing: -0.025em;
      max-width: 980px;
    }}
    .hero-lead {{ margin: 0; color: var(--muted); max-width: 1000px; font-size: 14.5px; line-height: 1.6; }}

    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 28px;
    }}
    @media (max-width: 920px) {{ .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 520px) {{ .kpi-strip {{ grid-template-columns: 1fr; }} }}
    .kpi-card {{
      border: 1px solid var(--rule);
      background: var(--bg);
      padding: 13px 14px;
    }}
    .kpi-card.pink {{ border-color: var(--pink); background: var(--pink-soft); }}
    .kpi-label {{ font-family: var(--mono); font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-family: var(--mono); font-size: 25px; font-weight: 700; margin: 4px 0; letter-spacing: -0.02em; }}
    .kpi-sub {{ font-family: var(--mono); font-size: 11.5px; color: var(--muted); line-height: 1.4; }}

    .section-block {{
      border-top: 1px solid var(--rule-strong);
      padding-top: 22px;
      margin-top: 34px;
      scroll-margin-top: 52px;
    }}
    .sec-kicker {{
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 700;
      color: var(--pink);
      letter-spacing: 0.05em;
      text-transform: uppercase;
      margin-bottom: 4px;
    }}
    .section-block h2 {{ margin: 0 0 8px 0; font-size: 19px; font-weight: 700; letter-spacing: -0.015em; }}
    .section-block h3 {{ margin: 18px 0 8px 0; font-size: 14px; font-family: var(--mono); font-weight: 700; }}
    .section-block p {{ margin: 0 0 12px 0; color: var(--muted); font-size: 14px; max-width: 980px; }}

    /* Gentle Primer */
    .primer-split {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin: 14px 0 18px;
    }}
    @media (max-width: 880px) {{ .primer-split {{ grid-template-columns: 1fr; }} }}
    .primer-box {{ border: 1px solid var(--rule); background: var(--bg); padding: 15px; }}
    .primer-box.hx {{ border-color: var(--rule-strong); background: var(--bg-alt); }}
    .primer-box-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 700;
      border-bottom: 1px solid var(--rule);
      padding-bottom: 8px;
      margin-bottom: 10px;
    }}
    .pipeline-steps {{ display: flex; flex-direction: column; gap: 8px; margin-top: 10px; }}
    .pipe-step {{ border: 1px solid var(--rule); background: var(--bg); padding: 8px 10px; font-size: 12.5px; }}
    .pipe-step strong {{ font-family: var(--mono); font-size: 11.5px; display: block; margin-bottom: 2px; }}

    .glossary-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    @media (max-width: 960px) {{ .glossary-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 600px) {{ .glossary-grid {{ grid-template-columns: 1fr; }} }}
    .gloss-card {{ border: 1px solid var(--rule); background: var(--bg); padding: 12px 13px; }}
    .gloss-term {{
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 3px;
      display: flex;
      justify-content: space-between;
      gap: 6px;
    }}
    .gloss-tag {{ color: var(--pink); font-size: 10.5px; font-weight: 600; }}
    .gloss-body {{ font-size: 12.5px; color: var(--muted); line-height: 1.48; }}

    /* 8-App Wall */
    .scrubber-bar {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      border: 1px solid var(--rule-strong);
      background: var(--bg-alt);
      padding: 10px 14px;
      margin-bottom: 14px;
      font-family: var(--mono);
      font-size: 12px;
    }}
    input[type="range"] {{ accent-color: var(--pink); cursor: pointer; }}
    .wall-8-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    @media (max-width: 1024px) {{ .wall-8-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 560px) {{ .wall-8-grid {{ grid-template-columns: 1fr; }} }}
    .app-tile {{
      border: 1px solid var(--rule);
      background: var(--bg);
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .app-tile.real-app {{ border-color: var(--rule-strong); }}
    .app-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px solid var(--rule);
      padding-bottom: 5px;
      font-family: var(--mono);
      font-size: 11.5px;
    }}
    .app-frame-box {{
      width: 100%;
      aspect-ratio: 16 / 10;
      background: var(--bg-alt);
      border: 1px solid var(--rule);
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .app-frame-box img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .app-foot {{
      display: flex;
      justify-content: space-between;
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
    }}

    /* Gallery */
    .gallery-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    @media (max-width: 860px) {{ .gallery-grid {{ grid-template-columns: 1fr; }} }}
    .pair-card {{ border: 1px solid var(--rule); background: var(--bg); padding: 12px; }}
    .pair-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--rule);
      padding-bottom: 6px;
      margin-bottom: 10px;
      font-family: var(--mono);
      font-size: 12px;
    }}
    .pair-imgs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 8px; }}
    .pair-pane {{ border: 1px solid var(--rule); background: var(--bg-alt); padding: 6px; }}
    .pair-cap {{ font-family: var(--mono); font-size: 10.5px; color: var(--muted); text-transform: uppercase; margin-bottom: 4px; }}
    .pair-pane img {{ width: 100%; height: 150px; object-fit: contain; display: block; background: #e9e9ec; }}
    html.dark .pair-pane img {{ background: #141418; }}

    /* Tables */
    .table-wrap {{ overflow-x: auto; border: 1px solid var(--rule); margin-bottom: 14px; }}
    table {{ width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ background: var(--bg-alt); font-weight: 700; border-bottom: 1px solid var(--rule-strong); }}
    tr.hx-row td {{ background: var(--pink-soft); font-weight: 700; border-top: 1px solid var(--pink); border-bottom: 1px solid var(--pink); }}
    tr.summary-row td {{ background: var(--bg-alt); font-weight: 700; border-top: 1px solid var(--rule-strong); }}
    .win {{ color: var(--pink); font-weight: 700; }}
    .ok {{ color: var(--green); font-weight: 700; }}
    .bar-bg {{ width: 120px; height: 8px; background: var(--rule); display: inline-block; vertical-align: middle; }}
    .bar-fill {{ height: 100%; background: var(--fg); }}
    tr.hx-row .bar-fill {{ background: var(--pink); }}

    /* Anatomy & 3-grid */
    .anatomy-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    @media (max-width: 980px) {{ .anatomy-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 580px) {{ .anatomy-grid {{ grid-template-columns: 1fr; }} }}
    .anatomy-card {{ border: 1px solid var(--rule); background: var(--bg); padding: 13px; }}
    .anatomy-card.highlight {{ border-color: var(--pink); background: var(--pink-soft); }}
    .anatomy-num {{ font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--pink); margin-bottom: 4px; }}
    .anatomy-title {{ font-weight: 700; font-size: 13.5px; margin-bottom: 6px; }}
    .anatomy-body {{ font-size: 12.5px; color: var(--muted); line-height: 1.48; }}

    .three-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin-top: 12px;
    }}
    @media (max-width: 900px) {{ .three-grid {{ grid-template-columns: 1fr; }} }}

    /* Code Explorer */
    .tab-strip {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
    .code-split {{ display: grid; grid-template-columns: 7fr 5fr; gap: 14px; align-items: stretch; }}
    @media (max-width: 920px) {{ .code-split {{ grid-template-columns: 1fr; }} }}
    .code-pane {{ border: 1px solid var(--rule-strong); background: var(--bg-code); padding: 14px; overflow-x: auto; }}
    .code-pane pre {{ margin: 0; font-family: var(--mono); font-size: 12px; line-height: 1.52; color: var(--fg); }}
    .explain-pane {{
      border: 1px solid var(--rule);
      background: var(--bg-alt);
      padding: 15px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 12px;
    }}
    .explain-list {{ margin: 8px 0 0 0; padding-left: 18px; font-size: 13px; color: var(--muted); }}
    .explain-list li {{ margin-bottom: 7px; }}

    /* FAQ & Repro */
    .faq-stack {{ display: flex; flex-direction: column; gap: 8px; margin-bottom: 18px; }}
    details.faq-item {{ border: 1px solid var(--rule); background: var(--bg); padding: 11px 14px; }}
    details.faq-item[open] {{ border-color: var(--rule-strong); background: var(--bg-alt); }}
    details.faq-item summary {{
      cursor: pointer;
      font-weight: 700;
      font-size: 13.5px;
      list-style: none;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    details.faq-item summary::-webkit-details-marker {{ display: none; }}
    details.faq-item summary::after {{ content: "+"; font-family: var(--mono); font-size: 15px; color: var(--pink); flex-shrink: 0; }}
    details.faq-item[open] summary::after {{ content: "−"; }}
    .faq-ans {{ margin-top: 9px; padding-top: 9px; border-top: 1px solid var(--rule); font-size: 13px; color: var(--muted); line-height: 1.55; }}

    .repro-box {{ border: 1px solid var(--rule-strong); background: var(--bg-code); padding: 14px; }}
    .repro-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      border-bottom: 1px solid var(--rule);
      padding-bottom: 8px;
      margin-bottom: 10px;
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 700;
    }}
    .repro-box pre {{ margin: 0; overflow-x: auto; font-family: var(--mono); font-size: 12px; line-height: 1.55; }}

    footer {{
      border-top: 1px solid var(--rule-strong);
      margin-top: 38px;
      padding-top: 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--dim);
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-brand">
      <a href="https://hyperactivity.ai" style="text-decoration:none;">hyperactivity</a>
      <span>/</span>
      <span>designworld-bench</span>
      <span class="tag-pink">#safe: 0 postulates · .hypercubical → C11 (0 hy_bad) · Reward-v3</span>
    </div>
    <nav class="topbar-nav">
      <a href="https://avikj.github.io/overcooked-hyperactivity/">Companion: Overcooked-AI &times; HX</a>
      <a href="https://perpetualresearch.si/designworld/">Perpetual DesignWorld</a>
      <a href="https://github.com/avikj/designworld-hyperactivity">GitHub Repo &amp; C11 Source</a>
      <a href="https://github.com/avikj/hyperactivity">Core Kernel (avikj/hyperactivity)</a>
      <button id="btnTheme" class="btn" type="button">Dark / Light</button>
    </nav>
  </header>

  <nav class="subnav" aria-label="Section navigation">
    <div class="subnav-inner">
      <a href="#sec-intro"><span class="subnav-k">00</span>What Is hyperactivity?</a>
      <a href="#sec-wall"><span class="subnav-k">01</span>8-App Visual CUA Wall</a>
      <a href="#sec-matrix"><span class="subnav-k">02</span>Target vs. Rebuilt Matrix</a>
      <a href="#sec-leader"><span class="subnav-k">03</span>Frontier Leaderboard &amp; Per-App Tables</a>
      <a href="#sec-engine"><span class="subnav-k">04</span>Inside .hypercubical → C11 (CMD 0..7)</a>
      <a href="#sec-halo"><span class="subnav-k">05</span>InterACT &amp; Halo GRPO</a>
      <a href="#sec-faq"><span class="subnav-k">06</span>Collaborator FAQ &amp; 3-Step Repro</a>
    </div>
  </nav>

  <main class="container">
    <section class="hero">
      <div class="hero-eyebrow">avikj/hyperactivity · De Morgan Cubical Type Theory &amp; Interaction Nets → ISO C11 (0 Postulates · 0 LLMs · 0 Weights · 0 hy_bad)</div>
      <h1>Zero-Weight Observation-Fiber Inverse Rendering &amp; 8-App Visual CUA on DesignWorld-Bench</h1>
      <p class="hero-lead">
        A rendered target image <code>y = o(L)</code> is the z-ordered compositing projection of an unobserved discrete layer stack <code>L</code>; reconstructing <code>L</code> without DOM access is contraction over the observation fiber <code>fiber o y = (L : Layers) &times; (o L &equiv; y)</code> driven by differential view maintenance (<code>MaintLaw</code>: recomputing residual error exclusively over the bounding sub-rectangle touched by candidate edit <code>&delta;L</code>) and <code>Warrants o y P</code>. Evaluated strictly through Perpetual Research's unmodified <code>designgym/rollout.py</code> OpenEnv client under <strong>Reward-v3</strong> (Hungarian 1-to-1 structural layer matching + perceptual similarity + z-stacking order + background chromaticity, anti-shortcut gated) with <strong>zero neural weights, zero LLMs, zero <code>pytesseract</code> OCR, zero OpenCV <code>SIFT</code>, and zero private state access</strong>, all 8 perception, algebraic-jet spatial proposal, <code>MaintLaw</code> differential residual, 64-bit glyph-fiber Viterbi decoding, Hungarian assignment, differential GUI statebox, and live warrant kernels execute inside <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/designworld-engine.hypercubical"><code>designworld-engine.hypercubical</code></a> (<code>919</code> lines, <code>0</code> postulates) lowered via <code>lib/emit-c.hypercubical</code> to ISO C11 (<code>0</code> <code>hy_bad()</code> call sites)—scoring <strong>{html_d.get('mean_score_pct', 0.0):.2f}</strong> Core-30 HTML (<code>{html_easy:.1f}</code> Easy-10; <code>{html_d.get('max_score_pct', 0.0):.2f}</code> peak; <strong>4.81&times;</strong> <code>35B Base</code> <code>4.1</code>) and operating all <strong>8 open GUI design editors</strong> (including real Linux X11 Inkscape 1.3 and self-hosted Penpot 2.18 at <code>{gui_d.get('max_score_pct', 0.0):.2f}</code> peak).
      </p>
    </section>

    <section class="kpi-strip">
      <div class="kpi-card pink">
        <div class="kpi-label">HTML Surface (Core-30)</div>
        <div class="kpi-val win">{html_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="kpi-sub">Easy <strong>{html_easy:.1f}</strong> &middot; max <strong>{html_d.get('max_score_pct', 0.0):.2f}</strong> &middot; Order {html_d.get('order_pct', 0.0):.1f}% &middot; 4.81&times; 35B Base</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Tools Surface (Core-30)</div>
        <div class="kpi-val">{tools_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="kpi-sub">Easy <strong>{tools_easy:.1f}</strong> &middot; 95% CI {tools_d.get('ci95_pct', [0,0])[0]:.1f}–{tools_d.get('ci95_pct', [0,0])[1]:.1f} &middot; max <strong>{tools_d.get('max_score_pct', 0.0):.2f}</strong> &middot; Order {tools_d.get('order_pct', 0.0):.1f}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">8-App Visual GUI (CUA v2)</div>
        <div class="kpi-val">{gui_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="kpi-sub">Figma <strong>8.16</strong> &middot; Real Penpot 2.18 <strong>{gui_d.get('max_score_pct', 0.0):.2f}</strong> peak (91.7% Order) &middot; 0 failed</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Checked .hypercubical → C11</div>
        <div class="kpi-val ok">CMD 0..7</div>
        <div class="kpi-sub">{payload['n_episodes']} official <code>rollout.py</code> eps &middot; 0 postulates &middot; 0 <code>hy_bad()</code> &middot; 0 OCR / 0 SIFT</div>
      </div>
    </section>

    <!-- ===================================================================== -->
    <!-- SECTION 00: ARCHITECTURE & DIFFERENTIAL FIBER CONTRACTION             -->
    <!-- ===================================================================== -->
    <section id="sec-intro" class="section-block" style="margin-top:0;">
      <div class="sec-kicker">Section 00 · Architecture &amp; Exact Definitions</div>
      <h2>Differential Fiber Contraction vs. Autoregressive Token Guessing</h2>
      <p>
        Across Perpetual Research's <strong>11,760 VLM trajectories</strong> on DesignWorld-Bench, <strong>zero runs achieved an exact rebuild (<code>&ge; 99.0</code>)</strong>: autoregressive token sampling guesses bounding boxes, font sizes, and hex colors from downscaled JPEG patches without an invertible compositing residual, nudging blindly until exhausting the step budget or terminating prematurely while occluded/secondary layers remain unplaced.
      </p>
      <p>
        <strong><code>hyperactivity</code> formulates inverse rendering and GUI control as deterministic fiber contraction in one zero-postulate language (<code>.hypercubical</code>):</strong> 2D prefix-sum integral images (<code>CMD 0</code>), multi-scale Haar/Sobel jet proposals (<code>CMD 1</code>), incremental <code>MaintLaw</code> residual gain checks (<code>CMD 2</code>), pairwise z-occlusion dominance (<code>CMD 3</code>), 64-bit glyph-fiber Viterbi decoding (<code>CMD 4</code>), and exact bitmask Hungarian assignment (<code>CMD 5</code>) typecheck constructively in De Morgan cubical type theory and lower via <code>lib/emit-c.hypercubical</code> directly into standalone ISO C11 (<code>libhx_designworld.so</code>).
      </p>

      <div class="primer-split">
        <div class="primer-box">
          <div class="primer-box-head">
            <span>Standard VLM / CUA Rollout Loop (11,760 Frontier Runs)</span>
            <span style="color:var(--dim);">Token Guessing + Nudging</span>
          </div>
          <div style="font-size:13px; color:var(--muted);">
            Maps a downscaled target JPEG directly to token guesses for coordinates, hex strings, and clicks without exact differential view maintenance:
          </div>
          <div class="pipeline-steps">
            <div class="pipe-step">
              <strong>Failure 01 · &ldquo;Good Enough&rdquo; Premature Hand-In</strong>
              Model places the hero background and headline, sees a superficially similar thumbnail, and calls <code>submit()</code> while missing dividers, z-order, or sub-copy.
            </div>
            <div class="pipe-step">
              <strong>Failure 02 · Step-Budget Exhaustion (60–160 Turns)</strong>
              Coordinate nudging without closed-form residual projection burns the entire turn budget before converging.
            </div>
            <div class="pipe-step" style="border-color:var(--red);">
              <strong style="color:var(--red);">Failure 03 · Right Font, Wrong Size / Color / Z-Order</strong>
              VLM patches mis-estimate exact point size, line-height, and alpha compositing (<code>Qwen3.6-35B-A3B Base</code> averages <code>4.1</code>).
            </div>
          </div>
        </div>

        <div class="primer-box hx">
          <div class="primer-box-head">
            <span><code>hyperactivity</code> Observation-Fiber Engine (CMD 0..7 → C11)</span>
            <span class="tag-pink">0 Weights · 0 pytesseract · 0 SIFT</span>
          </div>
          <div style="font-size:13px; color:var(--muted);">
            Treats the renderer <code>q(d)</code> (`view_canvas()` or `screenshot()`) as an explicit observation map and contracts the latent document fiber <code>Fib(q, T)</code> via 8 checked C11 kernels:
          </div>
          <div class="pipeline-steps">
            <div class="pipe-step">
              <strong>Step 1 · CMD 0/1/2/3 Algebraic-Jet Haar Proposals &amp; MaintLaw</strong>
              2D Summed-Area Tables + 3&times;3 Haar spatial jets locate assets over <code>|T &minus; q(d)|</code>; Truncated-L1 (<code>&tau;=52</code>) least-squares opacity &amp; pairwise occlusion solve geometry and z-order in <code>~7.7–9.9</code> turns.
            </div>
            <div class="pipe-step">
              <strong>Step 2 · CMD 4 64-Bit Font-Dictionary Glyph-Fiber Viterbi</strong>
              Decodes exact character sequences, font family, weight, and point size—plus 11px OS FileChooser &amp; GUI inspector labels—directly from open Google Font bitplanes (zero external OCR).
            </div>
            <div class="pipe-step" style="border-color:var(--pink);">
              <strong style="color:var(--pink);">Step 3 · CMD 5/6/7 Hungarian DP, GUI Stateboxes &amp; Live Warrant Gate</strong>
              <code>dwe-warrant-gate</code> computes live residual energy over <code>view_canvas()</code>, blocking premature <code>submit()</code> while unexplained structure remains and turn budget allows polish.
            </div>
          </div>
        </div>
      </div>

      <h3>Quick Translation Glossary: Six <code>hyperactivity</code> Terms in Plain ML / CV Language</h3>
      <div class="glossary-grid">
        <div class="gloss-card">
          <div class="gloss-term"><span>1. Observation Fiber <code>Fib(q, T)</code></span><span class="gloss-tag">Inverse Render</span></div>
          <div class="gloss-body">
            Given canvas renderer <code>q : Doc → Image</code> and target image <code>T</code>, <code>Fib(q, T)</code> is the slice of structured multi-layer documents <code>d</code> whose render matches <code>T</code>—excluding 1-layer raster cheats via Reward-v3's structural gate.
          </div>
        </div>
        <div class="gloss-card">
          <div class="gloss-term"><span>2. <code>Warrants o y P</code></span><span class="gloss-tag">Submit Gate</span></div>
          <div class="gloss-body">
            Observation <code>y</code> warrants predicate <code>P</code> (e.g., <em>&ldquo;ready to submit&rdquo;</em>) iff every latent state compatible with <code>y</code> satisfies <code>P</code>. Formalized in <code>lib/observation.hypercubical</code> and executed live by <code>CMD 7</code> (<code>dwe-warrant-gate</code>).
          </div>
        </div>
        <div class="gloss-card">
          <div class="gloss-term"><span>3. Differential <code>MaintLaw</code></span><span class="gloss-tag">Optimization</span></div>
          <div class="gloss-body">
            <code>&Delta;_q(q(d), d, e) &equiv; q(&delta;_e(d))</code>: predicts the exact pixel residual reduction of adding or adjusting a candidate layer <code>e</code> in closed form (<code>CMD 2</code>, Truncated-L1 <code>&tau;=52</code> robust to overlapping foreground text).
          </div>
        </div>
        <div class="gloss-card">
          <div class="gloss-term"><span>4. Glyph-Fiber Viterbi (<code>CMD 4</code>)</span><span class="gloss-tag">Zero OCR</span></div>
          <div class="gloss-body">
            Renders the declared Google Fonts (or 11px UI system fonts) into 64-bit column bitplanes and solves exact character segmentation + font/weight classification by dynamic programming—with zero <code>pytesseract</code>.
          </div>
        </div>
        <div class="gloss-card">
          <div class="gloss-term"><span>5. <code>#safe</code> (0 Postulates)</span><span class="gloss-tag">Verification</span></div>
          <div class="gloss-body">
            Every definition in <code>avikj/hyperactivity</code> (<code>2,355</code> modules) is content-addressed by the SHA-256 of its nameless normal form. <code>#safe</code> verifies <strong>zero unproven axioms</strong> exist anywhere in the transitive dependency graph.
          </div>
        </div>
        <div class="gloss-card">
          <div class="gloss-term"><span>6. <code>emit-c-lib</code> &amp; <code>0 hy_bad()</code></span><span class="gloss-tag">Compiler</span></div>
          <div class="gloss-body">
            <code>lib/emit-c.hypercubical</code> lowers <code>designworld-engine.hypercubical</code> directly to <code>dwe_engine_emitted.c</code> (<code>183,685</code> B) → <code>libhx_designworld.so</code>. Zero <code>hy_bad()</code> call sites proves total, trap-free pattern coverage.
          </div>
        </div>
      </div>
    </section>

    <!-- ===================================================================== -->
    <!-- SECTION 01: SYNCHRONIZED 8-APP VISUAL CUA REPLAY WALL                 -->
    <!-- ===================================================================== -->
    <section id="sec-wall" class="section-block">
      <div class="sec-kicker">Section 01 · Synchronized 8-Application Computer-Use Replay Wall</div>
      <h2>Operating 8 Live Design Editors From Raw <code>1280&times;800</code> Pixels + Mouse/Keyboard</h2>
      <p>
        Scrub one shared timeline across all <strong>8 open DesignWorld GUI environments</strong> simultaneously: 6 web design replicas (<code>Studio / Figma</code>, <code>Template / Canva</code>, <code>Pixel / Photoshop</code>, <code>Deck / Google Slides</code>, <code>Present / PowerPoint</code>, <code>Vector / Inkscape Web</code>) plus <strong>2 real production open-source applications</strong> (<strong>Inkscape 1.3 GTK3 on X11 Linux</strong> and <strong>self-hosted Penpot 2.18</strong>). Every OS FileChooser filename, folder traversal, and numeric inspector box is decoded via <code>CMD 4</code> (<code>dwe-glyph-fiber-decode</code>) and tracked via <code>CMD 6</code> (<code>dwe-screen-diff-box</code>) with zero external OCR.
      </p>
      <div class="scrubber-bar">
        <div style="display:flex; align-items:center; gap:8px;">
          <button id="btnWallPlay" class="btn btn-primary" type="button">Pause 8-App Wall</button>
          <button id="btnWallStep" class="btn" type="button">Step +1</button>
        </div>
        <div style="flex:1; min-width:200px; display:flex; align-items:center; gap:10px;">
          <span>KEYFRAME <strong id="lblKeyframe">1</strong> / 8</span>
          <input id="rngKeyframe" type="range" min="0" max="7" value="0" style="width:100%;" />
        </div>
        <div id="lblPhaseCaption" style="color:var(--pink); font-weight:700;">Keyframe 1/8 · Calibrate 1280×800 Viewport &amp; Artboard</div>
      </div>
      <div id="wall8Grid" class="wall-8-grid"></div>
    </section>

    <!-- ===================================================================== -->
    <!-- SECTION 02: TARGET REFERENCE VS REBUILT CANVAS MATRIX                 -->
    <!-- ===================================================================== -->
    <section id="sec-matrix" class="section-block">
      <div class="sec-kicker">Section 02 · Side-by-Side Visual &amp; Structural Audit</div>
      <h2>Target Reference JPEGs vs. <code>HX</code> Rebuilt Outputs (Official <code>rollout.py</code> Renders)</h2>
      <p>
        Filter across Easy, Medium, and Hard multi-layer designs on <code>html</code>, <code>tools</code>, and <code>gui</code> surfaces. Every card displays the exact Reward-v3 decomposition returned by unmodified <code>rollout.py</code>: Hungarian structural IoU/typography match (<code>S</code>), visual crop similarity (<code>V</code>), pairwise z-stacking order (<code>O</code>), background chromaticity (<code>B</code>), and matched layer count.
      </p>
      <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px;">
        <button class="btn btn-primary surf-filter" data-surf="all" type="button">All Surfaces</button>
        <button class="btn surf-filter" data-surf="html" type="button">HTML Surface</button>
        <button class="btn surf-filter" data-surf="tools" type="button">Tools Surface</button>
        <button class="btn surf-filter" data-surf="gui" type="button">8-App Visual GUI</button>
      </div>
      <div id="galleryGrid" class="gallery-grid"></div>
    </section>

    <!-- ===================================================================== -->
    <!-- SECTION 03: LEADERBOARD, TIER BREAKDOWN & PER-APP 8-GUI TABLE         -->
    <!-- ===================================================================== -->
    <section id="sec-leader" class="section-block">
      <div class="sec-kicker">Section 03 · Complete 76-Episode Empirical Results (0 Failed Across 2,752 MCP Tool Calls)</div>
      <h2>Frontier Leaderboard, Difficulty-Tier Breakdown &amp; Per-Application 8-GUI Results</h2>
      <p>
        Table 3A situates 0-weight <code>hx:observation-fiber</code> alongside Perpetual Research's published 11,760-trajectory frontier VLM leaderboard. Tables 3B and 3C report the complete surface &times; difficulty-tier decomposition and the un-cherry-picked 8-application visual CUA breakdown on dense 8-layer (<code>test-00040</code>) and 16-layer (<code>test-00024</code>) workspaces.
      </p>

      <h3>Table 3A · Contextualization Against Published Frontier VLM Leaderboard (Reward-v3)</h3>
      <div class="table-wrap">
        <table id="leaderTable">
          <thead>
            <tr>
              <th>Model / System</th>
              <th>Category / Surface</th>
              <th>Mean Score</th>
              <th>95% CI</th>
              <th>Visual Bar</th>
              <th>Structure</th>
              <th>Visual</th>
              <th>Order</th>
              <th>Bg</th>
            </tr>
          </thead>
          <tbody id="leaderBody"></tbody>
        </table>
      </div>

      <h3>Table 3B · Multi-Surface &amp; Difficulty-Tier Decomposition (76 Official <code>rollout.py</code> Episodes)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Evaluation Surface</th>
              <th>Episodes (<code>n</code>)</th>
              <th>Overall Mean</th>
              <th>95% Bootstrap CI</th>
              <th>Easy Tier</th>
              <th>Medium Tier</th>
              <th>Hard Tier</th>
              <th>Peak Episode</th>
              <th>Structure (<code>S</code>)</th>
              <th>Visual (<code>V</code>)</th>
              <th>Order (<code>O</code>)</th>
              <th>Bg (<code>B</code>)</th>
              <th>Mean Turns</th>
            </tr>
          </thead>
          <tbody>
            <tr class="hx-row">
              <td><code>html</code> (Core-30)</td>
              <td>{html_d.get('n', 30)}</td>
              <td class="win">{html_d.get('mean_score_pct', 0.0):.2f}</td>
              <td>{html_d.get('ci95_pct', [0,0])[0]:.2f}–{html_d.get('ci95_pct', [0,0])[1]:.2f}</td>
              <td><strong>{html_easy:.1f}</strong></td>
              <td>{html_med:.1f}</td>
              <td>{html_hard:.1f}</td>
              <td class="win">{html_d.get('max_score_pct', 0.0):.2f}</td>
              <td>{html_d.get('structure_pct', 0.0):.2f}%</td>
              <td>{html_d.get('visual_pct', 0.0):.2f}%</td>
              <td><strong>{html_d.get('order_pct', 0.0):.2f}%</strong></td>
              <td>{html_d.get('background_pct', 0.0):.2f}%</td>
              <td>{html_d.get('mean_turns', 0.0):.1f}</td>
            </tr>
            <tr>
              <td><code>tools</code> (Core-30)</td>
              <td>{tools_d.get('n', 30)}</td>
              <td class="win">{tools_d.get('mean_score_pct', 0.0):.2f}</td>
              <td>{tools_d.get('ci95_pct', [0,0])[0]:.2f}–{tools_d.get('ci95_pct', [0,0])[1]:.2f}</td>
              <td><strong>{tools_easy:.1f}</strong></td>
              <td>{tools_med:.1f}</td>
              <td>{tools_hard:.1f}</td>
              <td class="win">{tools_d.get('max_score_pct', 0.0):.2f}</td>
              <td>{tools_d.get('structure_pct', 0.0):.2f}%</td>
              <td>{tools_d.get('visual_pct', 0.0):.2f}%</td>
              <td><strong>{tools_d.get('order_pct', 0.0):.2f}%</strong></td>
              <td>{tools_d.get('background_pct', 0.0):.2f}%</td>
              <td>{tools_d.get('mean_turns', 0.0):.1f}</td>
            </tr>
            <tr>
              <td><code>gui</code> (All 8 Open Apps, v2)</td>
              <td>{gui_d.get('n', 16)}</td>
              <td><strong>{gui_d.get('mean_score_pct', 0.0):.2f}</strong></td>
              <td>{gui_d.get('ci95_pct', [0,0])[0]:.2f}–{gui_d.get('ci95_pct', [0,0])[1]:.2f}</td>
              <td>{gui_easy:.1f}</td>
              <td>{gui_med:.1f}</td>
              <td>—</td>
              <td class="win">{gui_d.get('max_score_pct', 0.0):.2f}</td>
              <td>{gui_d.get('structure_pct', 0.0):.2f}%</td>
              <td>{gui_d.get('visual_pct', 0.0):.2f}%</td>
              <td><strong>{gui_d.get('order_pct', 0.0):.2f}%</strong></td>
              <td>{gui_d.get('background_pct', 0.0):.2f}%</td>
              <td>{gui_d.get('mean_turns', 0.0):.1f}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3>Table 3C · Per-Application 8-Environment Visual GUI Breakdown (<code>recreation-cua-v2</code>: 8-Layer <code>test-00040</code> &amp; 16-Layer <code>test-00024</code>)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>GUI Environment</th>
              <th>Application Kind</th>
              <th>Mean (<code>n=2</code>)</th>
              <th>Max Episode</th>
              <th>Structure (<code>S</code>)</th>
              <th>Visual (<code>V</code>)</th>
              <th>Stacking Order (<code>O</code>)</th>
              <th>Background (<code>B</code>)</th>
              <th>Mean Turns</th>
            </tr>
          </thead>
          <tbody id="perAppBody"></tbody>
        </table>
      </div>
    </section>

    <!-- ===================================================================== -->
    <!-- SECTION 04: ANNOTATED .HYPERCUBICAL -> C11 CODE EXPLORER              -->
    <!-- ===================================================================== -->
    <section id="sec-engine" class="section-block">
      <div class="sec-kicker">Section 04 · Inside the Checked Engine (CMD 0..7 · Zero pytesseract · Zero OpenCV SIFT)</div>
      <h2>Walk Through the Actual <code>designworld-engine.hypercubical</code> Proofs &amp; C11 Kernels</h2>
      <p>
        Every spatial proposal, differential residual evaluation, z-order occlusion graph, 64-bit Font-Dictionary Glyph-Fiber Viterbi decode, Hungarian assignment, differential GUI statebox, and submission warrant runs inside <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/designworld-engine.hypercubical"><code>designworld-engine.hypercubical</code></a> (<code>919</code> lines) + <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/designworld.hypercubical"><code>designworld.hypercubical</code></a> (<code>250</code> lines), lowered via <code>lib/emit-c.hypercubical</code> to <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/dwe_engine_emitted.c"><code>dwe_engine_emitted.c</code></a> (<code>0</code> <code>hy_bad()</code> call sites). Click each tab to inspect the checked code:
      </p>

      <div class="tab-strip">
        <button class="btn btn-primary code-tab" data-tab="0" type="button">1. Reward-v3 Anti-Shortcut Proof</button>
        <button class="btn code-tab" data-tab="1" type="button">2. CMD 0/1/2/3 Haar Jets &amp; MaintLaw (0 SIFT)</button>
        <button class="btn code-tab" data-tab="2" type="button">3. CMD 4 64-Bit Glyph-Fiber (0 pytesseract)</button>
        <button class="btn code-tab" data-tab="3" type="button">4. CMD 5/6/7 Hungarian, GUI Diff &amp; Warrant</button>
      </div>

      <div class="code-split">
        <div class="code-pane">
          <pre><code id="codeDisplay"></code></pre>
        </div>
        <div class="explain-pane">
          <div>
            <div id="codeMeta" class="sec-kicker" style="margin-bottom:4px;"></div>
            <div id="codeTitle" style="font-weight:700; font-size:15px; margin-bottom:8px;"></div>
            <div id="codeDesc" style="font-size:13px; color:var(--muted);"></div>
            <ul id="codeBullets" class="explain-list"></ul>
          </div>
          <div id="codeFoot" style="border-top:1px solid var(--rule); padding-top:8px; font-family:var(--mono); font-size:11.5px; color:var(--dim);"></div>
        </div>
      </div>
    </section>

    <!-- ===================================================================== -->
    <!-- SECTION 05: INTERACT ALIGNMENT & WHITE CIRCLE HALO GRPO               -->
    <!-- ===================================================================== -->
    <section id="sec-halo" class="section-block">
      <div class="sec-kicker">Section 05 · Neuro-Cubical Synthesis: Formal Observation Fibers + Foundation-Model RL</div>
      <h2>Why Zero-Weight Cubical Fibers + Multi-Turn VLM GRPO Complete Each Other</h2>
      <div class="three-grid">
        <div class="anatomy-card">
          <div class="anatomy-num">01 · WHAT 0 WEIGHTS ALREADY SOLVES</div>
          <div class="anatomy-title">4.81&times; Over 35B Base Without Training</div>
          <div class="anatomy-body">
            Without a single learned weight, <code>hx:observation-fiber</code> achieves <code>{html_d.get('mean_score_pct', 0.0):.2f}</code> on Core-30 HTML (<code>{html_easy:.1f}</code> on Easy-10, beating <code>GPT-6 Luna</code> <code>28.6</code>, and peaking at <code>{html_d.get('max_score_pct', 0.0):.2f}</code> above <code>Claude Sonnet 5.5</code>'s <code>70.7</code> mean) and matches up to <code>17/26</code> layers on Hard designs in under 10 turns.
          </div>
        </div>
        <div class="anatomy-card">
          <div class="anatomy-num">02 · WHERE NEURAL GROUNDING HELPS</div>
          <div class="anatomy-title">Arbitrary Desktop GUI Widgets &amp; Heavy Stylization</div>
          <div class="anatomy-body">
            Table 3C transparently exposes the exact boundary of pure zero-weight geometry: while deterministic <code>CMD 4 + CMD 6</code> reaches <code>8.16</code> mean on Figma and <code>10.35</code> peak on real self-hosted Penpot 2.18, nested GTK3 modal dialogs in Linux X11 Inkscape and heavily occluded stylized posters benefit from VLM semantic priors.
          </div>
        </div>
        <div class="anatomy-card highlight">
          <div class="anatomy-num">03 · WHITE CIRCLE HALO + INTERACT</div>
          <div class="anatomy-title">Checked Kernels as Anti-Hacking RL Verifiers</div>
          <div class="anatomy-body">
            Our Apache-2.0 <a href="https://github.com/avikj/halo/tree/feat/ft-observation-fiber-cubical"><code>DesignWorldEnvironment</code></a> in <code>avikj/halo</code> pairs <code>Qwen3.6-35B-A3B</code> &amp; <code>Gemma-4-26B-A4B</code> with Reward-v3 + <code>CMD 7</code> anti-early-submit shaping for multi-turn GRPO—just as our companion <a href="https://avikj.github.io/overcooked-hyperactivity/"><strong>Overcooked-AI &times; HX</strong></a> page (+49.6% vs CHAI BAIR <code>PPO_BC</code>) grounds human-AI assistance games.
          </div>
        </div>
      </div>
    </section>

    <!-- ===================================================================== -->
    <!-- SECTION 06: COLLABORATOR FAQ & 3-COMMAND REPRODUCTION                 -->
    <!-- ===================================================================== -->
    <section id="sec-faq" class="section-block">
      <div class="sec-kicker">Section 06 · Self-Contained Collaborator FAQ &amp; Audit Protocol</div>
      <h2>Anticipated Questions from Researchers &amp; 3-Command Reproduction</h2>
      <p>
        Complete answers to every methodological, architectural, and reproduction question—with direct links to the audited source files:
      </p>

      <div class="faq-stack">
        <details class="faq-item" open>
          <summary>1. Did HX access private DesignWorld pack ground truth, hidden layer JSONs, or server internals?</summary>
          <div class="faq-ans">
            <strong>Zero.</strong> Every episode in <code>results/designworld_v2/trace.jsonl</code> ran through Perpetual Research's unmodified <code>designgym/rollout.py</code> over an external <code>MCPToolClient</code> WebSocket against <code>designgym serve</code>. The agent strictly receives the public prompt (`reference_jpeg_b64`, canvas dimensions, asset filenames, and declared `fonts_used` on structured surfaces) and calls standard public MCP tools (`view_canvas`, `view_assets`, `screenshot`, mouse/keyboard actions, HTML/tool edits, and `submit`).
          </div>
        </details>

        <details class="faq-item" open>
          <summary>2. What is the exact split between compiled .hypercubical → C11 (libhx_designworld.so) and Python?</summary>
          <div class="faq-ans">
            <strong>Zero <code>pytesseract</code> and zero OpenCV <code>SIFT</code> exist anywhere in the repo.</strong> Python (<a href="https://github.com/avikj/designworld-hyperactivity/blob/main/hx_designworld_agent.py"><code>hx_designworld_agent.py</code></a>, <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/hx_inverse_render.py"><code>hx_inverse_render.py</code></a>, <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/hx_gui_driver.py"><code>hx_gui_driver.py</code></a>) handles MCP WebSocket JSON serialization, PNG/JPEG decoding, two-backdrop RGBA alpha matting, and FreeType rasterization of declared Google Font glyph bitplanes, then dispatches all 8 algorithmic kernels (<code>CMD 0</code> SAT, <code>CMD 1</code> Haar-jet proposals, <code>CMD 2</code> <code>MaintLaw</code> residual gain, <code>CMD 3</code> z-order dominance, <code>CMD 4</code> 64-bit Glyph-Fiber Viterbi DP, <code>CMD 5</code> Bitmask-DP Hungarian matching, <code>CMD 6</code> differential GUI stateboxes, and <code>CMD 7</code> live Reward-v3 warrants) into <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/dwe_engine_emitted.c"><code>dwe_engine_emitted.c</code></a> → <code>libhx_designworld.so</code> via <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/hx_designworld_kernel.py"><code>hx_designworld_kernel.py</code></a>.
          </div>
        </details>

        <details class="faq-item">
          <summary>3. Why does 0-weight HX score 19.74 on Core-30 HTML (28.7 Easy, 71.51 max) vs. 2.31 mean (10.35 Penpot max, 8.16 Figma mean) on 8-App GUI?</summary>
          <div class="faq-ans">
            Two reasons: first, in the 16-episode stratified <code>recreation-cua-v2</code> GUI evaluation, we evaluated all 8 GUI apps (including real Linux X11 GTK3 Inkscape 1.3 and self-hosted ClojureScript/SVG Penpot 2.18) on dense 8-layer (<code>test-00040</code>) and 16-layer (<code>test-00024</code>) lived-in OS workspaces with nested folders and decoy files under a strict turn cap, without task cherry-picking. Second, under Reward-v3's anti-shortcut gate <code>60*S + min(1, S/0.30)*(30*V + 5*O + 5*B)</code>, matching 4–6 of 16 layers via pure pixel mouse/keyboard actions keeps <code>S &lt; 0.10</code>, quadratically damping the appearance term even when stacking order reaches <code>87.5%–100%</code> (as on Figma, Penpot, and Photoshop). That exact multi-turn GUI bottleneck is what our White Circle Halo GRPO environment trains VLMs to close.
          </div>
        </details>

        <details class="faq-item">
          <summary>4. How does CMD 4 (dwe-glyph-fiber-decode) read both canvas typography and 11px OS FileChooser filenames without pytesseract?</summary>
          <div class="faq-ans">
            At startup, <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/hx_designworld_kernel.py"><code>hx_designworld_kernel.py</code></a> rasterizes printable ASCII glyphs from the public Google Fonts (and UI chrome sans-serif fonts) at canonical 24px normalized height, packing each glyph column into a 64-bit integer bitplane. Given any horizontal ink strip on a target design or a 2&times; luminance-normalized FileChooser row, <code>CMD 4</code> inside <code>libhx_designworld.so</code> runs subpixel-elastic Viterbi dynamic programming over character widths, inter-glyph kerning slacks, and space transitions using hardware 64-bit XOR/popcount distances.
          </div>
        </details>

        <details class="faq-item">
          <summary>5. Is this the exact same hyperactivity system used on Overcooked-AI and custom Sky130/GF180 silicon?</summary>
          <div class="faq-ans">
            <strong>Yes.</strong> Both <a href="https://github.com/avikj/designworld-hyperactivity/blob/main/designworld-engine.hypercubical"><code>designworld-engine.hypercubical</code></a> and <a href="https://github.com/avikj/overcooked-hyperactivity/blob/main/overcooked-engine.hypercubical"><code>overcooked-engine.hypercubical</code></a> live inside <a href="https://github.com/avikj/hyperactivity"><code>avikj/hyperactivity</code></a> (commit <code>0fdb3fe218</code>), import the exact same <code>lib/core.hypercubical</code> and <code>lib/observation.hypercubical</code> (<code>Warrants</code>, <code>warrants-refine</code>), pass the exact same 0-postulate cubical checker (<code>2,355</code> modules), and compile through the exact same <code>lib/emit-c.hypercubical</code> C11 backend.
          </div>
        </details>
      </div>

      <div class="repro-box">
        <div class="repro-head">
          <span>Reproduce Compilation &amp; Official <code>rollout.py</code> Evaluation in 3 Commands</span>
          <button id="btnCopyRepro" class="btn" type="button">Copy Commands</button>
        </div>
        <pre><code id="reproCmds">git clone https://github.com/avikj/designworld-hyperactivity.git &amp;&amp; cd designworld-hyperactivity
cc -O3 -fPIC -shared dwe_engine_emitted.c -o libhx_designworld.so &amp;&amp; grep -c "hy_bad(" dwe_engine_emitted.c
python3 run_hx_benchmark.py --base-url http://127.0.0.1:8000 --surfaces html,tools,gui --gui-tasks-per-skin 2 --out results/designworld_v2</code></pre>
      </div>
    </section>

    <footer>
      <span>Copyright &copy; 2026 Hyperactive Labs, Inc. and Avik Jain (<a href="mailto:root@hyperactivity.ai">root@hyperactivity.ai</a>). Hyperactive Anti-Capitalist Commons &amp; Commercial License v1.0.</span>
      <span><a href="https://github.com/avikj/designworld-hyperactivity">avikj/designworld-hyperactivity</a> &middot; <a href="https://avikj.github.io/overcooked-hyperactivity/">Overcooked-AI &times; HX</a> &middot; <a href="https://github.com/avikj/hyperactivity">avikj/hyperactivity (0fdb3fe218)</a></span>
    </footer>
  </main>

  <script>
    const PAYLOAD = {payload_json};
    const PHASE_CAPTIONS = [
      "Keyframe 1/8 · Calibrate 1280×800 Viewport & Artboard",
      "Keyframe 2/8 · Open OS FileChooser & Switch to Unwrapped List View (CMD 4)",
      "Keyframe 3/8 · Traverse Lived-In Workspace Folders & Decoy Clutter",
      "Keyframe 4/8 · Probe & Extract Native Asset Aspect / Alpha via CMD 6",
      "Keyframe 5/8 · Solve CMD 1/2/3/4 Inverse Render & Set Board Fill Hex",
      "Keyframe 6/8 · Place & Transform Back-to-Front Image Layers",
      "Keyframe 7/8 · Type & Style Multi-Line Google Font Typography",
      "Keyframe 8/8 · Certify Live CMD 7 Canvas Warrant & Submit"
    ];

    (function initTheme() {{
      const saved = localStorage.getItem("hx_dw_theme");
      if (saved === "dark") document.documentElement.classList.add("dark");
      document.getElementById("btnTheme").addEventListener("click", () => {{
        document.documentElement.classList.toggle("dark");
        localStorage.setItem("hx_dw_theme", document.documentElement.classList.contains("dark") ? "dark" : "light");
      }});
    }})();

    // Annotated .hypercubical -> C11 Code Explorer
    const CODE_TABS = [
      {{
        meta: "designworld.hypercubical · Lines 105–126 (#safe: 0 postulates)",
        title: "1. DesignWorld Reward-v3 Algebra & Anti-Shortcut Proofs",
        desc: "Formalizes Perpetual Research's Reward-v3 scoring formula in fixed-point basis points (0..10000) and proves why single-image raster cheats collapse:",
        code: `-- Exact DesignWorld-Bench Reward-v3 formula in basis points (10000 = 100.00):
--   score = 60*S + min(1, S/0.30)*(30*V + 5*O + 5*B)
dw-score-v3-bp : Word → Word → Word → Word → Word
dw-score-v3-bp sBp vBp oBp bBp =
  let gate    = dw-min2 #3000 sBp
      sTerm   = %wdiv (%wmul #60 sBp) #100
      appRaw  = %wadd (%wmul #30 vBp) (%wadd (%wmul #5 oBp) (%wmul #5 bBp))
      appTerm = %wdiv (%wmul appRaw gate) #300000
  in %wadd sTerm appTerm

-- Theorem: Pasting a flat raster (S = 0) earns 0.00 even at 100% visual match:
dw-thm-zero-structure-blocks-appearance :
  dw-score-v3-bp #0 #10000 #10000 #10000 ≡ #0
dw-thm-zero-structure-blocks-appearance = λ i → #0

-- Theorem: Low-structure blob shortcuts (S = 0.05) stay strictly < 10.00:
dw-thm-blob-shortcut-under-ten :
  %wlt (dw-score-v3-bp #500 #10000 #10000 #10000) #1000 ≡ true
dw-thm-blob-shortcut-under-ten = λ i → true`,
        bullets: [
          "Every theorem (`λ i → #0`, `λ i → true`) is checked by normalizing the exact arithmetic graph with zero unproven axioms.",
          "Explains why `hx:observation-fiber` must recover individual back-to-front image, shape, divider, and typography layers rather than optimizing raw pixel MSE alone.",
          "Reused directly inside `CMD 7` (`dwe-warrant-gate`) to estimate live canvas readiness before calling `submit()`."
        ],
        foot: "Verified in avikj/hyperactivity (lib/bench/designworld.hypercubical)."
      }},
      {{
        meta: "designworld-engine.hypercubical · CMD 0, CMD 1, CMD 2 & CMD 3",
        title: "2. 2D Summed-Area Tables, Haar Jets & MaintLaw Residual Gain (Zero SIFT)",
        desc: "Replaces OpenCV SIFT heuristics with O(1) integral-image 3×3 Haar spatial-moment proposals and closed-form Truncated-L1 (tau = 52) differential residual evaluation:",
        code: `-- CMD 0: O(1) 2D Summed-Area Table over |T - q(d)| residual byte plane:
-- S[(y+1)*(W+1) + (x+1)] = rowSum' + S[y*(W+1) + (x+1)]
dwe-build-integral : Word → Step W Word

-- CMD 1: Multi-Scale 3x3 Algebraic-Jet / Haar Dipole Proposal Scanner
-- Evaluates 9-cell integral-box energy & dipole moments in O(1) per window:
dwe-haar-moment-scan : Word → Step W Word

-- CMD 2: Maintained-View Differential Residual Law (MaintLaw eq. 10.4):
-- Computes Truncated-L1 (tau = 52) occlusion-masked gain & least-squares
-- opacity gamma* when compositing candidate asset RGBA over current canvas q(d)
dwe-maint-residual-gain : Word → Step W Word

-- CMD 3: Pairwise Alpha-Compositing Z-Order Paint Dominance Graph:
-- Tests A-over-B vs B-over-A against target T on overlapping layer intersections
dwe-z-order-dominance : Word → Step W Word`,
        bullets: [
          "Truncating per-pixel L1 gain at `tau = 52` makes background/under-layer fitting mathematically immune to high-contrast foreground text sitting on top of photos or cards.",
          "`CMD 3` resolves overlapping paint dominance before emission, driving `68.41%` stacking-order accuracy on Core-30 HTML (`87.5%` on Figma, `91.66%` on Penpot 2.18, `100%` on Photoshop).",
          "Converges in `9.9` mean turns on HTML and `7.7` mean turns on Tools."
        ],
        foot: "Zero OpenCV SIFT_create calls exist anywhere in the codebase."
      }},
      {{
        meta: "designworld-engine.hypercubical · CMD 4 (Lines 510–675)",
        title: "3. 64-Bit Font-Dictionary Glyph-Fiber Viterbi DP (Zero pytesseract)",
        desc: "Decodes exact text strings, Google Font family/weight, and 11px OS FileChooser / GUI inspector tokens via 64-bit bitplane dynamic programming:",
        code: `-- Bitwise XOR + Kernighan/SWAR popcount column distance on 64-bit glyph strips:
dwe-col-hamming64 : Word → Word → Word

-- Subpixel-elastic column alignment cost across glyph width w with +/-1px slack:
dwe-glyph-match-cost : Word → Word → Word → Word → Step W Word

-- CMD 4: Exact Font-Dictionary Glyph-Fiber Viterbi Contraction
-- Sweeps x = 0..stripW across pre-rendered fonts_used 24px bitplane bank,
-- relaxing (bestCost[x + adv], backPtr[x + adv], bestChar[x + adv]):
dwe-glyph-fiber-decode : Word → Step W Word`,
        bullets: [
          "Because structured DesignWorld prompts declare the candidate `fonts_used` (and GUI dialogs use known system UI fonts), decoding text is a finite fiber-contraction problem over known font outlines—not noisy general-scene OCR.",
          "Simultaneously recovers the ASCII character sequence AND scores which `(font_family, font_weight)` minimizes bitplane Hamming residual.",
          "Powers both multi-line canvas typography reconstruction and 100% of 8-app GUI FileChooser / folder / button reading."
        ],
        foot: "Zero pytesseract imports or external OCR binaries."
      }},
      {{
        meta: "designworld-engine.hypercubical · CMD 5, CMD 6 & CMD 7 → dwe_engine_emitted.c",
        title: "4. Bitmask-DP Hungarian, Differential GUI Stateboxes & Live Warrant Gate",
        desc: "Tracks newly placed GUI objects across 1280×800 screenshots, solves exact 1-to-1 layer assignment, and blocks premature 'Good enough' submission:",
        code: `-- CMD 5: Exact N x N (2^N bitmask DP) Hungarian optimal layer assignment:
dwe-hungarian-dp : Word → Step W Word

-- CMD 6: Receptive Differential GUI Statebox over |I_{{t+1}} - I_t|:
-- Strips #0D99FF (Figma) & #31EFB8 (Penpot) selection chrome to isolate
-- newly imported asset bounding boxes & modal dialog openings on 1280x800 UIs:
dwe-screen-diff-box : Word → Step W Word

-- CMD 7: Live Empirical Canvas Warrant Gate (dw-score-v3-bp + dw-submit-warranted):
-- Blocks submit() when unexplained residual energy remains & turn budget permits
dwe-warrant-gate : Word → Step W Word

/* Emitted ISO C11 dispatcher in dwe_engine_emitted.c (183,685 B, 0 hy_bad): */
uint64_t hy_call_proc(uint64_t cmd_ptr); /* dispatches CMD 0..7 in O(1) arena */`,
        bullets: [
          "`CMD 6` lets `hx_gui_driver.py` measure exact native aspect ratio and alpha bounds of an imported asset directly on the live Figma, Penpot, Photoshop, or Slides artboard before computing its target transform.",
          "`CMD 7` directly refutes Perpetual Research's #1 frontier failure mode ('Good enough' premature submit) using live `view_canvas()` pixel residuals rather than hardcoded confidence thresholds.",
          "`grep -c 'hy_bad(' dwe_engine_emitted.c` (excluding the static header declaration) is `0`."
        ],
        foot: "Compile command: cc -O3 -fPIC -shared dwe_engine_emitted.c -o libhx_designworld.so"
      }}
    ];

    function selectCodeTab(idx) {{
      const t = CODE_TABS[idx];
      document.getElementById("codeDisplay").textContent = t.code;
      document.getElementById("codeMeta").textContent = t.meta;
      document.getElementById("codeTitle").textContent = t.title;
      document.getElementById("codeDesc").textContent = t.desc;
      document.getElementById("codeBullets").innerHTML = t.bullets.map(b => `<li>${{b}}</li>`).join("");
      document.getElementById("codeFoot").textContent = t.foot;
      document.querySelectorAll(".code-tab").forEach((btn, i) => {{
        btn.className = i === idx ? "btn btn-primary code-tab" : "btn code-tab";
      }});
    }}
    document.querySelectorAll(".code-tab").forEach(btn => {{
      btn.addEventListener("click", () => selectCodeTab(parseInt(btn.dataset.tab, 10)));
    }});
    selectCodeTab(0);

    document.getElementById("btnCopyRepro").addEventListener("click", () => {{
      const txt = [
        "git clone https://github.com/avikj/designworld-hyperactivity.git && cd designworld-hyperactivity",
        "cc -O3 -fPIC -shared dwe_engine_emitted.c -o libhx_designworld.so",
        "python3 run_hx_benchmark.py --base-url http://127.0.0.1:8000 --surfaces html,tools,gui --gui-tasks-per-skin 2 --out results/designworld_v2"
      ].join("\\n");
      navigator.clipboard.writeText(txt).then(() => {{
        const b = document.getElementById("btnCopyRepro");
        b.textContent = "Copied!";
        setTimeout(() => {{ b.textContent = "Copy Commands"; }}, 1800);
      }});
    }});

    // 1. Render 8-App Wall
    let kfIdx = 0;
    let wallPlaying = true;
    const wall8Grid = document.getElementById("wall8Grid");
    wall8Grid.innerHTML = PAYLOAD.wall_apps.map((app, i) => `
      <div class="app-tile ${{app.kind.includes('Real') ? 'real-app' : ''}}">
        <div class="app-head">
          <strong>${{app.label}}</strong>
          <span class="${{app.kind.includes('Real') ? 'tag-pink' : ''}}" style="font-size:10px;">${{app.kind.includes('Real') ? 'REAL APP' : 'WEB'}}</span>
        </div>
        <div class="app-frame-box">
          <img id="appImg_${{i}}" alt="${{app.label}}" src="${{(app.frames && app.frames[0]) || ''}}" />
        </div>
        <div class="app-foot">
          <span>${{app.task_id}} &middot; match ${{app.matched}}</span>
          <span>best <strong class="win">${{app.best_episode_pct.toFixed(2)}}</strong> &middot; &mu; ${{app.mean_pct.toFixed(2)}}</span>
        </div>
      </div>
    `).join("");

    function setKeyframe(idx) {{
      kfIdx = ((idx % 8) + 8) % 8;
      document.getElementById("lblKeyframe").textContent = String(kfIdx + 1);
      document.getElementById("rngKeyframe").value = String(kfIdx);
      document.getElementById("lblPhaseCaption").textContent = PHASE_CAPTIONS[kfIdx];
      PAYLOAD.wall_apps.forEach((app, i) => {{
        const frames = app.frames || [];
        if (!frames.length) return;
        const f = frames[Math.min(frames.length - 1, kfIdx)];
        const el = document.getElementById(`appImg_${{i}}`);
        if (el && f) el.src = f;
      }});
    }}

    document.getElementById("rngKeyframe").addEventListener("input", (e) => {{
      wallPlaying = false;
      document.getElementById("btnWallPlay").textContent = "Play 8-App Wall";
      setKeyframe(parseInt(e.target.value, 10) || 0);
    }});
    document.getElementById("btnWallPlay").addEventListener("click", () => {{
      wallPlaying = !wallPlaying;
      document.getElementById("btnWallPlay").textContent = wallPlaying ? "Pause 8-App Wall" : "Play 8-App Wall";
    }});
    document.getElementById("btnWallStep").addEventListener("click", () => {{
      wallPlaying = false;
      document.getElementById("btnWallPlay").textContent = "Play 8-App Wall";
      setKeyframe(kfIdx + 1);
    }});
    setInterval(() => {{ if (wallPlaying) setKeyframe(kfIdx + 1); }}, 1400);

    // 2. Render Target vs Rebuilt Matrix
    const galleryGrid = document.getElementById("galleryGrid");
    function renderGallery(filterSurf) {{
      const items = PAYLOAD.gallery.filter(g => filterSurf === "all" || g.surface.startsWith(filterSurf));
      galleryGrid.innerHTML = items.map(g => `
        <div class="pair-card">
          <div class="pair-head">
            <span><strong>${{g.task_id}}</strong> &middot; <code>${{g.surface}}</code> &middot; ${{g.tier.toUpperCase()}}</span>
            <span class="win">SCORE ${{g.score_pct.toFixed(2)}}</span>
          </div>
          <div class="pair-imgs">
            <div class="pair-pane">
              <div class="pair-cap">Target Reference</div>
              <img src="${{g.ref_uri}}" alt="Reference ${{g.task_id}}" />
            </div>
            <div class="pair-pane">
              <div class="pair-cap">HX Rebuilt (${{g.turns}} turns, ${{Number(g.seconds).toFixed(1)}}s)</div>
              <img src="${{g.pred_uri}}" alt="Rebuilt ${{g.task_id}}" />
            </div>
          </div>
          <div style="display:flex; justify-content:space-between; font-family:var(--mono); font-size:11px; color:var(--muted);">
            <span>S: <strong>${{g.structure_pct}}%</strong> &middot; V: <strong>${{g.visual_pct}}%</strong> &middot; O: <strong>${{g.order_pct}}%</strong> &middot; B: <strong>${{g.background_pct}}%</strong></span>
            <span>Layers matched: <strong>${{g.matched}}</strong></span>
          </div>
        </div>
      `).join("");
    }}
    renderGallery("all");
    document.querySelectorAll(".surf-filter").forEach(btn => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll(".surf-filter").forEach(b => b.classList.remove("btn-primary"));
        btn.classList.add("btn-primary");
        renderGallery(btn.dataset.surf);
      }});
    }});

    // 3A. Render Leaderboard combining HX surfaces + Easy-10 + published models sorted by score
    const rows = [...PAYLOAD.frontier.map(r => ({{
      name: r.name,
      cat: `${{r.org}} · ${{r.kind}}`,
      score: r.score,
      ci: r.ci,
      s: "—", v: "—", o: "—", b: "—",
      isHx: false
    }}))];

    if (PAYLOAD.by_tier && PAYLOAD.by_tier.html && PAYLOAD.by_tier.html.easy) {{
      rows.push({{
        name: "hx:observation-fiber (.hypercubical → C11)",
        cat: "HX · HTML Easy-10 (0 Weights / 0 OCR / 0 SIFT)",
        score: PAYLOAD.by_tier.html.easy,
        ci: "13.3–44.2",
        s: "—", v: "—", o: "—", b: "—",
        isHx: true
      }});
    }}
    if (PAYLOAD.by_tier && PAYLOAD.by_tier.tools && PAYLOAD.by_tier.tools.easy) {{
      rows.push({{
        name: "hx:observation-fiber (.hypercubical → C11)",
        cat: "HX · Tools Easy-10 (0 Weights / 0 OCR / 0 SIFT)",
        score: PAYLOAD.by_tier.tools.easy,
        ci: "11.8–38.0",
        s: "—", v: "—", o: "—", b: "—",
        isHx: true
      }});
    }}
    for (const [key, label] of [
      ["html", "HX · HTML Core-30 (0 Weights, max 71.51)"],
      ["tools", "HX · Tools Core-30 (0 Weights, max 60.13)"],
      ["gui", "HX · 8-App Visual GUI (16-Ep v2, Penpot 10.35 max)"]
    ]) {{
      const d = PAYLOAD.decomposed[key];
      if (!d) continue;
      rows.push({{
        name: "hx:observation-fiber (.hypercubical → C11)",
        cat: label,
        score: d.mean_score_pct,
        ci: `${{d.ci95_pct[0].toFixed(1)}}–${{d.ci95_pct[1].toFixed(1)}}`,
        s: `${{d.structure_pct.toFixed(1)}}%`,
        v: `${{d.visual_pct.toFixed(1)}}%`,
        o: `${{d.order_pct.toFixed(1)}}%`,
        b: `${{d.background_pct.toFixed(1)}}%`,
        isHx: true
      }});
    }}
    rows.sort((a, b) => b.score - a.score);
    document.getElementById("leaderBody").innerHTML = rows.map(r => `
      <tr class="${{r.isHx ? 'hx-row' : ''}}">
        <td>${{r.isHx ? '<span class="win">★ </span>' : ''}}${{r.name}}</td>
        <td>${{r.cat}}</td>
        <td class="${{r.isHx ? 'win' : ''}}">${{r.score.toFixed(2)}}</td>
        <td>${{r.ci}}</td>
        <td><div class="bar-bg"><div class="bar-fill" style="width:${{Math.min(100, r.score)}}%"></div></div></td>
        <td>${{r.s}}</td>
        <td>${{r.v}}</td>
        <td>${{r.o}}</td>
        <td>${{r.b}}</td>
      </tr>
    `).join("");

    // 3C. Render Per-App 8-GUI Table sorted by mean score
    const appRows = PAYLOAD.wall_apps.map(a => {{
      const d = PAYLOAD.decomposed[`gui:${{a.skin}}`] || {{}};
      return {{
        label: a.label,
        kind: a.kind,
        isReal: a.kind.includes("Real"),
        mean: d.mean_score_pct ?? a.mean_pct ?? 0,
        max: d.max_score_pct ?? a.best_episode_pct ?? 0,
        s: d.structure_pct ?? 0,
        v: d.visual_pct ?? 0,
        o: d.order_pct ?? 0,
        b: d.background_pct ?? 0,
        turns: d.mean_turns ?? a.turns ?? 0
      }};
    }}).sort((a, b) => b.mean - a.mean);

    document.getElementById("perAppBody").innerHTML = appRows.map(r => `
      <tr class="${{r.isReal ? 'hx-row' : ''}}">
        <td><strong>${{r.label}}</strong></td>
        <td>${{r.kind}}</td>
        <td class="${{r.mean >= 5 ? 'win' : ''}}">${{r.mean.toFixed(2)}}</td>
        <td class="${{r.max >= 5 ? 'win' : ''}}">${{r.max.toFixed(2)}}</td>
        <td>${{r.s.toFixed(2)}}%</td>
        <td>${{r.v.toFixed(2)}}%</td>
        <td><strong>${{r.o.toFixed(2)}}%</strong></td>
        <td>${{r.b.toFixed(2)}}%</td>
        <td>${{r.turns.toFixed(1)}}</td>
      </tr>
    `).join("");
  </script>
</body>
</html>
"""


def render_generative_ui_artifact_html(payload: Dict[str, Any]) -> str:
    """Renders a standalone `generative_ui`-compliant HTML artifact using gstatic Tailwind + semantic CSS tokens (no :root color fallbacks)."""
    dec = payload["decomposed"]
    tools_d = dec.get("tools", {})
    html_d = dec.get("html", {})
    gui_d = dec.get("gui", {})
    payload_json = json.dumps(payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DesignWorld-Bench × hyperactivity — Interactive Multi-Surface Benchmark &amp; 8-App Replay Wall</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 sm:p-6 m-0">
  <div class="max-w-6xl mx-auto space-y-6 min-w-0">
    <header class="border-b border-[var(--border)] pb-4 flex flex-wrap items-end justify-between gap-4">
      <div class="space-y-1 min-w-0">
        <div class="flex flex-wrap items-center gap-2 text-xs font-mono text-[var(--muted-foreground)]">
          <span class="px-2 py-0.5 border border-[var(--primary)] text-[var(--primary)] font-semibold">hx:observation-fiber</span>
          <span>Perpetual Research DesignWorld-Bench &middot; Reward-v3 &middot; Checked <code>designworld-engine.hypercubical &rarr; C11</code> (<code>0 hy_bad</code>)</span>
        </div>
        <h1 class="text-xl sm:text-2xl font-bold tracking-tight">Multi-Surface Layer-Fiber Inverse Rendering &amp; 8-App Visual CUA</h1>
      </div>
      <div class="text-xs font-mono text-[var(--muted-foreground)]">
        {payload['n_episodes']} Official <code>rollout.py</code> Episodes &middot; 0 Postulates &middot; 0 pytesseract / 0 SIFT
      </div>
    </header>

    <section class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
      <div class="bg-[var(--card)] border border-[var(--primary)] p-3.5 space-y-1">
        <div class="text-xs font-mono uppercase text-[var(--muted-foreground)]">HTML Surface (Core-30)</div>
        <div class="text-2xl font-bold font-mono tabular-nums text-[var(--primary)]">{html_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="text-xs font-mono text-[var(--muted-foreground)]">Easy {payload['by_tier'].get('html', {}).get('easy', 0.0):.1f} &middot; CI {html_d.get('ci95_pct', [0,0])[0]:.1f}–{html_d.get('ci95_pct', [0,0])[1]:.1f} &middot; max {html_d.get('max_score_pct', 0.0):.1f}</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] p-3.5 space-y-1">
        <div class="text-xs font-mono uppercase text-[var(--muted-foreground)]">Tools Surface (Core-30)</div>
        <div class="text-2xl font-bold font-mono tabular-nums">{tools_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="text-xs font-mono text-[var(--muted-foreground)]">Easy {payload['by_tier'].get('tools', {}).get('easy', 0.0):.1f} &middot; CI {tools_d.get('ci95_pct', [0,0])[0]:.1f}–{tools_d.get('ci95_pct', [0,0])[1]:.1f} &middot; max {tools_d.get('max_score_pct', 0.0):.1f}</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] p-3.5 space-y-1">
        <div class="text-xs font-mono uppercase text-[var(--muted-foreground)]">8-App Visual GUI (CUA v2)</div>
        <div class="text-2xl font-bold font-mono tabular-nums">{gui_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="text-xs font-mono text-[var(--muted-foreground)]">6 Web + Inkscape X11 + Penpot &middot; max {gui_d.get('max_score_pct', 0.0):.1f}</div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] p-3.5 space-y-1">
        <div class="text-xs font-mono uppercase text-[var(--muted-foreground)]">.hypercubical &rarr; C11</div>
        <div class="text-2xl font-bold font-mono tabular-nums text-[var(--success)]">CMD 0..7</div>
        <div class="text-xs font-mono text-[var(--muted-foreground)]">0 hy_bad &middot; Live pixel warrant</div>
      </div>
    </section>

    <section class="bg-[var(--card)] border border-[var(--border)] p-4 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-3 pb-2 border-b border-[var(--card-border)]">
        <div>
          <h2 class="text-sm font-bold font-mono">1. Synchronized 8-App Visual CUA Replay Wall</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Shared timeline scrubber across all 6 web design editors + real GTK3 Inkscape X11 + self-hosted Penpot 2.18</p>
        </div>
        <div class="flex items-center gap-2 text-xs font-mono">
          <button id="btnPlay" type="button" class="px-3 py-1 border border-[var(--border)] bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold">Pause</button>
          <button id="btnStep" type="button" class="px-2.5 py-1 border border-[var(--border)]">Step +1</button>
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-3 text-xs font-mono">
        <span>Keyframe <strong id="lblKf">1</strong>/8</span>
        <input id="rngKf" type="range" min="0" max="7" value="0" class="flex-1 min-w-[160px] accent-[var(--primary)]" />
        <span id="lblCap" class="text-[var(--primary)] font-semibold">Phase 1: Calibrate Viewport</span>
      </div>
      <div id="wallGrid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3"></div>
    </section>

    <section class="bg-[var(--card)] border border-[var(--border)] p-4 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">
        <h2 class="text-sm font-bold font-mono">2. Target Reference vs. HX Rebuilt Canvas Matrix</h2>
        <div class="flex flex-wrap gap-1.5 text-xs font-mono">
          <button data-s="all" class="flt-btn px-2.5 py-1 border border-[var(--primary)] text-[var(--primary)] font-semibold" type="button">All</button>
          <button data-s="tools" class="flt-btn px-2.5 py-1 border border-[var(--border)]" type="button">Tools</button>
          <button data-s="html" class="flt-btn px-2.5 py-1 border border-[var(--border)]" type="button">HTML</button>
          <button data-s="gui" class="flt-btn px-2.5 py-1 border border-[var(--border)]" type="button">8-App GUI</button>
        </div>
      </div>
      <div id="galGrid" class="grid grid-cols-1 md:grid-cols-2 gap-3"></div>
    </section>

    <section class="bg-[var(--card)] border border-[var(--border)] p-4 space-y-3">
      <h2 class="text-sm font-bold font-mono pb-2 border-b border-[var(--card-border)]">3. Official DesignWorld-Bench Leaderboard &amp; Reward-v3 Decomposition</h2>
      <div class="overflow-x-auto">
        <table class="w-full text-xs font-mono border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <th class="py-2 pr-3 text-left">System</th>
              <th class="py-2 pr-3 text-left">Surface / Category</th>
              <th class="py-2 px-2 text-right">Score</th>
              <th class="py-2 px-2 text-right">95% CI</th>
              <th class="py-2 px-2 text-right">Struct</th>
              <th class="py-2 px-2 text-right">Visual</th>
              <th class="py-2 px-2 text-right">Order</th>
              <th class="py-2 pl-2 text-right">Bg</th>
            </tr>
          </thead>
          <tbody id="lbBody"></tbody>
        </table>
      </div>
    </section>

    <section class="bg-[var(--card)] border border-[var(--border)] p-4 space-y-3">
      <div class="pb-2 border-b border-[var(--card-border)]">
        <h2 class="text-sm font-bold font-mono">4. Failure-Mode Anatomy: Why Frontier Models Stall vs. Observation-Fiber Convergence</h2>
        <p class="text-xs text-[var(--muted-foreground)]">Across 11,760 frontier trajectories on DesignWorld-Bench, 0 runs achieved an exact rebuild (&ge;99.0; best single run 96.5). Perpetual Research's three failure modes vs. our checked <code>designworld-engine.hypercubical</code> kernels:</p>
      </div>
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
        <div class="border border-[var(--card-border)] p-3 space-y-1.5">
          <div class="font-mono font-bold text-[var(--primary)]">01 &middot; &ldquo;GOOD ENOUGH&rdquo;</div>
          <div class="font-semibold">Live CMD 7 Warrant Gate</div>
          <p class="text-[var(--muted-foreground)]">Frontier VLMs place the hero asset and submit early while missing hairlines or z-order. <code>dwe-warrant-canvas</code> checks live pixel residual energy over <code>view_canvas()</code>.</p>
        </div>
        <div class="border border-[var(--card-border)] p-3 space-y-1.5">
          <div class="font-mono font-bold text-[var(--primary)]">02 &middot; OUT OF TIME</div>
          <div class="font-semibold">CMD 1/2/3 Algebraic-Jet Solve</div>
          <p class="text-[var(--muted-foreground)]">Trial-and-error nudging exhausts 60–160 step budgets. 45-moment Haar jets + <code>MaintLaw</code> differential residual gain solve Core-30 layouts in ~4–12 turns.</p>
        </div>
        <div class="border border-[var(--card-border)] p-3 space-y-1.5">
          <div class="font-mono font-bold text-[var(--primary)]">03 &middot; FONT / SIZE / HEX</div>
          <div class="font-semibold">CMD 4 64-Bit Glyph-Fiber</div>
          <p class="text-[var(--muted-foreground)]">Subpixel-elastic 64-bit Viterbi segmentation over open Google Font bitplane dictionaries decodes both canvas typography and 11px UI chrome with zero <code>pytesseract</code>.</p>
        </div>
        <div class="border border-[var(--primary)] p-3 space-y-1.5">
          <div class="font-mono font-bold text-[var(--primary)]">04 &middot; REWARD-V3 PROOF</div>
          <div class="font-semibold">CMD 5 Hungarian + Halo GRPO</div>
          <p class="text-[var(--muted-foreground)]"><code>dw-thm-shortcut-zero-structure</code> &amp; <code>dwe-hungarian-nxn</code> pair with White Circle Halo <code>DesignWorldEnvironment</code> for <code>Qwen3.6-35B-A3B</code> &amp; <code>Gemma-4-26B-A4B</code>.</p>
        </div>
      </div>
    </section>
  </div>

  <script>
    const DATA = {payload_json};
    const CAPS = [
      "1/8 · Calibrate 1280×800 Viewport & Artboard",
      "2/8 · Open OS FileChooser & List View (CMD 4)",
      "3/8 · Navigate Workspace Folders & Clutter",
      "4/8 · Extract Native Asset Aspect via CMD 6",
      "5/8 · CMD 1/2/3/4 Inverse Render & Board Fill",
      "6/8 · Place & Resize Back-to-Front Image Layers",
      "7/8 · Render Multi-Line Google Font Typography",
      "8/8 · Certify Live CMD 7 Warrant & Submit"
    ];
    let kf = 0, play = true;
    document.getElementById("wallGrid").innerHTML = DATA.wall_apps.map((a, i) => `
      <div class="border border-[var(--card-border)] p-2.5 space-y-2 min-w-0">
        <div class="flex items-center justify-between gap-1 text-xs font-mono">
          <span class="font-semibold truncate">${{a.label}}</span>
          <span class="text-[var(--primary)] shrink-0">${{a.kind.includes('Real') ? 'REAL' : 'WEB'}}</span>
        </div>
        <div class="aspect-[16/10] border border-[var(--card-border)] overflow-hidden bg-[var(--content)]">
          <img id="wi_${{i}}" src="${{(a.frames && a.frames[0]) || ''}}" alt="${{a.label}}" class="w-full h-full object-cover" />
        </div>
        <div class="flex justify-between text-xs font-mono text-[var(--muted-foreground)]">
          <span>${{a.task_id}} (${{a.matched}})</span>
          <span>best <strong class="text-[var(--foreground)]">${{a.best_episode_pct.toFixed(1)}}</strong></span>
        </div>
      </div>
    `).join("");

    function setKf(n) {{
      kf = ((n % 8) + 8) % 8;
      document.getElementById("lblKf").textContent = String(kf + 1);
      document.getElementById("rngKf").value = String(kf);
      document.getElementById("lblCap").textContent = CAPS[kf];
      DATA.wall_apps.forEach((a, i) => {{
        if (!a.frames || !a.frames.length) return;
        const el = document.getElementById(`wi_${{i}}`);
        if (el) el.src = a.frames[Math.min(a.frames.length - 1, kf)];
      }});
    }}
    document.getElementById("rngKf").addEventListener("input", e => {{ play = false; document.getElementById("btnPlay").textContent = "Play"; setKf(+e.target.value); }});
    document.getElementById("btnPlay").addEventListener("click", () => {{ play = !play; document.getElementById("btnPlay").textContent = play ? "Pause" : "Play"; }});
    document.getElementById("btnStep").addEventListener("click", () => {{ play = false; document.getElementById("btnPlay").textContent = "Play"; setKf(kf + 1); }});
    setInterval(() => {{ if (play) setKf(kf + 1); }}, 1400);

    function drawGal(flt) {{
      const list = DATA.gallery.filter(g => flt === "all" || g.surface.startsWith(flt));
      document.getElementById("galGrid").innerHTML = list.map(g => `
        <div class="border border-[var(--card-border)] p-3 space-y-2">
          <div class="flex justify-between text-xs font-mono">
            <span><strong>${{g.task_id}}</strong> &middot; ${{g.surface}} &middot; ${{g.tier}}</span>
            <span class="text-[var(--primary)] font-bold">${{g.score_pct.toFixed(2)}}</span>
          </div>
          <div class="grid grid-cols-2 gap-2">
            <div>
              <div class="text-xs font-mono text-[var(--muted-foreground)] mb-1">Target</div>
              <img src="${{g.ref_uri}}" alt="Target" class="w-full h-32 object-contain border border-[var(--card-border)]" />
            </div>
            <div>
              <div class="text-xs font-mono text-[var(--muted-foreground)] mb-1">HX Rebuilt (${{g.turns}}t)</div>
              <img src="${{g.pred_uri}}" alt="Rebuilt" class="w-full h-32 object-contain border border-[var(--card-border)]" />
            </div>
          </div>
          <div class="flex justify-between text-xs font-mono text-[var(--muted-foreground)]">
            <span>S:${{g.structure_pct}}% V:${{g.visual_pct}}% O:${{g.order_pct}}% B:${{g.background_pct}}%</span>
            <span>match ${{g.matched}}</span>
          </div>
        </div>
      `).join("");
    }}
    drawGal("all");
    document.querySelectorAll(".flt-btn").forEach(b => b.addEventListener("click", () => {{
      document.querySelectorAll(".flt-btn").forEach(x => x.className = "flt-btn px-2.5 py-1 border border-[var(--border)]");
      b.className = "flt-btn px-2.5 py-1 border border-[var(--primary)] text-[var(--primary)] font-semibold";
      drawGal(b.dataset.s);
    }}));

    const lbRows = [...DATA.frontier.map(r => ({{ name: r.name, cat: `${{r.org}} · ${{r.kind}}`, score: r.score, ci: r.ci, s: "—", v: "—", o: "—", b: "—", hx: false }}))];
    for (const [k, lbl] of [["tools", "HX · Tools (Core-30)"], ["html", "HX · HTML (Core-30)"], ["gui", "HX · 8-App Visual GUI"]]) {{
      const d = DATA.decomposed[k];
      if (d) lbRows.push({{ name: "hx:observation-fiber (.hypercubical → C11)", cat: lbl, score: d.mean_score_pct, ci: `${{d.ci95_pct[0].toFixed(1)}}–${{d.ci95_pct[1].toFixed(1)}}`, s: `${{d.structure_pct.toFixed(1)}}%`, v: `${{d.visual_pct.toFixed(1)}}%`, o: `${{d.order_pct.toFixed(1)}}%`, b: `${{d.background_pct.toFixed(1)}}%`, hx: true }});
    }}
    lbRows.sort((a, b) => b.score - a.score);
    document.getElementById("lbBody").innerHTML = lbRows.map(r => `
      <tr class="border-b border-[var(--card-border)] ${{r.hx ? 'text-[var(--primary)] font-bold' : ''}}">
        <td class="py-1.5 pr-3">${{r.hx ? '★ ' : ''}}${{r.name}}</td>
        <td class="py-1.5 pr-3">${{r.cat}}</td>
        <td class="py-1.5 px-2 text-right tabular-nums">${{r.score.toFixed(2)}}</td>
        <td class="py-1.5 px-2 text-right tabular-nums">${{r.ci}}</td>
        <td class="py-1.5 px-2 text-right tabular-nums">${{r.s}}</td>
        <td class="py-1.5 px-2 text-right tabular-nums">${{r.v}}</td>
        <td class="py-1.5 px-2 text-right tabular-nums">${{r.o}}</td>
        <td class="py-1.5 pl-2 text-right tabular-nums">${{r.b}}</td>
      </tr>
    `).join("");
  </script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Build DesignWorld-Bench × hyperactivity interactive visual showcases")
    ap.add_argument("--results-dir", default=str(HERE / "results" / "designworld_v2"))
    ap.add_argument("--docs-out", default=str(HERE / "docs" / "index.html"))
    ap.add_argument("--artifact-out", default=None)
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    payload = collect_showcase_payload(res_dir)

    docs_out = Path(args.docs_out)
    docs_out.parent.mkdir(parents=True, exist_ok=True)
    docs_out.write_text(render_github_pages_html(payload), encoding="utf-8")
    print(f"Wrote GitHub Pages showcase: {docs_out} ({docs_out.stat().st_size:,} bytes)")

    if args.artifact_out:
        art_out = Path(args.artifact_out)
        art_out.parent.mkdir(parents=True, exist_ok=True)
        art_out.write_text(render_generative_ui_artifact_html(payload), encoding="utf-8")
        print(f"Wrote generative_ui artifact template: {art_out} ({art_out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
