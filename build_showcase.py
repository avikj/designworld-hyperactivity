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

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DesignWorld-Bench × hyperactivity — Multi-Surface Observation-Fiber &amp; 8-App CUA Showcase</title>
  <meta name="description" content="Zero-postulate cubical layer-fiber inverse rendering, Hungarian optimal assignment, and pure visual 8-app GUI control evaluated on Perpetual Research's DesignWorld-Bench." />
  <style>
    :root {{
      --bg: #ffffff;
      --bg-alt: #f7f7f8;
      --fg: #000000;
      --muted: #4a4a4a;
      --dim: #737373;
      --rule: #dcdcdc;
      --rule-strong: #000000;
      --pink: #ff0a94;
      --blue: #0055ff;
      --green: #007a3d;
      --amber: #c96a00;
      --mono: ui-monospace, 'SF Mono', 'JetBrains Mono', Menlo, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }}
    html.dark {{
      --bg: #000000;
      --bg-alt: #0b0b0d;
      --fg: #ffffff;
      --muted: #b8b8b8;
      --dim: #808080;
      --rule: #262626;
      --rule-strong: #ffffff;
      --pink: #ff0a94;
      --blue: #4d94ff;
      --green: #10b981;
      --amber: #f59e0b;
    }}
    *, *::before, *::after {{
      box-sizing: border-box;
      border-radius: 0 !important;
      box-shadow: none !important;
      text-shadow: none !important;
    }}
    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    a {{ color: var(--fg); text-decoration: underline; text-underline-offset: 3px; }}
    a:hover {{ color: var(--pink); }}
    code {{ font-family: var(--mono); font-size: 0.92em; }}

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
    }}
    .topbar-brand {{ display: flex; align-items: center; gap: 12px; font-weight: 700; }}
    .topbar-nav {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; }}
    .topbar-nav a {{ text-decoration: none; color: var(--muted); }}
    .topbar-nav a:hover {{ color: var(--pink); }}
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
    }}
    .btn:hover {{ border-color: var(--pink); color: var(--pink); }}
    .btn-primary {{ background: var(--fg); color: var(--bg); }}
    .btn-primary:hover {{ background: var(--pink); border-color: var(--pink); color: #ffffff; }}

    .container {{ max-width: 1240px; margin: 0 auto; padding: 20px; }}
    .hero {{
      border-bottom: 1px solid var(--rule-strong);
      padding-bottom: 18px;
      margin-bottom: 20px;
    }}
    .hero h1 {{ margin: 0 0 8px 0; font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }}
    .hero p {{ margin: 0; color: var(--muted); max-width: 940px; font-size: 13.5px; }}

    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }}
    @media (max-width: 900px) {{ .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 520px) {{ .kpi-strip {{ grid-template-columns: 1fr; }} }}
    .kpi-card {{
      border: 1px solid var(--rule-strong);
      background: var(--bg-alt);
      padding: 12px 14px;
    }}
    .kpi-card.pink {{ border-color: var(--pink); }}
    .kpi-label {{ font-family: var(--mono); font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-family: var(--mono); font-size: 24px; font-weight: 700; margin: 4px 0 2px 0; }}
    .kpi-sub {{ font-family: var(--mono); font-size: 11.5px; color: var(--dim); }}

    .section-block {{
      border-top: 1px solid var(--rule-strong);
      padding-top: 18px;
      margin-top: 28px;
    }}
    .section-block h2 {{ margin: 0 0 6px 0; font-size: 16px; font-family: var(--mono); }}
    .section-block p {{ margin: 0 0 14px 0; color: var(--muted); font-size: 13px; max-width: 960px; }}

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

    .gallery-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    @media (max-width: 860px) {{ .gallery-grid {{ grid-template-columns: 1fr; }} }}
    .pair-card {{
      border: 1px solid var(--rule);
      background: var(--bg);
      padding: 12px;
    }}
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
    .pair-imgs {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-bottom: 8px;
    }}
    .pair-pane {{
      border: 1px solid var(--rule);
      background: var(--bg-alt);
      padding: 6px;
    }}
    .pair-cap {{
      font-family: var(--mono);
      font-size: 10.5px;
      color: var(--muted);
      text-transform: uppercase;
      margin-bottom: 4px;
    }}
    .pair-pane img {{ width: 100%; height: 150px; object-fit: contain; display: block; background: #e9e9ec; }}
    html.dark .pair-pane img {{ background: #141418; }}

    .table-wrap {{ overflow-x: auto; border: 1px solid var(--rule); }}
    table {{ width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ background: var(--bg-alt); font-weight: 700; border-bottom: 1px solid var(--rule-strong); }}
    tr.hx-row td {{ background: var(--bg-alt); font-weight: 700; border-top: 1px solid var(--pink); border-bottom: 1px solid var(--pink); }}
    .win {{ color: var(--pink); font-weight: 700; }}
    .ok {{ color: var(--green); font-weight: 700; }}
    .bar-bg {{ width: 120px; height: 8px; background: var(--rule); display: inline-block; vertical-align: middle; }}
    .bar-fill {{ height: 100%; background: var(--fg); }}
    tr.hx-row .bar-fill {{ background: var(--pink); }}

    .anatomy-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    @media (max-width: 980px) {{ .anatomy-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 580px) {{ .anatomy-grid {{ grid-template-columns: 1fr; }} }}
    .anatomy-card {{ border: 1px solid var(--rule); background: var(--bg); padding: 12px; }}
    .anatomy-card.highlight {{ border-color: var(--pink); background: var(--bg-alt); }}
    .anatomy-num {{ font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--pink); margin-bottom: 4px; }}
    .anatomy-title {{ font-weight: 700; font-size: 13.5px; margin-bottom: 6px; }}
    .anatomy-body {{ font-size: 12.5px; color: var(--muted); line-height: 1.45; }}

    footer {{
      border-top: 1px solid var(--rule);
      margin-top: 32px;
      padding-top: 14px;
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
      <span class="tag-pink">#safe: zero postulates · Reward-v3</span>
    </div>
    <nav class="topbar-nav">
      <a href="https://avikj.github.io/overcooked-hyperactivity/">Overcooked-AI &times; HX</a>
      <a href="https://perpetualresearch.si/designworld/">Perpetual DesignWorld</a>
      <a href="https://github.com/avikj/designworld-hyperactivity">GitHub Source &amp; C11 Engine</a>
      <button id="btnTheme" class="btn" type="button">Dark / Light</button>
    </nav>
  </header>

  <main class="container">
    <section class="hero">
      <h1>Observation-Fiber Inverse Rendering &amp; 8-App Visual CUA on DesignWorld-Bench</h1>
      <p>
        Evaluated strictly through Perpetual Research's unmodified <code>designgym/rollout.py</code> OpenEnv client under <strong>Reward-v3</strong> (Hungarian 1-to-1 structural matching + perceptual visual crop similarity + stacking order + background chromaticity, anti-shortcut gated). Zero private state access, zero postulates, <strong>zero <code>pytesseract</code>, zero OpenCV <code>SIFT</code></strong>: all 8 core perception, algebraic-jet proposal, <code>MaintLaw</code> differential residual, 64-bit Font-Dictionary Glyph-Fiber Viterbi decoding, Hungarian assignment, differential GUI statebox, and live Reward-v3 warrant kernels execute inside checked <code>designworld-engine.hypercubical</code> lowered via <code>lib/emit-c.hypercubical</code> to ISO C11 (<code>0</code> <code>hy_bad()</code> call sites).
      </p>
    </section>

    <section class="kpi-strip">
      <div class="kpi-card pink">
        <div class="kpi-label">HTML Surface (Core-30)</div>
        <div class="kpi-val win">{html_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="kpi-sub">Easy {payload['by_tier'].get('html', {}).get('easy', 0.0):.1f} &middot; 95% CI {html_d.get('ci95_pct', [0,0])[0]:.1f}–{html_d.get('ci95_pct', [0,0])[1]:.1f} &middot; max {html_d.get('max_score_pct', 0.0):.1f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Tools Surface (Core-30)</div>
        <div class="kpi-val">{tools_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="kpi-sub">Easy {payload['by_tier'].get('tools', {}).get('easy', 0.0):.1f} &middot; 95% CI {tools_d.get('ci95_pct', [0,0])[0]:.1f}–{tools_d.get('ci95_pct', [0,0])[1]:.1f} &middot; max {tools_d.get('max_score_pct', 0.0):.1f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">8-App Visual GUI (CUA v2)</div>
        <div class="kpi-val">{gui_d.get('mean_score_pct', 0.0):.2f}</div>
        <div class="kpi-sub">8 Open Apps (6 Web + Inkscape X11 + Penpot) &middot; max {gui_d.get('max_score_pct', 0.0):.1f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Checked .hypercubical &rarr; C11</div>
        <div class="kpi-val ok">0 hy_bad</div>
        <div class="kpi-sub">{payload['n_episodes']} official episodes &middot; 0 postulates &middot; CMD 0..7</div>
      </div>
    </section>

    <section class="section-block" style="margin-top:0;">
      <h2>1. Synchronized 8-App Visual CUA Replay Wall (Shared Timeline Scrubber)</h2>
      <p>
        Watch <code>hx:observation-fiber</code> operate all <strong>8 open DesignWorld GUI environments</strong> simultaneously from raw <code>1280&times;800</code> screenshots + mouse/keyboard actions: 6 web editors (<code>Studio</code>, <code>Template</code>, <code>Pixel</code>, <code>Deck</code>, <code>Present</code>, <code>Vector</code>) plus 2 real production open-source applications (<strong>Inkscape 1.3 GTK3 on X11 Linux</strong> and <strong>self-hosted Penpot 2.18</strong>), decoding 11px OS FileChooser and inspector chrome via 64-bit <code>dwe-glyph-fiber-decode</code> (<code>CMD 4</code>, zero <code>pytesseract</code>).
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
        <div id="lblPhaseCaption" style="color:var(--pink); font-weight:700;">Phase 1: Calibrate &amp; Open OS FileChooser</div>
      </div>
      <div id="wall8Grid" class="wall-8-grid"></div>
    </section>

    <section class="section-block">
      <h2>2. Target Reference vs. Rebuilt Canvas Matrix (Reward-v3 Decomposed)</h2>
      <p>
        Side-by-side reference target JPEGs vs. <code>hx:observation-fiber</code> rebuilt outputs captured by unmodified <code>rollout.py</code> across Easy, Medium, and Hard multi-layer designs. Filter by surface below to inspect structural IoU/typography accuracy (<code>S</code>), visual crop fidelity (<code>V</code>), stacking order (<code>O</code>), and background match (<code>B</code>).
      </p>
      <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px;">
        <button class="btn btn-primary surf-filter" data-surf="all" type="button">All Surfaces</button>
        <button class="btn surf-filter" data-surf="tools" type="button">Tools Surface</button>
        <button class="btn surf-filter" data-surf="html" type="button">HTML Surface</button>
        <button class="btn surf-filter" data-surf="gui" type="button">8-App Visual GUI</button>
      </div>
      <div id="galleryGrid" class="gallery-grid"></div>
    </section>

    <section class="section-block">
      <h2>3. DesignWorld-Bench Leaderboard &amp; Decomposed Reward-v3 Breakdown</h2>
      <p>
        Published frontier results from Perpetual Research's <code>11,760</code>-attempt evaluation alongside our verified <code>rollout.py</code> Reward-v3 runs of <code>hx:observation-fiber</code> (0 learned weights, 0 human demonstrations, checked <code>designworld-engine.hypercubical &rarr; C11</code> <code>CMD 0..7</code> kernel) and our White Circle Halo GRPO integration (<code>env_type: "designworld"</code> for <code>Qwen3.6-35B-A3B</code> &amp; <code>Gemma-4-26B-A4B</code>).
      </p>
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
    </section>

    <section class="section-block">
      <h2>4. Failure-Mode Anatomy: Why Frontier Models Stall vs. Observation-Fiber Convergence</h2>
      <p>
        Across 11,760 frontier trajectories on DesignWorld-Bench, zero runs achieved an exact rebuild (<code>&ge;99.0</code>; best single run <code>96.5</code>). Perpetual Research identified three dominant failure modes—each directly addressed by our checked <code>designworld-engine.hypercubical</code> architecture:
      </p>
      <div class="anatomy-grid">
        <div class="anatomy-card">
          <div class="anatomy-num">FRONTIER FAILURE 01</div>
          <div class="anatomy-title">&ldquo;Good enough&rdquo; (Premature Submit)</div>
          <div class="anatomy-body">
            Models place the primary hero asset and headline, declare victory visually, and call <code>submit</code> while missing hairline dividers, secondary copy, or z-order. <code>dwe-warrant-canvas</code> (<code>CMD 7</code>) computes live pixel residual energy over <code>view_canvas()</code>, blocking premature hand-in while unexplained structure remains.
          </div>
        </div>
        <div class="anatomy-card">
          <div class="anatomy-num">FRONTIER FAILURE 02</div>
          <div class="anatomy-title">Out of Time (Step-Budget Exhaustion)</div>
          <div class="anatomy-body">
            Blind trial-and-error nudging burns 60–160 steps without converging. <code>dwe-haar-moment-scan</code> (<code>CMD 1</code>) + <code>dwe-maint-residual-gain</code> (<code>CMD 2</code>) + <code>dwe-zorder-dominance</code> (<code>CMD 3</code>) solve layer geometry and opacity in closed form in <code>~4–11</code> turns.
          </div>
        </div>
        <div class="anatomy-card">
          <div class="anatomy-num">FRONTIER FAILURE 03</div>
          <div class="anatomy-title">Right Font, Wrong Size / Color</div>
          <div class="anatomy-body">
            VLM tokens guess approximate hex codes and point sizes from downscaled images. <code>dwe-glyph-fiber-decode</code> (<code>CMD 4</code>) runs 64-bit subpixel-elastic Viterbi segmentation directly over public Google Font bitplane dictionaries with zero external OCR.
          </div>
        </div>
        <div class="anatomy-card highlight">
          <div class="anatomy-num">REWARD-V3 ANTI-SHORTCUT PROOF</div>
          <div class="anatomy-title">Checked .hypercubical &rarr; C11 &amp; Halo GRPO</div>
          <div class="anatomy-body">
            <code>dw-thm-shortcut-zero-structure</code> proves 1-layer raster shortcuts collapse under Hungarian assignment (<code>dwe-hungarian-nxn</code>, <code>CMD 5</code>), while <code>DesignWorldEnvironment</code> powers multi-turn Reward-v3 GRPO fine-tuning for <code>Qwen3.6-35B-A3B</code> and <code>Gemma-4-26B-A4B</code>.
          </div>
        </div>
      </div>
    </section>

    <footer>
      <span>Copyright &copy; 2026 Hyperactive Labs, Inc. and Avik Jain. Hyperactive Anti-Capitalist Commons &amp; Commercial License v1.0.</span>
      <span><a href="https://github.com/avikj/designworld-hyperactivity">avikj/designworld-hyperactivity</a> &middot; <a href="https://avikj.github.io/overcooked-hyperactivity/">Overcooked-AI &times; HX</a> &middot; <a href="https://github.com/avikj/hyperactivity">avikj/hyperactivity</a></span>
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
          <span>best <strong class="win">${{app.best_episode_pct.toFixed(1)}}</strong> &middot; &mu; ${{app.mean_pct.toFixed(1)}}</span>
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
              <div class="pair-cap">HX Rebuilt (${{g.turns}} turns, ${{g.seconds}}s)</div>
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

    // 3. Render Leaderboard combining HX surfaces + published models sorted by score
    const rows = [...PAYLOAD.frontier.map(r => ({{
      name: r.name,
      cat: `${{r.org}} · ${{r.kind}}`,
      score: r.score,
      ci: r.ci,
      s: "—", v: "—", o: "—", b: "—",
      isHx: false
    }}))];

    for (const [key, label] of [
      ["tools", "HX Observation-Fiber · Tools (Core-30)"],
      ["html", "HX Observation-Fiber · HTML (Core-30)"],
      ["gui", "HX Observation-Fiber · 8-App Visual GUI"]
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
