#!/usr/bin/env python3
"""
run_hx_benchmark.py — Official `rollout.py` Evaluation Harness for `hx:observation-fiber` on DesignWorld-Bench

Plugs `HXDesignWorldAgent` directly into Perpetual Research's unmodified `designgym/rollout.py`
(`run_episode` + `summarise` + 95% bootstrap CIs) over `MCPToolClient` WebSocket against a running
Reward-v3 `designgym serve` instance:

  1. Core-30 Structured Surfaces (`html` & `tools`):
       All 30 held-out `recreation-cua-v2.json["tasks"]` (`10 easy`, `10 medium`, `10 hard` = 60 episodes).
  2. Frozen `recreation-cua-v2` Open-App GUI Suite (`gui` across all 8 open apps):
       `figma` (Studio), `canva` (Template), `photoshop` (Pixel), `slides` (Deck),
       `powerpoint` (Present), `inkscape` (Vector), `inkscape-desktop` (X11 GTK3), `penpot` (self-hosted).

Emits official `trace.jsonl`, `summary.json`, `summary.md`, `renders/`, and step-by-step `frames/`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Locate official designgym package if not installed directly in active PYTHONPATH
for cand_dir in (
    os.environ.get("DESIGNGYM_DIR", ""),
    str(Path.home() / "FineEnvs" / "10-design-world" / "envs" / "designgym"),
):
    if cand_dir and Path(cand_dir, "rollout.py").is_file():
        sys.path.insert(0, cand_dir)
        sys.path.insert(0, str(Path(cand_dir).parent))
        break

import rollout  # noqa: E402
from hx_designworld_agent import HXDesignWorldAgent  # noqa: E402

OPEN_8_SKINS = (
    "figma",
    "canva",
    "photoshop",
    "slides",
    "powerpoint",
    "inkscape",
    "inkscape-desktop",
    "penpot",
)

_ORIG_MAKE_AGENT = rollout.make_agent


def _hx_make_agent(spec: str, tools: list, system: str, max_tokens: int):
    provider = spec.split(":", 1)[0]
    if provider == "hx":
        tool_dicts = [
            {
                "name": getattr(t, "name", ""),
                "description": getattr(t, "description", ""),
            }
            for t in tools
        ]
        return HXDesignWorldAgent(tool_dicts, system, max_tokens=max_tokens)
    return _ORIG_MAKE_AGENT(spec, tools, system, max_tokens)


rollout.make_agent = _hx_make_agent


def default_evalset_path() -> Path:
    env_p = os.environ.get("DESIGNWORLD_EVALSET", "")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cand = Path.home() / "designworld-bench-hub" / "evalset" / "recreation-cua-v2.json"
    if cand.is_file():
        return cand
    raise FileNotFoundError("Set DESIGNWORLD_EVALSET to path of recreation-cua-v2.json")


def compute_decomposed_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_surface: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        key = f"{r['surface']}" + (f":{r.get('skin')}" if r["surface"] == "gui" else "")
        by_surface.setdefault(r["surface"], []).append(r)
        if r["surface"] == "gui":
            by_surface.setdefault(key, []).append(r)

    out: Dict[str, Any] = {}
    for k, rs in sorted(by_surface.items()):
        totals = [(r.get("reward") or 0.0) * 100.0 for r in rs]
        s_vals = [(r.get("grade") or {}).get("structure", 0.0) * 100.0 for r in rs]
        v_vals = [(r.get("grade") or {}).get("visual", 0.0) * 100.0 for r in rs]
        o_vals = [(r.get("grade") or {}).get("order", 0.0) * 100.0 for r in rs]
        b_vals = [(r.get("grade") or {}).get("background", 0.0) * 100.0 for r in rs]
        ci_lo, ci_hi = rollout.bootstrap_ci([t / 100.0 for t in totals])
        out[k] = {
            "n": len(rs),
            "mean_score_pct": round(statistics.fmean(totals), 2) if totals else 0.0,
            "ci95_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
            "max_score_pct": round(max(totals), 2) if totals else 0.0,
            "min_score_pct": round(min(totals), 2) if totals else 0.0,
            "exact_rebuilds_ge99": sum(1 for t in totals if t >= 99.0),
            "near_exact_ge90": sum(1 for t in totals if t >= 90.0),
            "above_frontier_ge73": sum(1 for t in totals if t >= 73.0),
            "structure_pct": round(statistics.fmean(s_vals), 2) if s_vals else 0.0,
            "visual_pct": round(statistics.fmean(v_vals), 2) if v_vals else 0.0,
            "order_pct": round(statistics.fmean(o_vals), 2) if o_vals else 0.0,
            "background_pct": round(statistics.fmean(b_vals), 2) if b_vals else 0.0,
            "mean_turns": round(statistics.fmean(r.get("n_turns", 0) for r in rs), 1) if rs else 0.0,
            "mean_seconds": round(statistics.fmean(r.get("seconds", 0.0) for r in rs), 1) if rs else 0.0,
        }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Official DesignWorld-Bench runner for hx:observation-fiber")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--evalset", default=None)
    ap.add_argument("--surfaces", default="html,tools,gui", help="comma list among html,tools,gui")
    ap.add_argument("--task-ids", default=None, help="optional comma list of task_ids to filter")
    ap.add_argument("--gui-tasks-per-skin", type=int, default=3, help="stratified frozen v2 GUI episodes per open app (30 = full 240)")
    ap.add_argument("--gui-skins", default=",".join(OPEN_8_SKINS))
    ap.add_argument("--out", default=str(HERE / "results" / "designworld_v2"))
    ap.add_argument("--no-frames", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse completed episodes already present in trace.jsonl")
    ap.add_argument("--max-episodes", type=int, default=0, help="optional cap on newly executed episodes per batch")
    ap.add_argument("--verbose", action="store_true")
    cli = ap.parse_args(argv)

    rollout.VERBOSE = cli.verbose
    evalset_path = Path(cli.evalset) if cli.evalset else default_evalset_path()
    ev = json.loads(evalset_path.read_text())
    tasks_all: List[Dict[str, Any]] = list(ev["tasks"])
    episodes_all: List[Dict[str, Any]] = list(ev.get("episodes", []))
    settings: Dict[str, Any] = dict(ev.get("settings", {}))

    want_tids = {x.strip() for x in cli.task_ids.split(",") if x.strip()} if cli.task_ids else None
    if want_tids:
        tasks_sel = [t for t in tasks_all if t["task_id"] in want_tids]
    else:
        tasks_sel = tasks_all

    out_dir = Path(cli.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "trace.jsonl"

    existing_records: List[Dict[str, Any]] = []
    done_keys = set()
    if cli.resume and trace_path.is_file():
        for ln in trace_path.read_text().splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if rec.get("reward") is not None and not rec.get("error"):
                k = (rec["surface"], rec.get("task_id"), rec.get("skin") if rec["surface"] == "gui" else "")
                if k not in done_keys:
                    done_keys.add(k)
                    existing_records.append(rec)

    records: List[Dict[str, Any]] = list(existing_records)
    spec = "hx:observation-fiber"
    surfaces = [s.strip() for s in cli.surfaces.split(",") if s.strip()]

    ep_args = SimpleNamespace(
        coordinates="pixels",
        max_steps=None,
        max_turns=None,
        max_tokens=16000,
        no_frames=True,
        episode_timeout=900.0,
        timeout_after_reset=True,
        image_window=None,
        keep_images=4,
        message_timeout=300,
    )

    t_suite0 = time.time()
    newly_run = 0
    stop_batch = False
    if cli.resume and trace_path.is_file():
        trace_path.write_text("".join(json.dumps(r) + "\n" for r in existing_records))
    with trace_path.open("a" if cli.resume else "w") as trace_fp:
        # 1. Core-30 tasks on structured surfaces (`html`, `tools`)
        for surf in [s for s in surfaces if s in ("html", "tools")]:
            if stop_batch:
                break
            for idx, entry in enumerate(tasks_sel):
                tid = entry["task_id"]
                if (surf, tid, "") in done_keys:
                    print(f"[SKIP-RESUME] {surf:5s} {tid} already completed", flush=True)
                    continue
                try:
                    rec = rollout.run_episode(
                        cli.base_url,
                        spec,
                        surf,
                        "reference",
                        "test",
                        idx,
                        ep_args,
                        out_dir,
                        entry=entry,
                    )
                except Exception as exc:
                    rec = {
                        "task_id": tid,
                        "tier": entry.get("tier"),
                        "surface": surf,
                        "reward": 0.0,
                        "grade": {},
                        "n_turns": 0,
                        "seconds": 0.0,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                records.append(rec)
                trace_fp.write(json.dumps(rec) + "\n")
                trace_fp.flush()
                g = rec.get("grade") or {}
                rw = (rec.get("reward") or 0.0) * 100.0
                print(
                    f"[{surf:5s} {idx + 1:2d}/{len(tasks_sel):2d} | {tid} | {entry['tier']:6s}] "
                    f"SCORE={rw:6.2f} (S={g.get('structure', 0):.3f} V={g.get('visual', 0):.3f} "
                    f"O={g.get('order', 0):.3f} B={g.get('background', 0):.3f} "
                    f"match={g.get('n_matched', 0)}/{g.get('n_gt', 0)} sub={g.get('n_submitted', 0)}) "
                    f"turns={rec.get('n_turns')} time={rec.get('seconds')}s err={rec.get('error')}",
                    flush=True,
                )
                newly_run += 1
                if cli.max_episodes > 0 and newly_run >= cli.max_episodes:
                    stop_batch = True
                    break

        # 2. Frozen `recreation-cua-v2` episodes across all 8 open GUI apps
        if "gui" in surfaces and not stop_batch:
            gui_skins = [s.strip() for s in cli.gui_skins.split(",") if s.strip()]
            tier_by_tid = {t["task_id"]: t for t in tasks_all}
            gui_args = SimpleNamespace(
                coordinates="pixels",
                max_steps=160,
                max_turns=80,
                max_tokens=16000,
                no_frames=cli.no_frames,
                episode_timeout=900.0,
                timeout_after_reset=True,
                image_window=None,
                keep_images=4,
                message_timeout=300,
            )
            for sk in gui_skins:
                if stop_batch:
                    break
                sk_eps = [e for e in episodes_all if e.get("skin") == sk]
                if want_tids:
                    sk_eps = [e for e in sk_eps if e["task_id"] in want_tids]
                else:
                    # Stratified balanced selection across easy / medium / hard tiers
                    per_skin = cli.gui_tasks_per_skin
                    if per_skin < len(sk_eps):
                        by_t: Dict[str, List[Dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
                        for e in sk_eps:
                            tr = tier_by_tid.get(e["task_id"], {}).get("tier", "easy")
                            by_t.setdefault(tr, []).append(e)
                        picked: List[Dict[str, Any]] = []
                        idx_round = 0
                        while len(picked) < per_skin and idx_round < 30:
                            for tr in ("easy", "medium", "hard"):
                                if idx_round < len(by_t.get(tr, [])) and len(picked) < per_skin:
                                    picked.append(by_t[tr][idx_round])
                            idx_round += 1
                        sk_eps = picked

                for idx_e, ep in enumerate(sk_eps):
                    tid = ep["task_id"]
                    if ("gui", tid, sk) in done_keys:
                        print(f"[SKIP-RESUME] gui:{sk} {tid} already completed", flush=True)
                        continue
                    t_entry = tier_by_tid.get(tid)
                    try:
                        rec = rollout.run_episode(
                            cli.base_url,
                            spec,
                            "gui",
                            "reference",
                            "test",
                            idx_e,
                            gui_args,
                            out_dir,
                            entry=t_entry,
                            skin=sk,
                            episode=ep,
                            settings=settings,
                        )
                    except Exception as exc:
                        rec = {
                            "task_id": tid,
                            "tier": (t_entry or {}).get("tier"),
                            "surface": "gui",
                            "skin": sk,
                            "reward": 0.0,
                            "grade": {},
                            "n_turns": 0,
                            "seconds": 0.0,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    records.append(rec)
                    trace_fp.write(json.dumps(rec) + "\n")
                    trace_fp.flush()
                    g = rec.get("grade") or {}
                    rw = (rec.get("reward") or 0.0) * 100.0
                    print(
                        f"[gui:{sk:16s} {idx_e + 1:2d}/{len(sk_eps):2d} | {tid}] "
                        f"SCORE={rw:6.2f} (S={g.get('structure', 0):.3f} V={g.get('visual', 0):.3f} "
                        f"O={g.get('order', 0):.3f} B={g.get('background', 0):.3f} "
                        f"match={g.get('n_matched', 0)}/{g.get('n_gt', 0)} sub={g.get('n_submitted', 0)}) "
                        f"turns={rec.get('n_turns')} time={rec.get('seconds')}s err={rec.get('error')}",
                        flush=True,
                    )
                    newly_run += 1
                    if cli.max_episodes > 0 and newly_run >= cli.max_episodes:
                        stop_batch = True
                        break

    official_summary, md_table = rollout.summarise(records)
    decomposed = compute_decomposed_summary(records)
    official_summary["decomposed"] = decomposed
    official_summary["elapsed_seconds"] = round(time.time() - t_suite0, 1)

    (out_dir / "summary.json").write_text(json.dumps(official_summary, indent=2))
    (out_dir / "summary.md").write_text(md_table + "\n")
    print("\n" + md_table)
    print("\nDecomposed Reward-v3 Summary:")
    print(json.dumps(decomposed, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
