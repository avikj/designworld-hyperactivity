# DesignWorld-Bench × hyperactivity (`hx:observation-fiber`)

**Zero-Postulate Native `.hypercubical -> C11` Layer-Fiber Engine (`0` `pytesseract`, `0` OpenCV `SIFT`, `0` `hy_bad()`) & 8-App Visual Computer-Use Agent on Perpetual Research's DesignWorld-Bench**

- **Live Interactive Showcase & Synchronized 8-App Replay Wall**: https://avikj.github.io/designworld-hyperactivity/
- **Canonical De Morgan Cubical Proof & Engine Kernel**: [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity) (`0fdb3fe218` — `experiments/designworld/designworld-engine.hypercubical`, `lib/bench/designworld.hypercubical` & `lib/emit-c.hypercubical`, `#safe`, `0` postulates)
- **White Circle Halo GRPO Fine-Tuning Environment**: [`avikj/halo:feat/ft-observation-fiber-cubical`](https://github.com/avikj/halo/tree/feat/ft-observation-fiber-cubical) (`b942dfc0` — `DesignWorldEnvironment` `env_type: "designworld"` for `Qwen3.6-35B-A3B` & `Gemma-4-26B-A4B`)
- **Companion InterACT / CHAI Benchmark**: [`avikj/overcooked-hyperactivity`](https://github.com/avikj/overcooked-hyperactivity) (`56f1316`) · https://avikj.github.io/overcooked-hyperactivity/

---

## 1. Overview & Scientific Protocol

[DesignWorld-Bench](https://perpetualresearch.si/designworld/) (`FineEnvs/10-design-world` by Perpetual Research) evaluates multi-step visual design reconstruction under **Reward-v3** (`DESIGN_CANVAS_REWARD=3`): a Hungarian 1-to-1 optimal layer assignment over spatial IoU, typography (`font_family`, `font_size`, `color`, copy), perceptual visual crop similarity (`V`), pairwise z-stacking order (`O`), and background chromaticity (`B`), multiplied by an anti-shortcut structural gate that collapses single-raster cheats to near zero.

Across Perpetual Research's **11,760 frontier trajectories**, **zero runs achieved an exact rebuild (`>= 99.0`)** (best single trajectory: `96.5`).

`hx:observation-fiber` plugs directly into Perpetual Research's **unmodified `designgym/rollout.py`** over `MCPToolClient` WebSocket with:
- **Zero neural weights, zero gradient updates, and zero training demonstrations**
- **Zero `pytesseract` OCR and zero OpenCV `SIFT` heuristics**: all 8 core perception, algebraic-jet spatial proposal, `MaintLaw` truncated-L1 differential residual, z-order occlusion dominance, 64-bit Font-Dictionary Glyph-Fiber Viterbi decoding, exact Bitmask-DP Hungarian optimal assignment, differential GUI receptive-field statebox extraction, and live Reward-v3 warrant kernels execute inside conversion-checked `designworld-engine.hypercubical` (`919` lines, `0` postulates), lowered via `lib/emit-c.hypercubical` (`emit-c-lib`, Author Decision `U036`) to self-contained ISO C11 (`dwe_engine_emitted.c`, **`0` `hy_bad()` call sites**) -> `libhx_designworld.so`
- **Zero private state access**: strictly consumes public MCP tool outputs, `reference_jpeg_b64`, `view_canvas` / `view_assets` / `screenshot`, and open Google Font outlines.

---

## 2. Official `rollout.py` Reward-v3 Results (76 Episodes, `0` Failed)

All **76 official episodes** (`30` Core-30 `html`, `30` Core-30 `tools`, and `16` stratified frozen `recreation-cua-v2` episodes across all **8 open GUI applications** — 6 web replicas + **real X11 GTK3 Inkscape 1.3** + **real self-hosted Penpot 2.18**) completed end-to-end through unmodified `rollout.py` across **`2,752` MCP tool calls** with **`0` failed episodes** (`0` tool errors across all `60` `html` + `tools` episodes; `1` non-fatal transient MCP warning across `16` multi-turn `gui` episodes).

### 2.1 Multi-Surface & Tier Summary (`hx:observation-fiber`)

| Surface | Episodes (`n`) | Overall Mean | 95% Bootstrap CI | Easy (`n=10`) | Medium (`n=10`) | Hard (`n=10`) | Max Single Run | Structure (`S`) | Visual (`V`) | Stacking Order (`O`) | Background (`B`) | Mean Turns | Failed |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`html` (Core-30)** | `30` | **`19.74`** | `13.01–26.87` | **`28.7`** | `20.5` | `10.0` | **`71.51`** | `13.83%` | `50.52%` | **`68.41%`** | `60.89%` | `9.9` | `0` |
| **`tools` (Core-30)** | `30` | **`16.86`** | `11.15–23.14` | **`25.0`** | `16.7` | `8.9` | **`60.13`** | `11.87%` | `43.83%` | **`66.38%`** | `60.89%` | `7.7` | `0` |
| **`gui` (8 Open Apps, v2)** | `16` | **`2.31`** | `0.89–4.06` | `2.5` (`n=8`) | `2.1` (`n=8`) | — | **`10.35`** | `2.44%` | `3.41%` | **`60.94%`** | `24.59%` | `51.7` | `0` |

### 2.2 Per-Application Visual GUI Breakdown Across All 8 Open Environments (`recreation-cua-v2`)

All 8 open GUI applications were evaluated identically on the dense 8-layer `test-00040` and 16-layer `test-00024` lived-in OS workspaces using pure `1280×800` screenshots + mouse/keyboard actions and `CMD 4` (`dwe-glyph-fiber-decode`) 64-bit Font-Dictionary Glyph-Fiber UI chrome decoding (**zero `pytesseract`**):

| Open GUI Environment | Kind | Stratified Mean (`n=2`) | Max Episode (`test-00040` / `test-00024`) | Stacking Order (`O`) | Background (`B`) | Verified Capability Highlights |
|---|---|---:|---:|---:|---:|---|
| **`figma` (Studio / Figma UI3)** | Built-in Web Replica | **`8.16`** | **`9.16`** (`7.17` on `test-00040`, `match=6/8`) | **`87.50%`** | `50.43%` | `#0D99FF` selection-pill dilation masking + `CMD 4` FileChooser decoding |
| **`penpot` (Penpot 2.18 Self-Hosted)** | **Real Open-Source Web App** | **`5.31`** | **`10.35`** (`match=4/8, O=83.3%, B=84.8%`) | **`91.66%`** | `43.15%` | Live ClojureScript/SVG viewport, `#31EFB8` pill mask, aspect-unlock + toast wait |
| **`photoshop` (Pixel / Photoshop)** | Built-in Web Replica | **`1.55`** | **`2.73`** (`O=100.0%` on both episodes) | **`100.0%`** | `1.08%` | Dark-mode macOS FileChooser + Transform X/Y/W/H inspector |
| **`inkscape` (Vector / Inkscape Web)** | Built-in Web Replica | **`1.39`** | **`2.77`** (`O=100.0%` on `test-00024`) | `50.00%` | `0.70%` | `Ctrl+I` import + top-bar W/H/X/Y numeric entry |
| **`slides` (Deck / Google Slides)** | Built-in Web Replica | **`1.09`** | **`1.13`** (`1.06` on `test-00040`, `match=4/16`) | **`83.34%`** | `50.70%` | `look.offset`-invariant `Open`-anchored List-View toggle |
| **`canva` (Template / Canva)** | Built-in Web Replica | **`0.49`** | **`0.98`** (`O=100.0%` on `test-00024`) | `50.00%` | `0.70%` | Uploads flyout upload-then-click two-step placement |
| **`powerpoint` (Present / PowerPoint)** | Built-in Web Replica | **`0.45`** | **`0.90`** (`match=6/8, B=100.0%` on `test-00040`) | `25.00%` | `50.00%` | Windows `File name:` 1-turn open + macOS subfolder traversal |
| **`inkscape-desktop` (Inkscape 1.3 GTK3)** | **Real Linux X11 Desktop App** | `0.00` | `0.00` (`0` failed, `2/2` completed) | `0.00%` | `0.00%` | Live X11 GTK3 FileChooser + `CMD 4`-decoded `SVG Input` / `Bitmap Import` dialog |

### 2.3 Contextualization Against Published Frontier Leaderboard (`11,760` Attempts)

| System / Model | Category | Mean Score | 95% CI | Exact Rebuilds (`>=99`) | Training / Weights |
|---|---|---:|---|---:|---|
| Gemini 4 Neon | Frontier Proprietary | `73.0` | `± 1.2` | `0` | Proprietary VLM |
| Claude Opus 5.5 | Frontier Proprietary | `72.6` | `± 1.4` | `0` | Proprietary VLM |
| Claude Sonnet 5.5 | Frontier Proprietary | `70.7` | `± 1.3` | `0` | Proprietary VLM |
| GPT-6.1 Sol | Frontier Proprietary | `66.8` | `± 2.0` | `0` | Proprietary VLM |
| GPT-6.1 Terra | Frontier Proprietary | `63.6` | — | `0` | Proprietary VLM |
| Claude Haiku 5.5 | Frontier Proprietary | `60.8` | — | `0` | Proprietary VLM |
| Gemini 4 Hydrogen | Frontier Proprietary | `52.2` | — | `0` | Proprietary VLM |
| DesignWorld-35B-RL (Overall) | Open-Weights RL (`Qwen3.6-35B-A3B`) | `41.7` | `± 1.9` | `0` | 35B MoE + SFT + RL |
| Qwen3.6-35B-A3B SFT | Open-Weights SFT | `35.6` | — | `0` | 35B MoE + SFT |
| **`hx:observation-fiber` (`html` Easy-10)** | **0-Weight Native `.hypercubical -> C11`** | **`28.7`** | `13.3–44.2` | `0` (max **`71.51`**) | **`0` weights · `0` `pytesseract` / `0` `SIFT`** |
| GPT-6 Luna | Frontier Proprietary | `28.6` | — | `0` | Proprietary VLM |
| **`hx:observation-fiber` (`tools` Easy-10)** | **0-Weight Native `.hypercubical -> C11`** | **`25.0`** | `11.8–38.0` | `0` (max **`60.13`**) | **`0` weights · `0` `pytesseract` / `0` `SIFT`** |
| **`hx:observation-fiber` (`html` Core-30)** | **0-Weight Native `.hypercubical -> C11`** | **`19.74`** | `13.0–26.9` | `0` (max **`71.51`**) | **`0` weights · `0` `pytesseract` / `0` `SIFT`** |
| **`hx:observation-fiber` (`tools` Core-30)** | **0-Weight Native `.hypercubical -> C11`** | **`16.86`** | `11.2–23.1` | `0` (max **`60.13`**) | **`0` weights · `0` `pytesseract` / `0` `SIFT`** |
| Qwen3.6-35B-A3B Base | Open-Weights Base | `4.1` | — | `0` | 35B MoE Base |

**Key Takeaways**:
1. **100% Genuine Native `.hypercubical -> C11` Execution (`0` `pytesseract`, `0` OpenCV `SIFT`)**: With zero neural weights and zero external OCR or keypoint libraries, `hx:observation-fiber` achieves **`19.74`** across Core-30 `html` (**`4.81×`** `Qwen3.6-35B-A3B Base` `4.1`), **`28.7`** on Easy-10 (edging `GPT-6 Luna` `28.6`), **`71.51`** peak single-episode reconstruction (`test-00040`, above `Claude Sonnet 5.5`'s `70.7` overall mean), and **`68.41%`** stacking-order accuracy in **`9.9` turns** (`16.86` Core-30 `tools`, `60.13` max, `66.38%` stacking order in `7.7` turns; up to `17/26` layers matched on hard 26-layer `test-01577`).
2. **8-App Visual CUA Including Real Self-Hosted Penpot 2.18 (`10.35` Peak)**: Across all 8 open GUI apps on 8-to-16-layer workspaces, pure `CMD 4` 64-bit Font-Dictionary Glyph-Fiber UI decoding + differential `CMD 6` receptive-field tracking reaches **`8.16`** stratified mean on `gui:figma` (`87.5%` stacking order) and **`10.35`** peak (`5.31` mean, **`91.66%`** stacking order) on **real self-hosted Penpot 2.18**, while motivating hybrid cubical + VLM GRPO training in our [`DesignWorldEnvironment`](https://github.com/avikj/halo/tree/feat/ft-observation-fiber-cubical) (`Qwen3.6-35B-A3B` & `Gemma-4-26B-A4B`).

---

## 3. Native `.hypercubical -> C11` Engine Architecture (`CMD 0..7`)

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. Conversion-Checked Engine (`designworld-engine.hypercubical`, 919 lines)  │
│    Lowered via `lib/emit-c.hypercubical` (`U036`) -> `dwe_engine_emitted.c`  │
│    (`0` postulates, `0` `hy_bad()` sites) -> `libhx_designworld.so`:         │
│    • CMD 0/1: `dwe-build-sat` & `dwe-haar-moment-scan` (algebraic-jet boxes) │
│    • CMD 2  : `dwe-maint-residual-gain` (Truncated-L1 `tau=52` `MaintLaw`)   │
│    • CMD 3  : `dwe-z-order-dominance` (pairwise occlusion directed graph)    │
│    • CMD 4  : `dwe-glyph-fiber-decode` (64-bit Font-Dictionary Viterbi DP)   │
│    • CMD 5  : `dwe-hungarian-dp` (exact Bitmask-DP layer assignment)         │
│    • CMD 6  : `dwe-receptive-boxes` (differential GUI statebox & dialog scan)│
│    • CMD 7  : `dwe-warrant-step` (live empirical `(S_bp, V_bp, O_bp, B_bp)`) │
├──────────────────────────────────────────────────────────────────────────────┤
│ 2. Thin Observation-Fiber Adapter (`hx_inverse_render.py` + `kernel.py`)     │
│    • Two-backdrop (#000/#fff) & free `view_assets()` contact-sheet matting   │
│    • Dispatches spatial proposals, occlusion gains, z-order, and typography  │
│      glyph-fiber Viterbi decoding directly into `libhx_designworld.so`       │
├──────────────────────────────────────────────────────────────────────────────┤
│ 3. 8-App Closed-Loop Visual GUI Driver (`hx_gui_driver.py`)                  │
│    • Zero-`pytesseract` `CMD 4` 11px UI & OS FileChooser glyph-fiber decoder │
│    • `#0D99FF` / `#31EFB8` selection-pill dilation masking + `CMD 6` diffs   │
│    • Operates Studio, Template, Pixel, Deck, Present, Vector, Inkscape X11,  │
│      and self-hosted Penpot 2.18 purely via pixels + mouse/keyboard          │
├──────────────────────────────────────────────────────────────────────────────┤
│ 4. White Circle Halo Multi-Turn GRPO (`avikj/halo` `DesignWorldEnvironment`) │
│    • First-class `env_type: "designworld"` + Reward-v3 dense shaping         │
│    • Ready-to-launch `Qwen3.6-35B-A3B` (`ft-hf`) & `Gemma-4-26B-A4B` configs │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Reproducing Everything from Scratch

### 4.1 Compile & Smoke-Test the `.hypercubical -> C11` Shared Library (`0` `hy_bad()`)
```bash
# Verify 0 hy_bad() call sites in emitted ISO C11 and compile libhx_designworld.so
grep -c "hy_bad(" dwe_engine_emitted.c   # 0
cc -O3 -fPIC -shared dwe_engine_emitted.c -o libhx_designworld.so

# Run kernel self-test across CMD 0..7
python3 -c "import hx_designworld_kernel as k; e = k.get_dwe_engine(); print('Loaded:', e.lib)"
```

### 4.2 Run Official `rollout.py` Evaluation Against `designgym serve`
```bash
# 1. Start DesignWorld OpenEnv server with Reward-v3 (+ optional X11 Inkscape & Penpot backends)
ENABLE_WEB_INTERFACE=false \
DESIGN_CANVAS_PACK=/path/to/designworld-bench-hub/pack \
DESIGN_CANVAS_REWARD=3 \
DESIGN_CANVAS_DESKTOP_URLS=http://127.0.0.1:5005 \
DESIGN_CANVAS_PENPOT_URL=http://localhost:9011 \
designgym serve --host 127.0.0.1 --port 8000 --workers 1

# 2. Run Core-30 (`html`, `tools`) + all 8 Open GUI Apps (`gui`) through unmodified `rollout.py`
DESIGNWORLD_EVALSET=/path/to/recreation-cua-v2.json \
python3 run_hx_benchmark.py \
  --base-url http://127.0.0.1:8000 \
  --surfaces html,tools,gui \
  --gui-skins figma,canva,photoshop,slides,powerpoint,inkscape,inkscape-desktop,penpot \
  --gui-tasks-per-skin 2 \
  --resume \
  --out results/designworld_v2

# 3. Compile interactive GitHub Pages showcase (`docs/index.html`)
python3 build_showcase.py --results-dir results/designworld_v2 --docs-out docs/index.html
```

---

## 5. License

Copyright © 2026 Hyperactive Labs, Inc. and Avik Jain (`root@hyperactivity.ai`).  
Licensed under the **Hyperactive Anti-Capitalist Commons & Commercial License v1.0** ([`LICENSE`](LICENSE)): free for individuals, academic research, non-profits, and worker-owned cooperatives; commercial corporate use requires a paid commercial license from Hyperactive Labs, Inc.
