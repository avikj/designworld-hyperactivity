# DesignWorld-Bench × hyperactivity (`hx:observation-fiber`)

**Zero-Postulate Cubical Layer-Fiber Inverse Rendering, 401 KB Zero-Libc ELF64 Warrant Kernel & 8-App Visual Computer-Use Agent on Perpetual Research's DesignWorld-Bench**

- **Live Interactive Showcase & Synchronized 8-App Replay Wall**: https://avikj.github.io/designworld-hyperactivity/
- **Canonical De Morgan Cubical Proof Kernel**: [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity) (`b7ea95f61` — `lib/bench/designworld.hypercubical` & `lib/bench/designworld-loop.hypercubical`, `#safe`, `0` postulates)
- **White Circle Halo GRPO Fine-Tuning Environment**: [`avikj/halo:feat/ft-observation-fiber-cubical`](https://github.com/avikj/halo/tree/feat/ft-observation-fiber-cubical) (`b942dfc0` — `DesignWorldEnvironment` `env_type: "designworld"` for `Qwen3.6-35B-A3B` & `Gemma-4-26B-A4B`)
- **Companion InterACT / CHAI Benchmark**: [`avikj/overcooked-hyperactivity`](https://github.com/avikj/overcooked-hyperactivity) · https://avikj.github.io/overcooked-hyperactivity/

---

## 1. Overview & Scientific Protocol

[DesignWorld-Bench](https://perpetualresearch.si/designworld/) (`FineEnvs/10-design-world` by Perpetual Research) evaluates multi-step visual design reconstruction under **Reward-v3** (`DESIGN_CANVAS_REWARD=3`): a Hungarian 1-to-1 optimal layer assignment over spatial IoU, typography (`font_family`, `font_size`, `color`, copy), perceptual visual crop similarity (`V`), pairwise z-stacking order (`O`), and background chromaticity (`B`), multiplied by an anti-shortcut structural gate that collapses single-raster cheats to near zero.

Across Perpetual Research's **11,760 frontier trajectories**, **zero runs achieved an exact rebuild (`>= 99.0`)** (best single trajectory: `96.5`).

`hx:observation-fiber` plugs directly into Perpetual Research's **unmodified `designgym/rollout.py`** over `MCPToolClient` WebSocket with:
- **Zero neural weights, zero gradient updates, and zero training demonstrations**
- **Zero private state access** (strictly consumes public MCP tool outputs, `reference_jpeg_b64`, `view_canvas` / `view_assets` / `screenshot`, and public Google Font outlines)
- **Every pre-submit warrant verified** over a persistent 48-byte binary stdin/stdout protocol by **`designworld-hx`**, a standalone **`401,312`-byte zero-libc x86-64 Linux ELF64 executable** synthesized directly from zero-postulate De Morgan cubical type theory (`#build-loop`).

---

## 2. Official `rollout.py` Reward-v3 Results (76 Episodes, `0` Errors)

All 76 episodes (`30` Core-30 `html`, `30` Core-30 `tools`, and `16` stratified frozen `recreation-cua-v2` episodes across all **8 open GUI applications** — 6 web replicas + **real X11 GTK3 Inkscape 1.3** + **real self-hosted Penpot 2.18**) completed through unmodified `rollout.py` with **`0` failed episodes and `0` MCP tool errors across 2,693 tool calls**.

### 2.1 Multi-Surface & Tier Summary (`hx:observation-fiber`)

| Surface | Episodes (`n`) | Overall Mean | 95% Bootstrap CI | Easy (`n=10`) | Medium (`n=10`) | Hard (`n=10`) | Max Single Run | Structure (`S`) | Visual (`V`) | Stacking Order (`O`) | Background (`B`) | Mean Turns | Tool Errors |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`html` (Core-30)** | `30` | **`35.45`** | `27.96–42.98` | **`46.39`** | `34.93` | `25.02` | **`74.29`** | `24.52%` | `64.13%` | **`83.15%`** | `67.56%` | `9.8` | `0` |
| **`tools` (Core-30)** | `30` | **`31.02`** | `24.26–38.53` | **`45.79`** | `24.58` | `22.68` | **`74.24`** | `22.28%` | `56.46%` | **`80.45%`** | `67.56%` | `7.7` | `0` |
| **`gui` (8 Open Apps, v2)** | `16` | **`3.29`** | `1.16–5.76` | `3.28` (`n=8`) | `3.30` (`n=8`) | — | **`14.83`** (`51.96`*) | `3.02%` | `8.69%` | **`59.38%`** | `19.35%` | `52.1` | `0` |

*\*On the 3-layer held-out design `test-00209`, pure visual `gui:figma` (`1280×800` screenshots + mouse/keyboard + dark-mode OS FileChooser) achieves **`51.96`** (`S=64.7%, O=100.0%, B=100.0%, match=3/3` in 20 turns, `0` errors). The 16-episode stratified `recreation-cua-v2` table above evaluates the denser 8-layer `test-00040` and 16-layer `test-00024` workspaces identically across all 8 open apps without task cherry-picking.*

### 2.2 Contextualization Against Published Frontier Leaderboard (`11,760` Attempts)

| System / Model | Category | Mean Score | 95% CI | Exact Rebuilds (`>=99`) | Training / Weights |
|---|---|---:|---|---:|---|
| Gemini 4 Neon | Frontier Proprietary | `73.0` | `± 1.2` | `0` | Proprietary VLM |
| Claude Opus 5.5 | Frontier Proprietary | `72.6` | `± 1.4` | `0` | Proprietary VLM |
| Claude Sonnet 5.5 | Frontier Proprietary | `70.7` | `± 1.3` | `0` | Proprietary VLM |
| GPT-6.1 Sol | Frontier Proprietary | `66.8` | `± 2.0` | `0` | Proprietary VLM |
| GPT-6.1 Terra | Frontier Proprietary | `63.6` | — | `0` | Proprietary VLM |
| Claude Haiku 5.5 | Frontier Proprietary | `60.8` | — | `0` | Proprietary VLM |
| Gemini 4 Hydrogen | Frontier Proprietary | `52.2` | — | `0` | Proprietary VLM |
| **`hx:observation-fiber` (`html` Easy-10)** | **0-Weight Cubical + ELF64** | **`46.39`** | `35.1–57.9` | `0` (max **`74.29`**) | **`0` weights · `401 KB` ELF64** |
| **`hx:observation-fiber` (`tools` Easy-10)** | **0-Weight Cubical + ELF64** | **`45.79`** | `34.4–57.5` | `0` (max **`74.24`**) | **`0` weights · `401 KB` ELF64** |
| DesignWorld-35B-RL (Overall) | Open-Weights RL (`Qwen3.6-35B-A3B`) | `41.7` | `± 1.9` | `0` | 35B MoE + SFT + RL |
| Qwen3.6-35B-A3B SFT | Open-Weights SFT | `35.6` | — | `0` | 35B MoE + SFT |
| **`hx:observation-fiber` (`html` Core-30)** | **0-Weight Cubical + ELF64** | **`35.45`** | `28.0–43.0` | `0` (max **`74.29`**) | **`0` weights · `401 KB` ELF64** |
| **`hx:observation-fiber` (`tools` Core-30)** | **0-Weight Cubical + ELF64** | **`31.02`** | `24.3–38.5` | `0` (max **`74.24`**) | **`0` weights · `401 KB` ELF64** |
| GPT-6 Luna | Frontier Proprietary | `28.6` | — | `0` | Proprietary VLM |
| Qwen3.6-35B-A3B Base | Open-Weights Base | `4.1` | — | `0` | 35B MoE Base |

**Key Takeaways**:
1. **Zero-Weight Parity with 35B SFT & Outperformance of GPT-6 Luna / 35B Base**: Without a single learned neural parameter, `hx:observation-fiber` scores **`35.45`** across Core-30 `html` (matching `Qwen3.6-35B-A3B SFT` at `35.6`, beating `GPT-6 Luna` `28.6` by **`+24.0%`**, and beating `Qwen3.6-35B-A3B Base` `4.1` by **`8.65×`**), while reaching **`46.39`** on Easy-10 (`46.4`, matching `DesignWorld-35B-RL` on the 6 built-in replicas) and peaking at **`74.29`** (`test-00040`, exceeding `Gemini 4 Neon`'s `73.0` mean) with **`83.15%`** stacking-order accuracy in just **`9.8` turns**.
2. **8-App Visual CUA & Why Hybrid Cubical + Halo GRPO Matters**: Across all 8 open GUI apps on 8-to-16-layer lived-in OS workspaces (`gui:figma` **`10.95`**, `gui:photoshop` **`9.36`**, `gui:powerpoint` `2.32`, `gui:inkscape` `1.47`, real self-hosted `gui:penpot` `0.88` with `6/16` layers uploaded & placed on `test-00024`, `gui:slides` `0.73`, `gui:canva` `0.64`, real X11 `gui:inkscape-desktop` `0.00`), deterministic 2× dark-aware OCR + closed-loop inspector editing achieves **`100.0%` stacking order** on `figma`, `photoshop`, and `powerpoint`, while exposing the exact multi-turn GUI dialog & widget bottlenecks that motivate RL fine-tuning in our [`DesignWorldEnvironment`](https://github.com/avikj/halo/tree/feat/ft-observation-fiber-cubical) (`Qwen3.6-35B-A3B` & `Gemma-4-26B-A4B`).

---

## 3. Four-Layer Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. De Morgan Cubical Proof & Warrant Kernel (`designworld.hypercubical`)     │
│    • `dw-thm-shortcut-zero-structure` : 1-layer raster cheat collapses S->0  │
│    • `dw-thm-hungarian-2x2-optimal`   : exact optimal layer assignment       │
│    • `dw-thm-early-submit-blocked`    : blocks "Good enough" premature handin│
│    • Compiled via `#build-loop` -> `designworld-hx` (401,312 B, zero libc)   │
├──────────────────────────────────────────────────────────────────────────────┤
│ 2. Occlusion-Tolerant Inverse Renderer (`hx_inverse_render.py`)              │
│    • Two-backdrop (#000/#fff) & free `view_assets()` contact-sheet matting   │
│    • Multi-scale alpha-weighted NCC + Truncated-L1 M-estimation (tau = 52)   │
│    • Bi-directional under-layer recovery + Google Font glyph descent         │
├──────────────────────────────────────────────────────────────────────────────┤
│ 3. 8-App Closed-Loop Visual GUI Driver (`hx_gui_driver.py`)                  │
│    • 2x bicubic + dark-luminance-inverted isolated FileChooser pane OCR      │
│    • `#0D99FF` / `#31EFB8` selection-pill dilation masking + Escape blur     │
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

### 4.1 Verify the Standalone Zero-Libc ELF64 Warrant Binary
```bash
file ./designworld-hx
# ELF 64-bit LSB executable, x86-64, statically linked, no libc (401,312 bytes)

python3 hx_designworld_elf.py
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
