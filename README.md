# DesignWorld-Bench × Hyperactivity (`hx:observation-fiber`)

**Differential Observation-Fiber Inverse Rendering (`MaintLaw`, `Warrants`) & 8-App Visual Computer-Use Engine (`designworld-engine.hypercubical → ISO C11`) on Perpetual Research's DesignWorld-Bench**

- **Interactive Monograph & Synchronized 8-App Replay Wall**: <https://avikj.github.io/designworld-hyperactivity/>
- **Upstream Cubical Modules**: [`avikj/hyperactivity`](https://github.com/avikj/hyperactivity) (`experiments/designworld/designworld-engine.hypercubical`, `lib/bench/designworld.hypercubical`, `lib/emit-c.hypercubical`)
- **Closed-Loop RL Verifier Environment**: [`avikj/halo:feat/ft-observation-fiber-cubical`](https://github.com/avikj/halo/tree/feat/ft-observation-fiber-cubical) (`DesignWorldEnvironment`, `env_type: "designworld"`)
- **Companion Benchmarks**: [`avikj/overcooked-hyperactivity`](https://github.com/avikj/overcooked-hyperactivity) (<https://avikj.github.io/overcooked-hyperactivity/>) · [`avikj/immunebench-hyperactivity`](https://github.com/avikj/immunebench-hyperactivity) (<https://avikj.github.io/immunebench-hyperactivity/>)

---

## 1. Mathematical Formulation & Evaluation Protocol

[DesignWorld-Bench](https://perpetualresearch.si/designworld/) (`FineEnvs/10-design-world` by Perpetual Research) evaluates multi-step visual design reconstruction under **Reward-v3** (`DESIGN_CANVAS_REWARD=3`): a Hungarian 1-to-1 optimal layer assignment over spatial IoU, typography (`font_family`, `font_size`, `color`, copy), perceptual visual crop similarity (`V`), pairwise z-stacking order (`O`), and background chromaticity (`B`), multiplied by an anti-shortcut structural gate `min(1, S / 0.30)` that collapses single-raster shortcuts to zero (`dw-thm-zero-structure-blocks-appearance`).

A rendered target image `y = o(L)` is the z-ordered alpha-compositing projection of an unobserved discrete layer stack `L`. Reconstructing `L` without DOM access is contraction over the observation fiber `fiber o y = (L : Layers) × (o L ≡ y)` driven by differential view maintenance (`MaintLaw`: updating pixel residual energy exclusively over the sub-rectangle touched by candidate edit `δL`) and `Warrants o y P` (`CMD 7` submission gating).

`hx:observation-fiber` connects directly to Perpetual Research's **unmodified `designgym/rollout.py`** over `MCPToolClient` WebSocket with:
- **No neural weights, no gradient updates, and no training demonstrations**
- **No external OCR (`pytesseract`) and no OpenCV `SIFT`**: all 8 perception, algebraic-jet spatial proposal, `MaintLaw` truncated-L1 differential residual, z-order occlusion dominance, 64-bit Font-Dictionary Glyph-Fiber Viterbi decoding, Bitmask-DP Hungarian assignment, differential GUI receptive-field statebox extraction, and live Reward-v3 warrant kernels execute inside [`designworld-engine.hypercubical`](designworld-engine.hypercubical), lowered via `lib/emit-c.hypercubical` (`emit-c-lib`) to standalone ISO C11 ([`dwe_engine_emitted.c`](dwe_engine_emitted.c) → [`libhx_designworld.so`](libhx_designworld.so))
- **No private state access**: consumes only public MCP tool outputs (`reference_jpeg_b64`, `view_canvas`, `view_assets`, `screenshot`) and open Google Font outlines.

---

## 2. Official `rollout.py` Reward-v3 Results (76 Episodes Across `2,752` MCP Tool Calls)

### 2.1 Multi-Surface & Difficulty-Tier Summary (`hx:observation-fiber`)

| Surface | Episodes (`n`) | Overall Mean | 95% Bootstrap CI | Easy (`n=10`) | Medium (`n=10`) | Hard (`n=10`) | Peak Episode | Structure (`S`) | Visual (`V`) | Stacking Order (`O`) | Background (`B`) | Mean Turns |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`html` (Core-30)** | `30` | **`19.74`** | `13.01–26.87` | **`28.7`** | `20.5` | `10.0` | **`71.51`** | `13.83%` | `50.52%` | **`68.41%`** | `60.89%` | `9.9` |
| **`tools` (Core-30)** | `30` | **`16.86`** | `11.15–23.14` | **`25.0`** | `16.7` | `8.9` | **`60.13`** | `11.87%` | `43.83%` | **`66.38%`** | `60.89%` | `7.7` |
| **`gui` (8 Open Apps, v2)** | `16` | **`2.31`** | `0.89–4.06` | `2.5` (`n=8`) | `2.1` (`n=8`) | — | **`10.35`** | `2.44%` | `3.41%` | **`60.94%`** | `24.59%` | `51.7` |

### 2.2 Per-Application Visual GUI Breakdown Across All 8 Open Environments (`recreation-cua-v2`)

All 8 open GUI applications were evaluated on the dense 8-layer `test-00040` and 16-layer `test-00024` lived-in OS workspaces using raw `1280×800` screenshots + mouse/keyboard actions and `CMD 4` (`dwe-glyph-fiber-decode`) 64-bit Font-Dictionary Glyph-Fiber UI chrome decoding:

| Open GUI Environment | Kind | Stratified Mean (`n=2`) | Max Episode (`test-00040` / `test-00024`) | Stacking Order (`O`) | Background (`B`) | Technical Mechanism |
|---|---|---:|---:|---:|---:|---|
| **`figma` (Studio / Figma UI3)** | Built-in Web Replica | **`8.16`** | **`9.16`** (`7.17` on `test-00040`, `match=6/8`) | **`87.50%`** | `50.43%` | `#0D99FF` selection-pill dilation masking + `CMD 4` FileChooser decoding |
| **`penpot` (Penpot 2.18 Self-Hosted)** | **Real Open-Source Web App** | **`5.31`** | **`10.35`** (`match=4/8, O=83.3%, B=84.8%`) | **`91.66%`** | `43.15%` | Live ClojureScript/SVG viewport, `#31EFB8` pill mask, aspect-unlock + toast wait |
| **`photoshop` (Pixel / Photoshop)** | Built-in Web Replica | **`1.55`** | **`2.73`** (`O=100.0%` on both episodes) | **`100.0%`** | `1.08%` | Dark-mode macOS FileChooser + Transform X/Y/W/H inspector |
| **`inkscape` (Vector / Inkscape Web)** | Built-in Web Replica | **`1.39`** | **`2.77`** (`O=100.0%` on `test-00024`) | `50.00%` | `0.70%` | `Ctrl+I` import + top-bar W/H/X/Y numeric entry |
| **`slides` (Deck / Google Slides)** | Built-in Web Replica | **`1.09`** | **`1.13`** (`1.06` on `test-00040`, `match=4/16`) | **`83.34%`** | `50.70%` | `look.offset`-invariant `Open`-anchored List-View toggle |
| **`canva` (Template / Canva)** | Built-in Web Replica | **`0.49`** | **`0.98`** (`O=100.0%` on `test-00024`) | `50.00%` | `0.70%` | Uploads flyout upload-then-click two-step placement |
| **`powerpoint` (Present / PowerPoint)** | Built-in Web Replica | **`0.45`** | **`0.90`** (`match=6/8, B=100.0%` on `test-00040`) | `25.00%` | `50.00%` | Windows `File name:` 1-turn open + macOS subfolder traversal |
| **`inkscape-desktop` (Inkscape 1.3 GTK3)** | **Real Linux X11 Desktop App** | `0.00` | `0.00` (`2/2` completed) | `0.00%` | `0.00%` | Live X11 GTK3 FileChooser + `CMD 4`-decoded `SVG Input` / `Bitmap Import` dialog |

### 2.3 Contextualization Against Published DesignWorld-Bench Reference Strata (`11,760` Attempts)

| System / Reference Stratum | Category | Mean Score | 95% CI | Exact Rebuilds (`>=99`) | Parameters / Dependencies |
|---|---|---:|---|---:|---|
| Proprietary VLM Benchmark Ceiling (11,760-Run Max Config) | Proprietary VLM | `73.0` | `± 1.2` | `0` | Frontier Proprietary VLM |
| DesignWorld-35B-RL (6 Web Replicas) | Open-Weights RL (35B MoE + SFT + RL) | `46.4` | — | `0` | 35B MoE + SFT + RL |
| DesignWorld-35B-RL (Overall) | Open-Weights RL (35B MoE + SFT + RL) | `41.7` | `± 1.9` | `0` | 35B MoE + SFT + RL |
| DesignWorld-35B-RL (8 Real Apps) | Open-Weights RL (35B MoE + SFT + RL) | `38.1` | — | `0` | 35B MoE + SFT + RL |
| Open-Weights 35B MoE SFT Baseline | Open-Weights SFT | `35.6` | — | `0` | 35B MoE + SFT |
| **`hx:observation-fiber` (`html` Easy-10)** | **Pure `.hypercubical -> ISO C11`** | **`28.7`** | `13.3–44.2` | `0` (max **`71.51`**) | **No neural weights · No external OCR/SIFT** |
| **`hx:observation-fiber` (`tools` Easy-10)** | **Pure `.hypercubical -> ISO C11`** | **`25.0`** | `11.8–38.0` | `0` (max **`60.13`**) | **No neural weights · No external OCR/SIFT** |
| **`hx:observation-fiber` (`html` Core-30)** | **Pure `.hypercubical -> ISO C11`** | **`19.74`** | `13.0–26.9` | `0` (max **`71.51`**) | **No neural weights · No external OCR/SIFT** |
| **`hx:observation-fiber` (`tools` Core-30)** | **Pure `.hypercubical -> ISO C11`** | **`16.86`** | `11.2–23.1` | `0` (max **`60.13`**) | **No neural weights · No external OCR/SIFT** |
| Open-Weights 35B MoE Base (Pre-SFT) | Open-Weights Base | `4.1` | — | `0` | 35B MoE Base |

---

## 3. `.hypercubical -> ISO C11` Engine Architecture (`CMD 0..7`)

- **`CMD 0` & `CMD 1` (`dwe-build-integral`, `dwe-haar-moment-scan`)**: 2D Summed-Area Tables and 3×3 multi-scale Haar dipole spatial proposals over `|T - q(d)|`.
- **`CMD 2` (`dwe-maint-residual-gain`)**: Incremental `MaintLaw` Truncated-L1 (`τ = 52`) occlusion-masked residual gain and closed-form opacity fitting.
- **`CMD 3` (`dwe-z-order-dominance`)**: Pairwise Cauchy–Binet alpha-compositing paint-order graph (`A over B` vs. `B over A`) on overlapping layer intersections.
- **`CMD 4` (`dwe-glyph-fiber-decode`)**: 64-bit Font-Dictionary Glyph-Fiber Viterbi dynamic programming over declared Google Fonts and 11px OS FileChooser UI bitplanes.
- **`CMD 5` (`dwe-hungarian-dp`)**: Exact `2^N` bitmask-DP Hungarian 1-to-1 structural layer matching.
- **`CMD 6` (`dwe-screen-diff-box`)**: Receptive differential GUI stateboxes stripping `#0D99FF` (Figma) and `#31EFB8` (Penpot) selection chrome across `1280×800` screenshots.
- **`CMD 7` (`dwe-warrant-gate`)**: Live empirical Reward-v3 `(S_bp, V_bp, O_bp, B_bp)` canvas warrant gate blocking premature `submit()`.

---

## 4. Local Reproduction

```bash
# 1. Compile emitted ISO C11 shared library
cc -O3 -fPIC -shared dwe_engine_emitted.c -o libhx_designworld.so

# 2. Run Core-30 (`html`, `tools`) + all 8 Open GUI Apps (`gui`) through unmodified `rollout.py`
python3 run_hx_benchmark.py \
  --base-url http://127.0.0.1:8000 \
  --surfaces html,tools,gui \
  --gui-skins figma,canva,photoshop,slides,powerpoint,inkscape,inkscape-desktop,penpot \
  --gui-tasks-per-skin 2 \
  --out results/designworld_v2

# 3. Rebuild interactive monograph (`docs/index.html`)
python3 build_showcase.py --results-dir results/designworld_v2 --docs-out docs/index.html
```

---

## 5. License

Copyright © 2026 Hyperactive Labs, Inc. and Avik Jain (`root@hyperactivity.ai`).  
Licensed under the **Hyperactive Anti-Capitalist Commons & Commercial License v1.0** ([`LICENSE`](LICENSE)).
