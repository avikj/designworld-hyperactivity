#!/usr/bin/env python3
"""
hx_designworld_elf.py — Native Binary Pipe Driver for Zero-GCC, Zero-Libc ELF64 `designworld-hx`

Streams 32-byte observation-fiber & layer-similarity frames over OS stdin/stdout pipes into the
standalone static Linux x86-64 ELF64 binary synthesized directly from `designworld-loop.hypercubical`
via `#build-loop` (zero gcc, zero libc, zero dynamic linker, bounded loop state).

Frame ABI (little-endian):
  Input (32 bytes = `<4Q`):
    w0 : target_layers (8b) | matched_layers (8b) | extra_layers (8b) | tol_bp (16b) | reset_flag (8b)
    w1 : s_bp (16b) | v_bp (16b) | o_bp (16b) | b_bp (16b)    [each in 0..10000 basis points]
    w2 : typo_res_bp (16b) | pixel_res_bp (16b) | (row0_3x10b << 32)
    w3 : row1_3x10b (30b) | (row2_3x10b << 30)

  Output (8 bytes = `<Q`):
    out0 : submit_warranted (4b: 0 or 1)
           | (best_perm_id << 4)        [0..5 over S_3 = {(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)}]
           | (fiber_mask << 8)          [4-bit DesignStandpoint observation fiber]
           | (score_v3_bp << 16)        [certified DesignWorld Reward-v3 basis points 0..10000]
           | (best_assign_sim << 32)    [optimal 1-to-1 layer assignment similarity sum]
           | (step_count_16b << 48)
"""

from __future__ import annotations

import os
import struct
import subprocess
import time
from typing import Dict, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PERM3_TABLE: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)
DEFAULT_ELF_PATHS: Tuple[str, ...] = (
    os.path.join(HERE, "designworld-hx"),
    os.path.join(HERE, "..", "hyperactivity", "build", "designworld-hx"),
    os.path.join(os.path.expanduser("~"), "hyperactivity", "build", "designworld-hx"),
    os.path.join(os.path.expanduser("~"), "avikj", "hyperactivity", "build", "designworld-hx"),
)


def resolve_designworld_elf(explicit_path: Optional[str] = None) -> str:
    candidates = ([explicit_path] if explicit_path else []) + list(DEFAULT_ELF_PATHS)
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return os.path.abspath(path)
    raise FileNotFoundError(
        "Standalone ELF64 `designworld-hx` binary not found; build it via "
        "`./build/cubical experiments/designworld/designworld-loop.hypercubical`."
    )


def pack_row_3x10(scores: Sequence[int]) -> int:
    vals = list(scores[:3]) + [0] * max(0, 3 - len(scores))
    out = 0
    for idx, val in enumerate(vals):
        out |= (max(0, min(1023, int(val))) & 0x3FF) << (10 * idx)
    return out


def unpack_decision64(out0: int) -> Dict[str, object]:
    perm_id = (out0 >> 4) & 0xF
    score_bp = (out0 >> 16) & 0xFFFF
    return {
        "submit_warranted": bool(out0 & 0x1),
        "perm_id": perm_id,
        "assignment": PERM3_TABLE[perm_id] if perm_id < len(PERM3_TABLE) else (0, 1, 2),
        "fiber": (out0 >> 8) & 0xFF,
        "score_v3_bp": score_bp,
        "score_v3_pct": round(score_bp / 100.0, 2),
        "best_assign_sim": (out0 >> 32) & 0xFFFF,
        "steps": (out0 >> 48) & 0xFFFF,
    }


class HXDesignWorldElf:
    """Persistent zero-libc ELF64 `designworld-hx` verifier coprocess over OS pipes."""

    def __init__(self, elf_path: Optional[str] = None) -> None:
        self.elf_path = resolve_designworld_elf(elf_path)
        with open(self.elf_path, "rb") as f:
            magic = f.read(4)
        if magic != b"\x7fELF":
            raise ValueError(f"{self.elf_path} is not an ELF binary (magic={magic!r})")
        self._proc = subprocess.Popen(
            [self.elf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )

    def verify_step(
        self,
        *,
        target_layers: int,
        matched_layers: int,
        extra_layers: int,
        s_bp: int,
        v_bp: int,
        o_bp: int,
        b_bp: int,
        typo_res_bp: int,
        pixel_res_bp: int,
        tol_bp: int = 250,
        sim_matrix_3x3: Optional[Sequence[Sequence[int]]] = None,
        reset_fiber: bool = False,
    ) -> Dict[str, object]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        rows = list(sim_matrix_3x3 or ((1000, 0, 0), (0, 1000, 0), (0, 0, 1000)))
        while len(rows) < 3:
            rows.append((0, 0, 0))
        r0 = pack_row_3x10(rows[0])
        r1 = pack_row_3x10(rows[1])
        r2 = pack_row_3x10(rows[2])
        w0 = (
            (int(target_layers) & 0xFF)
            | ((int(matched_layers) & 0xFF) << 8)
            | ((int(extra_layers) & 0xFF) << 16)
            | ((max(0, min(65535, int(tol_bp))) & 0xFFFF) << 24)
            | ((1 if reset_fiber else 0) << 40)
        )
        w1 = (
            (max(0, min(10000, int(s_bp))) & 0xFFFF)
            | ((max(0, min(10000, int(v_bp))) & 0xFFFF) << 16)
            | ((max(0, min(10000, int(o_bp))) & 0xFFFF) << 32)
            | ((max(0, min(10000, int(b_bp))) & 0xFFFF) << 48)
        )
        w2 = (
            (max(0, min(65535, int(typo_res_bp))) & 0xFFFF)
            | ((max(0, min(65535, int(pixel_res_bp))) & 0xFFFF) << 16)
            | ((r0 & 0x3FFFFFFF) << 32)
        )
        w3 = (r1 & 0x3FFFFFFF) | ((r2 & 0x3FFFFFFF) << 30)
        self._proc.stdin.write(struct.pack("<4Q", w0, w1, w2, w3))
        reply = self._proc.stdout.read(8)
        if len(reply) != 8:
            raise RuntimeError(f"Short read from designworld-hx ELF64 ({len(reply)} bytes)")
        (out0,) = struct.unpack("<Q", reply)
        return unpack_decision64(out0)

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=5)

    def __enter__(self) -> "HXDesignWorldElf":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def self_test() -> Dict[str, object]:
    elf = resolve_designworld_elf()
    size_bytes = os.path.getsize(elf)
    with HXDesignWorldElf(elf) as proc:
        # 1. Frontier Failure Mode 01 ("Good enough; submit." — 2/8 postcard layers placed) -> REJECTED!
        r1 = proc.verify_step(
            target_layers=8,
            matched_layers=2,
            extra_layers=0,
            s_bp=2500,
            v_bp=4000,
            o_bp=10000,
            b_bp=10000,
            typo_res_bp=0,
            pixel_res_bp=1800,
            tol_bp=250,
            sim_matrix_3x3=((60, 55, 0), (55, 0, 10), (0, 50, 90)),
        )
        assert r1["submit_warranted"] is False, r1
        assert r1["assignment"] == (1, 0, 2) and r1["best_assign_sim"] == 200, r1

        # 2. Anti-shortcut gate: S=0 blocks 100% visual match (score = 0.00)!
        r2 = proc.verify_step(
            target_layers=8,
            matched_layers=0,
            extra_layers=1,
            s_bp=0,
            v_bp=10000,
            o_bp=10000,
            b_bp=10000,
            typo_res_bp=5000,
            pixel_res_bp=0,
            tol_bp=250,
        )
        assert r2["submit_warranted"] is False and r2["score_v3_bp"] == 0, r2

        # 3. Exact rebuild: 8/8 layers matched, 0 extra decoys, residuals <= tol -> WARRANTED!
        r3 = proc.verify_step(
            target_layers=8,
            matched_layers=8,
            extra_layers=0,
            s_bp=9980,
            v_bp=9990,
            o_bp=10000,
            b_bp=10000,
            typo_res_bp=40,
            pixel_res_bp=65,
            tol_bp=250,
            reset_fiber=False,
        )
        # Note: after reset_fiber=True on episode start, exact witness collapses fiber to 1 (DWExactRebuild)
        assert r3["submit_warranted"] is True, r3
        assert r3["score_v3_bp"] >= 9980, r3

        r4 = proc.verify_step(
            target_layers=12,
            matched_layers=12,
            extra_layers=0,
            s_bp=10000,
            v_bp=10000,
            o_bp=10000,
            b_bp=10000,
            typo_res_bp=0,
            pixel_res_bp=0,
            tol_bp=200,
            reset_fiber=True,
        )
        assert r4["submit_warranted"] is True and r4["score_v3_bp"] == 10000, r4

    # 4. Throughput benchmark: 50,000 raw syscall frames
    frame = struct.pack("<4Q", 12 | (12 << 8) | (200 << 24), 10000 | (10000 << 16) | (10000 << 32) | (10000 << 48), 0, 0)
    n_frames = 50000
    t0 = time.perf_counter()
    completed = subprocess.run([elf], input=frame * n_frames, capture_output=True, check=True)
    dt = time.perf_counter() - t0
    assert len(completed.stdout) == 8 * n_frames
    return {
        "elf_bytes": size_bytes,
        "frames": n_frames,
        "elapsed_ms": round(dt * 1000.0, 2),
        "verifications_per_sec": round(n_frames / dt, 1),
        "us_per_verification": round((dt * 1e6) / n_frames, 3),
    }


if __name__ == "__main__":
    stats = self_test()
    print(f"Verified standalone zero-libc ELF64 designworld-hx: {stats}")
