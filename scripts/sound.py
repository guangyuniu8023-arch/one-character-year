#!/usr/bin/env python3
"""Procedural foley synthesizer — exact mathematical port of upstream scripts/sound.js.

Synthesizes sample-accurate 48 kHz mono float32 tactile click, camera shutter,
typewriter tick, and transition swish cues synced to chapter clocks.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

SR = 48000


def synthesize_foley(scenes: Sequence[dict], total_frames: int, fps: int) -> bytes:
    """Return raw little-endian float32 mono PCM bytes matching upstream sound.js."""
    n_samples = int(round((total_frames * SR) / float(fps)))
    signal = np.zeros(n_samples, dtype=np.float32)

    seed = 51

    def next_noise_array(count: int) -> np.ndarray:
        nonlocal seed
        out = np.empty(count, dtype=np.float64)
        s = seed
        for i in range(count):
            s = (s * 16807) % 2147483647
            out[i] = s / 1073741823.5 - 1.0
        seed = s
        return out

    def emit_click(t: float, amp: float) -> None:
        length = 0.075
        frm = int(round(t * SR))
        count = int(math.ceil(length * SR))
        if frm >= n_samples or frm + count <= 0:
            return
        # Match upstream exact loop: for (k=0; k < len*sr && from+k < signal.length; k++)
        limit = min(count, n_samples - frm) if frm >= 0 else count
        if limit <= 0:
            return
        # Note: in JS, noise() is only invoked when from + k >= 0
        k_start = max(0, -frm)
        k_end = min(int(math.ceil(length * SR)), n_samples - frm)
        # Strict JS condition: k < length * SR (0.075 * 48000 = 3600.0)
        max_k = int(math.ceil(length * SR - 1e-12))
        k_end = min(max_k, n_samples - frm)
        if k_end <= k_start:
            return
        n_active = k_end - k_start
        ns = next_noise_array(n_active)
        z = 0.0
        z_arr = np.empty(n_active, dtype=np.float64)
        for idx in range(n_active):
            z += 0.62 * (ns[idx] - z)
            z_arr[idx] = z
        ks = np.arange(k_start, k_end, dtype=np.float64)
        v = ks / float(SR)
        x = v / length
        wav = (
            amp
            * np.exp(-x * 10.0)
            * (
                z_arr * 0.45
                + np.sin(v * 14865.0) * 0.26
                + np.sin(v * 5600.0) * 0.44
                + np.sin(v * 7644.0) * 0.23
            )
        )
        signal[frm + k_start : frm + k_end] += wav.astype(np.float32)

    def emit_swish(t: float, d: float, amp: float, cut: float) -> None:
        if d <= 0.0:
            return
        frm = int(round(t * SR))
        max_k = int(math.ceil(d * SR - 1e-12))
        k_start = max(0, -frm)
        k_end = min(max_k, n_samples - frm)
        if k_end <= k_start:
            return
        n_active = k_end - k_start
        ns = next_noise_array(n_active)
        ks = np.arange(k_start, k_end, dtype=np.float64)
        xs = ks / (d * SR)
        z = 0.0
        y = 0.0
        bp = np.empty(n_active, dtype=np.float64)
        for idx in range(n_active):
            z += (0.021 + cut * xs[idx]) * (ns[idx] - z)
            y += 0.015 * (z - y)
            bp[idx] = z - y
        env = np.sin(xs * math.pi) ** 2
        signal[frm + k_start : frm + k_end] += (amp * bp * env).astype(np.float32)

    for s in scenes:
        offset = s["first"] / float(fps)
        has_char = bool(s.get("char"))
        if has_char and s.get("cues") is None:
            for i, p in enumerate(s["shots"]):
                t = offset + p["start"]
                if i == 0:
                    emit_click(t, 0.32)
                    emit_click(t + 0.081, 0.15)
                if s.get("shutter"):
                    emit_swish(t, 0.15, 0.28, 0.3)
                    emit_click(t, 0.38)
                    emit_click(t + 0.11, 0.31)
                elif i > 0:
                    emit_swish(t, min(0.36, p["sec"] * 0.45), 0.24, 0.14)
            note = s.get("note")
            if note:
                for i in range(len(note)):
                    emit_click(offset + s["lead"] + (i + 1) / 14.0, 0.18)
        elif not has_char:
            emit_click(offset + s["duration"] - 0.38, 0.34)

        for cue in s.get("cues") or []:
            ctime, ctype = float(cue[0]), str(cue[1])
            if ctype == "swish":
                emit_swish(offset + ctime, 0.42, 0.32, 0.13)
            else:
                emit_click(offset + ctime, 0.32)

        if not s.get("last"):
            emit_swish(offset + s["duration"] - 0.24, 0.43, 0.33, 0.055)

    return np.ascontiguousarray(signal, dtype="<f4").tobytes()
