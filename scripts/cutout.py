#!/usr/bin/env python3
"""Cross-platform 100% offline foreground cutout engine (replaces macOS-only cut.swift).

Runs completely offline on Linux / Windows / macOS pure-CPU sandboxes with zero external APIs:
- Primary: bundled Apache-2.0 ONNX models (`assets/models/pphumanseg.onnx` + `u2netp.onnx`)
  via `onnxruntime` if installed, or natively via OpenCV `cv2.dnn` (zero onnxruntime required!).
- Fallback (pure Pillow+NumPy container without OpenCV): border-prior LAB/RGB saliency matte.
- Tightly crops RGBA sprite to foreground instance extent (exact parity with Apple Vision
  `VNGenerateForegroundInstanceMaskRequest(croppedToInstancesExtent: true)`), plus stores
  normalized bounding box `[u0, v0, u1, v1]` in source photo coordinates for seamless handoffs.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

try:
    import onnxruntime as ort  # type: ignore
except Exception:
    ort = None  # type: ignore

SKILL_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = SKILL_DIR / "assets" / "models"


class _OnnxRunner:
    def __init__(self, model_path: Path, threads: int = 4):
        self.backend: Optional[str] = None
        self.ort_sess = None
        self.in_name = ""
        self.out_names: List[str] = []
        self.cv_net = None

        if not model_path.is_file():
            return

        if ort is not None:
            try:
                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                opts.intra_op_num_threads = threads
                self.ort_sess = ort.InferenceSession(
                    str(model_path), opts, providers=["CPUExecutionProvider"]
                )
                self.in_name = self.ort_sess.get_inputs()[0].name
                self.out_names = [o.name for o in self.ort_sess.get_outputs()]
                self.backend = "ort"
                return
            except Exception:
                self.ort_sess = None

        if cv2 is not None:
            try:
                try:
                    weights = np.fromfile(model_path, dtype=np.uint8)
                    net = cv2.dnn.readNetFromONNX(weights)
                except Exception:
                    net = cv2.dnn.readNetFromONNX(str(model_path))
                self.cv_net = net
                self.out_names = list(net.getUnconnectedOutLayersNames())
                self.backend = "cv2"
            except Exception:
                self.cv_net = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    def run(self, tensor: np.ndarray) -> List[np.ndarray]:
        arr = np.ascontiguousarray(tensor, dtype=np.float32)
        if self.backend == "ort" and self.ort_sess is not None:
            return list(self.ort_sess.run(self.out_names, {self.in_name: arr}))
        if self.backend == "cv2" and self.cv_net is not None:
            self.cv_net.setInput(arr)
            if len(self.out_names) > 1:
                outs = self.cv_net.forward(self.out_names)
                return list(outs) if isinstance(outs, (list, tuple)) else [outs]
            return [self.cv_net.forward()]
        return []


def _guided_refine(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if cv2 is None:
        return mask
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    radius = max(2, max(gray.shape) // 200)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.blur(gray, k)
    mean_m = cv2.blur(mask, k)
    mean_gm = cv2.blur(gray * mask, k)
    mean_gg = cv2.blur(gray * gray, k)
    slope = (mean_gm - mean_g * mean_m) / (mean_gg - mean_g * mean_g + 0.0025)
    matte = cv2.blur(slope, k) * gray + cv2.blur(mean_m - slope * mean_g, k)
    return np.clip((matte - 0.14) / 0.72, 0.0, 1.0).astype(np.float32)


def _keep_salient_components(mask: np.ndarray, min_rel: float = 0.08) -> np.ndarray:
    if cv2 is None:
        return mask
    bin_m = (mask > 0.35).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if num <= 2:
        return mask
    areas = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, num)]
    areas.sort(reverse=True)
    largest = areas[0][0]
    keep = np.zeros_like(bin_m)
    for area, idx in areas:
        if area >= largest * min_rel:
            keep[labels == idx] = 1
    # Soften keep gate slightly to preserve hair/edges
    gate = cv2.GaussianBlur(keep.astype(np.float32), (5, 5), 1.2)
    return mask * np.clip(gate * 1.4, 0.0, 1.0)


def _fallback_saliency(rgb: np.ndarray) -> np.ndarray:
    """Pure NumPy/Pillow border-contrast saliency fallback if OpenCV and onnxruntime are both absent."""
    h, w = rgb.shape[:2]
    arr = rgb.astype(np.float32)
    border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
    # Center prior
    yy = (np.linspace(-1.0, 1.0, h, dtype=np.float32))[:, None]
    xx = (np.linspace(-1.0, 1.0, w, dtype=np.float32))[None, :]
    center_w = np.exp(-0.55 * (xx * xx + yy * yy))
    sal = dist * (0.45 + 0.55 * center_w)
    lo, hi = np.percentile(sal, [40, 86])
    m = np.clip((sal - lo) / max(float(hi - lo), 1e-4), 0.0, 1.0)
    # Push core subject solidly opaque while keeping soft edges
    m = np.clip((m - 0.22) / 0.45, 0.0, 1.0)
    m_pil = Image.fromarray((m * 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=1.5))
    return (np.array(m_pil, dtype=np.float32) / 255.0)


class ForegroundCutoutEngine:
    """Lazy-loaded offline foreground extractor supporting person, object, and auto fusion."""

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = models_dir or MODELS_DIR
        self._human: Optional[_OnnxRunner] = None
        self._u2net: Optional[_OnnxRunner] = None

    def _ensure_models(self) -> None:
        if self._human is None:
            self._human = _OnnxRunner(self.models_dir / "pphumanseg.onnx")
        if self._u2net is None:
            self._u2net = _OnnxRunner(self.models_dir / "u2netp.onnx")

    def _predict_human(self, rgb: np.ndarray) -> np.ndarray:
        self._ensure_models()
        h, w = rgb.shape[:2]
        if self._human is None or not self._human.available:
            return np.zeros((h, w), dtype=np.float32)
        if cv2 is not None:
            small = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        else:
            small = np.array(
                Image.fromarray(rgb).resize((192, 192), Image.Resampling.BILINEAR), dtype=np.float32
            ) / 255.0
        inp = ((small - 0.5) / 0.5).transpose(2, 0, 1)[None]
        outs = self._human.run(inp)
        if not outs:
            return np.zeros((h, w), dtype=np.float32)
        out = outs[0][0]
        if out.min() >= -0.02 and out.max() <= 1.02:
            prob = out[1]
        else:
            logits = out - out.max(axis=0, keepdims=True)
            ex = np.exp(logits)
            prob = ex[1] / np.maximum(ex.sum(axis=0), 1e-6)
        if cv2 is not None:
            mask = cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            mask = np.array(
                Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
                dtype=np.float32,
            ) / 255.0
        mask = _guided_refine(rgb, np.clip(mask, 0.0, 1.0))
        return np.clip((mask - 0.22) / 0.56, 0.0, 1.0).astype(np.float32)

    def _predict_u2net(self, rgb: np.ndarray) -> np.ndarray:
        self._ensure_models()
        h, w = rgb.shape[:2]
        if self._u2net is None or not self._u2net.available:
            return _fallback_saliency(rgb)
        scale = 320.0 / float(max(w, h))
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        if cv2 is not None:
            reduced = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
            pad_x, pad_y = 320 - sw, 320 - sh
            left, top = pad_x // 2, pad_y // 2
            reduced = cv2.copyMakeBorder(reduced, top, pad_y - top, left, pad_x - left, cv2.BORDER_REFLECT)
        else:
            reduced = np.array(
                Image.fromarray(rgb).resize((sw, sh), Image.Resampling.LANCZOS), dtype=np.float32
            )
            pad_x, pad_y = 320 - sw, 320 - sh
            left, top = pad_x // 2, pad_y // 2
            reduced = np.pad(reduced, ((top, pad_y - top), (left, pad_x - left), (0, 0)), mode="reflect")
        reduced /= max(1.0, float(reduced.max()))
        reduced -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        reduced /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        outs = self._u2net.run(reduced.transpose(2, 0, 1)[None])
        if not outs:
            return _fallback_saliency(rgb)
        raw = outs[0][0, 0][top : top + sh, left : left + sw]
        lo, hi = float(raw.min()), float(raw.max())
        if hi - lo < 1e-4:
            return np.zeros((h, w), dtype=np.float32)
        norm = (raw - lo) / (hi - lo)
        if cv2 is not None:
            mask = cv2.resize(norm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            mask = np.array(
                Image.fromarray((np.clip(norm, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
        mask = _guided_refine(rgb, np.clip(mask, 0.0, 1.0))
        return np.clip((mask - 0.18) / 0.64, 0.0, 1.0).astype(np.float32)

    def extract(
        self,
        img: np.ndarray,
        mode: Union[bool, str] = "auto",
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        """Extract foreground RGBA tightly cropped to instance bounds.

        Returns (cropped_rgba_uint8, normalized_bbox_uv01).
        If img already has meaningful transparency (RGBA), crops directly without re-segmenting.
        """
        h, w = img.shape[:2]
        # Respect already-transparent RGBA inputs
        if img.ndim == 3 and img.shape[2] == 4 and float((img[:, :, 3] < 245).mean()) > 0.05:
            rgba = img.copy()
            alpha = rgba[:, :, 3]
        else:
            rgb = img[:, :, :3] if img.ndim == 3 else np.stack([img] * 3, axis=2)
            m_str = "auto" if mode is True else str(mode).lower().strip()
            if m_str == "person":
                matte = self._predict_human(rgb)
                if float((matte > 0.5).mean()) < 0.008:
                    matte = self._predict_u2net(rgb)
            elif m_str in ("object", "pet", "saliency"):
                matte = self._predict_u2net(rgb)
            else:
                # Smart auto fusion: combine human silhouette + salient object/gear when overlapping
                h_m = self._predict_human(rgb)
                u_m = self._predict_u2net(rgb)
                h_bin = h_m > 0.5
                u_bin = u_m > 0.5
                h_area = float(h_bin.mean())
                u_area = float(u_bin.mean())
                if h_area >= 0.018:
                    overlap = float((h_bin & u_bin).sum()) / max(1.0, float(h_bin.sum()))
                    # If U2Net overlaps the person well (e.g. skier+skis, climber+chalkbag), preserve gear
                    if overlap >= 0.35 and u_area <= max(0.75, h_area * 2.4):
                        matte = np.maximum(h_m, u_m * 0.94)
                    else:
                        matte = h_m
                elif u_area >= 0.006:
                    matte = u_m
                else:
                    matte = np.maximum(h_m, u_m)

            matte = _keep_salient_components(matte)
            alpha = np.clip(matte * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            rgba = np.dstack([rgb, alpha])

        ys, xs = np.nonzero(alpha > 20)
        if len(xs) < 16:
            return rgba, (0.0, 0.0, 1.0, 1.0)
        x0 = max(0, int(xs.min()) - 2)
        y0 = max(0, int(ys.min()) - 2)
        x1 = min(w, int(xs.max()) + 3)
        y1 = min(h, int(ys.max()) + 3)
        cropped = np.ascontiguousarray(rgba[y0:y1, x0:x1])
        bbox_uv = (x0 / float(w), y0 / float(h), x1 / float(w), y1 / float(h))
        return cropped, bbox_uv
