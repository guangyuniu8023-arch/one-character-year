#!/usr/bin/env python3
"""Choreography & frame renderer for one-character-year.

Faithfully reproduces all 7 upstream modes from motion.js (`window`, `iris`, `open`,
`turn`, `actor`, `path`, `ink`), adds 4 signature stroke-choreography modes generalizing
the upstream masterpieces (`split_lift`, `tilt_level`, `compress_reveal`, `stroke_pin`),
and provides a 100% declarative, sandbox-safe JSON `layers` + `dot_path` engine
(using a strict pure-math AST evaluator with zero eval/exec) for arbitrary custom
stroke choreography with zero visual degradation.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

from stage import (
    INK,
    PALETTE,
    PAPER,
    WHITE,
    Stage,
    back,
    clamp,
    ease,
    mix,
    resolve_color,
)

PI = math.pi


# ---------------------------------------------------------------------------
# Safe pure-math AST expression evaluator for declarative layers / dot_path
# ---------------------------------------------------------------------------

_ALLOWED_FUNCS: Dict[str, Callable[..., float]] = {
    "ease": ease,
    "back": back,
    "clamp": clamp,
    "mix": mix,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "atan2": math.atan2,
    "hypot": math.hypot,
    "sqrt": math.sqrt,
    "abs": abs,
    "exp": math.exp,
    "min": min,
    "max": max,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
}

_EXPR_CACHE: Dict[str, ast.Expression] = {}


def eval_expr(val: Any, env: Dict[str, float]) -> float:
    """Evaluate a numeric literal or safe pure-math expression string over scalar frame vars."""
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        raise ValueError(f"Expected number or math expression string, got {val!r}")
    expr = val.strip()
    if expr in env:
        return float(env[expr])
    tree = _EXPR_CACHE.get(expr)
    if tree is None:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid math expression {expr!r}: {exc}") from exc
        _EXPR_CACHE[expr] = tree
    return float(_eval_node(tree.body, env))


def eval_cond(val: Any, env: Dict[str, float]) -> bool:
    if val is None:
        return True
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    expr = str(val).strip()
    tree = _EXPR_CACHE.get(expr)
    if tree is None:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid condition expression {expr!r}: {exc}") from exc
        _EXPR_CACHE[expr] = tree
    return bool(_eval_node(tree.body, env))


def _eval_node(node: ast.AST, env: Dict[str, float]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ValueError(f"Disallowed literal in expression: {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id == "pi":
            return PI
        raise ValueError(f"Unknown variable {node.id!r} in expression")
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Not):
            return not bool(v)
        raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        a = float(_eval_node(node.left, env))
        b = float(_eval_node(node.right, env))
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b if abs(b) > 1e-12 else 0.0
        if isinstance(node.op, ast.Pow):
            return a ** b
        if isinstance(node.op, ast.Mod):
            return a % b if abs(b) > 1e-12 else 0.0
        raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_node(comp, env)
            ok = False
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            else:
                raise ValueError(f"Disallowed comparison: {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_node(v, env)) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_node(v, env)) for v in node.values)
        raise ValueError(f"Disallowed bool op: {type(node.op).__name__}")
    if isinstance(node, ast.IfExp):
        return _eval_node(node.body, env) if bool(_eval_node(node.test, env)) else _eval_node(node.orelse, env)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError(f"Disallowed function call in expression")
        fn = _ALLOWED_FUNCS[node.func.id]
        args = [float(_eval_node(a, env)) for a in node.args]
        return fn(*args)
    raise ValueError(f"Disallowed AST node in expression: {type(node).__name__}")


def _eval_seq(seq: Sequence[Any], env: Dict[str, float]) -> List[float]:
    return [eval_expr(x, env) for x in seq]


# ---------------------------------------------------------------------------
# Helpers & cached ink silhouette
# ---------------------------------------------------------------------------

def _get_ink_sprite(letter: np.ndarray, image: dict) -> np.ndarray:
    """Create and cache a 1080x1080 RGBA sprite of image cropped inside glyph silhouette."""
    cache = image.setdefault("_ink_cache", {})
    key = id(letter)
    if key in cache:
        return cache[key]
    im = image["img"]
    ih, iw = im.shape[:2]
    focus = image.get("focus") or [0.5, 0.5, 1.0]
    fx = float(focus[0]) if len(focus) > 0 else 0.5
    fy = float(focus[1]) if len(focus) > 1 else 0.5
    z = float(focus[2]) if len(focus) > 2 else 1.0
    s = max(1080.0 / iw, 1080.0 / ih) * z
    w_s = iw * s
    h_s = ih * s
    left = max(1080.0 - w_s, min(0.0, 540.0 - w_s * fx))
    top = max(1080.0 - h_s, min(0.0, 540.0 - h_s * fy))
    if cv2 is not None:
        M = np.array([[s, 0.0, left], [0.0, s, top]], dtype=np.float64)
        interp = cv2.INTER_AREA if s < 0.7 else cv2.INTER_LINEAR
        rgb_src = im[:, :, :3]
        warped = cv2.warpAffine(rgb_src, M, (1080, 1080), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    else:
        inv = np.array([[1.0 / s, 0.0, -left / s], [0.0, 1.0 / s, -top / s]], dtype=np.float64)
        pil_im = Image.fromarray(im[:, :, :3], mode="RGB")
        warped_pil = pil_im.transform(
            (1080, 1080),
            Image.Transform.AFFINE,
            tuple(inv.flatten()),
            resample=Image.Resampling.BICUBIC,
        )
        warped = np.array(warped_pil, dtype=np.uint8)
    sprite = np.empty((1080, 1080, 4), dtype=np.uint8)
    sprite[:, :, :3] = warped
    sprite[:, :, 3] = letter[:, :, 3]
    cache[key] = sprite
    return sprite


def _resolve_rect(stage: Stage, scene: dict, key: str = "rect", square: bool = False) -> List[float]:
    val = scene.get(key)
    if val is None or val == "auto":
        metrics = stage.analyze_glyph(scene["char"])
        rect = [float(v) for v in metrics["cavity"]]
    else:
        rect = [float(v) for v in val]
        # Guard against normalized [0..1] rects accidentally passed by an agent
        if len(rect) == 4 and max(rect) <= 1.5 and min(rect) >= 0.0 and rect[2] > 0.0 and rect[3] > 0.0:
            rect = [v * 1080.0 for v in rect]
    if square and len(rect) == 4:
        side = min(rect[2], rect[3])
        cx = rect[0] + rect[2] * 0.5
        cy = rect[1] + rect[3] * 0.5
        return [cx - side * 0.5, cy - side * 0.5, side, side]
    return rect


def _resolve_place(stage: Stage, scene: dict, p: dict) -> List[float]:
    pl = p.get("place") or scene.get("place")
    if pl is None or pl == "auto":
        metrics = stage.analyze_glyph(scene["char"])
        x0, y0, x1, y1 = metrics["bbox"]
        return [0.5 * (x0 + x1), float(metrics["bottom_stroke_y"]), max(280.0, (x1 - x0) * 0.44), 0.0]
    vals = [float(v) for v in pl]
    while len(vals) < 4:
        vals.append(0.0)
    return vals


def _resolve_route(stage: Stage, scene: dict) -> List[List[float]]:
    rt = scene.get("route")
    if rt is None or rt == "auto" or len(rt) < 2:
        metrics = stage.analyze_glyph(scene["char"])
        x0, _, x1, _ = metrics["bbox"]
        y = float(metrics["top_stroke_y"])
        return [[x0 + 60.0, y], [0.5 * (x0 + x1), y], [x1 - 60.0, y]]
    return [[float(pt[0]), float(pt[1])] for pt in rt]


# ---------------------------------------------------------------------------
# Reel helper & 7 upstream modes (100% parity with scripts/motion.js)
# ---------------------------------------------------------------------------

def reel(v: dict, x: float, y: float, w: float, h: float) -> None:
    st: Stage = v["stage"]
    p = v["p"]
    prev = v["prev"]
    change = v["change"]
    color = v["color"]
    scene = v["scene"]

    def show(shot: dict, dx: float, dy: float, k: float) -> None:
        st.photo(shot, x + dx, y + dy, w + 1.0, h + 1.0, 1.0 + 0.025 * k)
        if scene.get("mode") != "iris" and not scene.get("hide_stamp"):
            st.stamp(shot, x + dx + 14.0, y + dy + 14.0, color)

    def _draw() -> None:
        axis = scene.get("axis")
        vertical = axis == "y"
        shift = 1.0 if axis == "cut" else change
        dx = 0.0 if vertical else w
        dy = h if vertical else 0.0
        if prev is not None and shift < 1.0:
            show(prev, -dx * shift, -dy * shift, 1.0)
        show(p, dx * (1.0 - shift), dy * (1.0 - shift), v["progress"])

    st.clip(x, y, w, h, _draw)


def mode_window(v: dict) -> None:
    st: Stage = v["stage"]
    scene = v["scene"]
    letter = v["letter"]
    g = v["g"]
    color = v["color"]
    hit = v["hit"]
    is_iris = scene.get("mode") == "iris"
    x, y, w, h = _resolve_rect(st, scene, "rect", square=is_iris)
    st.draw_image(letter, 0.0, 0.0)
    cx, cy = x + w * 0.5, y + h * 0.5

    def _inner() -> None:
        if is_iris:
            st.ring(0.0, 0.0, w * 0.5 + 16.0, color)
            st.clip_circle(0.0, 0.0, w * 0.5, lambda: (
                reel(v, -w * 0.5, -h * 0.5, w, h),
                st.stamp(v["p"], -62.0, h * 0.23, color) if not scene.get("hide_stamp") else None,
            ))
        else:
            st.box(-w * 0.5 - 15.0, -h * 0.5 - 15.0, w + 30.0, h + 30.0, color)
            reel(v, -w * 0.5, -h * 0.5, w, h)

    st.at(cx, cy, g, 0.0, _inner)
    v["pointer"](cx, cy, hit, color)


def mode_open(v: dict) -> None:
    st: Stage = v["stage"]
    letter = v["letter"]
    g = v["g"]
    hit = v["hit"]
    scene = v["scene"]
    base_gap = float(scene.get("gap") or 400.0)
    raw_sx = scene.get("split_x")
    if raw_sx == "auto":
        sx = float(st.analyze_glyph(scene["char"])["split_x"])
    elif raw_sx is not None:
        sx = float(raw_sx)
    else:
        sx = 510.0
    left_edge = mix(sx, 510.0 - base_gap, g)
    right_edge = mix(sx, 510.0 + base_gap, g)
    open_w = right_edge - left_edge
    if open_w > 2.0:
        st.clip(
            left_edge,
            65.0,
            open_w,
            900.0,
            lambda: reel(v, 510.0 - base_gap, 65.0, base_gap * 2.0, 900.0),
        )
    a_pinch = ease(hit, -0.3, 0.0) * (1.0 - ease(hit, 0.32, 0.62))
    for sign, edge in ((-1.0, left_edge), (1.0, right_edge)):
        shift = edge - sx
        st.at(
            shift,
            0.0,
            1.0,
            0.0,
            lambda s=sign: st.clip(
                -100.0 if s < 0 else sx,
                0.0,
                (sx + 100.0) if s < 0 else (1180.0 - sx),
                1080.0,
                lambda: st.draw_image(letter, 0.0, 0.0),
            ),
        )
        px = edge + sign * 60.0
        if a_pinch > 0.002 and not scene.get("structureOnly"):
            st.alpha(a_pinch, lambda xx=px: (st.ring(xx, 530.0, 32.0, WHITE), st.ring(xx, 530.0, 32.0, INK, 6.0)))


def mode_turn(v: dict) -> None:
    st: Stage = v["stage"]
    letter = v["letter"]
    g = v["g"]
    color = v["color"]
    hit = v["hit"]
    scene = v["scene"]
    direction = float(scene.get("direction") or 1.0)
    r = (PI * 0.5) * g * direction
    st.at(510.0, 510.0 - 211.0 * g, 1.0 - 0.23 * g, r, lambda: st.draw_image(letter, -510.0, -510.0))
    st.clip(60.0, 555.0, 900.0, 522.0 * g, lambda: reel(v, 60.0, 555.0, 900.0, 522.0))
    v["pointer"](510.0 + 410.0 * math.cos(r), 510.0 - 211.0 * g + 410.0 * math.sin(r), hit, color)


def mode_actor(v: dict) -> None:
    st: Stage = v["stage"]
    letter = v["letter"]
    g = v["g"]
    color = v["color"]
    scene = v["scene"]
    p = v["p"]
    hit = v["hit"]
    u = v["u"]
    st.draw_image(letter, 0.0, 0.0)
    x, y, w, r = _resolve_place(st, scene, p)
    frm = scene.get("from")
    a, b = (float(frm[0]), float(frm[1])) if frm else (x, y + 90.0)
    arc_h = float(scene.get("arc") or 0.0)
    xx = mix(a, x, u)
    yy = mix(b, y, u) - arc_h * math.sin(PI * u)
    st.at(xx, yy, g, r, lambda: (
        st.cut(p, 0.0, 0.0, w),
        st.stamp(p, w * 0.17, -45.0, color) if not scene.get("hide_stamp") else None,
    ))
    v["pointer"](a, b, hit, color)


def mode_path(v: dict) -> None:
    st: Stage = v["stage"]
    letter = v["letter"]
    scene = v["scene"]
    g = v["g"]
    color = v["color"]
    hit = v["hit"]
    u = v["u"]
    st.draw_image(letter, 0.0, 0.0)
    if scene.get("rect"):
        x, y, w, h = _resolve_rect(st, scene, "rect")
        st.clip(
            x - 16.0,
            y + h - (h + 16.0) * g,
            w + 32.0,
            (h + 32.0) * g,
            lambda: (st.box(x - 16.0, y - 16.0, w + 32.0, h + 32.0, color), reel(v, x, y, w, h)),
        )
    points = _resolve_route(st, scene)
    n = u * (len(points) - 1)
    idx = min(len(points) - 2, max(0, int(math.floor(n))))
    ax, ay = points[idx]
    bx, by = points[idx + 1]
    frac = n - idx
    hop = float(scene.get("hop", 12.0))
    xx = mix(ax, bx, frac)
    yy = mix(ay, by, frac) - hop * abs(math.sin(u * 5.0 * PI))
    runner = scene.get("runner") or v["p"]
    rw = float(scene.get("width") or 180.0)
    tilt = float(scene.get("wobble", 0.045)) * math.sin(10.0 * PI * u)
    st.at(xx, yy, g, tilt, lambda: (
        st.cut(runner, 0.0, 0.0, rw),
        st.stamp(runner, 18.0, -28.0, color) if not scene.get("hide_stamp") else None,
    ))
    v["pointer"](points[0][0], points[0][1], hit, color)


def mode_ink(v: dict) -> None:
    st: Stage = v["stage"]
    letter = v["letter"]
    color = v["color"]
    p = v["p"]
    hit = v["hit"]
    g = v["g"]
    scene = v["scene"]
    image = p.get("backdrop") or p
    st.draw_image(letter, 0.0, 0.0)
    if g > 0.001:
        sprite = _get_ink_sprite(letter, image)
        st.clip_circle(510.0, 500.0, 790.0 * g, lambda: st.draw_image(sprite, 0.0, 0.0))
    if p.get("mask") is not None:
        x, y, w, _ = _resolve_place(st, scene, p)
        sc = g * back(v["local"] / 0.42)
        st.at(x, y, sc, 0.0, lambda: (
            st.cut(p, 0.0, 0.0, w),
            st.stamp(p, -w * 0.42, -35.0, color) if not scene.get("hide_stamp") else None,
        ))
    elif not scene.get("hide_stamp"):
        st.alpha(g, lambda: st.stamp(p, 65.0, 975.0, color))
    v["pointer"](510.0, 500.0, hit, color)


# ---------------------------------------------------------------------------
# 4 Signature High-Craft Stroke Choreography Modes (generalizing dian/ping/kun/滑/攀)
# ---------------------------------------------------------------------------

def mode_split_lift(v: dict) -> None:
    """Horizontal glyph split opening a photo right in the middle of the character.

    Supports two clean styles:
    - Default symmetric split (like '攀'): splits at `split_y` (`"auto"` or pixel 0..1080),
      lifts top half by `-lift_top * g` (default 210) AND lowers bottom half by `+lift_bottom * g`
      (default 210), unfolding the framed photo seamlessly inside the parted gap right in the
      middle of the character with zero overlap over the strokes!
    - Custom explicit rect / radial bulb mode (exact parity with `examples/dian.json`):
      when explicit `rect` or `bulb` is provided, keeps `lift_top` (default 240), `lift_bottom`
      (default 0), framed pop-out window, and radial light-up reveal + golden ripple.
    """
    st: Stage = v["stage"]
    scene = v["scene"]
    letter = v["letter"]
    g = v["g"]
    t = v["t"]
    color = v["color"]
    metrics = st.analyze_glyph(scene["char"])
    split_y = float(metrics["split_y"] if scene.get("split_y") in (None, "auto") else scene["split_y"])
    has_explicit_rect = scene.get("rect") not in (None, "auto")
    has_bulb = scene.get("bulb") is not None

    if has_explicit_rect or has_bulb:
        lift_top = float(scene.get("lift_top", 240.0))
        lift_bottom = float(scene.get("lift_bottom", 0.0))
    else:
        # Default symmetric parting so the photo expands cleanly right in the middle of the character
        lift_top = float(scene.get("lift_top", 215.0))
        lift_bottom = float(scene.get("lift_bottom", 215.0))

    # Draw parted glyph halves
    if split_y > 0:
        st.draw_image(letter, 0.0, -g * lift_top, 1080.0, split_y, src_rect=(0.0, 0.0, 1080.0, split_y))
    if split_y < 1080.0:
        st.draw_image(letter, 0.0, split_y + g * lift_bottom, 1080.0, 1080.0 - split_y, src_rect=(0.0, split_y, 1080.0, 1080.0 - split_y))

    border = float(scene.get("border", 18.0 if not (has_explicit_rect or has_bulb) else 23.0))

    if not has_explicit_rect and not has_bulb:
        # Unfold photo seamlessly inside the parted gap between top and bottom halves
        full_top = split_y - lift_top
        full_h = max(120.0, lift_top + lift_bottom)
        cur_top = split_y - lift_top * g
        cur_h = (lift_top + lift_bottom) * g
        rx, rw = 90.0, 840.0
        if cur_h > 2.0:
            def _gap_reveal() -> None:
                st.box(rx - border, full_top, rw + 2.0 * border, full_h, color)
                reel(v, rx, full_top + border, rw, max(60.0, full_h - 2.0 * border))
            st.clip(rx - border, cur_top, rw + 2.0 * border, cur_h, _gap_reveal)
        if not scene.get("hide_pointer"):
            v["pointer"](510.0, split_y, v["hit"], color)
    else:
        raw_rect = scene.get("rect")
        if raw_rect is None or raw_rect == "auto":
            win_h = max(260.0, min(480.0, lift_top + lift_bottom + 180.0))
            win_y = split_y - win_h * 0.5 - lift_top * 0.4 + lift_bottom * 0.4
            rect = [105.0, win_y, 810.0, win_h]
        else:
            rect = [float(x) for x in raw_rect]
        rx, ry, rw, rh = rect
        cx = rx + rw * 0.5
        cy = ry + rh * 0.5

        bulb = scene.get("bulb")
        contact = float(scene.get("contact", scene["shots"][1]["start"] if len(scene["shots"]) > 1 else scene["lead"] + 1.2))
        ripple_color = scene.get("ripple_color", "#ffb751")

        def _window() -> None:
            st.translate(-cx, -cy)
            st.box(rx - border, ry - border, rw + 2.0 * border, rh + 2.0 * border, color)
            if bulb is not None and len(scene["shots"]) >= 2:
                # Exact examples/dian.cjs radial light-up reveal
                s0 = scene["shots"][0]
                st.photo(s0, rx, ry, rw, rh)
                bx, by = st.point(s0, bulb, rx, ry, rw, rh)
                if v["i"] >= 1:
                    rad = 900.0 * ease(t, contact, contact + 0.55)
                    if rad > 0.5:
                        st.clip_circle(bx, by, rad, lambda: st.photo(v["p"], rx, ry, rw, rh))
                    rip_a = 1.0 - ease(t, contact, contact + 0.45)
                    if rip_a > 0.002:
                        st.alpha(rip_a, lambda: st.ring(bx, by, 36.0 + 220.0 * (t - contact), ripple_color, 8.0))
                if not scene.get("hide_stamp"):
                    st.stamp(v["p"], rx + 15.0, ry + 18.0, color)
            else:
                reel(v, rx, ry, rw, rh)

        if g > 0.001:
            st.at(cx, cy, g, 0.0, _window)

    # Optional cutout actor stepping onto the stroke when gap closes (like '攀')
    runner = scene.get("runner")
    if runner is not None and runner.get("mask") is not None:
        r_start = float(scene.get("runner_start", scene["endTime"] - 0.15))
        r_dur = float(scene.get("runner_dur", 0.55))
        pl = scene.get("runner_place") or [560.0, split_y + 12.0, 320.0, 0.0]
        rs = back((t - r_start) / max(0.05, r_dur)) if t >= r_start else 0.0
        if rs > 0.005:
            st.at(float(pl[0]), float(pl[1]), rs, float(pl[3]) if len(pl) > 3 else 0.0,
                  lambda: st.cut(runner, 0.0, 0.0, float(pl[2])))


def mode_tilt_level(v: dict) -> None:
    """Tilt-and-level stroke alignment (generalizes examples/ping.cjs).

    Measures angle between two normalized landmarks `line: [u1, v1, u2, v2]` on the photo,
    tilts the top stroke (above `split_y`) to match, reveals the clipped photo, then rotates
    both top stroke and photo together back to horizontal over `[fix_start, fix_end]`.
    """
    st: Stage = v["stage"]
    scene = v["scene"]
    letter = v["letter"]
    p = v["p"]
    t = v["t"]
    g = v["g"]
    color = v["color"]

    metrics = st.analyze_glyph(scene["char"])
    split_y = float(metrics["top_stroke_y"] + 60.0 if scene.get("split_y") in (None, "auto") else scene["split_y"])
    shift_y = float(scene.get("shift_y", 135.0))
    lower_drop = float(scene.get("lower_drop", 70.0))
    upper_lift = float(scene.get("upper_lift", 302.0))
    clip_w = float(scene.get("clip_w", 810.0))
    clip_x = float(scene.get("clip_x", 105.0))
    clip_h = float(scene.get("clip_h", 380.0))
    clip_base = float(scene.get("clip_base", split_y - 17.0))
    if scene.get("rect"):
        rect = [float(x) for x in scene["rect"]]
    else:
        # Adaptive rect centered vertically in the gap opened above split_y
        # (equals [10, -287, 1000, 590] when split_y=194 for exact ping.json parity)
        rect_y = clip_base + lower_drop - clip_h - 154.0
        rect = [10.0, rect_y, 1000.0, 590.0]
    line = scene.get("line") or [0.19, 0.40, 0.81, 0.60]
    pivot = [float(x) for x in (scene.get("pivot") or [510.0, split_y * 0.588])]
    photo_pivot = [float(x) for x in (scene.get("photo_pivot") or [510.0, rect[1] + rect[3] * 0.5])]
    fix_start = float(scene.get("fix_start", scene["lead"] + 0.80))
    fix_end = float(scene.get("fix_end", scene["lead"] + 1.41))

    def _body() -> None:
        st.translate(0.0, shift_y * g)
        x1, y1 = st.point(p, [line[0], line[1]], *rect)
        x2, y2 = st.point(p, [line[2], line[3]], *rect)
        tilt = math.atan2(y2 - y1, x2 - x1)
        fix = ease(t, fix_start, fix_end)

        # Lower part of glyph stays level as reference
        st.draw_image(letter, 0.0, lower_drop * g + split_y, 1080.0, 1080.0 - split_y,
                      src_rect=(0.0, split_y, 1080.0, 1080.0 - split_y))

        # Clipped photo rotating from tilted to level
        bottom = clip_base + g * lower_drop
        h_clip = g * clip_h
        if h_clip > 0.5:
            def _in_clip() -> None:
                def _rot_photo() -> None:
                    st.translate(-photo_pivot[0], -photo_pivot[1])
                    st.photo(p, *rect)
                st.at(photo_pivot[0], photo_pivot[1], 1.0, -tilt * fix, _rot_photo)
                if not scene.get("hide_stamp"):
                    st.stamp(p, clip_x + 18.0, clip_base - 17.0, color)
            st.clip(clip_x, bottom - h_clip, clip_w, h_clip, _in_clip)

        # Upper stroke follows roof/horizon tilt, then levels together with photo
        st.at(
            pivot[0],
            pivot[1] - upper_lift * g,
            1.0,
            tilt * (1.0 - fix) * g,
            lambda: st.draw_image(letter, -pivot[0], -pivot[1], 1080.0, split_y, src_rect=(0.0, 0.0, 1080.0, split_y)),
        )

    st.save(_body)


def mode_compress_reveal(v: dict) -> None:
    """Fixed outer frame + compressing inner radical (generalizes examples/kun.cjs & preview '困').

    Keeps the outer enclosure fixed, masks & compresses `inner_rect` upward (`direction='up'`)
    or downward (`direction='down'`) by `compress_h * g`, revealing a framed photo reel in
    the vacated cavity. Optionally pops a `runner` cutout behind the glyph top rim!
    """
    st: Stage = v["stage"]
    scene = v["scene"]
    letter = v["letter"]
    t = v["t"]
    g = v["g"]
    color = v["color"]
    bg = scene.get("bg") or PAPER

    # Optional peeking cutout drawn BEHIND the glyph (like the cat in kun.cjs)
    runner = scene.get("runner")
    if runner is not None and runner.get("mask") is not None:
        r_start = float(scene.get("runner_start", 2.61))
        r_dur = float(scene.get("runner_dur", 0.62))
        pl = scene.get("runner_place") or [731.0, 160.0, 280.0, -0.06]
        sc = back((t - r_start) / max(0.05, r_dur)) if t >= r_start else 0.0
        if sc > 0.005:
            st.at(float(pl[0]), float(pl[1]), sc, float(pl[3]) if len(pl) > 3 else 0.0,
                  lambda: st.cut(runner, 0.0, 0.0, float(pl[2])))

    st.draw_image(letter, 0.0, 0.0)

    metrics = st.analyze_glyph(scene["char"])
    inner = [float(x) for x in (metrics["inner_rect"] if scene.get("inner_rect") in (None, "auto") else scene["inner_rect"])]
    ix, iy, iw, ih = inner
    compress_h = float(scene.get("compress_h", ih * 0.585))
    direction = str(scene.get("direction", "up")).lower()
    h = g * compress_h
    if h > 0.5:
        st.box(ix, iy, iw, ih, bg)
        rem_h = max(0.0, ih - h)
        if direction == "down":
            if rem_h > 1.0:
                st.draw_image(letter, ix, iy + h, iw, rem_h, src_rect=(ix, iy, iw, ih))
            box_pad = 6.0
            st.clip(
                ix - box_pad,
                iy,
                iw + 2.0 * box_pad,
                h,
                lambda: (
                    st.box(ix - box_pad, iy, iw + 2.0 * box_pad, ih, color),
                    reel(v, ix + 18.0, iy + 12.0, iw - 36.0, max(120.0, compress_h - 12.0)),
                ),
            )
        else:
            # Exact examples/kun.cjs geometry when inner_rect=[189,208,641,598], compress_h=350
            if rem_h > 1.0:
                st.draw_image(letter, ix, iy, iw, rem_h, src_rect=(ix, iy, iw, ih))
            box_pad = 6.0
            reel_rect = scene.get("reel_rect") or [ix + 18.0, iy + ih - compress_h + 14.0, iw - 36.0, max(120.0, compress_h - 6.0)]
            st.clip(
                ix - box_pad,
                iy + ih - h,
                iw + 2.0 * box_pad,
                h,
                lambda: (
                    st.box(ix - box_pad, iy + 93.0, iw + 2.0 * box_pad, ih - 81.0, color),
                    reel(v, float(reel_rect[0]), float(reel_rect[1]), float(reel_rect[2]), float(reel_rect[3])),
                ),
            )

    ptr = scene.get("pointer_pos") or [ix + iw * 0.37, iy + ih * 0.69]
    v["pointer"](float(ptr[0]), float(ptr[1]), v["hit"], color)


def mode_stroke_pin(v: dict) -> None:
    """Stroke stretch + 2-landmark photo pin + optional character tilt & runner (motion.md / preview '滑').

    Supports:
    - `tilt`: character tilt angle in radians multiplied by `g` (e.g. `0.24` turns a horizontal into a slope!)
    - `stretch_xs` / `stretch_ys`: `[[orig, dst_at_0, dst_at_1], ...]` piecewise glyph stretch
    - `pin_src`: `[u1, v1, u2, v2]`, `pin_dst`: `[x1, y1, x2, y2]` (with optional `pin_clip: [x,y,w,h]`)
    - `runner` + `route` gliding along the tilted stroke
    """
    st: Stage = v["stage"]
    scene = v["scene"]
    letter = v["letter"]
    g = v["g"]
    u = v["u"]
    color = v["color"]

    tilt_ang = float(scene.get("tilt", 0.0)) * g
    pivot = [float(x) for x in (scene.get("pivot") or [510.0, 510.0])]

    def _draw_all() -> None:
        st.translate(-pivot[0], -pivot[1])
        sxs = scene.get("stretch_xs") or []
        sys_ = scene.get("stretch_ys") or []
        if sxs or sys_:
            xs_eval = [[float(m[0]), mix(float(m[1]), float(m[2]), g)] for m in sxs]
            ys_eval = [[float(m[0]), mix(float(m[1]), float(m[2]), g)] for m in sys_]
            st.stretch(letter, xs_eval, ys_eval)
        else:
            st.draw_image(letter, 0.0, 0.0)

        if scene.get("pin_src") and scene.get("pin_dst") and g > 0.002:
            src_pts = [float(x) for x in scene["pin_src"]]
            dst_raw = scene["pin_dst"]
            dst_pts = [eval_expr(x, v["env"]) for x in dst_raw]
            pclip = scene.get("pin_clip")
            if pclip:
                crect = [eval_expr(x, v["env"]) for x in pclip]
                st.clip(crect[0], crect[1], crect[2], crect[3], lambda: st.pin(v["p"], src_pts, dst_pts))
            else:
                st.pin(v["p"], src_pts, dst_pts)

        if scene.get("rect") and g > 0.002:
            rx, ry, rw, rh = _resolve_rect(st, scene, "rect")
            st.clip(rx - 14.0, ry - 14.0, (rw + 28.0) * g, rh + 28.0,
                    lambda: (st.box(rx - 14.0, ry - 14.0, rw + 28.0, rh + 28.0, color), reel(v, rx, ry, rw, rh)))

        runner = scene.get("runner") or (v["p"] if v["p"].get("mask") is not None else None)
        drew_media = bool((scene.get("pin_src") and scene.get("pin_dst")) or scene.get("rect"))
        if runner is not None and runner.get("mask") is not None and scene.get("route"):
            pts = _resolve_route(st, scene)
            n = u * (len(pts) - 1)
            idx = min(len(pts) - 2, max(0, int(math.floor(n))))
            ax, ay = pts[idx]
            bx, by = pts[idx + 1]
            frac = n - idx
            xx = mix(ax, bx, frac)
            yy = mix(ay, by, frac) - float(scene.get("hop", 0.0)) * abs(math.sin(u * 4.0 * PI))
            rw = float(scene.get("width", 220.0))
            rot_r = float(scene.get("runner_rotate", 0.0)) * u
            st.at(xx, yy, g, rot_r, lambda: st.cut(runner, 0.0, 0.0, rw))
            drew_media = True
        if not drew_media and g > 0.002:
            # Safety fallback: if stroke_pin had neither pin/rect nor cutout runner, expand photo in glyph center
            rx, ry, rw, rh = _resolve_rect(st, scene, "rect")
            st.clip(rx - 14.0, ry - 14.0, (rw + 28.0) * g, rh + 28.0,
                    lambda: (st.box(rx - 14.0, ry - 14.0, rw + 28.0, rh + 28.0, color), reel(v, rx, ry, rw, rh)))

    st.at(pivot[0], pivot[1], 1.0, tilt_ang, _draw_all)
    if not scene.get("hide_pointer"):
        ptr = scene.get("pointer_pos") or [510.0, 510.0]
        v["pointer"](float(ptr[0]), float(ptr[1]), v["hit"], color)


# ---------------------------------------------------------------------------
# Declarative Composable Layers Engine (zero-degradation replacement for paint(v))
# ---------------------------------------------------------------------------

def _resolve_shot_ref(v: dict, ref: Any) -> Optional[dict]:
    scene = v["scene"]
    if ref is None or ref == "current":
        return v["p"]
    if ref == "prev":
        return v["prev"]
    if ref == "runner":
        return scene.get("runner")
    if isinstance(ref, int):
        shots = scene["shots"]
        if 0 <= ref < len(shots):
            return shots[ref]
        # Also allow matching by photo id
        for s in shots:
            if s.get("id") == ref:
                return s
    return v["p"]


def _render_layer_list(v: dict, layers: Sequence[dict]) -> None:
    st: Stage = v["stage"]
    env = v["env"]
    scene = v["scene"]

    for item in layers:
        if not eval_cond(item.get("when"), env):
            continue

        def _exec(it: dict = item) -> None:
            ltype = str(it.get("type", "")).lower()
            if ltype == "group":
                _render_layer_list(v, it.get("children") or [])
            elif ltype == "mode":
                fn = MODES.get(scene.get("mode", ""))
                if fn is not None:
                    fn(v)
            elif ltype == "glyph":
                letter = v["letter"]
                if it.get("color"):
                    letter = st.glyph(it.get("char", scene["char"]), resolve_color(it["color"]))
                st.draw_image(letter, 0.0, 0.0)
            elif ltype == "glyph_part":
                letter = v["letter"]
                if it.get("color"):
                    letter = st.glyph(it.get("char", scene["char"]), resolve_color(it["color"]))
                src = _eval_seq(it["src"], env)
                dst = _eval_seq(it.get("dst") or it["src"], env)
                if dst[2] > 0.0 and dst[3] > 0.0:
                    st.draw_image(letter, dst[0], dst[1], dst[2], dst[3], src_rect=(src[0], src[1], src[2], src[3]))
            elif ltype == "glyph_stretch":
                letter = v["letter"]
                xs = [[eval_expr(m[0], env), eval_expr(m[1], env)] for m in (it.get("xs") or [])]
                ys = [[eval_expr(m[0], env), eval_expr(m[1], env)] for m in (it.get("ys") or [])]
                st.stretch(letter, xs, ys)
            elif ltype == "box":
                r = _eval_seq(it["rect"], env)
                col = it.get("color", v["color"])
                if col == "paper":
                    col = scene.get("bg") or PAPER
                elif col == "scene":
                    col = v["color"]
                st.box(r[0], r[1], r[2], r[3], resolve_color(col))
            elif ltype == "ring":
                x = eval_expr(it["x"], env)
                y = eval_expr(it["y"], env)
                r = eval_expr(it["r"], env)
                col = it.get("color", v["color"])
                if col == "scene":
                    col = v["color"]
                lw = eval_expr(it.get("line", 0.0), env)
                st.ring(x, y, r, resolve_color(col), lw)
            elif ltype == "photo":
                shot = _resolve_shot_ref(v, it.get("shot", "current"))
                if shot is not None:
                    r = _eval_seq(it["rect"], env)
                    zm = eval_expr(it.get("zoom", 1.0), env)
                    st.photo(shot, r[0], r[1], r[2], r[3], zm)
            elif ltype == "reel":
                r = _eval_seq(it["rect"], env)
                reel(v, r[0], r[1], r[2], r[3])
            elif ltype == "pin":
                shot = _resolve_shot_ref(v, it.get("shot", "current"))
                if shot is not None:
                    sp = _eval_seq(it["src_pts"], env)
                    dp = _eval_seq(it["dst_pts"], env)
                    st.pin(shot, sp, dp)
            elif ltype == "cut":
                shot = _resolve_shot_ref(v, it.get("shot", "current"))
                if shot is not None:
                    x = eval_expr(it.get("x", 0.0), env)
                    btm = eval_expr(it.get("bottom", 0.0), env)
                    w = eval_expr(it.get("width", 240.0), env)
                    ang = eval_expr(it.get("angle", 0.0), env)
                    st.cut(shot, x, btm, w, ang)
            elif ltype == "stamp":
                shot = _resolve_shot_ref(v, it.get("shot", "current"))
                if shot is not None:
                    x = eval_expr(it["x"], env)
                    y = eval_expr(it["y"], env)
                    col = it.get("color", v["color"])
                    st.stamp(shot, x, y, v["color"] if col == "scene" else resolve_color(col))
            elif ltype == "pointer":
                x = eval_expr(it["x"], env)
                y = eval_expr(it["y"], env)
                pt = eval_expr(it.get("t", "hit"), env)
                col = it.get("color", v["color"])
                v["pointer"](x, y, pt, v["color"] if col == "scene" else resolve_color(col))
            elif ltype == "label":
                txt = str(it.get("text", ""))
                x = eval_expr(it["x"], env)
                y = eval_expr(it["y"], env)
                sz = eval_expr(it.get("size", 48.0), env)
                col = it.get("color", INK)
                align = str(it.get("align", "left"))
                st.label(txt, x, y, sz, v["color"] if col == "scene" else resolve_color(col), align)

        # Wrap with optional alpha, clip_rect, clip_circle, translate, at
        wrapped: Callable[[], None] = _exec

        if it_tr := item.get("translate"):
            prev_w = wrapped
            def _wrap_tr(fn=prev_w, tr=it_tr) -> None:
                tx, ty = eval_expr(tr[0], env), eval_expr(tr[1], env)
                st.save(lambda: (st.translate(tx, ty), fn()))
            wrapped = _wrap_tr

        if it_at := item.get("at"):
            prev_w = wrapped
            def _wrap_at(fn=prev_w, atv=it_at) -> None:
                ax = eval_expr(atv[0], env)
                ay = eval_expr(atv[1], env)
                sc = eval_expr(atv[2], env) if len(atv) > 2 else 1.0
                ro = eval_expr(atv[3], env) if len(atv) > 3 else 0.0
                st.at(ax, ay, sc, ro, fn)
            wrapped = _wrap_at

        if it_cc := item.get("clip_circle"):
            prev_w = wrapped
            def _wrap_cc(fn=prev_w, cc=it_cc) -> None:
                if isinstance(cc, dict) and cc.get("from_photo_point"):
                    shot = _resolve_shot_ref(v, cc.get("shot", 0))
                    rect = _eval_seq(cc["rect"], env)
                    cx, cy = st.point(shot, cc["uv"], *rect)
                    rad = eval_expr(cc["r"], env)
                else:
                    cx, cy, rad = eval_expr(cc[0], env), eval_expr(cc[1], env), eval_expr(cc[2], env)
                st.clip_circle(cx, cy, rad, fn)
            wrapped = _wrap_cc

        if it_cr := item.get("clip_rect"):
            prev_w = wrapped
            def _wrap_cr(fn=prev_w, cr=it_cr) -> None:
                r = _eval_seq(cr, env)
                st.clip(r[0], r[1], r[2], r[3], fn)
            wrapped = _wrap_cr

        if "alpha" in item:
            prev_w = wrapped
            def _wrap_al(fn=prev_w, al=item["alpha"]) -> None:
                st.alpha(eval_expr(al, env), fn)
            wrapped = _wrap_al

        wrapped()


def mode_compose(v: dict) -> None:
    layers = v["scene"].get("layers") or []
    _render_layer_list(v, layers)


MODES: Dict[str, Callable[[dict], None]] = {
    "window": mode_window,
    "iris": mode_window,
    "open": mode_open,
    "turn": mode_turn,
    "actor": mode_actor,
    "path": mode_path,
    "ink": mode_ink,
    "split_lift": mode_split_lift,
    "tilt_level": mode_tilt_level,
    "compress_reveal": mode_compress_reveal,
    "stroke_pin": mode_stroke_pin,
    "compose": mode_compose,
}


# ---------------------------------------------------------------------------
# Cover, Chapter & Frame orchestrator (100% parity with motion.js)
# ---------------------------------------------------------------------------

def render_cover(stage: Stage, scene: dict, t: float) -> None:
    shots = scene["shots"]
    color = scene["color"]
    year = str(scene["year"])
    duration = float(scene["duration"])
    q = t / max(1e-6, duration)
    a = ease(q, 0.0, 0.34)
    b = ease(q, 0.07, 0.43)
    stage.clip(63.0, 725.0 - 326.0 * a, 890.0, 326.0 * a,
               lambda: stage.photo(shots[0], 63.0, 399.0, 890.0, 326.0, 1.0 + 0.04 * q))
    if len(shots) > 1:
        stage.clip(953.0 - 890.0 * b, 1055.0, 890.0 * b, 326.0,
                   lambda: stage.photo(shots[1], 63.0, 1055.0, 890.0, 326.0, 1.05 - 0.04 * q))
    tw = max(1.0, stage.measure_text_width(year, 400.0))
    stage.at(53.0, 1025.0, 890.0 / tw, 0.0, lambda: stage.label(year, 0.0, 0.0, 400.0, color))
    stage.ring(995.0, 994.0, 32.0 * back((q - 0.2) * 4.0), color, 17.0)
    if not scene.get("structureOnly"):
        stage.pointer(995.0, 994.0, t - (duration - 0.38), color)


def _eval_custom_dot(v: dict, scene: dict, join: float) -> Tuple[float, float, float]:
    st: Stage = v["stage"]
    env = v["env"]
    dp = scene.get("dot_path")

    # Automatic dot-to-bulb flight for split_lift when bulb is set and dot_path omitted
    if dp is None and scene.get("mode") == "split_lift" and scene.get("bulb") is not None:
        raw_rect = scene.get("rect")
        metrics = st.analyze_glyph(scene["char"])
        split_y = float(metrics["split_y"] if scene.get("split_y") in (None, "auto") else scene["split_y"])
        lift_top = float(scene.get("lift_top", 240.0))
        lift_bottom = float(scene.get("lift_bottom", 0.0))
        if raw_rect is None or raw_rect == "auto":
            win_h = max(260.0, min(480.0, lift_top + lift_bottom + 180.0))
            win_y = split_y - win_h * 0.5 - lift_top * 0.4 + lift_bottom * 0.4
            rect = [105.0, win_y, 810.0, win_h]
        else:
            rect = [float(x) for x in raw_rect]
        contact = float(scene.get("contact", scene["shots"][1]["start"] if len(scene["shots"]) > 1 else scene["lead"] + 1.2))
        dp = {
            "target": "photo_point",
            "shot": 0,
            "uv": scene["bulb"],
            "rect": rect,
            "t_in": [contact - 0.65, contact],
            "t_out": [contact + 0.14, contact + 0.78],
            "arc": 110.0,
            "min_scale": 0.64,
        }

    if dp is None:
        return (
            976.0 - 106.0 * join,
            1247.0 + 180.0 * join - 195.0 * math.sin(PI * join),
            1.0,
        )

    if isinstance(dp, dict) and dp.get("target") == "photo_point":
        shot = _resolve_shot_ref(v, dp.get("shot", 0))
        rect = [eval_expr(x, env) for x in dp["rect"]]
        px, py = st.point(shot, dp["uv"], *rect)
        sx, sy = v["screen"](px, py)
        t_in = dp.get("t_in", [1.23, 1.88])
        t_out = dp.get("t_out", [2.02, 2.66])
        t = v["t"]
        k = ease(t, float(t_in[0]), float(t_in[1])) - ease(t, float(t_out[0]), float(t_out[1]))
        arc_h = float(dp.get("arc", 110.0))
        min_sc = float(dp.get("min_scale", 0.64))
        return (
            mix(976.0, sx, k),
            mix(1247.0, sy, k) - arc_h * math.sin(k * PI),
            1.0 - k * (1.0 - min_sc),
        )

    if isinstance(dp, dict) and dp.get("target") == "arc_up":
        # Preset matching kun.cjs period flight
        t = v["t"]
        up_t = dp.get("up", [2.32, 3.16])
        dn_t = dp.get("down", [3.92, 4.63])
        dx = float(dp.get("dx", -614.0))
        dy = float(dp.get("dy", -1018.0))
        arc_up = float(dp.get("arc_up", 252.0))
        arc_dn = float(dp.get("arc_down", 143.0))
        up = ease(t, float(up_t[0]), float(up_t[1]))
        dn = ease(t, float(dn_t[0]), float(dn_t[1]))
        arc = arc_up * math.sin(up * PI) + arc_dn * math.sin(dn * PI)
        return (976.0 + dx * (up - dn), 1247.0 + dy * (up - dn) - arc, 1.0)

    # General declarative expression dict {"x": expr, "y": expr, "scale": expr}
    x = eval_expr(dp.get("x", 976.0), env)
    y = eval_expr(dp.get("y", 1247.0), env)
    sc = eval_expr(dp.get("scale", 1.0), env)
    if dp.get("space") == "glyph":
        x, y = v["screen"](x, y)
    return (x, y, sc)


def render_chapter(stage: Stage, scene: dict, t: float) -> Optional[Tuple[float, float, str]]:
    shots = scene["shots"]
    color = scene["color"]
    char = scene["char"]
    word = scene.get("word")
    end_time = float(scene["endTime"])

    # Active shot index (matching shots.findLastIndex(p => p.start <= t))
    idx = 0
    for j, sh in enumerate(shots):
        if sh["start"] <= t:
            idx = j
    p = shots[idx]
    local = t - p["start"]
    enter = ease(t, 0.0, 0.34)
    hit = t - float(scene["lead"])
    g = ease(hit, -0.04, min(0.46, shots[0]["sec"] * 0.65)) * (
        1.0 if scene.get("hold") else (1.0 - ease(t, end_time, end_time + 0.42))
    )
    u = ease(t, float(scene["lead"]), end_time)
    progress = clamp(local / max(1e-6, p["sec"]))
    change = ease(local, 0.0, min(0.32, p["sec"] * 0.38)) if idx > 0 else 1.0
    letter = stage.glyph(char, color, stroke_width=scene.get("stroke_width"))

    join = ease(t, end_time + 0.3, end_time + 0.96) if word else 0.0
    x0 = 24.0 + 180.0 * join
    y0 = 397.0 - 225.0 * join + 62.0 * (1.0 - enter)
    scale = (0.86 + 0.049 * enter) * (1.0 - 0.36 * join)

    env: Dict[str, float] = {
        "t": t,
        "g": g,
        "u": u,
        "local": local,
        "progress": progress,
        "change": change,
        "hit": hit,
        "enter": enter,
        "i": float(idx),
        "join": join,
        "lead": float(scene["lead"]),
        "endTime": end_time,
        "duration": float(scene["duration"]),
        "pi": PI,
    }

    v = {
        "stage": stage,
        "scene": scene,
        "p": p,
        "prev": shots[idx - 1] if idx > 0 else None,
        "i": idx,
        "g": g,
        "u": u,
        "t": t,
        "local": local,
        "progress": progress,
        "change": change,
        "hit": hit,
        "enter": enter,
        "letter": letter,
        "color": color,
        "env": env,
        "screen": lambda gx, gy: (x0 + scale * gx, y0 + scale * gy),
        "pointer": (lambda *_: None) if scene.get("structureOnly") else stage.pointer,
    }

    def _chapter_body() -> None:
        if scene.get("before_layers"):
            _render_layer_list(v, scene["before_layers"])
        mode_name = scene.get("mode")
        if mode_name == "compose" or (not mode_name and scene.get("layers")):
            mode_compose(v)
        else:
            fn = MODES.get(mode_name or "window")
            if fn is None:
                raise ValueError(f"Unsupported scene mode: {mode_name!r}")
            fn(v)
        if scene.get("after_layers"):
            _render_layer_list(v, scene["after_layers"])
        note = scene.get("note")
        if note and not scene.get("structureOnly") and g > 0.002:
            n_chars = int(math.floor(14.0 * max(0.0, hit)))
            if n_chars > 0:
                stage.alpha(g, lambda: stage.label(note[:n_chars], 510.0, 1168.0, 52.0, INK, "center"))

    stage.at(x0, y0, scale, 0.0, lambda: stage.alpha(enter, _chapter_body))

    if join > 0.001 and word:
        b = back((t - end_time - 0.7) / 0.53)
        if b > 0.002:
            w_col = scene.get("secondColor") or PALETTE["berry"]
            w_glyph = stage.glyph(word, w_col)
            stage.at(505.0, 1190.0, b * 0.58, 0.0, lambda: stage.draw_image(w_glyph, -510.0, -510.0))

    if scene.get("structureOnly"):
        return None

    has_custom_dot = scene.get("dot_path") is not None or (
        scene.get("mode") == "split_lift" and scene.get("bulb") is not None
    )
    dx, dy, r_scale = _eval_custom_dot(v, scene, join)
    dot_color = (scene.get("secondColor") or PALETTE["berry"]) if join > 0.65 else color
    k = back((t - 0.045) / 0.39) * (1.0 - 0.25 * join) * r_scale * (1.0 - g if scene.get("mode") == "open" else 1.0)
    if k > 0.002:
        if has_custom_dot:
            stage.ring(dx, dy, 41.0 * k, scene.get("bg") or PAPER, 26.0 * k)
        stage.ring(dx, dy, 41.0 * k, dot_color, 18.0 * k)
    return (dx, dy, dot_color)


def render_frame(stage: Stage, scene: dict, t: float) -> Optional[Tuple[float, float, str]]:
    duration = float(scene["duration"])
    prev_dot = scene.get("prev")
    is_last = bool(scene.get("last"))
    year = int(scene["year"])

    stage.reset(scene.get("bg") or PAPER)
    dot: Optional[Tuple[float, float, str]] = (995.0, 994.0, scene["color"])

    if not scene.get("char"):
        render_cover(stage, scene, t)
    else:
        flip = ease(t, float(scene["endTime"]), float(scene["endTime"]) + 0.48) if scene.get("nextYear") else 0.0

        def _draw_year() -> None:
            stage.label(str(year), 70.0, 178.0 - 90.0 * flip, 55.0, INK)
            if flip > 0.001:
                stage.label(str(year + 1), 70.0, 268.0 - 90.0 * flip, 55.0, INK)

        stage.clip(63.0, 110.0, 225.0, 89.0, _draw_year)
        dot = render_chapter(stage, scene, t)

    if scene.get("structureOnly"):
        return None

    if prev_dot is not None:
        r_in = 1780.0 * (1.0 - ease(t, 0.0, 0.32))
        if r_in > 0.5:
            stage.ring(prev_dot[0], prev_dot[1], r_in, prev_dot[2])

    if not is_last and dot is not None:
        r_out = 1780.0 * ease(t, duration - 0.29, duration)
        if r_out > 0.5:
            stage.ring(dot[0], dot[1], r_out, dot[2])

    stage.apply_paper_grain()
    return dot
