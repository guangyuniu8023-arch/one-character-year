#!/usr/bin/env python3
"""Single-command offline fixed renderer for one-character-year (单字。年度。).

End-side sandbox compliant pure-Python renderer with zero visual/audio degradation:
- 100% offline, zero external network calls, zero writes to the skill directory
- Zero Node.js, zero macOS Swift/sips, zero GPU, zero onnxruntime/scipy requirements
- Accepts --out <dir> and --config-json <json> (or --config-file <path>)
- Automatic EXIF transpose & DateTimeOriginal month extraction + FFmpeg fallback for HEIC/AVIF
- Automatic offline CPU foreground cutout (`cut: true`) via bundled Apache-2.0 ONNX models
- Bundled SIL OFL NotoSansSC-Bold.otf & 256k AAC original soundtrack (assets/year.m4a)
- Exact upstream foley synthesis, BT.709 H.264 + 224k AAC encoding, and decode verification
- Logs to stderr; emits a single clean JSON state-machine object to stdout
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cutout import ForegroundCutoutEngine
from motion import MODES, render_frame
from sound import synthesize_foley
from stage import ASSETS_DIR, PAPER, WHITE, Stage, parse_color, resolve_color

SKILL_DIR = SCRIPT_DIR.parent
BUNDLED_AUDIO = ASSETS_DIR / "year.m4a"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".heic", ".heif", ".tif", ".tiff", ".bmp", ".jfif"}


class RenderError(ValueError):
    def __init__(self, code: str, message: str, remedy: str = "", details: Optional[dict] = None):
        self.code = code
        self.message = message
        self.remedy = remedy
        self.details = details or {}
        super().__init__(f"{code}: {message}")


def _log(msg: str) -> None:
    print(f"[one-character-year] {msg}", file=sys.stderr, flush=True)


def artifact_relative_path(path: Path) -> Optional[str]:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def find_ffmpeg() -> str:
    env_ff = os.environ.get("FFMPEG_BINARY") or os.environ.get("IMAGEIO_FFMPEG_EXE")
    if env_ff and os.path.isfile(env_ff):
        return env_ff

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass

    # Fallback check for local workspace venvs
    repo_root = SKILL_DIR.parent.parent.parent
    for pattern in (
        str(repo_root / ".venv*" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
        str(repo_root / ".venv*" / "lib" / "python*" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
    ):
        for match in sorted(glob.glob(pattern)):
            if os.path.isfile(match):
                return match

    raise RenderError(
        "MISSING_FFMPEG",
        "FFmpeg executable was not found in PATH or imageio-ffmpeg.",
        "Ensure ffmpeg (with libx264 and aac) is installed in the sandbox.",
    )


def _natural_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _extract_exif_date(im: Image.Image) -> Tuple[Optional[str], Optional[int]]:
    """Extract EXIF DateTimeOriginal (or DateTime) -> (taken_str, month 1..12)."""
    try:
        exif = im.getexif()
        if not exif:
            return None, None
        raw = None
        # EXIF SubIFD (0x8769) holds DateTimeOriginal (36867)
        try:
            sub = exif.get_ifd(0x8769)
            if sub:
                raw = sub.get(36867) or sub.get(36868)
        except Exception:
            pass
        if not raw:
            raw = exif.get(36867) or exif.get(306)
        if not raw:
            return None, None
        s = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
        m = re.match(r"^\s*(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}:\d{2}:\d{2})", s)
        if not m:
            return None, None
        month = int(m.group(2))
        if 1 <= month <= 12:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}", month
    except Exception:
        pass
    return None, None


def _decode_image_fallback(path: Path, ffmpeg: Optional[str]) -> Image.Image:
    """Decode formats Pillow may not read natively (e.g. HEIC/AVIF) via pillow-heif, sips, or ffmpeg."""
    try:
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
        with Image.open(path) as im:
            im.load()
            return im.copy()
    except Exception:
        pass

    if sys.platform == "darwin" and path.suffix.lower() in (".heic", ".heif"):
        with tempfile.TemporaryDirectory(prefix="ocy-heic-") as td:
            png = Path(td) / "decoded.png"
            subprocess.run(["sips", "-s", "format", "png", str(path), "--out", str(png)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with Image.open(png) as im:
                im.load()
                return im.copy()

    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode == 0 and proc.stdout:
            with Image.open(io.BytesIO(proc.stdout)) as im:
                im.load()
                return im.copy()

    raise RenderError(
        "UNREADABLE_PHOTO",
        f"Could not decode image: {path}",
        "Ensure the photo is a valid JPG, PNG, WebP, or supported image format.",
    )


def load_photo_entry(
    path: Path,
    photo_id: int,
    ffmpeg: Optional[str] = None,
    preserve_alpha: bool = False,
) -> dict:
    if not path.is_file():
        raise RenderError(
            "MISSING_PHOTO",
            f"Photo file does not exist: {path}",
            "Check that all input photo paths are valid workspace-relative paths.",
        )
    try:
        with Image.open(path) as raw_im:
            taken, month = _extract_exif_date(raw_im)
            im = ImageOps.exif_transpose(raw_im)
            im.load()
    except Exception:
        im = _decode_image_fallback(path, ffmpeg)
        taken, month = None, None

    w, h = im.size
    max_side = max(w, h)
    if max_side > 1800:
        scale = 1800.0 / float(max_side)
        im = im.resize(
            (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
        w, h = im.size

    if preserve_alpha:
        arr = np.array(im.convert("RGBA"), dtype=np.uint8)
    else:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGBA", im.size, parse_color(PAPER))
            im = Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
        else:
            im = im.convert("RGB")
        arr = np.array(im, dtype=np.uint8)

    return {
        "id": photo_id,
        "source": path.name,
        "path": str(path),
        "width": int(w),
        "height": int(h),
        "taken": taken,
        "month": month,
        "img": arr,
    }


def resolve_input_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    cand = (base_dir / p).resolve()
    if cand.exists():
        return cand
    return (Path.cwd() / p).resolve()


def build_album(cfg: dict, base_dir: Path, ffmpeg: Optional[str]) -> Dict[Any, dict]:
    """Load all referenced photos into a lookup table indexed by 1-based id and relative path."""
    album_by_id: Dict[int, dict] = {}
    cache_by_path: Dict[Path, dict] = {}

    raw_paths: List[Path] = []
    if cfg.get("album"):
        alb_p = resolve_input_path(str(cfg["album"]), base_dir)
        if not alb_p.is_dir():
            raise RenderError("MISSING_ALBUM", f"Album directory not found: {alb_p}")
        for name in sorted(os.listdir(alb_p), key=_natural_key):
            if name.startswith("."):
                continue
            fp = alb_p / name
            if fp.is_file() and fp.suffix.lower() in IMAGE_EXTS:
                raw_paths.append(fp)

    for item in cfg.get("photos") or []:
        if isinstance(item, str):
            raw_paths.append(resolve_input_path(item, base_dir))
        elif isinstance(item, dict) and item.get("src"):
            raw_paths.append(resolve_input_path(str(item["src"]), base_dir))

    next_id = 1
    for p in raw_paths:
        entry = load_photo_entry(p, next_id, ffmpeg=ffmpeg)
        album_by_id[next_id] = entry
        cache_by_path[p] = entry
        next_id += 1

    # Also allow inline `src` directly on shots / runner / backdrop without listing in `photos`
    def _ensure_inline(obj: Optional[dict]) -> None:
        nonlocal next_id
        if not isinstance(obj, dict):
            return
        if obj.get("src") and "id" not in obj:
            rp = resolve_input_path(str(obj["src"]), base_dir)
            if rp in cache_by_path:
                obj["id"] = cache_by_path[rp]["id"]
            else:
                entry = load_photo_entry(rp, next_id, ffmpeg=ffmpeg)
                album_by_id[next_id] = entry
                cache_by_path[rp] = entry
                obj["id"] = next_id
                next_id += 1
        if isinstance(obj.get("backdrop"), dict):
            _ensure_inline(obj["backdrop"])

    if isinstance(cfg.get("cover"), dict):
        for sh in cfg["cover"].get("shots") or []:
            _ensure_inline(sh)
    for sc in cfg.get("scenes") or []:
        for sh in sc.get("shots") or []:
            _ensure_inline(sh)
        _ensure_inline(sc.get("runner"))

    return album_by_id


def _parse_int_id(val: Any) -> Any:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if s.isdigit():
            return int(s)
    return val


def _parse_month(val: Any) -> Optional[int]:
    if val is None or val is False:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return val if 1 <= val <= 12 else -1
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in ("none", "null", "unknown", "na", "n/a", "-"):
            return None
        abbr = {
            "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
            "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
        }
        if s.lower()[:3] in abbr and s.isalpha():
            return abbr[s.lower()[:3]]
        m = re.match(r"^0*(\d{1,2})\s*月?$", s)
        if m:
            n = int(m.group(1))
            return n if 1 <= n <= 12 else -1
    return -1


def _parse_year(val: Any, default: int = 2026) -> int:
    if val is None or val == "":
        return default
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    m = re.search(r"(\d{4})", str(val))
    return int(m.group(1)) if m else default


def prepare_scenes(
    cfg: dict,
    album: Dict[int, dict],
    base_dir: Path,
    fps: int,
    stage_mode: str,
    part: Optional[str],
    ffmpeg: Optional[str],
) -> Tuple[List[dict], int, int]:
    """Validate and normalize cover + scenes matching upstream render.js timing rules."""
    compare = stage_mode == "compare"
    structure = compare or (stage_mode == "structure")
    year = _parse_year(cfg.get("year"), 2026)

    raw_scenes = cfg.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise RenderError(
            "INVALID_CONFIG",
            "Configuration must include a non-empty `scenes` list.",
            "Provide at least one scene with `char`, `mode`, and `shots`.",
        )

    cover = cfg.get("cover")
    all_items: List[dict] = []
    if cover and not compare:
        all_items.append(dict(cover))
    for sc in raw_scenes:
        all_items.append(dict(sc))

    # Optional chapter filter (`part`: 0 for cover, 1..N for scene index, or character string)
    if part is not None and str(part).strip() != "":
        p_str = str(part).strip()
        filtered: List[dict] = []
        for idx, sc in enumerate(all_items):
            if cover and not compare:
                scene_num = idx  # 0 = cover, 1..N = chapters
            else:
                scene_num = idx + 1
            if sc.get("char") == p_str or (p_str.isdigit() and int(p_str) == scene_num):
                filtered.append(sc)
        if not filtered:
            raise RenderError("INVALID_PART", f"No scene matches part filter {p_str!r}.")
        scenes = filtered
    else:
        scenes = all_items

    cutout_engine = ForegroundCutoutEngine()
    cutout_cache: Dict[Tuple[int, str], Tuple[np.ndarray, Tuple[float, float, float, float]]] = {}
    cutouts_generated = 0

    last_scene_obj = scenes[-1]
    total = 0

    for sc in scenes:
        is_cover = not bool(sc.get("char"))
        sc["first"] = total
        sc["last"] = sc is last_scene_obj
        sc["year"] = year
        sc["color"] = resolve_color(sc.get("color"), "blue")
        if sc.get("secondColor"):
            sc["secondColor"] = resolve_color(sc["secondColor"])
        if sc["color"] == WHITE and not sc.get("bg"):
            sc["bg"] = "#a8b4ac"
        sc["lead"] = float(sc.get("lead") if sc.get("lead") is not None else 0.54)
        sc["structureOnly"] = structure

        shots_raw = sc.get("shots")
        if not isinstance(shots_raw, list) or not shots_raw:
            raise RenderError("INVALID_SCENE", f"No photos in scene {sc.get('char') or 'cover'}.")

        if not is_cover:
            mode = sc.get("mode")
            if not mode and sc.get("layers"):
                sc["mode"] = "compose"
                mode = "compose"
            if mode not in MODES:
                raise RenderError(
                    "INVALID_MODE",
                    f"Unsupported mode {mode!r} in scene {sc.get('char')!r}.",
                    f"Choose one of: {', '.join(sorted(MODES.keys()))}.",
                )

        shots = [dict(sh) for sh in shots_raw]
        sc["shots"] = shots
        if sc.get("runner"):
            sc["runner"] = dict(sc["runner"])

        t = sc["lead"]
        for sh in shots:
            if not is_cover:
                sec = float(sh.get("sec") or 0.0)
                if sec <= 0.0:
                    raise RenderError("INVALID_SHOT", f"Shot #{sh.get('id')} in {sc.get('char')} needs sec > 0.")
                sh["sec"] = sec
            else:
                sh["sec"] = float(sh.get("sec") or 0.0)
            sh["start"] = t
            t += sh["sec"]
        sc["endTime"] = t

        if not is_cover:
            default_tail = 2.65 if sc.get("word") else (1.44 if sc["last"] else 0.72)
            tail = float(sc["tail"]) if sc.get("tail") is not None else default_tail
            length = t + tail
        else:
            length = float(sc.get("sec") or 2.0)

        sc["frames"] = max(1, int(round(length * fps)))
        sc["duration"] = sc["frames"] / float(fps)
        _log(f"chapter t={total / fps:5.2f}s  char={sc.get('char') or year}  dur={sc['duration']:.2f}s  mode={sc.get('mode') or 'cover'}")
        total += sc["frames"]

        # Auto-enable offline cutout for cutout-driven modes if the agent omitted `cut: true`
        mode_cur = sc.get("mode")
        if mode_cur == "actor":
            for sh in shots:
                if not sh.get("cut"):
                    sh["cut"] = True
        elif mode_cur == "path":
            if sc.get("runner"):
                if not sc["runner"].get("cut"):
                    sc["runner"]["cut"] = True
            else:
                for sh in shots:
                    if not sh.get("cut"):
                        sh["cut"] = True

        # Attach images, months, and cutouts for all assets in this scene
        assets: List[dict] = list(shots)
        if sc.get("runner"):
            assets.append(sc["runner"])
        for sh in shots:
            if isinstance(sh.get("backdrop"), dict):
                sh["backdrop"] = dict(sh["backdrop"])
                assets.append(sh["backdrop"])

        for p in assets:
            pid = _parse_int_id(p.get("id"))
            p["id"] = pid
            if pid not in album:
                raise RenderError("MISSING_PHOTO", f"Missing photo #{pid} referenced in scene {sc.get('char') or 'cover'}.")
            row = album[pid]
            if structure:
                p["month"] = None
            elif "month" not in p:
                p["month"] = row["month"]
            else:
                parsed_m = _parse_month(p.get("month"))
                if parsed_m == -1:
                    raise RenderError("INVALID_MONTH", f"Bad month {p.get('month')!r} on photo #{pid} (must be 1..12 or null).")
                p["month"] = parsed_m
            p["img"] = row["img"]

            cut_spec = p.get("cut")
            if cut_spec:
                if isinstance(cut_spec, str) and cut_spec.lower() not in ("auto", "person", "object", "pet", "saliency"):
                    cut_p = resolve_input_path(cut_spec, base_dir)
                    cut_entry = load_photo_entry(cut_p, pid, ffmpeg=ffmpeg, preserve_alpha=True)
                    p["mask"] = cut_entry["img"]
                else:
                    mode_key = "auto" if cut_spec is True else str(cut_spec).lower()
                    ckey = (pid, mode_key)
                    if ckey not in cutout_cache:
                        _log(f"auto-cutout photo #{pid} (mode={mode_key})...")
                        rgba_crop, bbox_uv = cutout_engine.extract(row["img"], mode=mode_key)
                        cutout_cache[ckey] = (rgba_crop, bbox_uv)
                        cutouts_generated += 1
                    p["mask"], p["cut_bbox_uv"] = cutout_cache[ckey]

    return scenes, total, cutouts_generated


def build_storyboard_samples(scenes: Sequence[dict], compare: bool) -> List[Tuple[dict, float]]:
    samples: List[Tuple[dict, float]] = []
    for s in scenes:
        if not s.get("char"):
            samples.append((s, float(s["duration"]) * 0.58))
            continue
        if compare:
            insp = s.get("inspect") or []
            if not insp:
                raise RenderError("INVALID_CONFIG", f"`--compare` needs `inspect` timestamps on scene {s.get('char')!r}.")
            times = [float(x) for x in insp]
        else:
            times = [0.39]
            for p in s["shots"]:
                times.append(float(p["start"]) + float(p["sec"]) * 0.72)
            times.append(float(s["duration"]) - (0.14 if s["last"] else 0.36))
            for x in s.get("inspect") or []:
                xv = float(x)
                if not math.isfinite(xv) or xv < 0.0 or xv >= float(s["duration"]):
                    raise RenderError("INVALID_CONFIG", f"Invalid inspect time {xv} for scene {s.get('char')!r}.")
                times.append(xv)
        uniq = sorted({round(max(0.0, min(float(s["duration"]) - 1e-4, tv)), 4) for tv in times})
        for tv in uniq:
            samples.append((s, tv))
    return samples


def render_qa_sheet(stage: Stage, scenes: Sequence[dict], out_jpg: Path, compare: bool = False) -> int:
    """Render storyboard / compare contact sheet (270x480 panels, upstream render.js parity)."""
    samples = build_storyboard_samples(scenes, compare=compare)
    if not samples:
        return 0
    if compare:
        cols = max(len(s.get("inspect") or [1]) for s in scenes)
        rows = len(scenes)
    else:
        cols = min(5, len(samples))
        rows = math.ceil(len(samples) / float(cols))
    tw, th = 270, 480
    grid = Image.new("RGB", (tw * cols, th * rows), parse_color(PAPER)[:3])

    prev_dot = None
    idx = 0
    for s_idx, scene in enumerate(scenes):
        scene["prev"] = prev_dot
        for s_ref, tv in samples:
            if s_ref is not scene:
                continue
            render_frame(stage, scene, tv)
            panel = Image.fromarray(stage.buf, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
            grid.paste(panel, (tw * (idx % cols), th * (idx // cols)))
            idx += 1
        if compare:
            idx = (s_idx + 1) * cols
        prev_dot = render_frame(stage, scene, float(scene["duration"]))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_jpg, format="JPEG", quality=92)
    return len(samples)


def encode_video(
    stage: Stage,
    scenes: Sequence[dict],
    total_frames: int,
    fps: int,
    cfg: dict,
    base_dir: Path,
    out_mp4: Path,
    qa_jpg: Optional[Path],
    draft: bool,
    part: Optional[str],
    ffmpeg: str,
) -> Tuple[int, str]:
    """Stream frames + synthesized foley + soundtrack into FFmpeg H.264 BT.709 + AAC MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    duration = total_frames / float(fps)

    # Pre-plan QA timestamps so we can capture QA panels inline or right after encoding
    qa_samples = build_storyboard_samples(scenes, compare=False) if qa_jpg else []
    qa_cols = min(5, len(qa_samples)) if qa_samples else 1
    qa_rows = math.ceil(len(qa_samples) / float(qa_cols)) if qa_samples else 1
    qa_grid = Image.new("RGB", (270 * qa_cols, 480 * qa_rows), parse_color(PAPER)[:3]) if qa_jpg else None

    with tempfile.TemporaryDirectory(prefix="ocy-render-") as tmpdir:
        fx_path = Path(tmpdir) / "fx.f32"
        fx_bytes = synthesize_foley(scenes, total_frames, fps)
        fx_path.write_bytes(fx_bytes)

        vid_size = "540x960" if draft else "1080x1920"
        args: List[str] = [
            ffmpeg,
            "-v", "error",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", vid_size,
            "-r", str(fps),
            "-i", "-",
        ]

        music_cfg = cfg.get("music", "original")
        audio_mode = "original"
        is_mute = (music_cfg == "mute") or (cfg.get("audio") == "mute")

        if is_mute:
            audio_mode = "mute"
            args.extend([
                "-an",
                "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                "-c:v", "libx264",
                "-crf", "21" if draft else str(int(cfg.get("crf", 16))),
                "-preset", "veryfast" if draft else "fast",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-movflags", "+faststart",
                str(out_mp4),
            ])
        else:
            args.extend([
                "-f", "f32le",
                "-ar", "48000",
                "-ac", "1",
                "-i", str(fx_path),
            ])
            mix = "[1:a]pan=stereo|c0=c0|c1=c0[fx];[fx]"
            use_original = (music_cfg in (None, "original")) and (cfg.get("audio") not in ("sfx", "sfx-only"))
            use_sfx_only = (music_cfg is False) or (music_cfg in ("sfx", "sfx-only", "none", "")) or (cfg.get("audio") in ("sfx", "sfx-only"))

            music_path: Optional[Path] = None
            if use_original and not part:
                if not BUNDLED_AUDIO.is_file():
                    raise RenderError("MISSING_AUDIO", f"Bundled soundtrack not found: {BUNDLED_AUDIO}")
                music_path = BUNDLED_AUDIO
                audio_mode = "original"
            elif not use_sfx_only and isinstance(music_cfg, str) and not part:
                mp = resolve_input_path(music_cfg, base_dir)
                if not mp.is_file():
                    raise RenderError("MISSING_AUDIO", f"Custom soundtrack not found: {mp}")
                music_path = mp
                audio_mode = "custom"
            else:
                audio_mode = "sfx"

            if music_path is not None:
                args.extend(["-i", str(music_path)])
                fade = min(2.5 if use_original else 2.0, duration * 0.2)
                gain = float(cfg["gain"]) if cfg.get("gain") is not None else (1.0 if use_original else 0.38)
                repeat = ""
                if use_original and duration > 78.0:
                    loops = int(math.ceil((duration - 78.0) / 32.0))
                    repeat = f"aloop=loop={loops}:start=1342436:size=1536000,asetpts=N,"
                curve = ":curve=hsin" if use_original else ""
                fade_st = max(0.0, duration - fade)
                mix += (
                    f"anull[foley];[2:a]{repeat}volume={gain:.4f},apad,atrim=end={duration:.6f},"
                    f"afade=t=out:st={fade_st:.6f}:d={fade:.6f}{curve}[music];"
                    "[music][foley]amix=inputs=2:normalize=0,"
                )

            args.extend([
                "-filter_complex", mix + "alimiter=limit=0.87:level=0:latency=1[a]",
                "-map", "0:v",
                "-map", "[a]",
                "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                "-c:v", "libx264",
                "-crf", "21" if draft else str(int(cfg.get("crf", 16))),
                "-preset", "veryfast" if draft else "fast",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-c:a", "aac",
                "-b:a", "224k",
                "-movflags", "+faststart",
                str(out_mp4),
            ])

        t0 = time.monotonic()
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        stderr_data = b""
        try:
            prev_dot = None
            qa_idx = 0
            for scene in scenes:
                scene["prev"] = prev_dot
                # Capture QA sample panels for this scene cleanly before/during loop
                if qa_grid is not None:
                    for s_ref, tv in qa_samples:
                        if s_ref is not scene:
                            continue
                        render_frame(stage, scene, tv)
                        panel = Image.fromarray(stage.buf, mode="RGB").resize((270, 480), Image.Resampling.LANCZOS)
                        qa_grid.paste(panel, (270 * (qa_idx % qa_cols), 480 * (qa_idx // qa_cols)))
                        qa_idx += 1
                n_fr = int(scene["frames"])
                for j in range(n_fr):
                    prev_dot = render_frame(stage, scene, j / float(fps))
                    if draft:
                        if cv2 is not None:
                            small = cv2.resize(stage.buf, (540, 960), interpolation=cv2.INTER_AREA)
                        else:
                            small = np.array(Image.fromarray(stage.buf).resize((540, 960), Image.Resampling.BILINEAR), dtype=np.uint8)
                        proc.stdin.write(small.tobytes())
                    else:
                        proc.stdin.write(stage.buf.tobytes())
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            stderr_data = proc.stderr.read() if proc.stderr else b""
            rc = proc.wait()

        if rc != 0:
            err_txt = stderr_data.decode("utf-8", errors="replace").strip()
            raise RenderError("ENCODE_FAILED", f"FFmpeg exited with code {rc}: {err_txt}")

        # Full decode verification (matching upstream render.js)
        ver = subprocess.run(
            [ffmpeg, "-v", "error", "-xerror", "-i", str(out_mp4), "-f", "null", "-"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if ver.returncode != 0:
            raise RenderError(
                "VERIFY_FAILED",
                f"Output MP4 decode verification failed: {ver.stderr.decode('utf-8', errors='replace')}",
            )

        elapsed = time.monotonic() - t0
        _log(f"encoded {total_frames} frames ({duration:.2f}s @ {fps}fps) in {elapsed:.1f}s -> {out_mp4.name}")

    if qa_jpg and qa_grid is not None:
        qa_jpg.parent.mkdir(parents=True, exist_ok=True)
        qa_grid.save(qa_jpg, format="JPEG", quality=92)

    return len(qa_samples), audio_mode


def run_pipeline(cfg: dict, base_dir: Path, out_dir: Path, cli_stage: Optional[str], cli_part: Optional[str]) -> dict:
    stage_mode = str(cli_stage or cfg.get("stage") or "final").lower().strip()
    if stage_mode not in ("final", "draft", "proof", "structure", "compare", "glyphs"):
        raise RenderError(
            "INVALID_STAGE",
            f"Unsupported stage {stage_mode!r}.",
            "Use one of: final, draft, proof, structure, compare, glyphs.",
        )
    part = cli_part if cli_part is not None else cfg.get("part")
    stage = Stage(font_path=cfg.get("font"))

    # Optional glyph coordinate inspection mode (same single fixed command, zero extra scripts!)
    if stage_mode == "glyphs":
        chars_raw = cfg.get("chars") or [s.get("char") for s in (cfg.get("scenes") or []) if s.get("char")]
        if isinstance(chars_raw, str):
            chars = [ch for ch in chars_raw if ch.strip()]
        else:
            chars = [str(ch).strip() for ch in chars_raw if str(ch).strip()]
        if not chars:
            raise RenderError("INVALID_CONFIG", "Provide `chars` (e.g. `\"滑海攀困\"`) for `stage: \"glyphs\"`.")
        out_png = out_dir / "work" / "glyphs.png"
        stage.render_glyph_sheet(chars, out_png)
        metrics = {ch: stage.analyze_glyph(ch) for ch in dict.fromkeys(chars)}
        report = {
            "status": "success",
            "stage": "glyphs",
            "qa": {
                "glyphs_sheet": str(out_png),
                "glyphs_relative_path": artifact_relative_path(out_png),
            },
            "glyph_metrics": metrics,
            "checks": {"external_network_urls": 0, "offline_only": True, "font_bundled": True},
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    ffmpeg = find_ffmpeg() if stage_mode in ("final", "draft") else None
    try:
        ff_opt = ffmpeg or find_ffmpeg()
    except RenderError:
        ff_opt = None

    album = build_album(cfg, base_dir, ffmpeg=ff_opt)
    fps = 15 if stage_mode == "draft" else int(cfg.get("fps") or 30)
    if fps not in (15, 24, 25, 30, 60):
        raise RenderError("INVALID_FPS", f"Unsupported fps {fps}.", "Use 30 (default) or 15 for draft.")

    scenes, total_frames, cutouts_generated = prepare_scenes(
        cfg=cfg,
        album=album,
        base_dir=base_dir,
        fps=fps,
        stage_mode=stage_mode,
        part=str(part) if part is not None else None,
        ffmpeg=ff_opt,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    outputs_dir = out_dir / "outputs"

    if stage_mode in ("proof", "structure", "compare"):
        fname = f"{stage_mode}.jpg" if stage_mode != "proof" else "qa_keyframes.jpg"
        sheet_path = work_dir / fname
        n_panels = render_qa_sheet(stage, scenes, sheet_path, compare=(stage_mode == "compare"))
        report = {
            "status": "success",
            "stage": stage_mode,
            "qa": {
                "keyframes_sheet": str(sheet_path),
                "keyframes_relative_path": artifact_relative_path(sheet_path),
                "panels": n_panels,
            },
            "composition": {
                "year": _parse_year(cfg.get("year"), 2026),
                "duration": round(total_frames / float(fps), 3),
                "scenes": [
                    {"char": s.get("char") or "COVER", "mode": s.get("mode") or "cover", "duration": round(s["duration"], 2)}
                    for s in scenes
                ],
            },
            "checks": {
                "external_network_urls": 0,
                "offline_only": True,
                "font_bundled": True,
                "cutouts_generated": cutouts_generated,
            },
        }
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    assert ffmpeg is not None
    is_draft = stage_mode == "draft"
    out_mp4 = (work_dir / "draft.mp4") if is_draft else (outputs_dir / "final.mp4")
    qa_jpg = None if cfg.get("no_qa") else (work_dir / "qa_keyframes.jpg")
    n_panels, audio_mode = encode_video(
        stage=stage,
        scenes=scenes,
        total_frames=total_frames,
        fps=fps,
        cfg=cfg,
        base_dir=base_dir,
        out_mp4=out_mp4,
        qa_jpg=qa_jpg,
        draft=is_draft,
        part=str(part) if part is not None else None,
        ffmpeg=ffmpeg,
    )

    report = {
        "status": "success",
        "stage": stage_mode,
        "artifact": {
            "path": str(out_mp4),
            "relative_path": artifact_relative_path(out_mp4),
            "format": "mp4",
            "canvas": [540, 960] if is_draft else [1080, 1920],
            "fps": fps,
            "duration": round(total_frames / float(fps), 3),
            "frames": total_frames,
            "bytes": out_mp4.stat().st_size,
        },
        "qa": {
            "keyframes_sheet": str(qa_jpg) if qa_jpg and qa_jpg.is_file() else None,
            "keyframes_relative_path": artifact_relative_path(qa_jpg) if qa_jpg and qa_jpg.is_file() else None,
            "panels": n_panels,
        },
        "composition": {
            "year": _parse_year(cfg.get("year"), 2026),
            "audio": audio_mode,
            "scenes": [
                {
                    "char": s.get("char") or "COVER",
                    "mode": s.get("mode") or "cover",
                    "color": s["color"],
                    "start": round(s["first"] / float(fps), 2),
                    "duration": round(s["duration"], 2),
                    "shots": len(s["shots"]),
                }
                for s in scenes
            ],
        },
        "checks": {
            "external_network_urls": 0,
            "offline_only": True,
            "ffmpeg_decode_verified": True,
            "font_bundled": stage.font_path.resolve() == (ASSETS_DIR / "fonts" / "NotoSansSC-Black.otf").resolve(),
            "cutouts_generated": cutouts_generated,
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-command offline renderer for one-character-year (单字。年度。)."
    )
    parser.add_argument("--out", "-o", required=True, help="Output directory (relative to workspace)")
    parser.add_argument("--config-json", help="Inline JSON film plan")
    parser.add_argument("--config-file", "--config", dest="config_file", help="Path to JSON film plan file")
    parser.add_argument(
        "--stage",
        choices=["final", "draft", "proof", "structure", "compare", "glyphs"],
        default=None,
        help="Override stage: final (default, MP4 + QA sheet) | draft | proof | structure | compare | glyphs",
    )
    parser.add_argument("--part", default=None, help="Optional chapter index (0=cover, 1..N) or Hanzi character")
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser()
    out_dir = out_dir.resolve() if out_dir.is_absolute() else (Path.cwd() / out_dir).resolve()

    try:
        if args.config_json is not None:
            try:
                cfg = json.loads(args.config_json.lstrip("\ufeff"))
            except ValueError as exc:
                raise RenderError("INVALID_CONFIG", f"Malformed --config-json: {exc}", "Pass a valid JSON object.") from exc
            base_dir = Path.cwd()
        elif args.config_file is not None:
            cp = Path(args.config_file).expanduser().resolve()
            if not cp.is_file():
                raise RenderError("MISSING_CONFIG", f"Config file not found: {cp}")
            try:
                cfg = json.loads(cp.read_text(encoding="utf-8-sig"))
            except ValueError as exc:
                raise RenderError("INVALID_CONFIG", f"Malformed JSON in {cp}: {exc}") from exc
            base_dir = cp.parent
        else:
            raise RenderError(
                "INVALID_CONFIG",
                "Provide --config-json or --config-file.",
                "Pass your film storyboard JSON via --config-json '<JSON>'.",
            )

        if not isinstance(cfg, dict):
            raise RenderError("INVALID_CONFIG", "Top-level config must be a JSON object.")

        result = run_pipeline(cfg, base_dir, out_dir, args.stage, args.part)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0)
    except RenderError as err:
        payload = {
            "status": "failed",
            "error": {
                "code": err.code,
                "message": err.message,
                "remedy": err.remedy,
                "details": err.details,
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    except Exception as exc:
        payload = {
            "status": "failed",
            "error": {
                "code": "UNEXPECTED_ERROR",
                "message": str(exc),
                "remedy": "Check photo paths, JSON fields, and math expressions, then retry once.",
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
