"""Keyframe extraction from a local video file.

ffmpeg scene-change detection + adaptive uniform sampling.
Cap: max ~24 frames per video, scene-change frames first.
"""
import glob
import os
import subprocess
import threading

MAX_FRAMES_DEFAULT = 24


def probe_duration(path):
    """Return video duration in seconds (float)."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr.strip()[-300:]}")
    try:
        return float(r.stdout.strip())
    except ValueError:
        raise RuntimeError(
            f"读不到视频时长（文件可能损坏或不是视频）: {path}")


def probe_streams(path):
    """Return (width, height, fps) of the first video stream, as
    DISPLAYED: phone portrait videos store landscape pixels plus a
    rotation flag, and ffmpeg extraction auto-rotates -- reporting
    stored dims would misplace every downstream band calculation."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries",
         "stream=width,height,r_frame_rate:stream_tags=rotate:"
         "stream_side_data=rotation",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=60)
    fields = [f.strip() for f in r.stdout.strip().split(",") if f.strip()]
    if r.returncode != 0 or len(fields) < 3:
        raise RuntimeError(
            f"没有视频流（纯音频文件或文件损坏）: {path}")
    try:
        w, h = int(fields[0]), int(fields[1])
        num, den = fields[2].split("/")
        fps = float(num) / float(den) if float(den) else 0.0
    except (ValueError, ZeroDivisionError):
        raise RuntimeError(f"视频流信息异常: {path} ({r.stdout.strip()})")
    rotation = 0
    for f in fields[3:]:
        try:
            rotation = int(float(f))
        except ValueError:
            pass
    if abs(rotation) % 180 == 90:
        w, h = h, w
    return w, h, fps


def scene_times(path, duration=None):
    """Timestamps (seconds) where ffmpeg detects a scene change.

    stderr is parsed as a stream (long videos emit a lot of it;
    capturing it whole is unbounded memory), and the timeout scales
    with duration instead of a fixed cap that killed long videos."""
    cmd = ["ffmpeg", "-v", "info", "-i", path,
           "-vf", "select='gt(scene,0.25)',showinfo",
           "-vsync", "vfr", "-f", "null", "-"]
    timeout = max(300, int((duration or 0) * 1.5) + 60)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    killer = threading.Timer(timeout, proc.kill)
    killer.start()
    times = []
    try:
        lines = proc.stderr
        for line in lines:
            if "pts_time:" not in line:
                continue
            for part in line.split():
                if part.startswith("pts_time:"):
                    try:
                        times.append(float(part.split(":", 1)[1]))
                    except ValueError:
                        pass
    finally:
        killer.cancel()
        proc.wait()
    if proc.returncode not in (0, None):
        raise RuntimeError(
            f"场景检测失败或超时（>{timeout}s）: {path}")
    # dedupe: fades trigger clusters; keep first hit within any 1.0s window
    deduped = []
    for t in sorted(set(times)):
        if not deduped or t - deduped[-1] > 1.0:
            deduped.append(t)
    return deduped


def uniform_times(duration, max_frames):
    """Adaptive uniform sample times. <=60s -> 1fps, longer -> sparser."""
    if duration <= 60:
        fps = 1.0
    elif duration <= 300:
        fps = 0.5
    elif duration <= 900:
        fps = 0.25
    else:
        fps = 0.1
    times = []
    t = 0.5
    while t < duration - 0.3 and len(times) < max_frames:
        times.append(round(t, 2))
        t += 1.0 / fps
    return times


def pick_times(duration, scene, max_frames=MAX_FRAMES_DEFAULT):
    """Merge scene-change + uniform times, cap at max_frames.

    Scene-change frames are always kept; uniform samples are thinned
    evenly to fill the remaining budget. Returns list of
    (time, kind) sorted by time, kind in {"scene", "uniform"}.
    """
    if max_frames <= 0:
        return []
    uniform = uniform_times(duration, max_frames)
    # dedupe: drop uniform times within 0.6s of a scene time
    kept_uniform = [t for t in uniform
                    if all(abs(t - s) > 0.6 for s in scene)]
    scene = [t for t in scene if 0.3 < t < duration - 0.3]
    budget = max_frames - len(scene)
    if budget < 0:
        # too many scene changes: thin them evenly too
        step = len(scene) / float(max_frames)
        scene = [scene[int(i * step)] for i in range(max_frames)]
        return sorted((t, "scene") for t in scene)
    if len(kept_uniform) > budget:
        step = len(kept_uniform) / float(budget) if budget > 0 else 0
        kept_uniform = ([kept_uniform[int(i * step)]
                         for i in range(budget)] if budget > 0 else [])
    picked = [(t, "scene") for t in scene] + [(t, "uniform") for t in kept_uniform]
    return sorted(picked)


def extract_frames(video_path, times, out_dir, width=480):
    """Extract one small JPEG per timestamp. Returns list of dicts.

    Always re-extracts and clears stale kf_*.jpg first: index-based
    names mean a reused output dir would otherwise silently serve
    the PREVIOUS video's frames under this video's timestamps."""
    os.makedirs(out_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(out_dir, "kf_*.jpg")):
        try:
            os.remove(stale)
        except OSError:
            pass
    frames = []
    for i, (t, kind) in enumerate(times):
        name = f"kf_{i+1:03d}_{int(t // 60):02d}m{int(t % 60):02d}s.jpg"
        dest = os.path.join(out_dir, name)
        cmd = ["ffmpeg", "-v", "error", "-ss", str(t), "-i", video_path,
               "-frames:v", "1", "-vf", f"scale={width}:-1",
               "-q:v", "4", "-y", dest]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=120)
        if r.returncode != 0 or not os.path.exists(dest):
            continue
        frames.append({"time": t, "time_str": fmt_time(t),
                       "kind": kind, "file": f"keyframes/{name}"})
    return frames


def fmt_time(seconds):
    """Seconds -> MM:SS (or H:MM:SS)."""
    s = float(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{int(h)}:{int(m):02d}:{int(s):02d}"
    return f"{int(m):02d}:{int(s):02d}"
