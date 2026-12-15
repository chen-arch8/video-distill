"""Keyframe extraction from a local video file.

ffmpeg scene-change detection + adaptive uniform sampling.
Cap: max ~24 frames per video, scene-change frames first.
"""
import os
import subprocess

MAX_FRAMES_DEFAULT = 24


def probe_duration(path):
    """Return video duration in seconds (float)."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr.strip()}")
    return float(r.stdout.strip())


def probe_streams(path):
    """Return (width, height, fps) of the first video stream."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=60)
    w, h, fr = r.stdout.strip().split(",")
    num, den = fr.split("/")
    return int(w), int(h), float(num) / float(den)


def scene_times(path):
    """Timestamps (seconds) where ffmpeg detects a scene change."""
    cmd = ["ffmpeg", "-v", "info", "-i", path,
           "-vf", "select='gt(scene,0.25)',showinfo",
           "-vsync", "vfr", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    times = []
    for line in r.stderr.splitlines():
        if "pts_time:" not in line:
            continue
        for part in line.split():
            if part.startswith("pts_time:"):
                try:
                    times.append(float(part.split(":", 1)[1]))
                except ValueError:
                    pass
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
    """Extract one small JPEG per timestamp. Returns list of dicts."""
    os.makedirs(out_dir, exist_ok=True)
    frames = []
    for i, (t, kind) in enumerate(times):
        name = f"kf_{i+1:03d}_{int(t // 60):02d}m{int(t % 60):02d}s.jpg"
        dest = os.path.join(out_dir, name)
        if not os.path.exists(dest):
            cmd = ["ffmpeg", "-v", "error", "-ss", str(t), "-i", video_path,
                   "-frames:v", "1", "-vf", f"scale={width}:-1",
                   "-q:v", "4", "-y", dest]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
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
