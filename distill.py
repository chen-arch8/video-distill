#!/usr/bin/env python3
"""Link distiller: turn a video link into a compact timestamped package.

Envoy-style output, but built only from tools that already work on
this VM: no network surgery, no money, no API keys, no new installs.

Usage:
    distill.py <douyin-url | bilibili-url-or-BV | local-video-file>
               [--out DIR] [--max-frames 24]

Output in DIR: distill.md, index.json, keyframes/*.jpg, and for Douyin
the original video.mp4. Phoenix reads distill.md instead of the raw
video; the Markdown + keyframes are the whole point.

Platform notes:
  Douyin    layzz API (often quota-exhausted) -> shineyear no-key API;
            video downloaded, keyframes via ffmpeg scene detection,
            transcript via local faster-whisper tiny.
  Bilibili  bili-cli info/subtitle/frames; CDN video download is 403
            from this VM, so no local file and no Whisper fallback:
            transcript only from subtitles when present, keyframes
            are uniform-sampled hd frames from bili-cli.
  Local file: skip fetch, distill directly.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fetchers
import keyframes as kf
import ocr as ocrmod
import render
import transcribe as tr

DEFAULT_OUT = os.environ.get("VIDEO_DISTILL_OUT", os.path.join(os.getcwd(), "output"))


def _stage(t0, name):
    # Per-stage wall time on stderr (per-stage timing, added after a
    # distill is slow; the split shows which stage to fix next).
    print(f"[timing] {name}: {time.time() - t0:.1f}s", file=sys.stderr)


def is_douyin(url):
    return any(h in url for h in ("douyin.com", "iesdouyin.com"))


def is_bilibili(url):
    return "bilibili.com" in url or url.startswith("BV")


def slug(platform, ident):
    """Output dir name. Includes a hash of the FULL identifier:
    truncating the URL alone made different videos collide (share
    links differ only in the ID tail), mixing their artifacts."""
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in ident)
    digest = hashlib.sha1(ident.encode("utf-8")).hexdigest()[:8]
    return f"{platform}-{safe[:24]}-{digest}"


def ocr_merge(video_path, segments, duration, out_dir, w, h,
              extra_times=None):
    """Run burned-in subtitle OCR and merge with the Whisper
    transcript. Returns (merged_segments, ocr_report). On any OCR
    failure warns and returns the raw segments with report None --
    OCR is a correction layer, never a reason to fail a distill."""
    try:
        step = ocrmod.ocr_step(duration, extra_times=extra_times)
        times = ocrmod.ocr_times(duration, extra_times=extra_times)
        ocr_dir = os.path.join(out_dir, "ocr_frames")
        scaled_h = int(round(480 * h / w)) if w else 0
        # Probe first (2026-12-08): music-only videos have no
        # burned-in subtitles, and the dense OCR grid on them is ~40s
        # wasted. OCR a small probe subset; if no subtitle-like line
        # shows up, skip the grid entirely.
        probe_t = ocrmod.probe_times(times, step)
        probe_frames = ocrmod.extract_ocr_frames(
            video_path, probe_t, ocr_dir, step=step)
        probe_results = (ocrmod.run_ocr([p for _t, p in probe_frames])
                         if probe_frames else [])
        probe_obs = ocrmod.subtitle_observations(
            probe_results, [t for t, _p in probe_frames], 480, scaled_h)
        if not probe_obs:
            return segments, {"corrected": [], "added": [], "confirmed": 0,
                              "conflicts": 0, "frames": len(probe_frames),
                              "lines": [], "skipped_no_subtitles": True}
        # Probe hit: the probe is ONLY a gate. Re-run extraction for
        # ALL times in one call (identical dedup to the pre-probe code
        # path) and reuse probe OCR results where the time matches --
        # merging probe + rest observations directly fragmented the
        # observation stream and split one lingering subtitle into two
        # groups (Amo 2026-12-08, fixed same day).
        frames = ocrmod.extract_ocr_frames(
            video_path, times, ocr_dir, step=step)
        probe_by_time = {t: r for (t, _p), r in
                         zip(probe_frames, probe_results)}
        need = [(t, p) for t, p in frames if t not in probe_by_time]
        need_results = (ocrmod.run_ocr([p for _t, p in need])
                        if need else [])
        need_map = {t: r for (t, _p), r in zip(need, need_results)}
        # NB: dict.get(key, default) evaluates default EAGERLY -- the
        # first version wrote probe_by_time.get(t, need_map[t]) and
        # raised KeyError for every probe time, discarding a whole
        # 100s OCR run (Amo 2026-12-08: 0 corrections). Use the
        # conditional form instead.
        results = [probe_by_time[t] if t in probe_by_time else need_map[t]
                   for t, _p in frames]
        obs = ocrmod.subtitle_observations(
            results, [t for t, _p in frames], 480, scaled_h)
        lines = ocrmod.group_lines(obs, step)
        merged, report = ocrmod.merge_transcript(segments, lines)
        report["frames"] = len(frames)
        report["lines"] = lines
        report["coverage_s"] = ([times[0], times[-1]] if times else None)
        report["step_s"] = round(step, 2)
        return merged, report
    except Exception as e:  # noqa: BLE001 - OCR must not fail a distill
        print(f"warning: OCR skipped ({e})", file=sys.stderr)
        return segments, None


def _scene_or_empty(video_path, duration, extra):
    """Scene detection failure must not lose the whole package."""
    try:
        return kf.scene_times(video_path, duration=duration)
    except Exception as e:  # noqa: BLE001 - partial product beats none
        extra.append(f"场景检测失败, 关键帧仅均匀采样: {e}")
        return []


def _transcribe_or_partial(video_path, duration, extra):
    """Transcription failure/timeout still renders keyframes (+OCR
    subtitle recovery) with the gap stated, instead of crashing
    after minutes of work with no product at all."""
    try:
        segments, info = tr.transcribe(video_path, duration=duration)
    except Exception as e:  # noqa: BLE001
        extra.append(f"转写失败: {e}")
        return [], {"language": None, "no_audio": False,
                    "transcribe_failed": True}
    if info.get("no_audio"):
        extra.append("无音频轨道: 无语音转写 "
                     "(画面内烧录字幕如有, 见 OCR 补录)")
    return segments, info


def _transcript_source(info, ocr_report):
    if info.get("transcribe_failed"):
        base = "转写失败 (见未覆盖)"
    elif info.get("no_audio"):
        base = "无音频轨道"
    else:
        base = "faster-whisper tiny (本地, 16kHz)"
    return base + (" + RapidOCR 烧录字幕" if ocr_report else "")


def distill_douyin(url, out_dir, max_frames, use_ocr=True):
    t0 = time.time()
    video_path, meta = fetchers.fetch_douyin(url, out_dir)
    _stage(t0, "fetch")
    duration = kf.probe_duration(video_path)
    w, h, fps = kf.probe_streams(video_path)
    meta.update({"width": w, "height": h, "fps": round(fps, 2),
                 "duration": round(duration, 1)})
    extra = []
    scene = _scene_or_empty(video_path, duration, extra)
    picked = kf.pick_times(duration, scene, max_frames)
    frames = kf.extract_frames(video_path, picked,
                               os.path.join(out_dir, "keyframes"))
    _stage(t0, "scene+keyframes")
    segments, info = _transcribe_or_partial(video_path, duration, extra)
    _stage(t0, "whisper")
    meta["transcript_language"] = info.get("language")
    ocr_report = None
    if use_ocr:
        segments, ocr_report = ocr_merge(video_path, segments, duration,
                                         out_dir, w, h,
                                         extra_times=[t for t, _k in picked])
        _stage(t0, "ocr")
    stats = render.render(meta, segments, frames, duration,
                          _transcript_source(info, ocr_report),
                          out_dir, extra_not_covered=extra,
                          ocr_report=ocr_report)
    _stage(t0, "total")
    return stats, {"duration": duration, "segments": len(segments),
                   "keyframes": len(frames), "scene_changes": len(scene),
                   "language": info.get("language"),
                   "ocr_corrected": len(ocr_report["corrected"]) if ocr_report else 0,
                   "ocr_added": len(ocr_report["added"]) if ocr_report else 0}


def distill_bilibili(url, out_dir, max_frames):
    meta, segments, frames = fetchers.fetch_bilibili(url, out_dir, max_frames)
    duration = float(meta.get("duration") or 0)
    extra = []
    if not segments:
        extra.append("无字幕轨道且无法下载原片音频: 转写不可用 "
                     "(bili asr 未配置, CDN 下载 403)")
    stats = render.render(
        meta, segments, frames, duration,
        f"B站字幕 ({meta.get('subtitle_lang')})" if segments else "无转写",
        out_dir, extra_not_covered=extra)
    return stats, {"duration": duration, "segments": len(segments),
                   "keyframes": len(frames),
                   "language": meta.get("subtitle_lang")}


def distill_local(path, out_dir, max_frames, use_ocr=True):
    t0 = time.time()
    duration = kf.probe_duration(path)
    w, h, fps = kf.probe_streams(path)
    meta = {"platform": "local-file", "url": path,
            "title": os.path.basename(path),
            "width": w, "height": h, "fps": round(fps, 2),
            "duration": round(duration, 1), "fetch_route": "local file"}
    extra = []
    scene = _scene_or_empty(path, duration, extra)
    picked = kf.pick_times(duration, scene, max_frames)
    frames = kf.extract_frames(path, picked,
                               os.path.join(out_dir, "keyframes"))
    _stage(t0, "scene+keyframes")
    segments, info = _transcribe_or_partial(path, duration, extra)
    _stage(t0, "whisper")
    meta["transcript_language"] = info.get("language")
    ocr_report = None
    if use_ocr:
        segments, ocr_report = ocr_merge(path, segments, duration,
                                         out_dir, w, h,
                                         extra_times=[t for t, _k in picked])
        _stage(t0, "ocr")
    stats = render.render(meta, segments, frames, duration,
                          _transcript_source(info, ocr_report),
                          out_dir, extra_not_covered=extra,
                          ocr_report=ocr_report)
    _stage(t0, "total")
    return stats, {"duration": duration, "segments": len(segments),
                   "keyframes": len(frames), "scene_changes": len(scene),
                   "language": info.get("language"),
                   "ocr_corrected": len(ocr_report["corrected"]) if ocr_report else 0,
                   "ocr_added": len(ocr_report["added"]) if ocr_report else 0}


def _nonnegative_int(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(
            f"--max-frames 不能为负数: {value}（0 表示不要关键帧）")
    return n


def _py_import_ok(py, module):
    if not (os.path.exists(py) or shutil.which(py)):
        return f"Python 不存在: {py}"
    try:
        r = subprocess.run([py, "-c", f"import {module}"],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=120)
    except Exception as e:  # noqa: BLE001
        return f"{py} 运行失败: {e}"
    if r.returncode != 0:
        return f"{py} 里缺 {module}（pip install 安装，见 README）"
    return None


def preflight(kind, use_ocr):
    """Check dependencies BEFORE any work, list everything missing
    at once. Returns (problems, warnings, use_ocr). OCR is a
    correction layer: missing OCR warns and disables, never blocks."""
    problems, warnings = [], []
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            problems.append(f"缺 {tool}（安装 ffmpeg，ffprobe 随它一起来）")
    try:
        import numpy  # noqa: F401
    except ImportError:
        problems.append("缺 numpy（pip install numpy）")
    if kind in ("douyin", "local"):
        err = _py_import_ok(tr.WHISPER_PY, "faster_whisper")
        if err:
            problems.append("转写依赖问题: " + err
                            + "；或设 VIDEO_DISTILL_WHISPER_PY 指向"
                              "装了 faster-whisper 的 Python")
    if kind == "douyin" and not shutil.which("curl"):
        problems.append("缺 curl（抖音下载要用）")
    if kind == "bilibili":
        bili = fetchers.BILI_WRAPPED
        if not (os.path.exists(bili) or shutil.which(bili)):
            problems.append(f"找不到 bili-cli 命令: {bili}"
                            "（装 bili-cli 或设 VIDEO_DISTILL_BILI）")
    if use_ocr and kind in ("douyin", "local"):
        err = _py_import_ok(ocrmod.OCR_PY, "rapidocr_onnxruntime")
        if err:
            warnings.append("OCR 依赖问题，已跳过字幕 OCR: " + err)
            use_ocr = False
    return problems, warnings, use_ocr


def main():
    ap = argparse.ArgumentParser(description="Distill a video link into "
                                 "compact timestamped Markdown + keyframes.")
    ap.add_argument("url", help="Douyin URL, Bilibili URL/BV, or local file")
    ap.add_argument("--out", help="output dir (default: auto under output/)")
    ap.add_argument("--max-frames", type=_nonnegative_int, default=24,
                    help="max keyframes, >=0 (0 = no keyframes)")
    ap.add_argument("--no-ocr", action="store_true",
                    help="skip burned-in subtitle OCR")
    args = ap.parse_args()

    if os.path.isfile(args.url):
        kind = "local"
    elif is_douyin(args.url):
        kind = "douyin"
    elif is_bilibili(args.url):
        kind = "bilibili"
    elif "://" not in args.url and ("/" in args.url or "\\" in args.url
          or args.url.startswith(("~", "."))):
        print(f"错误: 文件不存在: {args.url}", file=sys.stderr)
        return 2
    else:
        print(f"unsupported input: {args.url}", file=sys.stderr)
        return 2

    use_ocr = not args.no_ocr
    problems, warnings, use_ocr = preflight(kind, use_ocr)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if problems:
        print("环境缺东西，先装齐再跑:", file=sys.stderr)
        for prob in problems:
            print(f"  - {prob}", file=sys.stderr)
        return 2

    try:
        if kind == "local":
            out_dir = args.out or os.path.join(
                DEFAULT_OUT,
                slug("local", os.path.abspath(args.url)))
            stats, info = distill_local(args.url, out_dir,
                                        args.max_frames, use_ocr=use_ocr)
        elif kind == "douyin":
            out_dir = args.out or os.path.join(
                DEFAULT_OUT, slug("douyin", args.url))
            stats, info = distill_douyin(args.url, out_dir,
                                         args.max_frames, use_ocr=use_ocr)
        else:
            bvid = args.url
            if "BV" in bvid:
                bvid = "BV" + bvid.split("BV", 1)[1].split("/")[0].split("?")[0]
            out_dir = args.out or os.path.join(
                DEFAULT_OUT, slug("bili", bvid))
            stats, info = distill_bilibili(args.url, out_dir,
                                           args.max_frames)
    except RuntimeError as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    print(json.dumps({"out_dir": out_dir, "stats": stats, "info": info},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
