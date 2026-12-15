"""Burned-in subtitle OCR with RapidOCR (PP-OCRv4, CPU, bundled models).

Why: tiny-Whisper garbles Mandarin homophones and drops whole lines
(the Douyin test lost its opening line entirely, and one garble
escaped the word-probability flag). Burned-in subtitles are ground
truth in these videos, so OCR corrects the transcript and recovers
dropped lines.

How it runs: RapidOCR lives in its own venv
(rapidocr-onnxruntime + opencv, ~500MB) and
runs in a SUBPROCESS -- onnxruntime stays out of the main process
because RAM here is tight (~250MB free). Models (ch_PP-OCRv4 det/rec
+ cls, 16MB) ship inside the rapidocr-onnxruntime wheel, so after
pip install there is no model download and no network at OCR time.

Pipeline: extract frames at OCR density (denser than the 24-keyframe
cap -- subtitles change faster than scene cuts) -> OCR each frame ->
keep only subtitle-like text (big, top/bottom band, high score) ->
group consecutive sightings of the same line -> merge with the
Whisper transcript, preferring OCR text on time overlap.

Install note: tesseract was tried first (2026-12-08) but apt's Ubuntu
archive hangs behind this VM's egress proxy (apt-get update ran 5+
minutes with zero output, lists only contain nodesource). RapidOCR
via pip works (PyPI reachable at ~2.4MB/s) and is far more accurate
on Chinese video subtitles anyway.
"""
import difflib
import glob
import json
import os
import subprocess
import sys

OCR_PY = os.environ.get("VIDEO_DISTILL_OCR_PY", sys.executable)

# Subtitle-zone filter, as fractions of frame size. Burned-in subs in
# these videos are large white text with black outline, centred, in
# the top ~quarter or bottom ~third of the frame. Background text
# (signs, packaging) is smaller and off-centre; the filter drops it.
MIN_SCORE = 0.80
MIN_TEXT_LEN = 2
# Two large subtitle chars are only ~15% of frame width ("离婚" is
# 2 chars); the old 0.20 cut real dialogue. Background text is kept
# out mainly by the top/bottom band rule, not by width.
MIN_BOX_WIDTH_FRAC = 0.12
TOP_BAND_FRAC = 0.25
BOTTOM_BAND_FRAC = 0.70


def ocr_density(duration):
    """Seconds between OCR frames. Short subtitle-dense videos get
    2fps so no line is missed between 1fps keyframes; longer videos
    thin out (OCR is ~1s/frame)."""
    if duration <= 60:
        return 0.5
    if duration <= 300:
        return 1.0
    return 2.0


def ocr_step(duration, max_frames=400, extra_times=None):
    """Effective grid step. The density step is diluted for long
    videos so the frame budget covers the WHOLE video: the old code
    capped at max_frames by truncation, silently OCR-ing only the
    first ~13 minutes of an hour-long video."""
    step = ocr_density(duration)
    n_extra = len([et for et in (extra_times or [])
                   if 0.2 < et < duration - 0.2])
    budget = max(1, max_frames - n_extra)
    span = max(0.0, duration - 0.45)
    if span / step > budget:
        step = span / budget
    return step


def ocr_times(duration, max_frames=400, extra_times=None):
    """Sample times for OCR frames. Dense grid + any extra times
    (keyframe/scene times -- subtitle flashes often change on a cut
    and can be shorter than the grid step). Covers the full duration
    within the frame budget (see ocr_step); never tail-truncated."""
    step = ocr_step(duration, max_frames, extra_times)
    times = []
    t = 0.25
    while t < duration - 0.2:
        times.append(round(t, 2))
        t += step
    for et in (extra_times or []):
        if 0.2 < et < duration - 0.2:
            times.append(round(float(et), 2))
    times = sorted(set(times))
    if len(times) > max_frames:
        # thin evenly across the whole span, never cut the tail
        thin = len(times) / float(max_frames)
        times = [times[int(i * thin)] for i in range(max_frames)]
    return times


def _band_signature(path):
    """Cheap near-duplicate signature of the subtitle bands only.

    Subtitles live in the top 25% / bottom 30% of the frame, so hash
    just those bands (grayscale, downscaled to 48x8 each). Two frames
    showing the same subtitle line have near-identical band pixels
    even when the rest of the picture moves (camera pan, scrolling
    dashboard). Returns a small numpy vector, or None if unreadable.
    """
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(path).convert("L")
        w, h = im.size
        top = im.crop((0, 0, w, int(h * TOP_BAND_FRAC))).resize((48, 8))
        bot = im.crop((0, int(h * BOTTOM_BAND_FRAC), w, h)).resize((48, 8))
        return np.concatenate([np.asarray(top, dtype=np.float32).ravel(),
                               np.asarray(bot, dtype=np.float32).ravel()])
    except Exception:
        return None


def _is_grid_time(t, step, tol=0.011):
    k = round((t - 0.25) / step)
    return k >= 0 and abs(0.25 + k * step - t) <= tol


def probe_times(times, step, n_uniform=8):
    """Small probe subset of the full OCR time list: evenly spaced
    grid times plus all non-grid (scene/keyframe) times. Used to
    decide whether the dense OCR grid is worth running at all --
    music-only videos have no burned-in subtitles, and full OCR on
    them is ~40s wasted (probe-and-skip).
    Probe times are always a SUBSET of `times`, so probe OCR results
    can be reused verbatim by the full run -- and they must be: the
    first probe version sampled off-grid times, which fragmented the
    observation stream and split one lingering subtitle into two
    groups (Amo 2026-12-08: "别人问我为什么自卑" wrongly corrected
    the [00:04] line, and the true line came back as a duplicate
    [OCR补录]). A probe that finds nothing skips the grid; the cost
    of a miss is only uncorrected Whisper lines in that window, never
    a wrong transcript, because unmatched Whisper segments are kept
    as-is."""
    grid = [t for t in times if _is_grid_time(t, step)]
    extra = [t for t in times if t not in grid]
    if not grid:
        picked = []
    elif len(grid) <= n_uniform:
        picked = grid
    else:
        idx = [round(i * (len(grid) - 1) / (n_uniform - 1))
               for i in range(n_uniform)]
        picked = [grid[i] for i in sorted(set(idx))]
    return sorted(set(picked + extra))


def extract_ocr_frames(video_path, times, out_dir, width=480, step=None):
    """Extract one small JPEG per OCR time, named BY TIME
    (ocr_0007.50s.jpg). Time-based names matter: keyframes.py names
    files by index, so re-running with a different time list silently
    reuses stale frames from the earlier list -- that bit us during
    development (66 requested times, 108 files, some OCR'd at the
    wrong timestamp). Returns list of (time, path) for KEPT frames.

    Fast path: grid times come
    out of ONE ffmpeg call (fps filter) instead of one ffmpeg per
    frame, and near-duplicate frames are dropped before OCR --
    subtitles linger 1-3s, so 0.5s sampling re-OCRs the same line
    2-6x. Only the first sighting of each band state is kept, so
    subtitle start times stay correct. Dedup threshold is deliberately
    tight (mean abs diff < 2.5 gray levels on the downscaled bands):
    identical frames sit under ~1, a one-character subtitle change is
    ~6, so a changed line is never merged away. Panning shots dedup
    less; that is fine, dedup is opportunistic, batch ffmpeg alone
    already removes the per-frame spawn cost.
    """
    import subprocess
    os.makedirs(out_dir, exist_ok=True)
    # Clear stale frames from earlier runs/videos in this dir; names
    # are time-based, so a different video's frame at the same time
    # would otherwise be OCR'd as this video's.
    for stale in glob.glob(os.path.join(out_dir, "ocr_*.jpg")) + \
            glob.glob(os.path.join(out_dir, "grid_*.jpg")):
        try:
            os.remove(stale)
        except OSError:
            pass
    times = sorted(set(times))
    if step is None:
        from collections import Counter
        diffs = [round(b - a, 2) for a, b in zip(times, times[1:])
                 if b - a > 0.05]
        step = Counter(diffs).most_common(1)[0][0] if diffs else 1.0
    grid = [t for t in times if _is_grid_time(t, step)]
    extra = [t for t in times if t not in grid]
    out = []

    def _one(t):
        name = f"ocr_{t:07.2f}s.jpg"
        dest = os.path.join(out_dir, name)
        cmd = ["ffmpeg", "-v", "error", "-ss", str(t), "-i", video_path,
               "-frames:v", "1", "-vf", f"scale={width}:-1",
               "-q:v", "4", "-y", dest]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=120)
        if r.returncode == 0:
            out.append((t, dest))

    if grid:
        # The fps batch only works when the grid is consecutive
        # (0.25 + k*step): it emits frames at 0.25, 0.25+step, ...
        # and names them after grid[i]. A SPARSE grid (the probe's
        # evenly-spaced picks) would mislabel every frame -- e.g.
        # probe time 3.25 got the 0.75s frame, and its OCR text
        # ("别人问我为什么自卑") poisoned the merge as a phantom
        # group (Amo 2026-12-08). Sparse grids fall back to one
        # ffmpeg per frame, which seeks accurately.
        grid_ok = (abs(grid[0] - 0.25) < 0.02 and
                   all(abs((b - a) - step) < 0.02
                       for a, b in zip(grid, grid[1:])))
        if grid_ok:
            # One ffmpeg for the whole regular grid: -ss 0.25 then fps
            # emits frames at 0.25, 0.25+step, ... (within ~1 source
            # frame of the requested times -- irrelevant for subtitles).
            # An extra time within 0.011s of a grid time is served by
            # that grid frame instead of its own extraction.
            fps = 1.0 / step
            # pid in the temp pattern: concurrent runs sharing an
            # output dir must not overwrite each other's grid frames
            tmp_pat = os.path.join(out_dir, f"grid_{os.getpid()}_%04d.jpg")
            cmd = ["ffmpeg", "-v", "error", "-ss", "0.25", "-i", video_path,
                   "-vf", f"fps={fps},scale={width}:-1",
                   "-frames:v", str(len(grid)), "-q:v", "4", "-y", tmp_pat]
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               timeout=max(300, len(grid) * 2))
            if r.returncode == 0:
                for i, t in enumerate(grid):
                    tmp = os.path.join(
                        out_dir, f"grid_{os.getpid()}_{i + 1:04d}.jpg")
                    if os.path.exists(tmp):
                        dest = os.path.join(out_dir, f"ocr_{t:07.2f}s.jpg")
                        os.replace(tmp, dest)
                        out.append((t, dest))
            else:
                for t in grid:
                    _one(t)
        else:
            for t in grid:
                _one(t)
    for t in extra:
        _one(t)

    out.sort(key=lambda tp: tp[0])
    # Dedup against the last KEPT frame (not the previous frame, so a
    # subtitle that lingers collapses to its first sighting).
    kept = []
    last_sig = None
    for t, path in out:
        sig = _band_signature(path)
        if sig is not None and last_sig is not None:
            import numpy as np
            if float(np.mean(np.abs(sig - last_sig))) < 2.5:
                try:
                    os.remove(path)
                except OSError:
                    pass
                continue
        if sig is not None:
            last_sig = sig
        kept.append((t, path))
    return kept


def run_ocr(image_paths):
    """Run RapidOCR over image files in a subprocess. Returns
    [{file, lines: [{text, score, box}]}]. Raises RuntimeError if
    the OCR venv is missing or the engine fails."""
    if not os.path.exists(OCR_PY):
        raise RuntimeError(f"OCR python missing: {OCR_PY} (set VIDEO_DISTILL_OCR_PY)")
    script = (
        "import json, sys\n"
        "from rapidocr_onnxruntime import RapidOCR\n"
        "eng = RapidOCR()\n"
        "out = []\n"
        "for path in sys.argv[1:]:\n"
        "    res, _ = eng(path)\n"
        "    lines = []\n"
        "    for box, text, score in (res or []):\n"
        "        lines.append({'text': text, 'score': round(float(score), 3),\n"
        "                      'box': [[round(float(x), 1), round(float(y), 1)]\n"
        "                              for x, y in box]})\n"
        "    out.append({'file': path, 'lines': lines})\n"
        "print(json.dumps(out, ensure_ascii=False))\n"
    )
    r = subprocess.run([OCR_PY, "-c", script] + list(image_paths),
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace",
                       timeout=max(1800, len(image_paths) * 5))
    if r.returncode != 0:
        raise RuntimeError(
            f"RapidOCR failed: {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout)


def _box_fracs(box, frame_w, frame_h):
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return ((max(xs) - min(xs)) / frame_w,
            (max(ys) - min(ys)) / frame_h,
            (min(ys) + max(ys)) / 2.0 / frame_h)


def subtitle_observations(ocr_results, times, frame_w, frame_h):
    """Keep only subtitle-like OCR lines. Returns
    [(time, text, score)] sorted by time."""
    obs = []
    for result, t in zip(ocr_results, times):
        for line in result.get("lines", []):
            text = line["text"].strip()
            if len(text) < MIN_TEXT_LEN:
                continue
            if line["score"] < MIN_SCORE:
                continue
            w_frac, _h_frac, cy_frac = _box_fracs(line["box"], frame_w, frame_h)
            if w_frac < MIN_BOX_WIDTH_FRAC:
                continue
            if not (cy_frac < TOP_BAND_FRAC or cy_frac > BOTTOM_BAND_FRAC):
                continue
            obs.append((t, text, line["score"]))
    return sorted(obs)


def _norm(text):
    return "".join(ch for ch in text.strip()
                   if ch not in " \t，。、；：！？!?,.\"'「」『』（）()")


def group_lines(observations, step):
    """Group consecutive sightings of the same line. Returns
    [{start, end, text, max_score, n_frames}]. A line ends when the
    text changes or the gap exceeds ~2 sample steps.

    Post-merge: during a subtitle crossfade OCR can alternate between
    the outgoing and incoming line (A B A B), which splits one line
    into two same-text lines. Lines with identical text whose ranges
    are within 1.0s are merged back together (a genuinely repeated
    line minutes apart is far outside that window)."""
    lines = []
    for t, text, score in observations:
        # Gap threshold: consecutive sightings of a lingering line are
        # one step apart. A wider gap means at least one blank sample
        # between sightings -- a genuinely repeated line ("好" ...
        # "好") must stay two lines, not merge into one.
        if (lines and _norm(lines[-1]["text"]) == _norm(text)
                and t - lines[-1]["end"] <= step * 1.6):
            lines[-1]["end"] = t
            lines[-1]["max_score"] = max(lines[-1]["max_score"], score)
            lines[-1]["n_frames"] += 1
        else:
            lines.append({"start": t, "end": t, "text": text,
                          "max_score": score, "n_frames": 1})
    merged = []
    for idx, ln in enumerate(lines):
        hit = None
        for m in merged:
            # Crossfade merge only when a DIFFERENT line sits between
            # the fragments in the original order (A B A). Adjacent
            # same-text lines separated by a blank gap are repeats.
            between = any(_norm(x["text"]) != _norm(ln["text"])
                          for x in lines[:idx]
                          if x["start"] >= m["end"])
            if (_norm(m["text"]) == _norm(ln["text"])
                    and ln["start"] - m["end"] <= 1.0 and between):
                hit = m
                break
        if hit is None:
            merged.append(dict(ln))
        else:
            hit["end"] = max(hit["end"], ln["end"])
            hit["max_score"] = max(hit["max_score"], ln["max_score"])
            hit["n_frames"] += ln["n_frames"]
    for ln in merged:
        # subtitle lingers ~0.5s past its last sighting
        ln["end"] = round(ln["end"] + 0.5, 2)
    return merged


def _overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def merge_transcript(segments, ocr_lines):
    """Merge OCR subtitle lines into Whisper segments.

    Rule: on a confident time match, OCR text wins -- burned-in subs
    are ground truth. Matching is ONE-TO-ONE (an OCR line corrects
    at most one Whisper segment) and conservative, because a wrong
    correction is worse than no correction:
      1. Primary: the OCR line's first sighting falls inside a
         Whisper segment, or up to 0.6s before its start when the
         texts are similar (subtitle flashes slightly lead speech).
         Among candidates the best overlap wins.
      2. Garbage rescue: a Whisper segment whose worst word
         probability is < 0.15 is near-certain garbage ("别管" was
         0.027); it takes the nearest still-unused OCR line within
         0.8s of its centre.
      3. OCR lines with no segment are added as [OCR] segments
         (recovers dropped lines, e.g. defect (a)). Whisper segments
         with no OCR line are kept as-is, flags intact -- absence of
         a subtitle does not prove absence of speech.
    Equal text -> confirmed by both. Different text -> replace with
    OCR, keep the Whisper original for audit, flag conflict when the
    two barely resemble each other (a garble that escaped the
    word-probability flag, e.g. defect (b)).

    Returns (merged_segments, report) with report =
    {corrected: [{start, whisper, ocr}], added: [{start, text}],
     confirmed: n, conflicts: n}.
    """
    # Phase 1: one-to-one time matching, lines in time order.
    # 1a: the OCR line's first sighting falls inside a Whisper
    # segment. 1b: it falls up to 0.6s before an unmatched segment's
    # start (subtitle flashes slightly lead speech -- e.g. a line
    # first seen at 1.25s belongs to the segment starting at 1.44s).
    # No text-similarity gate on 1b: a badly garbled segment (defect
    # (b)) would fail it, and the 0.6s window plus one-to-one
    # assignment is the real guard against misassignment.
    assigned_seg = {}   # line index -> segment index
    assigned_line = {}  # segment index -> line index
    for i, ln in enumerate(ocr_lines):
        best, best_ov = None, 0.0
        for j, seg in enumerate(segments):
            if j in assigned_line:
                continue
            if not seg["start"] <= ln["start"] <= seg["end"]:
                continue
            ov = _overlap(seg["start"], seg["end"], ln["start"], ln["end"])
            if ov > best_ov:
                best, best_ov = j, ov
        if best is not None:
            assigned_seg[i] = best
            assigned_line[best] = i
    for i, ln in enumerate(ocr_lines):
        if i in assigned_seg:
            continue
        best, best_gap = None, 0.6
        for j, seg in enumerate(segments):
            if j in assigned_line:
                continue
            gap = seg["start"] - ln["start"]
            if 0 <= gap <= best_gap:
                best, best_gap = j, gap
        if best is not None:
            assigned_seg[i] = best
            assigned_line[best] = i
    # Phase 2: garbage rescue for still-unmatched segments.
    for j, seg in enumerate(segments):
        if j in assigned_line:
            continue
        min_prob = seg.get("min_word_prob")
        if min_prob is None or min_prob >= 0.15:
            continue
        centre = (seg["start"] + seg["end"]) / 2.0
        best, best_d = None, 0.8
        for i, ln in enumerate(ocr_lines):
            if i in assigned_seg:
                continue
            d = abs((ln["start"] + ln["end"]) / 2.0 - centre)
            if d < best_d:
                best, best_d = i, d
        if best is not None:
            assigned_seg[best] = j
            assigned_line[j] = best
    merged = []
    report = {"corrected": [], "added": [], "confirmed": 0, "conflicts": 0}
    for j, seg in enumerate(segments):
        s = dict(seg)
        if j not in assigned_line:
            s["source"] = "whisper"
            merged.append(s)
            continue
        ln = ocr_lines[assigned_line[j]]
        if _norm(s["text"]) == _norm(ln["text"]):
            s["source"] = "whisper+ocr"
            s["low_confidence"] = False
            report["confirmed"] += 1
        else:
            ratio = difflib.SequenceMatcher(
                None, _norm(s["text"]), _norm(ln["text"])).ratio()
            s["whisper_text"] = s["text"]
            s["text"] = ln["text"]
            s["source"] = "ocr"
            s["low_confidence"] = False
            s["conflict"] = ratio < 0.5
            if s["conflict"]:
                report["conflicts"] += 1
            report["corrected"].append({
                "start": s["start"], "whisper": s["whisper_text"],
                "ocr": ln["text"]})
        merged.append(s)
    for i, ln in enumerate(ocr_lines):
        if i in assigned_seg:
            continue
        merged.append({"start": ln["start"], "end": ln["end"],
                       "text": ln["text"], "avg_logprob": None,
                       "no_speech_prob": None, "low_confidence": False,
                       "likely_no_speech": False, "source": "ocr"})
        report["added"].append({"start": ln["start"], "text": ln["text"]})
    merged.sort(key=lambda s: s["start"])
    return merged, report
