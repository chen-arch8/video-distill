"""Fetchers: only routes already proven on this VM.

Douyin: layzz video-analyse API first (public test token; currently
quota-exhausted), fallback to the shineyear no-key API
(digitaldialogue.com.au/api/info) which returns a direct CDN URL.
Download with curl, iPhone UA, no Referer, no cookies (the CDN serves
a permissive variant only then).

Bilibili: bili-cli (path via VIDEO_DISTILL_BILI, default `bili` on PATH; in the original setup a wrapped launcher, never
bare bili). info + subtitle via the API; keyframes via
`bili video frames --quality hd` (bili-cli fetches the media itself).
Direct CDN download via yt-dlp is BLOCKED from this VM (403), and
`bili asr` has no engine configured -- so for Bilibili there is NO
local video file and NO Whisper fallback: transcript comes only from
native/AI subtitles when the video has them.
"""
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

LAYZZ_HELPER = os.environ.get("VIDEO_DISTILL_LAYZZ_HELPER", "")
BILI_WRAPPED = os.environ.get("VIDEO_DISTILL_BILI", "bili")
SHINEYEAR_API = "https://digitaldialogue.com.au/api/info?url="
IPHONE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) "
             "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 "
             "Mobile/15E148 Safari/604.1")


def _http_get_json(url, timeout=60):
    req = urllib.request.Request(
        url, headers={"User-Agent": IPHONE_UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _curl_download(url, dest, timeout=600):
    """curl with iPhone UA, no Referer, no cookies."""
    cmd = ["curl", "-sL", "-A", IPHONE_UA, "-o", dest, url]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not os.path.exists(dest) or os.path.getsize(dest) == 0:
        raise RuntimeError(f"curl download failed: {r.stderr.strip()[:200]}")
    return dest


def fetch_douyin(url, out_dir):
    """Return (video_path, meta). meta includes title/item_id/source."""
    os.makedirs(out_dir, exist_ok=True)
    video_path = os.path.join(out_dir, "video.mp4")
    meta = {"platform": "douyin", "url": url, "fetch_route": None}

    # Route 1: layzz (currently quota-exhausted, kept first so it
    # auto-recovers if the author refills the test token).
    try:
        if not LAYZZ_HELPER or not os.path.exists(LAYZZ_HELPER):
            raise RuntimeError("layzz helper not configured")
        r = subprocess.run([sys.executable, LAYZZ_HELPER, url, "--json"],
                           capture_output=True, text=True, timeout=90)
        data = json.loads(r.stdout)
        play = (data.get("data") or {}).get("playAddr")
        if play:
            _curl_download(play, video_path)
            meta.update({"fetch_route": "layzz",
                         "title": (data["data"] or {}).get("desc"),
                         "cover": (data["data"] or {}).get("cover")})
            return video_path, meta
        meta["layzz_error"] = f"code={data.get('code')} {data.get('message')}"
    except Exception as e:  # noqa: BLE001 - fall through to shineyear
        meta["layzz_error"] = str(e)[:200]

    # Route 2: shineyear no-key API.
    d = _http_get_json(SHINEYEAR_API + urllib.parse.quote(url, safe=""))
    direct = (d.get("direct") or {}).get("url")
    if not direct:
        raise RuntimeError(f"shineyear returned no direct URL: {str(d)[:300]}")
    _curl_download(direct, video_path)
    meta.update({"fetch_route": "shineyear",
                 "title": d.get("title"),
                 "item_id": d.get("item_id"),
                 "cover": d.get("cover")})
    with open(os.path.join(out_dir, "shineyear.json"), "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    return video_path, meta


def _bili_json(args, timeout=120):
    r = subprocess.run([BILI_WRAPPED] + args,
                       capture_output=True, text=True, timeout=timeout)
    try:
        out = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"bili-cli bad JSON: {r.stdout[:300]} {r.stderr[:200]}")
    if not out.get("ok"):
        raise RuntimeError(f"bili-cli failed: {out.get('error')}")
    return out["data"]


def fetch_bilibili(url_or_bvid, out_dir, max_frames=24):
    """Return (meta, subtitle_segments, keyframes).

    No video file: Bilibili CDN downloads are 403 from this VM, so
    keyframes come from `bili video frames --quality hd` and the
    transcript only from subtitles (native or AI) when present.
    """
    os.makedirs(out_dir, exist_ok=True)
    bvid = url_or_bvid
    if "BV" in url_or_bvid:
        bvid = "BV" + url_or_bvid.split("BV", 1)[1].split("/")[0].split("?")[0]
    info = _bili_json(["video", "info", bvid])
    meta = {"platform": "bilibili", "url": info.get("url", url_or_bvid),
            "bvid": bvid, "title": info.get("title"),
            "author": (info.get("owner") or {}).get("name"),
            "pubdate": info.get("pubdate"),
            "duration": info.get("duration"),
            "desc": info.get("desc"),
            "stat": info.get("stat"),
            "fetch_route": "bili-cli"}

    # Subtitles (native or AI). Absent on many videos -- not an error.
    subtitle_segments, subtitle_lang = [], None
    try:
        sub = _bili_json(["video", "subtitle", bvid])
        subtitle_lang = sub.get("lang")
        for it in sub.get("items", []):
            subtitle_segments.append({
                "start": round(float(it["from"]), 2),
                "end": round(float(it["to"]), 2),
                "text": it["content"],
                "avg_logprob": None, "no_speech_prob": None,
                "low_confidence": False, "likely_no_speech": False,
            })
    except RuntimeError as e:
        meta["subtitle_error"] = str(e)[:200]

    # Keyframes: hd = exact frames via bili-cli's own fetch (works).
    kf_dir = os.path.join(out_dir, "keyframes")
    count = max(6, min(max_frames, int((info.get("duration") or 60) / 5)))
    fr = _bili_json(["video", "frames", bvid, "--count", str(count),
                     "--quality", "hd", "--no-sheet", "--out", kf_dir])
    keyframes = []
    for f in fr.get("frames", []):
        # files are written into kf_dir; keep relative refs
        keyframes.append({"time": round(float(f["actual_time"]), 2),
                          "time_str": _fmt(f["actual_time"]),
                          "kind": "uniform",
                          "file": "keyframes/" + os.path.basename(f["path"])})
    meta["subtitle_lang"] = subtitle_lang
    return meta, subtitle_segments, keyframes


def _fmt(seconds):
    s = float(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{int(h)}:{int(m):02d}:{int(s):02d}"
    return f"{int(m):02d}:{int(s):02d}"
