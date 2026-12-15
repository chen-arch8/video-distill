"""Render the distilled package: distill.md + index.json.

The Markdown is the compact thing Phoenix reads instead of the raw
video. It contains: header metadata, scene-change timeline, timestamped
transcript (chunked on scene/sentence boundaries), keyframe list, and
an explicit "not covered" section. Gaps are stated as gaps, never
presented as facts.
"""
import json
import os

# Token estimates, stated as assumptions (see compactness()).
CHARS_PER_TOKEN = 3.0      # CJK-heavy text ~3 chars/token
TOKENS_PER_FULL_FRAME = 1000.0   # full-res frame in vision context
TOKENS_PER_SMALL_FRAME = 400.0   # 480px distilled keyframe


def fmt_time(seconds):
    s = float(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{int(h)}:{int(m):02d}:{int(s):02d}"
    return f"{int(m):02d}:{int(s):02d}"


def coverage_gaps(duration, segments):
    """Speech-free ranges (>=2s) between/around transcript segments."""
    gaps = []
    cursor = 0.0
    for s in segments:
        if s["start"] - cursor >= 2.0:
            gaps.append((round(cursor, 1), round(s["start"], 1)))
        cursor = max(cursor, s["end"])
    if duration - cursor >= 2.0:
        gaps.append((round(cursor, 1), round(duration, 1)))
    return gaps


def compactness(md_chars, transcript_chars, n_keyframes, duration):
    """Honest size comparison. Naive = full transcript + 1fps full frames;
    distilled = this Markdown + small keyframes. Token figures are
    estimates under the stated assumptions."""
    raw_frames = int(duration)  # 1fps over the whole video
    naive_tokens = transcript_chars / CHARS_PER_TOKEN + raw_frames * TOKENS_PER_FULL_FRAME
    distilled_tokens = md_chars / CHARS_PER_TOKEN + n_keyframes * TOKENS_PER_SMALL_FRAME
    saving = (1 - distilled_tokens / naive_tokens) if naive_tokens else 0.0
    return {
        "md_chars": md_chars,
        "transcript_chars": transcript_chars,
        "keyframes": n_keyframes,
        "raw_frames_at_1fps": raw_frames,
        "est_naive_tokens": round(naive_tokens),
        "est_distilled_tokens": round(distilled_tokens),
        "est_saving_pct": round(saving * 100, 1),
        "assumptions": ("tokens ~= chars/3 for CJK text; "
                        "~1000 tokens per full-res frame, "
                        "~400 per 480px keyframe"),
    }


def render(meta, segments, keyframes, duration, transcript_source,
           out_dir, extra_not_covered=None, ocr_report=None):
    """Write distill.md + index.json into out_dir. Returns stats dict."""
    os.makedirs(out_dir, exist_ok=True)
    gaps = coverage_gaps(duration, segments)
    low_conf = [s for s in segments if s.get("low_confidence")]
    scene_times = [k["time"] for k in keyframes if k["kind"] == "scene"]

    lines = []
    title = meta.get("title") or "(untitled)"
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"- 平台: {meta.get('platform')} | 来源: {meta.get('url')}")
    if meta.get("author"):
        lines.append(f"- 作者: {meta['author']}"
                     + (f" | 发布: {meta['pubdate']}" if meta.get("pubdate") else ""))
    stat = meta.get("stat") if isinstance(meta.get("stat"), dict) else {}
    lines.append(f"- 时长: {fmt_time(duration)} ({duration:.1f}s)"
                 + (f" | 播放 {stat['view']}" if stat.get("view") is not None
                    else ""))
    lines.append(f"- 转写来源: {transcript_source}")
    lines.append(f"- 关键帧: {len(keyframes)} 张"
                 f" (场景切换 {len(scene_times)} 张 + 均匀采样 "
                 f"{len(keyframes) - len(scene_times)} 张)")
    lines.append("")
    lines.append("## 场景变化")
    if scene_times:
        lines.append(" | ".join(f"[{fmt_time(t)}]" for t in scene_times))
    elif meta.get("platform") == "bilibili":
        lines.append("(无场景切换检测: Bilibili 关键帧为均匀采样)")
    else:
        lines.append("(未检测到场景切换)")
    lines.append("")
    lines.append("## 转写 (带时间戳)")
    if segments:
        for s in segments:
            src = s.get("source", "whisper")
            if src == "ocr" and "whisper_text" not in s:
                mark = " [OCR补录]"
            elif src in ("ocr", "whisper+ocr"):
                mark = " [OCR]"
            elif s.get("low_confidence"):
                mark = " [低置信度]"
            else:
                mark = ""
            lines.append(f"[{fmt_time(s['start'])}] {s['text']}{mark}")
    else:
        lines.append("(无转写: 见下方 未覆盖)")
    lines.append("")
    lines.append("## 关键帧")
    for k in keyframes:
        lines.append(f"- [{k['time_str']}] {k['file']} ({k['kind']})")
    lines.append("")
    lines.append("## 未覆盖 (明确缺口, 不是事实)")
    if gaps:
        lines.append("- 无语音段落 (音乐/静音/纯画面): "
                     + ", ".join(f"{fmt_time(a)}–{fmt_time(b)}" for a, b in gaps))
    if low_conf:
        lines.append(f"- 低置信度转写段落 {len(low_conf)} 段 "
                     "(tiny 模型中文同音字错误多, 原文照录, 不可直接引用; "
                     "可疑字: "
                     + "; ".join(f"[{fmt_time(s['start'])}] "
                                  + "、".join(s.get("low_prob_words") or ["?"])
                                  for s in low_conf) + ")")
    if meta.get("platform") == "bilibili":
        lines.append("- OCR 未跑 (Bilibili 未下载原片): 画面内文字未提取")
        lines.append("- 关键帧为均匀采样, 非场景切换检测 (Bilibili 未下载原片)")
    elif ocr_report is not None:
        if ocr_report.get("skipped_no_subtitles"):
            lines.append(f"- OCR 探查 {ocr_report['frames']} 帧未发现烧录字幕, "
                         f"跳过全量 OCR (探查点之间的小段字幕可能漏检)")
        else:
            cov = ocr_report.get("coverage_s")
            cov_txt = (f", 覆盖 {fmt_time(cov[0])}–{fmt_time(cov[1])}"
                       f" (采样步长 {ocr_report.get('step_s')}s)"
                       if cov else "")
            lines.append(f"- OCR 已跑 (RapidOCR PP-OCRv4, {ocr_report['frames']} 帧"
                         f"{cov_txt}, 烧录字幕 {len(ocr_report['lines'])} 行): "
                         f"修正 {len(ocr_report['corrected'])} 段, "
                         f"补录 {len(ocr_report['added'])} 段, "
                         f"双方一致 {ocr_report['confirmed']} 段"
                         + (f", 冲突 {ocr_report['conflicts']} 段 (见下)"
                            if ocr_report["conflicts"] else ""))
        for c in ocr_report["corrected"]:
            lines.append(f"  - [OCR修正 {fmt_time(c['start'])}] "
                         f"{c['whisper']} → {c['ocr']}")
        for a in ocr_report["added"]:
            lines.append(f"  - [OCR补录 {fmt_time(a['start'])}] {a['text']}")
    else:
        lines.append("- OCR 未跑或失败: 画面内文字未提取, "
                     "含视频内烧录字幕")
    lines.append("- 评论/弹幕未包含")
    if extra_not_covered:
        for item in extra_not_covered:
            lines.append(f"- {item}")
    if not gaps and not low_conf and not extra_not_covered:
        lines.append("- (无)")
    lines.append("")
    md = "\n".join(lines)

    transcript_chars = sum(len(s["text"]) for s in segments)
    stats = compactness(len(md), transcript_chars, len(keyframes), duration)
    md += (f"<!-- compactness: md {stats['md_chars']} chars, transcript "
           f"{stats['transcript_chars']} chars, keyframes {stats['keyframes']} "
           f"vs {stats['raw_frames_at_1fps']} raw 1fps frames; est. tokens "
           f"{stats['est_distilled_tokens']} vs naive {stats['est_naive_tokens']} "
           f"({stats['est_saving_pct']}% saving; {stats['assumptions']}) -->\n")

    with open(os.path.join(out_dir, "distill.md"), "w",
              encoding="utf-8") as f:
        f.write(md)
    index = {"meta": meta, "duration": duration,
             "transcript_source": transcript_source,
             "segments": segments, "keyframes": keyframes,
             "coverage_gaps_s": gaps,
             "low_confidence_segments": len(low_conf),
             "ocr": ocr_report,
             "compactness": stats}
    with open(os.path.join(out_dir, "index.json"), "w",
              encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return stats
