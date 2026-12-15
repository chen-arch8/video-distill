"""Local transcription with faster-whisper tiny.

Audio is extracted with ffmpeg as 16kHz mono float32 PCM and fed to the
model as a numpy array -- the wav-file path is broken in this env, do
not use it. Tiny model has heavy Mandarin homophone errors: the
transcript is kept as-is and low-confidence segments are flagged, never
silently cleaned into false quotes.
"""
import os
import subprocess
import sys

import numpy as np

MODEL_PATH = os.environ.get("VIDEO_DISTILL_WHISPER_MODEL", "tiny")
WHISPER_PY = os.environ.get("VIDEO_DISTILL_WHISPER_PY", sys.executable)

LOW_CONFIDENCE_WORD_PROB = 0.5  # a segment is low-confidence if any
# word's probability is below this. NOTE: faster-whisper 1.2.1 returns
# the SAME avg_logprob / no_speech_prob for every segment (verified
# 2026-12-08), so those fields are useless as confidence signals --
# word-level probabilities (word_timestamps=True) are the real signal.
NO_SPEECH_PROB = 0.9            # no_speech_prob above this -> likely music/silence


def extract_audio_pcm(video_path, sr=16000):
    """ffmpeg -> raw float32 little-endian PCM, mono, 16kHz."""
    cmd = ["ffmpeg", "-v", "error", "-i", video_path,
           "-vn", "-ar", str(sr), "-ac", "1", "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extract failed: {r.stderr.decode()[:300]}")
    return np.frombuffer(r.stdout, dtype=np.float32), sr


def transcribe(video_path, model_path=MODEL_PATH):
    """Return (segments, info). segments: [{start, end, text,
    avg_logprob, no_speech_prob, low_confidence}]."""
    audio, sr = extract_audio_pcm(video_path)
    if len(audio) == 0:
        return [], {"duration": 0.0, "language": None, "no_audio": True}
    script = (
        "import json, sys, numpy as np\n"
        "from faster_whisper import WhisperModel\n"
        "audio = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32)\n"
        f"model = WhisperModel({model_path!r}, device='cpu', compute_type='int8')\n"
        "segments, info = model.transcribe(audio, beam_size=1, language=None,\n"
        "                                  word_timestamps=True)\n"
        "out = {'language': info.language, 'language_probability': info.language_probability,\n"
        "       'duration': info.duration, 'segments': []}\n"
        "for s in segments:\n"
        "    probs = [w.probability for w in (s.words or [])]\n"
        "    low_words = [w.word for w in (s.words or [])\n"
        "                 if w.probability < 0.5]\n"
        "    words = [{'word': w.word, 'start': round(w.start, 2),\n"
        "             'end': round(w.end, 2),\n"
        "             'probability': round(w.probability, 3)}\n"
        "            for w in (s.words or [])]\n"
        "    out['segments'].append({'start': round(s.start, 2), 'end': round(s.end, 2),\n"
        "        'text': s.text.strip(), 'avg_logprob': round(s.avg_logprob, 3),\n"
        "        'no_speech_prob': round(s.no_speech_prob, 3),\n"
        "        'min_word_prob': round(min(probs), 3) if probs else None,\n"
        "        'mean_word_prob': round(sum(probs) / len(probs), 3) if probs else None,\n"
        "        'low_prob_words': low_words, 'words': words})\n"
        "print(json.dumps(out, ensure_ascii=False))\n"
    )
    r = subprocess.run([WHISPER_PY, "-c", script],
                       input=audio.tobytes(), capture_output=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"faster-whisper failed: {r.stderr.decode()[:500]}")
    out = __import__("json").loads(r.stdout.decode())
    segs = out["segments"]
    for s in segs:
        s["low_confidence"] = (s["min_word_prob"] is not None
                               and s["min_word_prob"] < LOW_CONFIDENCE_WORD_PROB)
        s["likely_no_speech"] = s["no_speech_prob"] > NO_SPEECH_PROB
    info = {"duration": out["duration"], "language": out["language"],
            "language_probability": round(out["language_probability"], 3),
            "no_audio": False}
    return segs, info
