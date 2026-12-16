"""audio -> timed phoneme stream via int8 ONNX wav2vec2 phoneme CTC.

model: facebook/wav2vec2-xlsr-53-espeak-cv-ft (Apache-2.0), int8 ONNX
export pinned by sha256. no language model anywhere in this path.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

from .phonemes import canonical, invented_spelling, is_vowel

MODEL_URL = ("https://huggingface.co/phoenixvan/"
             "wav2vec2-xlsr-53-espeak-cv-ft-onnx/resolve/main/model.int8.onnx")
VOCAB_URL = ("https://huggingface.co/phoenixvan/"
             "wav2vec2-xlsr-53-espeak-cv-ft-onnx/resolve/main/vocab.json")
MODEL_SHA256 = "1e772c31e0c62e74a8b9e6feeb7a2d35a27464d6f210512b7e53a3b63707fa0b"
VOCAB_SHA256 = "d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0"
FRAME_MS = 20
SAMPLE_RATE = 16000


def default_model_dir() -> Path:
    local = Path(__file__).resolve().parent.parent / "models"
    if (local / "model.int8.onnx").exists():
        return local
    return Path.home() / ".cache" / "bacalima" / "models"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_model(model_dir=None) -> Path:
    model_dir = Path(model_dir) if model_dir else (
        Path.home() / ".cache" / "bacalima" / "models")
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, url, sha in (("model.int8.onnx", MODEL_URL, MODEL_SHA256),
                           ("vocab.json", VOCAB_URL, VOCAB_SHA256)):
        dest = model_dir / name
        if dest.exists() and _sha256(dest) == sha:
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if _sha256(tmp) != sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"sha256 mismatch downloading {name}")
        tmp.rename(dest)
    return model_dir


def decode_audio(path) -> np.ndarray:
    """any ffmpeg-readable file -> 16kHz mono float32 in [-1, 1]."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode()[:400]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _median_f0(samples: np.ndarray) -> float | None:
    if len(samples) < SAMPLE_RATE // 10:
        return None
    x = samples - samples.mean()
    if np.sqrt(np.mean(x ** 2)) < 0.01:
        return None
    corr = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo, hi = SAMPLE_RATE // 400, SAMPLE_RATE // 60
    if hi >= len(corr):
        return None
    lag = lo + int(np.argmax(corr[lo:hi]))
    return round(SAMPLE_RATE / lag, 1) if lag else None


def transcribe(path, model_dir=None, pause_ms=240) -> dict:
    """audio file -> {phonemes, pauses, segments, spelling, ipa}.

    phonemes carry start/end ms and mean frame confidence; pauses are
    CTC-blank runs at least pause_ms long; segments split on pauses and
    carry rms + median f0. durations are preserved for lengthened
    rendering downstream.
    """
    import onnxruntime as ort

    model_dir = Path(model_dir) if model_dir else default_model_dir()
    if not (model_dir / "model.int8.onnx").exists():
        model_dir = fetch_model(model_dir)
    vocab = json.loads((model_dir / "vocab.json").read_text())
    inv_vocab = {i: t for t, i in vocab.items()}
    samples = decode_audio(path)
    if len(samples) == 0:
        raise RuntimeError("no audio decoded")
    norm = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    session = ort.InferenceSession(
        str(model_dir / "model.int8.onnx"),
        providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # chunk long audio; boundaries can split a phoneme (known slice limit)
    chunk = SAMPLE_RATE * 30
    frame_ids, frame_conf = [], []
    for start in range(0, len(norm), chunk):
        piece = norm[start:start + chunk][None, :].astype(np.float32)
        logits = session.run(None, {input_name: piece})[0][0]
        ids = logits.argmax(axis=-1)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=-1, keepdims=True)
        frame_ids.extend(ids.tolist())
        frame_conf.extend(probs.max(axis=-1).tolist())

    phonemes, pauses = [], []
    i = 0
    while i < len(frame_ids):
        j = i
        while j < len(frame_ids) and frame_ids[j] == frame_ids[i]:
            j += 1
        token = inv_vocab.get(frame_ids[i], "<unk>")
        start_ms, end_ms = i * FRAME_MS, j * FRAME_MS
        if token in ("<pad>", "<s>", "</s>"):
            if end_ms - start_ms >= pause_ms and phonemes:
                # a held sound is also CTC-blank; a pause must be quiet
                piece = samples[start_ms * SAMPLE_RATE // 1000:
                                end_ms * SAMPLE_RATE // 1000]
                win = SAMPLE_RATE * FRAME_MS // 1000
                windows = [float(np.sqrt(np.mean(piece[i:i + win] ** 2)))
                           for i in range(0, max(1, len(piece) - win + 1), win)]
                if windows and float(np.median(windows)) < 0.02:
                    pauses.append({"start_ms": start_ms, "end_ms": end_ms})
        elif token != "<unk>":
            canon = canonical(token)
            if canon:
                phonemes.append({
                    "ipa": canon, "raw": token,
                    "start_ms": start_ms, "end_ms": end_ms,
                    "duration_ms": end_ms - start_ms,
                    "conf": round(float(np.mean(frame_conf[i:j])), 3)})
        i = j
    # merge adjacent duplicates split only by a sub-pause blank
    merged = []
    for p in phonemes:
        if (merged and merged[-1]["ipa"] == p["ipa"]
                and p["start_ms"] - merged[-1]["end_ms"] < pause_ms
                and not is_vowel(p["ipa"])):
            merged[-1]["end_ms"] = p["end_ms"]
            merged[-1]["duration_ms"] = p["end_ms"] - merged[-1]["start_ms"]
        else:
            merged.append(dict(p))
    phonemes = merged

    # CTC argmax runs are spiky: a held vowel is mostly blank frames.
    # effective duration extends over trailing energy up to the next
    # phoneme onset, which is what makes lengthened vowels measurable.
    frame = SAMPLE_RATE * FRAME_MS // 1000
    for idx, p in enumerate(phonemes):
        limit_ms = (phonemes[idx + 1]["start_ms"] if idx + 1 < len(phonemes)
                    else p["end_ms"] + 1500)
        end_ms = p["end_ms"]
        while end_ms + FRAME_MS <= limit_ms:
            piece = samples[end_ms * SAMPLE_RATE // 1000:
                            (end_ms + FRAME_MS) * SAMPLE_RATE // 1000]
            if len(piece) < frame // 2:
                break
            if float(np.sqrt(np.mean(piece ** 2))) < 0.02:
                break
            end_ms += FRAME_MS
        p["argmax_duration_ms"] = p["duration_ms"]
        p["argmax_end_ms"] = p["end_ms"]
        p["end_ms"] = end_ms
        p["duration_ms"] = end_ms - p["start_ms"]

    segments, current = [], []
    pause_starts = {p["start_ms"] for p in pauses}
    for p in phonemes:
        if current and any(current[-1].get("argmax_end_ms", current[-1]["end_ms"])
                           <= s <= p["start_ms"] for s in pause_starts):
            segments.append(current)
            current = []
        current.append(p)
    if current:
        segments.append(current)
    seg_out = []
    for seg in segments:
        s0, s1 = seg[0]["start_ms"], seg[-1]["end_ms"]
        piece = samples[s0 * SAMPLE_RATE // 1000:s1 * SAMPLE_RATE // 1000]
        rms = float(np.sqrt(np.mean(piece ** 2))) if len(piece) else 0.0
        seg_out.append({
            "start_ms": s0, "end_ms": s1,
            "phonemes": [p["ipa"] for p in seg],
            "ipa": " ".join(p["ipa"] for p in seg),
            "spelling": invented_spelling(
                [p["ipa"] for p in seg], [p["duration_ms"] for p in seg]),
            "rms_db": round(20 * np.log10(rms + 1e-9), 1),
            "median_f0_hz": _median_f0(piece)})
    return {"phonemes": phonemes, "pauses": pauses, "segments": seg_out,
            "ipa": " ".join(p["ipa"] for p in phonemes),
            "spelling": " ".join(s["spelling"] for s in seg_out),
            "duration_ms": int(len(samples) * 1000 / SAMPLE_RATE)}
