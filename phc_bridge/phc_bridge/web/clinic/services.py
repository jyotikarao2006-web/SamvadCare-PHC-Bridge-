"""Pluggable ML services. Each degrades gracefully if its model isn't installed,
so the UI always works (typed text + rule baseline) while you train real models.

ENV:  ASR_MODEL=path-or-name (faster-whisper/CT2 dir, default 'small')
      LLM_MODEL=path to merged Unsloth model  (else rule baseline is used)
      MT_MODEL_INDIC_EN / MT_MODEL_EN_INDIC  (IndicTrans2 ids, sensible defaults)
"""
import importlib.util
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from phc_core.lexicon import IT2_CODE, clean_asr_text, make_note, rule_predict, triage

MT_UNAVAILABLE = "[Translation not available yet - open the System check page]"
_ASR_LOCK = threading.Lock()
_MT_LOCK = threading.Lock()
_LLM_LOCK = threading.Lock()
_WARMED = False


def _asr():
    """ASR_MODEL (env / phc.env) or models/phc_whisper_ct2. CTranslate2 folder (fast) or Hugging Face folder."""
    with _ASR_LOCK:
        return _asr_cached()


@lru_cache(maxsize=1)
def _asr_cached():
    from pathlib import Path
    from django.conf import settings
    path = os.environ.get("ASR_MODEL") or str(Path(settings.MODELS_DIR) / "phc_whisper_ct2")
    p = Path(path)
    if path != "small" and not p.is_dir():
        raise FileNotFoundError(f"Whisper model folder not found: {path}. Put 'phc_whisper_ct2' in the models folder.")
    if p.is_dir() and (p / "config.json").exists() and not (p / "model.bin").exists():
        from transformers import pipeline
        return "hf", pipeline("automatic-speech-recognition", model=path, device_map="auto")
    from faster_whisper import WhisperModel
    device = os.environ.get("ASR_DEVICE", "auto")
    threads = os.cpu_count() or 4
    if device == "auto":
        try:
            return "fw", WhisperModel(path, device="auto", compute_type="int8", cpu_threads=threads)
        except Exception:  # noqa: BLE001 - fall back cleanly to CPU if CUDA DLLs are incomplete
            pass
    return "fw", WhisperModel(path, device="cpu" if device == "auto" else device, compute_type="int8", cpu_threads=threads)


def _as_list(x):
    return [] if x is None else (x if isinstance(x, (list, tuple)) else [x])


def _decode_av(path: str):
    """Decode ANY audio file (webm/opus, mp3, ...) to 16 kHz mono float32 using PyAV directly.
    Written without the 'metadata_errors' option that breaks faster-whisper with new PyAV versions."""
    import av
    import numpy as np
    chunks = []
    with av.open(path) as c:
        stream = next(s for s in c.streams if s.type == "audio")
        rs = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in c.decode(stream):
            for f in _as_list(rs.resample(frame)):
                chunks.append(f.to_ndarray().reshape(-1))
        try:
            for f in _as_list(rs.resample(None)):
                chunks.append(f.to_ndarray().reshape(-1))
        except Exception:  # noqa: BLE001
            pass
    if not chunks:
        return None
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _load_wav(path: str):
    """Fast-path WAV loader (16 kHz mono float32) using stdlib wave + numpy.
    Returns None for non-WAV files (e.g. webm/opus) so _decode_av handles them."""
    import wave
    import numpy as np

    try:
        with wave.open(path, "rb") as w:
            if w.getcomptype() != "NONE":
                return None
            nchannels = w.getnchannels()
            sampwidth = w.getsampwidth()
            framerate = w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError):
        return None

    if not raw or nchannels < 1:
        return None
    if sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    if nchannels > 1:
        audio = audio.reshape(-1, nchannels).mean(axis=1)
    if framerate != 16000 and len(audio) > 0:
        target_len = max(1, int(round(len(audio) * 16000 / framerate)))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_len, dtype=np.float32),
            np.arange(len(audio), dtype=np.float32),
            audio,
        ).astype(np.float32)
    return audio


@lru_cache(maxsize=4)
def _hp_sos(cutoff_hz: float, rate: int):
    from scipy.signal import butter
    return butter(4, cutoff_hz, btype="highpass", fs=rate, output="sos")


def _clean_audio(audio, rate: int = 16000):
    """Remove DC/low-frequency room hum (<85 Hz) and normalize quiet speech safely."""
    import numpy as np

    if audio is None or len(audio) == 0:
        return audio
    x = audio.astype(np.float32, copy=False) - float(np.mean(audio))
    if len(x) >= 32:
        try:
            from scipy.signal import sosfilt
            x = sosfilt(_hp_sos(85.0, rate), x).astype(np.float32, copy=False)
        except Exception:  # noqa: BLE001 - pure-numpy 1st-order high-pass fallback
            alpha = 1.0 / (1.0 + (2.0 * 3.14159265 * 85.0 / rate))
            y = np.empty_like(x)
            y[0] = x[0]
            for i in range(1, len(x)):
                y[i] = alpha * (y[i - 1] + x[i] - x[i - 1])
            x = y
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    if rms > 0.012 and peak > 1e-4:
        gain = min(6.0, 0.7 / peak) if peak < 0.7 else (0.95 / peak if peak > 0.95 else 1.0)
        if gain != 1.0:
            x = np.clip(x * gain, -1.0, 1.0).astype(np.float32, copy=False)
    return x


def _load_audio(path: str):
    audio = _load_wav(path)
    if audio is None:
        try:
            audio = _decode_av(path)
        except Exception:  # noqa: BLE001
            import logging
            logging.getLogger("clinic.asr").exception("Could not decode the recording")
    return _clean_audio(audio) if audio is not None else None


def _repair_asr_llm(text: str, lang: str) -> str:
    """Optional phc-gemma phonetic repair for noisy ASR text when no lexicon symptom matched."""
    mode = os.environ.get("ASR_LLM_CLEANUP", "auto").strip().lower()
    if mode in ("0", "false", "off", "no") or not text or lang not in _SCRIPT_RANGE:
        return text
    if mode == "auto" and rule_predict(text, lang).get("complaints"):
        return text
    target = llm_target()
    if not target or not target.startswith("ollama:"):
        return text
    try:
        import requests
        from phc_core.lexicon import LANGS
        model = target.split(":", 1)[1]
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
        prompt = (
            f"Fix only obvious speech-recognition spelling typos in this {LANGS[lang]} patient statement "
            "without adding new symptoms or changing its meaning. Reply ONLY with the corrected sentence.\n\n"
            f"Text: {text}"
        )
        r = requests.post(
            f"{url}/api/chat",
            timeout=int(os.environ.get("ASR_CLEANUP_TIMEOUT", "12")),
            json={
                "model": model,
                "stream": False,
                "keep_alive": "30m",
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_predict": 120},
            },
        )
        r.raise_for_status()
        cand = (r.json()["message"]["content"] or "").strip()
        lo, hi = _SCRIPT_RANGE[lang]
        has_script = any(lo <= ord(c) <= hi for c in cand)
        has_foreign = any(c.isalpha() and ord(c) > 127 and not (lo <= ord(c) <= hi) for c in cand)
        if cand and has_script and not has_foreign and len(cand) <= max(60, len(text) * 2):
            return clean_asr_text(cand, lang)
    except Exception:  # noqa: BLE001 - never fail transcription on optional cleanup
        pass
    return text


@lru_cache(maxsize=8)
def _asr_prompt(lang: str) -> str:
    """Clinical prompt in the patient's language priming Whisper for all 16 symptoms & age."""
    from phc_core.lexicon import AGE, DUR, STOP, SUBJ, SYMPTOMS

    syms = SYMPTOMS.get(lang)
    if not syms:
        return ""
    phrases = [syms[k] for k in sorted(syms)]
    subj = SUBJ.get(lang, "")
    age_ex = AGE[lang].format(n=35) if lang in AGE else ""
    dur = DUR[lang][1].format(n=2) if lang in DUR else ""
    stop = STOP.get(lang, ".")
    return f"{age_ex}{stop} {subj} {dur} {', '.join(phrases)}{stop}".strip()


def transcribe(path: str, lang: str) -> str:
    import logging
    log = logging.getLogger("clinic.asr")
    try:
        kind, m = _asr()
        audio = _load_audio(path)
        prompt = os.environ.get("ASR_PROMPT", "") or _asr_prompt(lang)
        if kind == "hf":
            from phc_core.lexicon import WHISPER_NAME
            inp = {"raw": audio, "sampling_rate": 16000} if audio is not None else path
            out = m(inp, chunk_length_s=30,
                    generate_kwargs={"language": WHISPER_NAME[lang], "task": "transcribe"})
            return _repair_asr_llm(clean_asr_text(out["text"].strip(), lang), lang)
        if audio is None:
            return ""
        src = audio
        beam = int(os.environ.get("ASR_BEAM_SIZE", "5"))
        max_tok = int(os.environ.get("ASR_MAX_TOKENS", "128"))
        use_vad = os.environ.get("ASR_VAD", "1") == "1"
        no_speech = float(os.environ.get("ASR_NO_SPEECH_THRESHOLD", "0.6"))
        log_prob = float(os.environ.get("ASR_LOG_PROB_THRESHOLD", "-1.0"))
        comp_ratio = float(os.environ.get("ASR_COMPRESSION_RATIO", "2.2"))

        def _run(vad: bool) -> str:
            kw = (
                {"vad_parameters": {"threshold": 0.45, "min_speech_duration_ms": 200,
                                    "min_silence_duration_ms": 500, "speech_pad_ms": 300}}
                if vad else {}
            )
            segs, _ = m.transcribe(
                src,
                language=lang,
                beam_size=beam,
                vad_filter=vad,
                condition_on_previous_text=False,
                initial_prompt=prompt or None,
                max_new_tokens=max_tok,
                no_speech_threshold=no_speech,
                log_prob_threshold=log_prob,
                compression_ratio_threshold=comp_ratio,
                hallucination_silence_threshold=1.0,
                **kw,
            )
            kept = [
                s.text.strip() for s in segs
                if s.text.strip() and getattr(s, "no_speech_prob", 0.0) <= 0.75
            ]
            cleaned = clean_asr_text(" ".join(kept).strip(), lang)
            return _repair_asr_llm(cleaned, lang) if cleaned else ""

        try:
            text = _run(use_vad)
            if text:
                return text
        except Exception:  # noqa: BLE001 - if Silero VAD (e.g. onnxruntime) fails, retry without VAD
            if not use_vad:
                raise
            log.warning("VAD pass failed, retrying without VAD", exc_info=True)
            text = _run(False)
            if text:
                return text
        log.warning("Speech model returned no text (audio %s, %s samples)", path, len(audio))
        return ""
    except Exception:  # noqa: BLE001
        log.exception("Speech recognition failed - check ASR_MODEL and that faster-whisper is installed")
        return ""


_LLM = {"t": 0.0, "target": None, "fn": None}


def llm_target():
    """Which symptom-extraction model to use: LLM_MODEL, else Ollama 'phc-gemma', else a .gguf in models/."""
    import time
    if os.environ.get("LLM_MODEL"):
        return os.environ["LLM_MODEL"]
    if time.time() - _LLM["t"] < 30 and "auto" in _LLM:
        return _LLM["auto"]
    found = None
    try:
        import requests
        r = requests.get(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/tags", timeout=1.5)
        if any(m.get("name", "").startswith("phc-gemma") for m in r.json().get("models", [])):
            found = "ollama:phc-gemma"
    except Exception:  # noqa: BLE001
        pass
    if not found:
        import importlib.util
        from django.conf import settings
        g = next(
            (p for p in sorted(Path(settings.MODELS_DIR).glob("*.gguf")) if "mmproj" not in p.name),
            None,
        ) if Path(settings.MODELS_DIR).is_dir() else None
        if g and importlib.util.find_spec("llama_cpp"):
            found = str(g)
    _LLM.update(t=time.time(), auto=found)
    return found


def _extractor():
    import logging
    with _LLM_LOCK:
        target = llm_target()
        if not target:
            return rule_predict
        if _LLM["target"] != target:
            try:
                from phc_core.predict import load_llm
                _LLM.update(target=target, fn=load_llm(target))
            except Exception:  # noqa: BLE001
                logging.getLogger("clinic.llm").exception("Could not load the extraction model: %s", target)
                return rule_predict
        return _LLM["fn"]


def extract(text: str, lang: str) -> dict:
    return _extractor()(text, lang)


@lru_cache(maxsize=2)
def _mt(direction: str):
    from IndicTransToolkit.processor import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name = os.environ.get(
        "MT_MODEL_INDIC_EN" if direction == "indic-en" else "MT_MODEL_EN_INDIC",
        f"ai4bharat/indictrans2-{direction}-dist-200M")
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True)
    return tok, model, IndicProcessor(inference=True)


def _tr_indictrans2(text, src, tgt):
    import torch
    direction = "indic-en" if tgt == "en" else "en-indic"
    with _MT_LOCK:
        tok, model, ip = _mt(direction)
        batch = ip.preprocess_batch([text], src_lang=IT2_CODE[src], tgt_lang=IT2_CODE[tgt])
        inp = tok(batch, truncation=True, padding="longest", return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(**inp, num_beams=5, max_length=256)
        return ip.postprocess_batch(tok.batch_decode(out, skip_special_tokens=True), lang=IT2_CODE[tgt])[0]


def _nllb():
    with _MT_LOCK:
        return _nllb_cached()


@lru_cache(maxsize=1)
def _nllb_cached():
    if importlib.util.find_spec("sentencepiece") is None:
        raise ImportError("sentencepiece is not installed")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name = os.environ.get("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
    local_only = os.environ.get("MT_ALLOW_DOWNLOAD", "0") != "1"
    return (
        AutoTokenizer.from_pretrained(name, local_files_only=local_only),
        AutoModelForSeq2SeqLM.from_pretrained(name, local_files_only=local_only),
    )


def _tr_nllb(text, src, tgt):
    import re
    import torch
    tok, model = _nllb()           # same language codes as IndicTrans2 (hin_Deva, mar_Deva, ...)
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+|\n+", text.strip()) if p.strip()]
    if not parts:
        return ""
    tok.src_lang = IT2_CODE[src]
    inp = tok(parts, return_tensors="pt", padding=True, truncation=True, max_length=256)
    beams = int(os.environ.get("MT_BEAMS", "2"))
    with torch.inference_mode():
        out = model.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids(IT2_CODE[tgt]),
                             num_beams=beams, no_repeat_ngram_size=3, repetition_penalty=1.25,
                             max_new_tokens=160)
    return " ".join(s.strip() for s in tok.batch_decode(out, skip_special_tokens=True) if s.strip())


@lru_cache(maxsize=1)
def _ollama_mt_model():
    if os.environ.get("MT_OLLAMA_MODEL"):
        return os.environ["MT_OLLAMA_MODEL"]
    import requests
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    try:
        names = [m.get("name", "") for m in requests.get(f"{url}/api/tags", timeout=1.5).json().get("models", [])]
        for pref in ("phc-gemma", "gemma3:4b", "gemma3:latest", "gemma3"):
            match = next((n for n in names if n.startswith(pref)), None)
            if match:
                return match
    except Exception:  # noqa: BLE001
        pass
    return "gemma3:4b"


def _tr_ollama(text, src, tgt):
    """Fallback translation using a local Ollama Gemma model."""
    import requests
    from phc_core.lexicon import LANGS
    names = dict(LANGS, en="English")
    extra = (
        " Translate literally clause-by-clause; never invent causes, emotions, family events, or extra facts."
        if tgt == "en"
        else " Do not invent extra words or change numbers, frequencies, or dosages."
    )
    prompt = (
        f"You are a careful medical translator. Translate this {names[src]} text accurately "
        f"into clear, natural {names[tgt]}.{extra} Reply ONLY with the {names[tgt]} translation.\n\nText: {text}"
    )
    timeout = int(os.environ.get("MT_TIMEOUT", "90"))
    r = requests.post(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat", timeout=timeout, json={
        "model": _ollama_mt_model(), "stream": False, "keep_alive": "30m",
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0, "num_predict": 160}})
    r.raise_for_status()
    return r.json()["message"]["content"]


MT_ENGINES = {"indictrans2": _tr_indictrans2, "nllb": _tr_nllb, "ollama": _tr_ollama}
_MT_BAD = set()   # local engines that failed to load: skip them instead of retrying on every message
_SCRIPT_RANGE = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "mr": (0x0900, 0x097F),  # Devanagari
    "bn": (0x0980, 0x09FF),  # Bengali
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "kn": (0x0C80, 0x0CFF),  # Kannada
}


def _is_valid_translation(out: str, src: str, tgt: str) -> bool:
    """Reject untranslated echoes or foreign-script hallucinations (so fallback can run)."""
    out = (out or "").strip()
    if not out:
        return False
    if tgt == "en":
        has_latin = any("a" <= c.lower() <= "z" for c in out)
        has_indic = any(lo <= ord(c) <= hi for c in out for lo, hi in _SCRIPT_RANGE.values())
        return has_latin and not has_indic
    bounds = _SCRIPT_RANGE.get(tgt)
    if not bounds:
        return True
    lo, hi = bounds
    has_target = any(lo <= ord(c) <= hi for c in out)
    has_foreign = any(c.isalpha() and ord(c) > 127 and not (lo <= ord(c) <= hi) for c in out)
    return has_target and not has_foreign


def _engine_order(src: str, tgt: str) -> list[str]:
    """Use NLLB before Ollama for noisy indic->en patient ASR to prevent LLM hallucinations;
    keep Ollama before NLLB for en->indic doctor instructions."""
    if tgt == "en":
        raw = os.environ.get("MT_ENGINE_INDIC_EN") or "indictrans2,nllb,ollama"
    else:
        raw = os.environ.get("MT_ENGINE_EN_INDIC") or os.environ.get("MT_ENGINE", "indictrans2,ollama,nllb")
    return [e.strip() for e in raw.split(",") if e.strip()]


def translate(text: str, src: str, tgt: str) -> str:
    """Tries engines in direction-aware order (indic->en: indictrans2,nllb,ollama; en->indic: indictrans2,ollama,nllb)."""
    import logging
    log = logging.getLogger("clinic.mt")
    if not text or src == tgt:
        return text
    for name in _engine_order(src, tgt):
        if name not in MT_ENGINES or name in _MT_BAD:
            continue
        if name == "indictrans2" and importlib.util.find_spec("IndicTransToolkit") is None:
            log.debug("Translation engine 'indictrans2' skipped (IndicTransToolkit not installed)")
            _MT_BAD.add(name)
            continue
        try:
            out = MT_ENGINES[name](text, src, tgt)
            if out and out.strip():
                cleaned = out.strip()
                if not _is_valid_translation(cleaned, src, tgt):
                    log.warning("Translation engine '%s' failed script/sanity check for %s->%s; trying next", name, src, tgt)
                    continue
                return cleaned
        except Exception as e:  # noqa: BLE001
            log.warning("Translation engine '%s' unavailable: %s", name, str(e)[:200])
            if name != "ollama":
                _MT_BAD.add(name)
    return MT_UNAVAILABLE


def refresh_consultation(c):
    """Merge all patient messages -> structured note + triage on the consultation."""
    merged = {}
    for m in c.messages.filter(sender="patient"):
        for comp in (m.structured or {}).get("complaints", []):
            old = merged.get(comp["symptom"])
            if old is None or (comp.get("duration_days") or 0) > (old or 0):
                merged[comp["symptom"]] = comp.get("duration_days")
    struct = {"age_years": c.patient.age,
              "complaints": [{"symptom": s, "duration_days": d} for s, d in sorted(merged.items())]}
    level, reasons, action = triage(struct)
    c.structured = struct
    c.triage_level = level if merged else ""
    c.triage_reasons = reasons + [action] if merged else []
    c.summary_en = make_note(struct, c.patient.sex) if merged else ""
    c.save()


# ------------------------------------------------------------------ voice (TTS)
TTS_LANG = {"hi": "hi", "bn": "bn", "mr": "mr", "ta": "ta", "te": "te", "kn": "kn", "en": "en"}


def synthesize(text: str, lang: str) -> bytes:
    """Server-side voice (MP3) via gTTS (needs internet). The browser's built-in voice
    is tried first on the patient screen; this is the fallback. Offline alternative:
    Meta MMS-TTS (facebook/mms-tts-*) - swap this function."""
    import io
    from gtts import gTTS
    buf = io.BytesIO()
    gTTS(text=text, lang=TTS_LANG[lang]).write_to_fp(buf)
    return buf.getvalue()


def warmup_async():
    """Preload Whisper, cached NLLB, and Ollama Gemma in parallel once in the background."""
    global _WARMED
    if _WARMED or "test" in sys.argv:
        return
    _WARMED = True

    def _warm_asr():
        try:
            _asr()
        except Exception:  # noqa: BLE001
            pass

    def _warm_nllb():
        try:
            if importlib.util.find_spec("sentencepiece"):
                cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--nllb-200-distilled-600M"
                if any(cache.glob("snapshots/*/pytorch_model.bin")) or any(cache.glob("snapshots/*/model.safetensors")):
                    _nllb()
        except Exception:  # noqa: BLE001
            pass

    def _warm_ollama():
        try:
            import requests
            url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
            warmed = set()
            t = llm_target()
            if t and t.startswith("ollama:"):
                m = t.split(":", 1)[1]
                requests.post(f"{url}/api/generate", timeout=60,
                              json={"model": m, "prompt": "", "keep_alive": "30m"})
                warmed.add(m)
            if "ollama" in os.environ.get("MT_ENGINE", "indictrans2,ollama,nllb"):
                mt_m = _ollama_mt_model()
                if mt_m and mt_m not in warmed:
                    requests.post(f"{url}/api/generate", timeout=60,
                                  json={"model": mt_m, "prompt": "", "keep_alive": "30m"})
        except Exception:  # noqa: BLE001
            pass

    for fn, name in ((_warm_asr, "phc-warm-asr"), (_warm_nllb, "phc-warm-nllb"), (_warm_ollama, "phc-warm-llm")):
        threading.Thread(target=fn, daemon=True, name=name).start()
