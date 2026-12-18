"""System check: which parts of PHC Bridge work on THIS computer, and how to fix the rest."""
import importlib.util
import os
import shutil
from pathlib import Path

from django.conf import settings


def _has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:  # noqa: BLE001
        return False


def run_checks():
    from . import pdf, services
    out = []

    def add(name, ok, detail, fix="", optional=False):
        out.append({"name": name, "ok": ok, "detail": detail, "fix": "" if ok else fix, "optional": optional})

    # 1. Whisper
    asr = Path(os.environ.get("ASR_MODEL") or Path(settings.MODELS_DIR) / "phc_whisper_ct2")
    has_model = (asr / "model.bin").exists() or (asr / "model.safetensors").exists()
    add("Speech to text - Whisper model", has_model, str(asr) if has_model else f"Not found: {asr}",
        "Copy the 'phc_whisper_ct2' folder into the 'models' folder (it must contain model.bin).")
    add("Speech to text - faster-whisper library", _has("faster_whisper"), "installed" if _has("faster_whisper") else "missing",
        "Run setup.bat again, or: pip install faster-whisper")
    # 2. Gemma
    target = services.llm_target()
    add("Symptom extraction - Gemma", bool(target), target or "not connected (the simple rule-based extractor is used)",
        "Install Ollama, then double-click setup_gemma.bat (it registers your .gguf file as 'phc-gemma').")
    # 3. Translation
    mt_ok = _has("transformers") and _has("torch") and _has("sentencepiece")
    cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--nllb-200-distilled-600M"
    nllb_ready = cache.exists() and (
        any(cache.glob("snapshots/*/pytorch_model.bin"))
        or any(cache.glob("snapshots/*/model.safetensors"))
    )
    add("Translation - libraries", mt_ok, "transformers + torch + sentencepiece installed" if mt_ok else "missing",
        "Run setup.bat again (translation step), or: pip install torch transformers sentencepiece")
    add("Translation - NLLB model downloaded", nllb_ready, "ready" if nllb_ready else "not downloaded yet (about 2.5 GB, needs internet once)",
        "Double-click download_translation_model.bat, or press 'Test translation' below (first run downloads it).")
    # 4. PDF
    wp = False
    try:
        import weasyprint  # noqa: F401
        wp = True
    except Exception:  # noqa: BLE001
        pass
    br = pdf.find_browser()
    add("Prescription PDF", wp or bool(br), "WeasyPrint" if wp else (f"Browser: {br}" if br else "no PDF engine"),
        "Install Microsoft Edge or Google Chrome (the app uses it to make PDFs), or install WeasyPrint's GTK runtime.")
    # 5. Voice, messaging
    add("Voice fallback (gTTS, needs internet)", _has("gtts"), "installed" if _has("gtts") else "missing",
        "pip install gTTS. The browser's own voice is used first anyway.", optional=True)
    has_fast2sms = bool(os.environ.get("FAST2SMS_API_KEY", "").strip())
    auto_sms = bool(
        os.environ.get("TWILIO_SID")
        and os.environ.get("TWILIO_TOKEN")
        and (os.environ.get("TWILIO_FROM") or os.environ.get("TWILIO_MESSAGING_SERVICE_SID"))
    )
    add("SMS sending", True,
        "SMS: automatic (Fast2SMS)" if has_fast2sms else (
            "SMS: automatic (Twilio)" if auto_sms else "SMS: opens the SMS app"
        ),
        optional=True)
    smtp_host = getattr(settings, "EMAIL_HOST", "")
    add("Email sending", True,
        f"SMTP ({smtp_host})" if smtp_host else "Console log mode (set EMAIL_HOST, EMAIL_HOST_USER, EMAIL_HOST_PASSWORD in phc.env for real emails)",
        optional=True)
    return out
