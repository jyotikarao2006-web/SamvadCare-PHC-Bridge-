"""Prescription PDF (bilingual: English + patient's language).
Uses WeasyPrint because it shapes Indic scripts correctly (HarfBuzz). Fonts are bundled."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from django.conf import settings
from django.core.files.base import ContentFile
from django.template.loader import render_to_string

from phc_core.phrases import LABELS, how_to_take

FONT_DIR = Path(__file__).resolve().parent / "static" / "fonts"


def context(rx, font_base):
    c = rx.consultation
    p, lang = c.patient, c.patient.language
    items = [{"medicine": i.medicine, "dose": i.dose,
              "en": how_to_take(i.frequency, i.timing, i.duration_value, i.duration_unit, "en"),
              "local": how_to_take(i.frequency, i.timing, i.duration_value, i.duration_unit, lang)}
             for i in rx.items.all()]
    doctor = (c.doctor.get_full_name() or c.doctor.username) if c.doctor else ""
    if doctor.lower().startswith("dr. "):
        doctor = doctor[4:].strip()
    elif doctor.lower().startswith("dr "):
        doctor = doctor[3:].strip()
    prof = getattr(c.doctor, "profile", None) if c.doctor else None
    clinic = (prof.clinic_name if prof and prof.clinic_name else settings.CLINIC_NAME)
    return {"rx": rx, "c": c, "p": p, "items": items, "doctor": doctor, "profile": prof, "lang": lang,
            "L": LABELS[lang], "LE": LABELS["en"], "clinic": clinic, "font_base": font_base}


def render_html(rx, font_base):
    return render_to_string("clinic/prescription_pdf.html", context(rx, font_base))


def find_browser():
    """Edge / Chrome / Chromium used for headless PDF printing (Windows always has Edge)."""
    cands = [os.environ.get("PDF_BROWSER", ""),
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
             shutil.which("msedge") or "", shutil.which("google-chrome") or "",
             shutil.which("chromium") or "", shutil.which("chromium-browser") or ""]
    return next((c for c in cands if c and os.path.exists(c)), None)


def _pdf_via_browser(rx):
    exe = find_browser()
    if not exe:
        raise RuntimeError("No PDF engine: install Microsoft Edge/Chrome or WeasyPrint")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        html, out = Path(d) / "rx.html", Path(d) / "rx.pdf"
        html.write_text(render_html(rx, FONT_DIR.as_uri() + "/"), encoding="utf-8")
        cmd = [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={d}/profile",
               f"--print-to-pdf={out}", html.as_uri()]
        subprocess.run(cmd, timeout=90, capture_output=True)
        if not out.exists() or out.stat().st_size < 500:
            raise RuntimeError("Browser did not produce a PDF")
        return out.read_bytes()


def build_pdf(rx):
    try:
        from weasyprint import HTML
        data = HTML(string=render_html(rx, FONT_DIR.as_uri() + "/"), base_url=str(settings.BASE_DIR)).write_pdf()
    except Exception:  # noqa: BLE001  (WeasyPrint missing, or GTK libraries missing on Windows)
        data = _pdf_via_browser(rx)
    if rx.pdf:
        rx.pdf.delete(save=False)
    rx.pdf.save(f"rx_{rx.pk}.pdf", ContentFile(data), save=True)
