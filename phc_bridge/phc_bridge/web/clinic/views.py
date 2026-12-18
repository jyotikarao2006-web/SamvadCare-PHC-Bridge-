import datetime
import hashlib
import hmac
import secrets
import tempfile
import time

from django.conf import settings
from django.contrib import messages as flash
from django.contrib.auth import authenticate, get_user_model, login, logout, update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.password_validation import validate_password
from django.core.cache import cache
from django.core.exceptions import ValidationError
from django.db import close_old_connections
from django.db.models import Count, Max, Q
from django.http import FileResponse, Http404, HttpResponseRedirect, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.template.loader import render_to_string
from django.templatetags.static import static
from django.urls import reverse
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_POST

from phc_core.lexicon import LANGS, SUBJ, SYMPTOMS
from phc_core.phrases import FREQ_CHOICES, SEND_LABEL, TIMING_CHOICES, UNIT_CHOICES, how_to_take
from pathlib import Path

from . import notify, pdf, services
from .models import (Consultation, Delivery, DoctorProfile, LANG_CHOICES, Message, Patient,
                     Prescription, PrescriptionItem)


class ExternalRedirect(HttpResponseRedirect):  # lets us open sms: links
    allowed_schemes = ["http", "https", "sms"]


# ---- ownership helpers: a doctor can only ever touch their own records
def mine_c(request, pk):
    return get_object_or_404(Consultation.objects.select_related("patient", "doctor"), pk=pk, doctor=request.user)


def mine_p(request, pk):
    return get_object_or_404(Patient, pk=pk, created_by=request.user)


def mine_rx(request, pk):
    return get_object_or_404(Prescription.objects.select_related("consultation__patient", "consultation__doctor"),
                             pk=pk, consultation__doctor=request.user)


# ------------------------------------------------------------------ auth
def login_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    error = ""
    if request.method == "POST":
        email = request.POST.get("email", "").strip().lower()
        key = f"login:{email}:{request.META.get('REMOTE_ADDR', '')}"
        fails = cache.get(key, 0)
        if fails >= 5:
            error = "Too many attempts. Please wait 10 minutes and try again."
        else:
            user = authenticate(request, username=email, password=request.POST.get("password", ""))
            if user is not None and user.is_active:
                cache.delete(key)
                login(request, user)
                prof, _ = DoctorProfile.objects.get_or_create(user=user)
                if prof.must_change_password:
                    flash.warning(
                        request,
                        "Please fill in your profile details below, then change your default password.",
                    )
                    return redirect("profile")
                nxt = request.POST.get("next", "")
                if nxt and url_has_allowed_host_and_scheme(nxt, allowed_hosts={request.get_host()}):
                    return redirect(nxt)
                return redirect("dashboard")
            cache.set(key, fails + 1, 600)
            error = "Incorrect email or password."
    return render(request, "clinic/login.html", {"error": error, "next": request.GET.get("next", "")})


def _set_validated_password(user, new_pw: str, confirm_pw: str):
    """Validate new password, save it, and clear any mandatory-change flag."""
    if new_pw != confirm_pw:
        return "New passwords do not match.", False
    try:
        validate_password(new_pw, user=user)
    except ValidationError as e:
        return " ".join(e.messages), False
    user.set_password(new_pw)
    user.save(update_fields=["password"])
    prof, _ = DoctorProfile.objects.get_or_create(user=user)
    was_forced = bool(prof.must_change_password)
    if prof.must_change_password:
        prof.must_change_password = False
        prof.save(update_fields=["must_change_password"])
    return "", was_forced


def _apply_new_password(user, current_pw: str, new_pw: str, confirm_pw: str):
    """Validate and apply a doctor's new password; returns (error_message, was_forced)."""
    if not user.check_password(current_pw):
        return "Current (or default) password is incorrect.", False
    if new_pw == current_pw:
        return "Please choose a new password different from the current password.", False
    return _set_validated_password(user, new_pw, confirm_pw)


def _hash_reset_code(email: str, code: str) -> str:
    return hashlib.sha256(f"{settings.SECRET_KEY}:{email}:{code}".encode("utf-8")).hexdigest()


def forgot_password_view(request):
    """Two-step doctor self-service password reset: email 6-digit code -> verify -> set new password."""
    if request.user.is_authenticated:
        return redirect("profile")
    step = "send"
    error, info, done, email = "", "", False, ""
    if request.method == "POST":
        email = request.POST.get("email", "").strip().lower()
        action = request.POST.get("step", "send")
        ip = request.META.get("REMOTE_ADDR", "")
        User = get_user_model()
        user = User.objects.filter(Q(username__iexact=email) | Q(email__iexact=email), is_active=True).first() if email else None

        if action == "verify":
            step = "verify"
            code = request.POST.get("code", "").strip()
            new_pw = request.POST.get("new_password", "")
            confirm_pw = request.POST.get("confirm_password", "")
            rec = cache.get(f"reset_code:{email}") if email else None
            now = time.time()
            if not rec or rec.get("tries", 0) >= 5 or now > rec.get("exp", 0):
                error = "Verification code expired or too many wrong attempts. Please request a new code."
            elif not user or not hmac.compare_digest(_hash_reset_code(email, code), rec["hash"]):
                rec["tries"] = rec.get("tries", 0) + 1
                ttl = max(1, int(rec["exp"] - now))
                cache.set(f"reset_code:{email}", rec, ttl)
                error = "Invalid verification code."
            else:
                error, _ = _set_validated_password(user, new_pw, confirm_pw)
                if not error:
                    cache.delete(f"reset_code:{email}")
                    cache.delete(f"login:{email}:{ip}")
                    done = True
        else:
            send_key = f"reset_send:{email}:{ip}"
            sent_count = cache.get(send_key, 0)
            if not email:
                error = "Please enter your email address."
            elif sent_count >= 5:
                error = "Too many code requests. Please wait 10 minutes and try again."
            else:
                cache.set(send_key, sent_count + 1, 600)
                if user is not None:
                    code = f"{secrets.randbelow(900000) + 100000}"
                    cache.set(
                        f"reset_code:{email}",
                        {"hash": _hash_reset_code(email, code), "tries": 0, "exp": time.time() + 600},
                        600,
                    )
                    ok, detail = notify.send_password_reset_code(user, code, ttl_minutes=10)
                    if not ok:
                        error = detail
                if not error:
                    step = "verify"
                    info = f"If an account exists for {email}, a 6-digit verification code has been sent."

    return render(request, "clinic/forgot_password.html", {
        "step": step, "error": error, "info": info, "done": done, "email": email,
    })


@require_POST
def logout_view(request):
    logout(request)
    return redirect("login")


# ------------------------------------------------------------- dashboard
@login_required
def dashboard(request):
    services.warmup_async()
    qs = Consultation.objects.filter(doctor=request.user).select_related("patient")
    d = request.GET.get("date", "").strip()
    try:
        day = datetime.date.fromisoformat(d) if d else timezone.localdate()
    except ValueError:
        day = timezone.localdate()
    today = qs.filter(started_at__date=timezone.localdate())
    stats = {"today": today.count(), "red": today.filter(triage_level="RED").count(),
             "yellow": today.filter(triage_level="YELLOW").count(),
             "patients": Patient.objects.filter(created_by=request.user).count()}
    return render(request, "clinic/dashboard.html", {
        "visits": qs.filter(started_at__date=day), "stats": stats, "day": day,
        "is_today": day == timezone.localdate()})


@login_required
def patients(request):
    q = request.GET.get("q", "").strip()
    qs = Patient.objects.filter(created_by=request.user)
    if q:
        qs = qs.filter(Q(name__icontains=q) | Q(phone__icontains=q))
    qs = qs.annotate(visits=Count("consultations"), last=Max("consultations__started_at")).order_by("-last", "name")
    return render(request, "clinic/patients.html", {"patients": qs[:100], "q": q})


@login_required
def patient_detail(request, pk):
    p = mine_p(request, pk)
    visits = p.consultations.filter(doctor=request.user).select_related("prescription")
    return render(request, "clinic/patient_detail.html", {"p": p, "visits": visits})


# --------------------------------------------------------------- visits
@login_required
def start(request, patient_id=None):
    patient = mine_p(request, patient_id) if patient_id else None
    ctx = {"langs": LANG_CHOICES, "patient": patient}
    if request.method == "POST":
        if not patient:
            name = request.POST.get("name", "").strip()[:120]
            raw = request.POST.get("phone", "").strip()
            phone = notify.normalize_phone(raw) if raw else ""
            lang = request.POST.get("language", "")
            age = request.POST.get("age", "").strip()
            if not name:
                ctx["error"] = "Please enter the patient's name."
            elif age and not (age.isdigit() and 0 <= int(age) <= 129):
                ctx["error"] = "Please enter a valid age between 0 and 129."
            elif raw and not phone:
                ctx["error"] = "Please enter a valid 10-digit mobile number."
            elif lang not in LANGS:
                ctx["error"] = "Please choose the patient's language."
            if ctx.get("error"):
                ctx["form"] = request.POST
                return render(request, "clinic/start.html", ctx)
            existing = Patient.objects.filter(created_by=request.user, name__iexact=name, phone=phone).first() if phone else None
            patient = existing or Patient.objects.create(
                name=name, age=int(age) if age else None,
                sex=request.POST.get("sex", "")[:1], phone=phone, language=lang,
                consent_messages=request.POST.get("consent") == "on", created_by=request.user)
        c = Consultation.objects.create(patient=patient, doctor=request.user)
        return redirect("consultation", pk=c.pk)
    return render(request, "clinic/start.html", ctx)


@login_required
def consultation(request, pk):
    c = mine_c(request, pk)
    services.warmup_async()
    lang = c.patient.language
    syms = SYMPTOMS.get(lang, {})
    chip_keys = ("fever", "cough", "headache", "abdominal pain", "vomiting", "diarrhoea", "body ache", "chest pain")
    subj = SUBJ.get(lang, "")
    patient_prompts = [
        {"label": k.title(), "phrase": syms[k], "full": f"{subj} {syms[k]}".strip()}
        for k in chip_keys if k in syms
    ]
    return render(request, "clinic/consultation.html", {
        "c": c, "messages_list": c.messages.all(), "rx": Prescription.objects.filter(consultation=c).first(),
        "history": c.patient.consultations.filter(doctor=request.user).exclude(pk=c.pk)[:5],
        "patient_prompts": patient_prompts,
        "send_local": SEND_LABEL.get(lang, "Send")})


@login_required
@require_POST
def api_transcribe(request, pk):
    """Speech-to-text preview endpoint for 'Review voice before send' mode (no DB message saved)."""
    c = mine_c(request, pk)
    sender = request.POST.get("sender", "patient")
    if sender not in ("patient", "doctor"):
        return JsonResponse({"error": "bad sender"}, status=400)
    audio = request.FILES.get("audio")
    if not audio:
        return JsonResponse({"error": "No audio uploaded."}, status=400)
    if audio.size > 15 * 1024 * 1024:
        return JsonResponse({"error": "Audio recording exceeds 15 MB limit."}, status=413)
    lang = c.patient.language if sender == "patient" else "en"
    suffix = Path(audio.name).suffix.lower() or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            for chunk in audio.chunks():
                tf.write(chunk)
            tmp_path = tf.name
        text = services.transcribe(tmp_path, lang)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
    if not text:
        return JsonResponse({"error": "Nothing was recognised. Please type, or try speaking again."}, status=422)
    return JsonResponse({"text": text})


@login_required
@require_POST
def api_voice_preview(request, pk):
    """Server-side voice fallback for hearing a draft transcript before sending."""
    from django.http import HttpResponse
    c = mine_c(request, pk)
    sender = request.POST.get("sender", "patient")
    text = request.POST.get("text", "").strip()[:2000]
    if not text:
        return JsonResponse({"error": "no text"}, status=422)
    lang = c.patient.language if sender == "patient" else "en"
    if lang not in services.TTS_LANG:
        return JsonResponse({"error": "unsupported language"}, status=400)
    try:
        return HttpResponse(services.synthesize(text, lang), content_type="audio/mpeg")
    except Exception:  # noqa: BLE001
        return JsonResponse({"error": "voice unavailable"}, status=503)


@login_required
@require_POST
def api_message(request, pk):
    c = mine_c(request, pk)
    sender = request.POST.get("sender")
    if sender not in ("patient", "doctor"):
        return JsonResponse({"error": "bad sender"}, status=400)
    plang = c.patient.language
    src, tgt = (plang, "en") if sender == "patient" else ("en", plang)
    text = request.POST.get("text", "").strip()[:4000]
    audio = request.FILES.get("audio")
    if audio and audio.size > 15 * 1024 * 1024:
        return JsonResponse({"error": "Audio recording exceeds 15 MB limit."}, status=413)
    msg = Message(consultation=c, sender=sender, source_lang=src, target_lang=tgt, source_text=text)
    if audio:
        msg.audio = audio
        msg.save()
        if not text:
            msg.source_text = services.transcribe(msg.audio.path, src)
    if not msg.source_text:
        if audio:
            msg.delete()
        return JsonResponse({"error": "Nothing was recognised. Please type, or try speaking again."}, status=422)
    if sender == "patient" and request.POST.get("async_extract") == "1":
        import threading

        msg.translated_text = services.translate(msg.source_text, src, tgt)
        msg.save()
        mid, cid, src_text, src_lang = msg.pk, c.pk, msg.source_text, src

        def _bg_extract():
            import time
            from django.db import OperationalError

            try:
                struct = services.extract(src_text, src_lang) or {"age_years": None, "complaints": []}
                for attempt in range(6):
                    try:
                        Message.objects.filter(pk=mid).update(structured=struct)
                        cons = Consultation.objects.select_related("patient").get(pk=cid)
                        services.refresh_consultation(cons)
                        break
                    except OperationalError:
                        if attempt == 5:
                            raise
                        time.sleep(0.05)
            finally:
                close_old_connections()

        threading.Thread(target=_bg_extract, daemon=True, name=f"phc-extract-{mid}").start()
        return JsonResponse({
            "message": render_to_string("clinic/_message.html", {"m": msg, "c": c}, request),
            "sidebar": render_to_string("clinic/_sidebar.html", {"c": c}, request),
            "extracting": True,
            "mid": msg.pk,
        })

    if sender == "patient":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tr = pool.submit(services.translate, msg.source_text, src, tgt)
            f_ex = pool.submit(services.extract, msg.source_text, src)
            msg.translated_text = f_tr.result()
            msg.structured = f_ex.result()
    else:
        msg.translated_text = services.translate(msg.source_text, src, tgt)
    msg.save()
    if sender == "patient":
        services.refresh_consultation(c)
    payload = {
        "message": render_to_string("clinic/_message.html", {"m": msg, "c": c}, request),
        "sidebar": render_to_string("clinic/_sidebar.html", {"c": c}, request),
    }
    if sender == "doctor":
        payload.update({
            "translated_text": msg.translated_text,
            "target_lang": msg.target_lang,
            "voice_url": reverse("message_voice", args=[c.pk, msg.pk]),
        })
    return JsonResponse(payload)


@login_required
@require_POST
def api_edit_message(request, pk, mid):
    c = mine_c(request, pk)
    if c.ended_at:
        return JsonResponse({"error": "Visit is already closed."}, status=400)
    msg = get_object_or_404(Message, pk=mid, consultation=c, sender="patient")
    text = request.POST.get("text", "").strip()[:4000]
    if not text:
        return JsonResponse({"error": "Message text cannot be empty."}, status=400)
    msg.source_text = text
    msg.translated_text = services.translate(text, msg.source_lang, msg.target_lang)
    msg.structured = services.extract(text, msg.source_lang) or {"age_years": None, "complaints": []}
    msg.save(update_fields=["source_text", "translated_text", "structured"])
    services.refresh_consultation(c)
    return JsonResponse({
        "message": render_to_string("clinic/_message.html", {"m": msg, "c": c}, request),
        "sidebar": render_to_string("clinic/_sidebar.html", {"c": c}, request),
    })


@login_required
def api_sidebar(request, pk):
    c = mine_c(request, pk)
    mid = request.GET.get("mid")
    msg = c.messages.filter(pk=mid, sender="patient").first() if mid and mid.isdigit() else None
    done = bool(msg.structured) and not (msg.structured.get("complaints") and not c.summary_en) if msg else True
    return JsonResponse({
        "done": done,
        "sidebar": render_to_string("clinic/_sidebar.html", {"c": c}, request),
        "message": render_to_string("clinic/_message.html", {"m": msg, "c": c}, request) if msg else "",
    })


@login_required
@require_POST
def api_translate(request, pk):
    c = mine_c(request, pk)
    out = services.translate(request.POST.get("text", "").strip()[:2000], "en", c.patient.language)
    if out == services.MT_UNAVAILABLE:
        return JsonResponse({"error": "Translation model is not installed on this computer."}, status=503)
    return JsonResponse({"text": out})


@login_required
@require_POST
def end(request, pk):
    c = mine_c(request, pk)
    c.ended_at = timezone.now()
    c.save(update_fields=["ended_at"])
    flash.success(request, "Visit saved.")
    return redirect("dashboard")


@login_required
def audio(request, mid):
    m = get_object_or_404(Message, pk=mid, consultation__doctor=request.user)
    if not m.audio or not m.audio.storage.exists(m.audio.name):
        raise Http404
    return FileResponse(m.audio.open("rb"))


# ------------------------------------------------- patient-facing screen
def _rx_lines(rx, lang):
    return [{"medicine": f"{i.medicine} {i.dose}".strip(),
             "how": how_to_take(i.frequency, i.timing, i.duration_value, i.duration_unit, lang)}
            for i in rx.items.all()]


@login_required
def patient_screen(request, pk):
    c = mine_c(request, pk)
    return render(request, "clinic/patient_screen.html", {"c": c, "lang_name": LANGS[c.patient.language]})


@login_required
def patient_feed(request, pk):
    c = mine_c(request, pk)
    items = [{"id": m.pk, "text": m.translated_text, "english": m.source_text,
              "audio_url": f"/consultation/{c.pk}/message/{m.pk}/voice/"}
             for m in c.messages.filter(sender="doctor")]
    rx = Prescription.objects.filter(consultation=c).first()
    data = {"messages": items, "rx": None}
    if rx:
        data["rx"] = {"lines": _rx_lines(rx, c.patient.language), "advice": rx.advice_local,
                      "follow_up": f"{rx.follow_up_on:%d-%m-%Y}" if rx.follow_up_on else ""}
    return JsonResponse(data)


@login_required
def message_voice(request, pk, mid):
    """Server-side voice fallback (MP3). The browser voice is tried first on the patient screen."""
    c = mine_c(request, pk)
    m = get_object_or_404(Message, pk=mid, consultation=c, sender="doctor")
    if not m.tts_audio or not m.tts_audio.storage.exists(m.tts_audio.name):
        if not m.translated_text or m.translated_text == services.MT_UNAVAILABLE:
            return JsonResponse({"error": "no text"}, status=422)
        try:
            from django.core.files.base import ContentFile
            m.tts_audio.save(f"m{m.pk}.mp3", ContentFile(services.synthesize(m.translated_text, c.patient.language)))
        except Exception:  # noqa: BLE001  (offline / gTTS missing)
            return JsonResponse({"error": "voice unavailable"}, status=503)
    return FileResponse(m.tts_audio.open("rb"), content_type="audio/mpeg")


# ----------------------------------------------------------- prescription
def _parse_items(post):
    fk, tk = {k for k, _ in FREQ_CHOICES}, {k for k, _ in TIMING_CHOICES}
    items = []
    rows = zip(post.getlist("medicine"), post.getlist("dose"), post.getlist("frequency"),
               post.getlist("timing"), post.getlist("dur_value"), post.getlist("dur_unit"))
    for i, (m, d, f, t, dv, du) in enumerate(rows):
        m = m.strip()[:120]
        if not m:
            continue
        items.append({"position": i, "medicine": m, "dose": d.strip()[:60],
                      "frequency": f if f in fk else "BD", "timing": t if t in tk else "",
                      "duration_value": int(dv) if dv.isdigit() and 0 < int(dv) <= 365 else None,
                      "duration_unit": du if du in ("days", "weeks") else "days"})
    return items


@login_required
def rx_edit(request, pk):
    c = mine_c(request, pk)
    rx = Prescription.objects.filter(consultation=c).first()
    ctx = {"c": c, "rx": rx, "freq": FREQ_CHOICES, "timing": TIMING_CHOICES, "units": UNIT_CHOICES,
           "lang_name": LANGS[c.patient.language], "blank": {"frequency": "BD", "duration_unit": "days"}}
    if request.method == "POST":
        items = _parse_items(request.POST)
        advice_en = request.POST.get("advice_en", "").strip()[:2000]
        advice_local = request.POST.get("advice_local", "").strip()[:2000]
        if not items:
            ctx.update(error="Add at least one medicine.", rows=items or [{"frequency": "BD"}],
                       form=request.POST)
            return render(request, "clinic/rx_form.html", ctx)
        fu = request.POST.get("follow_up_on", "")
        try:
            fu = datetime.date.fromisoformat(fu) if fu else None
        except ValueError:
            fu = None
        rx, _ = Prescription.objects.get_or_create(consultation=c)
        rx.diagnosis = request.POST.get("diagnosis", "").strip()[:200]
        rx.advice_en, rx.follow_up_on = advice_en, fu
        if advice_en and not advice_local:
            t = services.translate(advice_en, "en", c.patient.language)
            if t == services.MT_UNAVAILABLE:
                flash.warning(request, "Advice was not translated (translation model not installed). "
                                       "Type the advice in the patient's language, or leave it blank.")
            else:
                advice_local = t
        rx.advice_local = advice_local
        rx.save()
        rx.items.all().delete()
        PrescriptionItem.objects.bulk_create([PrescriptionItem(prescription=rx, **it) for it in items])
        try:
            pdf.build_pdf(rx)
        except Exception as e:  # noqa: BLE001
            flash.error(request, "PDF engine is not available on this computer. Use the Print view instead.")
        return redirect("rx_detail", pk=rx.pk)
    rows = [{"medicine": i.medicine, "dose": i.dose, "frequency": i.frequency, "timing": i.timing,
             "duration_value": i.duration_value, "duration_unit": i.duration_unit}
            for i in rx.items.all()] if rx else []
    ctx["rows"] = rows or [{"frequency": "BD", "duration_unit": "days"}]
    return render(request, "clinic/rx_form.html", ctx)


def _ensure_rx_pdf(rx):
    """Return True if the prescription PDF exists on disk, regenerating it if missing."""
    if rx.pdf and rx.pdf.storage.exists(rx.pdf.name):
        return True
    try:
        pdf.build_pdf(rx)
    except Exception:  # noqa: BLE001
        return False
    return bool(rx.pdf and rx.pdf.storage.exists(rx.pdf.name))


@login_required
def rx_detail(request, pk):
    rx = mine_rx(request, pk)
    c, lang = rx.consultation, rx.consultation.patient.language
    lines = [{"medicine": f"{i.medicine} {i.dose}".strip(),
              "en": how_to_take(i.frequency, i.timing, i.duration_value, i.duration_unit, "en"),
              "local": how_to_take(i.frequency, i.timing, i.duration_value, i.duration_unit, lang)}
             for i in rx.items.all()]
    p = c.patient
    return render(request, "clinic/rx_detail.html", {
        "rx": rx, "c": c, "p": p, "lines": lines, "deliveries": rx.deliveries.all()[:10],
        "phone_ok": bool(notify.normalize_phone(p.phone)), "has_pdf": _ensure_rx_pdf(rx)})


@login_required
def rx_pdf(request, pk):
    rx = mine_rx(request, pk)
    if not _ensure_rx_pdf(rx):
        raise Http404
    return FileResponse(rx.pdf.open("rb"), content_type="application/pdf")


@login_required
def rx_print(request, pk):
    rx = mine_rx(request, pk)
    from django.http import HttpResponse
    return HttpResponse(pdf.render_html(rx, static("fonts/")))


@login_required
@require_POST
def rx_send(request, pk, channel):
    rx = mine_rx(request, pk)
    p = rx.consultation.patient
    if channel != "sms":
        raise Http404
    phone = notify.normalize_phone(p.phone)
    if not p.consent_messages:
        flash.error(request, "This patient has not agreed to receive messages.")
    elif not phone:
        flash.error(request, "This patient has no valid mobile number saved.")
    else:
        r = notify.send(rx, channel, phone)
        Delivery.objects.create(prescription=rx, channel=channel, mode=r["mode"], status=r["status"],
                                detail=r["detail"][:300])
        if r.get("url"):
            return ExternalRedirect(r["url"])
        (flash.success if r["status"] == "sent" else flash.error)(request, r["detail"])
    return redirect("rx_detail", pk=rx.pk)


# ------------------------------------------------------------ system check
@login_required
def system(request):
    from . import health
    return render(request, "clinic/system.html", {"checks": health.run_checks()})


@login_required
@require_POST
def system_test(request, what):
    """Live tests (can be slow the first time: models load / download)."""
    if what == "translation":
        en2mr = services.translate("Do you have difficulty breathing?", "en", "mr")
        mr2en = services.translate("मला 3 दिवसांपासून ताप आहे.", "mr", "en")
        ok = services.MT_UNAVAILABLE not in (en2mr, mr2en)
        return JsonResponse({"ok": ok, "lines": ["English to Marathi: " + en2mr, "Marathi to English: " + mr2en]})
    if what == "extraction":
        r = services.extract("मला 3 दिवसांपासून ताप आहे. मला छातीत दुखत आहे.", "mr")
        return JsonResponse({"ok": True, "lines": [f"Model used: {services.llm_target() or 'rule-based fallback'}",
                                                   "Result: " + str(r)]})
    raise Http404


def _has_valid_magic(uploaded, ext: str) -> bool:
    """Verify uploaded image/PDF header magic bytes match the declared extension."""
    pos = uploaded.tell() if hasattr(uploaded, "tell") else 0
    try:
        head = uploaded.read(12)
    finally:
        if hasattr(uploaded, "seek"):
            uploaded.seek(pos)
    if ext in {".jpg", ".jpeg"}:
        return head.startswith(b"\xff\xd8\xff")
    if ext == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if ext == ".webp":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if ext == ".pdf":
        return head.startswith(b"%PDF-")
    return False


# ------------------------------------------------ doctor profile & certificate
@login_required
def profile(request):
    prof, _ = DoctorProfile.objects.get_or_create(user=request.user)
    if request.method == "POST":
        full_name = request.POST.get("full_name", "").strip()[:120]
        if full_name:
            first, _, last = full_name.partition(" ")
            request.user.first_name = first
            request.user.last_name = last
            request.user.save(update_fields=["first_name", "last_name"])

        prof.qualification = request.POST.get("qualification", "").strip()[:160]
        prof.registration_no = request.POST.get("registration_no", "").strip()[:80]
        prof.specialization = request.POST.get("specialization", "").strip()[:120]
        prof.clinic_name = request.POST.get("clinic_name", "").strip()[:160]
        prof.phone = request.POST.get("phone", "").strip()[:20]
        prof.certificate_title = (
            request.POST.get("certificate_title", "").strip()[:160] or "Medical Registration Certificate"
        )
        prof.certificate_issued_by = request.POST.get("certificate_issued_by", "").strip()[:160]
        yr = request.POST.get("certificate_year", "").strip()
        prof.certificate_year = int(yr) if yr.isdigit() and 1950 <= int(yr) <= 2100 else None

        photo = request.FILES.get("photo")
        if photo:
            ext = Path(photo.name).suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png", ".webp"} or not _has_valid_magic(photo, ext):
                flash.error(request, "Doctor photo must be a valid JPG, PNG, or WEBP image.")
                return redirect("profile")
            if photo.size > 5 * 1024 * 1024:
                flash.error(request, "Doctor photo must be under 5 MB.")
                return redirect("profile")
            if prof.photo:
                prof.photo.delete(save=False)
            prof.photo = photo

        cert = request.FILES.get("certificate")
        if cert:
            ext = Path(cert.name).suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png", ".webp", ".pdf"} or not _has_valid_magic(cert, ext):
                flash.error(request, "Certificate must be a valid PDF, JPG, PNG, or WEBP file.")
                return redirect("profile")
            if cert.size > 10 * 1024 * 1024:
                flash.error(request, "Certificate file must be under 10 MB.")
                return redirect("profile")
            if prof.certificate:
                prof.certificate.delete(save=False)
            prof.certificate = cert

        prof.save()
        if prof.must_change_password:
            flash.success(request, "Profile saved. Now please change your default password below.")
        else:
            flash.success(request, "Doctor profile and certificate updated.")
        return redirect("profile")

    cert_is_pdf = bool(prof.certificate and prof.certificate.name.lower().endswith(".pdf"))
    return render(request, "clinic/profile.html", {
        "prof": prof,
        "full_name": request.user.get_full_name() or request.user.username,
        "cert_is_pdf": cert_is_pdf,
    })


@login_required
@require_POST
def change_password(request):
    """Allow a signed-in doctor to change their default/current password."""
    err, was_forced = _apply_new_password(
        request.user,
        request.POST.get("current_password", ""),
        request.POST.get("new_password", ""),
        request.POST.get("confirm_password", ""),
    )
    if err:
        flash.error(request, err)
        return redirect("profile")
    update_session_auth_hash(request, request.user)
    if was_forced:
        flash.success(request, "Default password changed. Welcome to SamvadCare!")
        return redirect("dashboard")
    flash.success(request, "Password changed successfully.")
    return redirect("profile")


@login_required
def doctor_file(request, kind):
    prof = get_object_or_404(DoctorProfile, user=request.user)
    if kind == "photo" and prof.photo and prof.photo.storage.exists(prof.photo.name):
        return FileResponse(prof.photo.open("rb"))
    if kind == "certificate" and prof.certificate and prof.certificate.storage.exists(prof.certificate.name):
        return FileResponse(prof.certificate.open("rb"))
    raise Http404
