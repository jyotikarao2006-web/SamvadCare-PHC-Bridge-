"""Send prescription to the patient via SMS.

MANUAL mode (default, no accounts needed): opens the device's SMS app with a ready
message in the patient's language.
API mode (set env vars):
  Fast2SMS   : FAST2SMS_API_KEY (recommended for Indian +91 SMS; optional FAST2SMS_ROUTE=q)
  Twilio SMS : TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM (or TWILIO_MESSAGING_SERVICE_SID)
NOTE: Fast2SMS is used first if FAST2SMS_API_KEY is set. For Twilio, TWILIO_FROM must
be a Twilio-owned SMS-capable phone number (e.g. +1...), not a personal Indian SIM.
"""
import logging
import os
import re
from urllib.parse import quote

import requests
from django.conf import settings
from django.core.mail import send_mail

from phc_core.phrases import summary_text

log = logging.getLogger("clinic.notify")


def normalize_phone(raw: str):
    d = re.sub(r"\D", "", raw or "")
    if len(d) == 12 and d.startswith("91"):
        d = d[2:]
    d = d.lstrip("0") if len(d) == 11 else d
    return "+91" + d if re.fullmatch(r"[6-9]\d{9}", d) else None


def message_for(rx):
    c = rx.consultation
    items = [{"medicine": i.medicine, "dose": i.dose, "frequency": i.frequency, "timing": i.timing,
              "duration_value": i.duration_value, "duration_unit": i.duration_unit} for i in rx.items.all()]
    doctor = (c.doctor.get_full_name() or c.doctor.username) if c.doctor else ""
    return summary_text(items, c.patient.language, doctor, rx.follow_up_on, rx.advice_local)


def send(rx, channel, phone):
    if channel != "sms":
        raise ValueError(f"Unsupported channel: {channel}")
    text = message_for(rx)
    fast2sms_key = os.environ.get("FAST2SMS_API_KEY", "").strip()
    if fast2sms_key:
        return _fast2sms(phone, text, fast2sms_key)
    sid = os.environ.get("TWILIO_SID", "").strip()
    token = os.environ.get("TWILIO_TOKEN", "").strip()
    sender = os.environ.get("TWILIO_FROM", "").strip()
    msid = os.environ.get("TWILIO_MESSAGING_SERVICE_SID", "").strip()
    if sid and token and (sender or msid):
        return _twilio(phone, text, sid, token, sender, msid)
    return {"mode": "manual", "status": "opened", "detail": "SMS app opened",
            "url": f"sms:{phone}?body={quote(text)}"}


def _fast2sms(phone, text, api_key):
    number = re.sub(r"\D", "", phone or "")[-10:]
    route = (os.environ.get("FAST2SMS_ROUTE", "q") or "q").strip().lower()
    if route == "dlt":
        payload = {
            "route": "dlt",
            "sender_id": os.environ.get("FAST2SMS_SENDER_ID", "").strip(),
            "message": os.environ.get("FAST2SMS_TEMPLATE_ID", "").strip(),
            "variables_values": text,
            "flash": 0,
            "numbers": number,
        }
    else:
        payload = {
            "route": route,
            "message": text,
            "language": "unicode",
            "flash": 0,
            "numbers": number,
        }
    try:
        r = requests.post(
            "https://www.fast2sms.com/dev/bulkV2",
            timeout=30,
            headers={"authorization": api_key, "Content-Type": "application/json"},
            json=payload,
        )
        try:
            body = r.json()
        except ValueError:
            body = {}
        if not r.ok or not body.get("return", False):
            msg = body.get("message")
            if isinstance(msg, list):
                msg = "; ".join(str(x) for x in msg)
            detail = f"SMS failed (Fast2SMS): {msg or ('HTTP ' + str(r.status_code))}"
            log.warning(detail)
            return {"mode": "api", "status": "failed", "detail": str(detail)[:300]}
        return {"mode": "api", "status": "sent", "detail": "SMS sent (Fast2SMS)"}
    except Exception as e:  # noqa: BLE001
        log.warning("Fast2SMS exception: %s", e)
        return {"mode": "api", "status": "failed", "detail": f"SMS failed: {type(e).__name__}"}


def _twilio(phone, text, sid, token, sender, msid=""):
    data = {"To": phone, "Body": text}
    if msid:
        data["MessagingServiceSid"] = msid
    else:
        data["From"] = sender
    try:
        r = requests.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
            timeout=30,
            auth=(sid, token),
            data=data,
        )
        if not r.ok:
            code, msg = "", ""
            try:
                body = r.json()
                code = str(body.get("code") or r.status_code)
                msg = str(body.get("message") or "").strip()
            except ValueError:
                code = str(r.status_code)
                msg = (r.text or "").strip()
            detail = f"SMS failed ({code}): {msg}" if msg else f"SMS failed (HTTP {code})"
            log.warning("Twilio SMS error: %s", detail)
            return {"mode": "api", "status": "failed", "detail": detail[:300]}
        return {"mode": "api", "status": "sent", "detail": "SMS sent"}
    except Exception as e:  # noqa: BLE001
        log.warning("Twilio SMS exception: %s", e)
        return {"mode": "api", "status": "failed", "detail": f"SMS failed: {type(e).__name__}"}


def _send_email(to_email: str, subject: str, body: str):
    to_email = (to_email or "").strip()
    if not to_email or "@" not in to_email:
        return False, "No valid email address on account."
    try:
        send_mail(subject, body, settings.DEFAULT_FROM_EMAIL, [to_email], fail_silently=False)
        return True, f"Email sent to {to_email}"
    except Exception as e:  # noqa: BLE001
        log.warning("Email send failed for %s: %s", to_email, e)
        return False, f"Email failed ({type(e).__name__}): {str(e)[:180]}"


def send_doctor_credentials(user, raw_password: str):
    """Email initial username and password when an admin creates a doctor account."""
    to_email = (user.email or user.username or "").strip()
    name = (user.get_full_name() or "").strip()
    greeting = f"Hello Dr. {name}," if name else "Hello Doctor,"
    clinic = getattr(settings, "CLINIC_NAME", "Primary Health Centre")
    body = (
        f"{greeting}\n\n"
        f"Your SamvadCare doctor account for {clinic} has been created.\n\n"
        f"Username / Email: {user.username}\n"
        f"Temporary Password: {raw_password}\n\n"
        "Please sign in, complete your Doctor Profile, and change your default password.\n"
    )
    return _send_email(to_email, f"Your {clinic} - SamvadCare login credentials", body)


def send_password_reset_code(user, code: str, ttl_minutes: int = 10):
    """Email a 6-digit verification code for doctor self-service password reset."""
    to_email = (user.email or user.username or "").strip()
    name = (user.get_full_name() or "").strip()
    greeting = f"Hello Dr. {name}," if name else "Hello Doctor,"
    clinic = getattr(settings, "CLINIC_NAME", "Primary Health Centre")
    body = (
        f"{greeting}\n\n"
        f"Your SamvadCare password reset verification code is: {code}\n\n"
        f"This code expires in {ttl_minutes} minutes. If you did not request this, you can ignore this email.\n"
    )
    return _send_email(to_email, f"{clinic} - Password reset verification code", body)

