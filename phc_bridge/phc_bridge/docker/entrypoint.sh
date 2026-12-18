#!/bin/sh
set -eu

mkdir -p /app/data/media

python manage.py migrate --noinput

if [ -n "${DOCTOR_EMAIL:-}" ] && [ -n "${DOCTOR_PASSWORD:-}" ]; then
  python - <<'PY'
import os
import django

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()

from django.contrib.auth import get_user_model
from clinic import notify
from clinic.models import DoctorProfile

email = os.environ["DOCTOR_EMAIL"].strip().lower()
password = os.environ["DOCTOR_PASSWORD"]
name = os.environ.get("DOCTOR_NAME", "").strip()
first, _, last = name.partition(" ")
User = get_user_model()
if not User.objects.filter(username=email).exists():
    user = User.objects.create_user(username=email, email=email, password=password, first_name=first, last_name=last)
    DoctorProfile.objects.get_or_create(user=user, defaults={"must_change_password": True})
    ok, detail = notify.send_doctor_credentials(user, password)
    print(f"Created doctor account: {email} ({detail})")
PY
fi

exec gunicorn config.wsgi:application \
  --bind 0.0.0.0:8000 \
  --workers "${GUNICORN_WORKERS:-1}" \
  --threads "${GUNICORN_THREADS:-8}" \
  --timeout "${GUNICORN_TIMEOUT:-180}"
