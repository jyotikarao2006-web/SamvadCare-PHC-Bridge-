import getpass

from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError

from clinic import notify
from clinic.models import DoctorProfile


class Command(BaseCommand):
    help = "Create a doctor account (login = email + password)."

    def add_arguments(self, p):
        p.add_argument("email")
        p.add_argument("--name", default="")
        p.add_argument("--password", default="", help="Initial/common password (doctor must change after filling profile)")

    def handle(self, *a, email, name, password, **o):
        email = email.strip().lower()
        U = get_user_model()
        if U.objects.filter(username=email).exists():
            raise CommandError("A doctor with this email already exists.")
        if password:
            pw = password
        else:
            pw = getpass.getpass("Initial/common password: ")
            if pw != getpass.getpass("Repeat password: "):
                raise CommandError("Passwords do not match.")
        try:
            validate_password(pw)
        except ValidationError as e:
            raise CommandError(" ".join(e.messages))
        first, _, last = name.partition(" ")
        user = U.objects.create_user(username=email, email=email, password=pw, first_name=first, last_name=last)
        DoctorProfile.objects.get_or_create(user=user, defaults={"must_change_password": True})
        ok, detail = notify.send_doctor_credentials(user, pw)
        self.stdout.write(self.style.SUCCESS(f"Doctor {email} created (must change default password after filling profile)."))
        if ok:
            self.stdout.write(self.style.SUCCESS(detail))
        else:
            self.stdout.write(self.style.WARNING(detail))
