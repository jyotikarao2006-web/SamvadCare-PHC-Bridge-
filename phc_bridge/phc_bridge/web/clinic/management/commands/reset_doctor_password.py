import getpass

from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError
from django.utils.crypto import get_random_string

from clinic.models import DoctorProfile


class Command(BaseCommand):
    help = "Admin command: set a temporary password for a doctor (forces change after login)."

    def add_arguments(self, p):
        p.add_argument("email", help="Doctor's login email")
        p.add_argument("--password", default="", help="Temporary password (omit to enter interactively or --generate)")
        p.add_argument("--generate", action="store_true", help="Auto-generate a random temporary password")

    def handle(self, *a, email, password, generate, **o):
        email = email.strip().lower()
        User = get_user_model()
        user = User.objects.filter(username__iexact=email).first() or User.objects.filter(email__iexact=email).first()
        if user is None:
            raise CommandError(f"No doctor account found for {email}.")

        if generate:
            pw = "Phc@" + get_random_string(8, allowed_chars="ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789")
        elif password:
            pw = password
        else:
            pw = getpass.getpass("Temporary password: ")
            if pw != getpass.getpass("Repeat temporary password: "):
                raise CommandError("Passwords do not match.")

        try:
            validate_password(pw, user=user)
        except ValidationError as e:
            raise CommandError(" ".join(e.messages))

        user.set_password(pw)
        user.save(update_fields=["password"])
        prof, _ = DoctorProfile.objects.get_or_create(user=user)
        prof.must_change_password = True
        prof.save(update_fields=["must_change_password"])

        self.stdout.write(self.style.SUCCESS(f"Temporary password set for {user.email or user.username}."))
        if generate:
            self.stdout.write(f"Temporary password: {pw}")
        self.stdout.write("Doctor will be prompted to change it on Profile after signing in.")
