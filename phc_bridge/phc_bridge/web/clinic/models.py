from django.conf import settings
from django.db import models

from phc_core.lexicon import LANGS
from phc_core.phrases import FREQ_CHOICES, TIMING_CHOICES, UNIT_CHOICES

LANG_CHOICES = [(k, v) for k, v in LANGS.items()]
ALL_LANG_CHOICES = LANG_CHOICES + [("en", "English")]
User = settings.AUTH_USER_MODEL


class Patient(models.Model):
    SEX = [("F", "Female"), ("M", "Male"), ("O", "Other")]
    name = models.CharField(max_length=120, db_index=True)
    age = models.PositiveSmallIntegerField(null=True, blank=True)
    sex = models.CharField(max_length=1, choices=SEX, blank=True)
    phone = models.CharField(max_length=15, blank=True)  # +91XXXXXXXXXX
    consent_messages = models.BooleanField(default=False)  # may we WhatsApp/SMS them?
    language = models.CharField(max_length=2, choices=LANG_CHOICES)
    created_by = models.ForeignKey(User, null=True, on_delete=models.SET_NULL, related_name="patients")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return f"{self.name} ({self.get_language_display()})"


class Consultation(models.Model):
    TRIAGE = [("GREEN", "Routine"), ("YELLOW", "See MO today"), ("RED", "Urgent")]
    patient = models.ForeignKey(Patient, on_delete=models.PROTECT, related_name="consultations")
    doctor = models.ForeignKey(User, null=True, on_delete=models.SET_NULL)
    started_at = models.DateTimeField(auto_now_add=True, db_index=True)
    ended_at = models.DateTimeField(null=True, blank=True)
    triage_level = models.CharField(max_length=6, choices=TRIAGE, blank=True)
    triage_reasons = models.JSONField(default=list, blank=True)
    summary_en = models.TextField(blank=True)
    structured = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-started_at"]

    @property
    def title(self):
        return f"{self.patient.name} - {self.started_at:%d %b %Y}"

    def __str__(self):
        return self.title


class Message(models.Model):
    SENDER = [("patient", "Patient"), ("doctor", "Doctor")]
    consultation = models.ForeignKey(Consultation, on_delete=models.CASCADE, related_name="messages")
    sender = models.CharField(max_length=7, choices=SENDER)
    source_lang = models.CharField(max_length=2, choices=ALL_LANG_CHOICES)
    source_text = models.TextField()
    target_lang = models.CharField(max_length=2, choices=ALL_LANG_CHOICES)
    translated_text = models.TextField(blank=True)
    structured = models.JSONField(default=dict, blank=True)
    audio = models.FileField(upload_to="audio/%Y/%m/%d/", blank=True)
    tts_audio = models.FileField(upload_to="tts/%Y/%m/", blank=True)  # spoken version of translated_text
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]


class Prescription(models.Model):
    consultation = models.OneToOneField(Consultation, on_delete=models.CASCADE, related_name="prescription")
    diagnosis = models.CharField(max_length=200, blank=True)
    advice_en = models.TextField(blank=True)
    advice_local = models.TextField(blank=True)  # patient's language (translated, doctor-editable)
    follow_up_on = models.DateField(null=True, blank=True)
    pdf = models.FileField(upload_to="prescriptions/%Y/%m/", blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)


class PrescriptionItem(models.Model):
    prescription = models.ForeignKey(Prescription, on_delete=models.CASCADE, related_name="items")
    position = models.PositiveSmallIntegerField(default=0)
    medicine = models.CharField(max_length=120)
    dose = models.CharField(max_length=60, blank=True)
    frequency = models.CharField(max_length=4, choices=FREQ_CHOICES, default="BD")
    timing = models.CharField(max_length=12, choices=TIMING_CHOICES, blank=True)
    duration_value = models.PositiveSmallIntegerField(null=True, blank=True)
    duration_unit = models.CharField(max_length=5, choices=UNIT_CHOICES, default="days")

    class Meta:
        ordering = ["position", "id"]


class Delivery(models.Model):
    CHANNEL = [("sms", "SMS")]
    prescription = models.ForeignKey(Prescription, on_delete=models.CASCADE, related_name="deliveries")
    channel = models.CharField(max_length=8, choices=CHANNEL)
    mode = models.CharField(max_length=6)  # manual | api
    status = models.CharField(max_length=10)  # opened | sent | failed
    detail = models.CharField(max_length=300, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class DoctorProfile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="profile")
    qualification = models.CharField(max_length=160, blank=True)
    registration_no = models.CharField(max_length=80, blank=True)
    specialization = models.CharField(max_length=120, blank=True)
    clinic_name = models.CharField(max_length=160, blank=True)
    phone = models.CharField(max_length=20, blank=True)
    photo = models.FileField(upload_to="doctors/", blank=True)
    certificate = models.FileField(upload_to="certificates/", blank=True)
    certificate_title = models.CharField(max_length=160, blank=True, default="Medical Registration Certificate")
    certificate_issued_by = models.CharField(max_length=160, blank=True)
    certificate_year = models.PositiveSmallIntegerField(null=True, blank=True)
    must_change_password = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Dr. {self.user.get_full_name() or self.user.username}"
