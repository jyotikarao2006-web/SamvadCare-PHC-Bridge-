from django.db import migrations


def assign(apps, schema_editor):
    """Existing patients belong to the doctor of their first consultation."""
    Patient = apps.get_model("clinic", "Patient")
    Consultation = apps.get_model("clinic", "Consultation")
    for p in Patient.objects.filter(created_by__isnull=True):
        c = Consultation.objects.filter(patient=p, doctor__isnull=False).order_by("started_at").first()
        if c:
            p.created_by_id = c.doctor_id
            p.save(update_fields=["created_by"])


class Migration(migrations.Migration):
    dependencies = [("clinic", "0002_message_tts_audio_patient_consent_messages_and_more")]
    operations = [migrations.RunPython(assign, migrations.RunPython.noop)]
