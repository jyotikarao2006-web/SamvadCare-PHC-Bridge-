from django.contrib import admin, messages
from django.contrib.auth import get_user_model
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.utils.crypto import get_random_string

from . import notify
from .models import Consultation, DoctorProfile, Message, Patient

User = get_user_model()


class MessageInline(admin.TabularInline):
    model = Message
    extra = 0
    readonly_fields = ("created_at",)


@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ("name", "age", "sex", "language", "created_at")
    search_fields = ("name", "phone")


@admin.register(Consultation)
class ConsultationAdmin(admin.ModelAdmin):
    list_display = ("title", "doctor", "triage_level", "started_at")
    list_filter = ("triage_level", "started_at")
    search_fields = ("patient__name",)
    inlines = [MessageInline]


def _reset_user_with_temp_password(user):
    """Issue a one-time temporary password and flag the doctor to change it on next login."""
    temp_pw = "Phc@" + get_random_string(8, allowed_chars="ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789")
    user.set_password(temp_pw)
    user.save(update_fields=["password"])
    prof, _ = DoctorProfile.objects.get_or_create(user=user)
    prof.must_change_password = True
    prof.save(update_fields=["must_change_password"])
    return f"{user.email or user.username}: {temp_pw}"


@admin.action(description="Issue temporary password (doctor must change on login)")
def issue_temporary_password(modeladmin, request, queryset):
    issued = [_reset_user_with_temp_password(prof.user) for prof in queryset.select_related("user")]
    if issued:
        modeladmin.message_user(
            request,
            "Temporary password(s) issued — share securely with the doctor: " + " | ".join(issued),
            level=messages.SUCCESS,
        )


@admin.register(DoctorProfile)
class DoctorProfileAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "qualification",
        "registration_no",
        "clinic_name",
        "must_change_password",
    )
    list_filter = ("must_change_password",)
    search_fields = ("user__username", "user__email", "user__first_name", "user__last_name", "registration_no")
    actions = [issue_temporary_password]


@admin.action(description="Issue temporary password (doctor must change on login)")
def issue_user_temporary_password(modeladmin, request, queryset):
    issued = [_reset_user_with_temp_password(user) for user in queryset]
    if issued:
        modeladmin.message_user(
            request,
            "Temporary password(s) issued — share securely with the doctor: " + " | ".join(issued),
            level=messages.SUCCESS,
        )


admin.site.unregister(User)


@admin.register(User)
class UserAdmin(BaseUserAdmin):
    actions = [*BaseUserAdmin.actions, issue_user_temporary_password]

    def save_model(self, request, obj, form, change):
        if not change and not obj.email and "@" in (obj.username or ""):
            obj.email = obj.username.strip().lower()
        raw_pw = form.cleaned_data.get("password1", "") if not change and hasattr(form, "cleaned_data") else ""
        super().save_model(request, obj, form, change)
        if not change and not obj.is_superuser:
            DoctorProfile.objects.get_or_create(user=obj, defaults={"must_change_password": True})
            if raw_pw:
                ok, detail = notify.send_doctor_credentials(obj, raw_pw)
                self.message_user(request, detail, level=messages.SUCCESS if ok else messages.WARNING)
