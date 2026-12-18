from django.contrib import messages as flash
from django.shortcuts import redirect
from django.urls import reverse


class ForcePasswordChangeMiddleware:
    """Keep doctors with an admin-issued default password on Profile until they change it."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        user = getattr(request, "user", None)
        if user is not None and user.is_authenticated and not user.is_superuser:
            prof = getattr(user, "profile", None)
            if getattr(prof, "must_change_password", False):
                allowed_prefixes = (
                    reverse("profile"),
                    reverse("change_password"),
                    reverse("logout"),
                    "/static/",
                    "/media/",
                    "/admin/",
                )
                if not any(request.path.startswith(p) for p in allowed_prefixes):
                    flash.warning(
                        request,
                        "Please fill in your profile and change your default password to continue.",
                    )
                    return redirect("profile")
        return self.get_response(request)
