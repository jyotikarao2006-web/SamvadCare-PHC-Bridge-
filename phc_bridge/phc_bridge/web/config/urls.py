from django.contrib import admin
from django.urls import include, path

# NOTE: no public /media/ route. Audio and PDFs are served only by clinic.views.serve_file
# after checking that the logged-in doctor owns the record.
urlpatterns = [path("admin/", admin.site.urls), path("", include("clinic.urls"))]
