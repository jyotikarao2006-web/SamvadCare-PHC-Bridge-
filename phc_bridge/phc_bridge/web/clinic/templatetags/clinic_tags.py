import re
from django import template

register = template.Library()


@register.filter
def dr_name(value: str) -> str:
    """Format doctor name as 'Dr. Name' without duplicating an existing 'Dr' prefix."""
    name = str(value or "").strip()
    if not name:
        return "Dr."
    if re.match(r"^dr\.?\s+", name, re.IGNORECASE):
        return "Dr. " + re.sub(r"^dr\.?\s+", "", name, count=1, flags=re.IGNORECASE)
    return f"Dr. {name}"
