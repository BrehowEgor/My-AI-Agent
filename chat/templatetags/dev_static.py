from pathlib import Path

from django import template
from django.conf import settings
from django.contrib.staticfiles import finders
from django.templatetags.static import static

register = template.Library()


@register.simple_tag
def dev_static(name):
    url = static(name)
    if settings.DEBUG and (path := finders.find(name)):
        try:
            return f'{url}?v={Path(path).stat().st_mtime_ns}'
        except OSError:
            pass
    return url
