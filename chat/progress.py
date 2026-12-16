"""Short-lived, browser-scoped operational status for in-flight requests."""
from collections import deque
from threading import Lock
from time import monotonic
from uuid import UUID

from django.middleware.csrf import get_token

_lock = Lock()
_runs = {}


def key_for(request, run_id):
    try:
        run_id = UUID(run_id).hex
    except (ValueError, TypeError, AttributeError):
        return None
    get_token(request)
    owner = request.user.pk if request.user.is_authenticated else None
    return owner, request.META['CSRF_COOKIE'], run_id


def record(key, step):
    if key is None:
        return
    now = monotonic()
    with _lock:
        for stale in [k for k, (t, _) in _runs.items() if now - t > 600]:
            del _runs[stale]
        if key not in _runs and len(_runs) >= 128:
            del _runs[min(_runs, key=lambda k: _runs[k][0])]
        events = _runs[key][1] if key in _runs else deque(maxlen=32)
        if not events or events[-1] != step:
            events.append(step)
        _runs[key] = (now, events)


def events_for(key):
    with _lock:
        entry = _runs.get(key)
        return list(entry[1]) if entry and monotonic() - entry[0] <= 600 else []
