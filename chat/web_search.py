"""Opt-in Brave search. Only the current search query leaves Django."""
import json
import re
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

import httpx
from django.conf import settings
from django.utils.html import strip_tags

API_ORIGIN = 'https://api.search.brave.com'
API = API_ORIGIN + '/res/v1/web/search'
LABELS = {
    'ready': 'Разрешить веб-поиск в этой вкладке: если он нужен, текст запроса будет отправлен в Brave Search',
    'offline': 'Нет сети',
    'unconfigured': 'Поиск не настроен',
    'unavailable': 'Поисковый сервис недоступен',
    'credentials': 'Поисковый сервис не принял ключ API',
    'limited': 'Лимит поискового сервиса исчерпан',
}
_lock = Lock()
_state = ('ready', 0)

_EXPLICIT = re.compile(r'^\s*(?:пожалуйста,?\s+)?(?:поищи|погугли|загугли|(?:найди|проверь|посмотри|поищите)\s+(?:в\s+)?(?:интернете|сети|онлайн)|(?:please\s+)?(?:search\s+(?:the\s+web|online|for)|look\s+up|google))\b', re.I)
_TIME = re.compile(r'\b(?:сегодня|завтра|вчера|сейчас|на этой неделе|последн\w*|свеж\w*|актуальн\w*|текущ\w*|today|tomorrow|yesterday|now|current|latest|this week)\b', re.I)
_FACT = re.compile(r'\b(?:погод\w*|прогноз\w*|новост\w*|курс\w*|котировк\w*|цен\w*|стоимост\w*|результат\w*|расписани\w*|релиз\w*|верси\w*|weather|forecast|news|rates?|prices?|results?|scores?|schedule|releases?|versions?)\b', re.I)
_LOOKUP = re.compile(
    r'\b(?:найди(?:те)?|найти|поищи(?:те)?|поискать|дай(?:те)?|дать|пришли(?:те)?|прислать|скинь(?:те)?|подбери(?:те)?|find|send|give)\b.{0,80}'
    r'\b(?:ссылк\w*|сайт\w*|источник\w*|стать\w*|публикаци\w*|новост\w*|документаци\w*|links?|websites?|sources?|articles?|news|documentation)\b'
    r'|\b(?:официальн\w*\s+(?:сайт\w*|страниц\w*)|official\s+(?:website|site|page)|где\s+(?:скачать|купить))\b', re.I | re.S)
_CHANGING = re.compile(r'\b(?:погод[аыуеой]*|прогноз\s+погоды|курс\s+(?:доллара|евро|рубля|юаня|биткоина|валют\w*)|новости\s+(?:о\s+|из\s+|в\s+)?\w+|weather\s+(?:in|for)|exchange\s+rate)\b', re.I)
_LOCAL = re.compile(r'^\s*(?:напиши|придумай|сочини|переведи|перефразируй|отредактируй|сократи|объясни\s+понятие|write|draft|translate|rewrite|summarize)\b|\b(?:без\s+(?:(?:веб[- ]?)?поиска|интернета)|не\s+(?:ищи|гугли)|(?:do not|don.t)\s+search|without\s+(?:web\s+)?search)\b', re.I)


def search_hint(prompt):
    """Resolve obvious cases without inference; let the model decide the rest."""
    if _LOCAL.search(prompt):
        return False
    if (_EXPLICIT.search(prompt) or _LOOKUP.search(prompt) or _CHANGING.search(prompt)
            or (_TIME.search(prompt) and _FACT.search(prompt))):
        return True
    return None


class SearchError(Exception):
    def __init__(self, state=None):
        super().__init__(LABELS[state] if state else 'Поиск не нашёл результатов. Уточните запрос или отключите Search.')
        self.state = state


def status():
    global _state
    if not settings.BRAVE_SEARCH_API_KEY:
        return 'unconfigured'
    with _lock:
        state, expires = _state
        if monotonic() < expires:
            return state
        try:
            # Reachability only: no API key, search query, or quota spent on polling.
            response = httpx.head(API_ORIGIN, timeout=2)
            state = 'unavailable' if response.status_code >= 500 else 'ready'
        except (httpx.ConnectError, httpx.ConnectTimeout):
            state = 'offline'
        except httpx.HTTPError:
            state = 'unavailable'
        _state = (state, monotonic() + 8)
        return state


def _remember(state, seconds):
    global _state
    with _lock:
        _state = (state, monotonic() + seconds)


def _clean(value, limit):
    return ' '.join(strip_tags(value[:4096]).split())[:limit] if isinstance(value, str) else ''


def _safe_url(url):
    if not isinstance(url, str) or len(url) > 2048 or any(ord(char) <= 32 or char == '\\' for char in url):
        return False
    try:
        parsed = urlsplit(url)
        return parsed.scheme in {'http', 'https'} and bool(parsed.hostname) and parsed.username is None and parsed.password is None
    except ValueError:
        return False


def search(prompt):
    if not settings.BRAVE_SEARCH_API_KEY:
        raise SearchError('unconfigured')
    query = ' '.join(prompt.split()[:50])[:400]
    try:
        response = httpx.get(API, params={'q': query, 'count': 3, 'text_decorations': 'false'},
                             headers={'Accept': 'application/json', 'X-Subscription-Token': settings.BRAVE_SEARCH_API_KEY},
                             timeout=5)
        response.raise_for_status()
        data = response.json()
        rows = data.get('web', {}).get('results', [])
        if not isinstance(rows, list):
            raise ValueError('Invalid Brave response')
    except (httpx.ConnectError, httpx.ConnectTimeout):
        state = 'offline'
    except httpx.HTTPStatusError as exc:
        state = {401: 'credentials', 403: 'credentials', 429: 'limited'}.get(exc.response.status_code, 'unavailable')
    except (httpx.HTTPError, AttributeError, ValueError):
        state = 'unavailable'
    else:
        sources = []
        seen = set()
        for row in rows[:3]:
            if not isinstance(row, dict):
                continue
            url = row.get('url')
            if _safe_url(url) and url not in seen:
                seen.add(url)
                sources.append({'url': url, 'title': _clean(row.get('title'), 80) or urlsplit(url).hostname,
                                'snippet': _clean(row.get('description'), 140)})
        _remember('ready', 8)
        if not sources:
            raise SearchError()
        return sources
    _remember(state, 60 if state in {'credentials', 'limited'} else 8)
    raise SearchError(state)


def model_context(sources):
    return json.dumps([{'id': i, 'title': source['title'], 'snippet': source['snippet']}
                       for i, source in enumerate(sources, 1)], ensure_ascii=False)
