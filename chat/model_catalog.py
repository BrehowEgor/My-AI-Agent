from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import struct

from django.conf import settings
from django.db import models


class LocalModel(models.TextChoices):
    QWEN35 = 'qwen35-4b', 'Qwen3.5 4B'
    QWEN3 = 'qwen3-4b-instruct', 'Qwen3 4B Instruct 2507'
    SMALL = 'qwen3-06b', 'Qwen3 0.6B'


DEFAULT_MODEL = LocalModel.QWEN35
THINKING_MODELS = frozenset({LocalModel.QWEN35, LocalModel.SMALL})
MODEL_FILES = {
    LocalModel.QWEN35: 'Qwen3.5-4B-Q4_K_M.gguf',
    LocalModel.QWEN3: 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
    LocalModel.SMALL: 'Qwen3-0.6B-Q4_K_M.gguf',
}

KNOWN_PROFILES = {LocalModel.QWEN35: (33, 32), LocalModel.QWEN3: (37, 144), LocalModel.SMALL: (29, 112)}


@dataclass(frozen=True)
class ModelInfo:
    label: str
    path: Path
    size: int
    modified: int
    layers: int | None
    kv_mib: int | None
    thinking: bool
    tools: bool


_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


@lru_cache(maxsize=128)
def _metadata(path, size, modified):
    """Read only bounded GGUF metadata; never map the weight tensors."""
    limit = min(size, 64 * 1024**2)
    try:
        with path.open('rb') as stream:
            def take(count):
                if stream.tell() + count > limit:
                    raise ValueError('GGUF metadata exceeds limit')
                result = stream.read(count)
                if len(result) != count:
                    raise ValueError('Truncated GGUF')
                return result

            def scalar(fmt):
                return struct.unpack('<' + fmt, take(struct.calcsize(fmt)))[0]

            def skip(count):
                if stream.tell() + count > limit:
                    raise ValueError('Invalid GGUF offset')
                stream.seek(count, 1)

            def string(max_bytes):
                length = scalar('Q')
                if length > max_bytes:
                    raise ValueError('Invalid GGUF string length')
                return take(length).decode('utf-8', errors='replace')

            if take(4) != b'GGUF' or scalar('I') not in (2, 3) or not scalar('Q'):
                return None
            count = scalar('Q')
            if not 0 < count <= 16384:
                return None
            result = {}
            for _ in range(count):
                key = string(4096)
                kind = scalar('I')
                if kind in _SCALARS:
                    value = scalar(_SCALARS[kind])
                    if key.endswith('.block_count') or key == 'split.count':
                        result[key] = value
                elif kind == 8:
                    if key in {'general.name', 'general.architecture', 'tokenizer.chat_template'}:
                        result[key] = string(1024 * 1024)
                    else:
                        skip(scalar('Q'))
                elif kind == 9:
                    item_type, items = scalar('I'), scalar('Q')
                    if item_type in _SCALARS:
                        skip(struct.calcsize(_SCALARS[item_type]) * items)
                    elif item_type == 8 and items <= 1024 * 1024:
                        for _ in range(items):
                            skip(scalar('Q'))
                    else:
                        return None
                else:
                    return None
            return result
    except (OSError, ValueError, struct.error):
        return None


def available_models():
    known = {name.casefold(): model for model, name in MODEL_FILES.items()}
    found = {}
    try:
        root = (settings.NIRS_DIR / 'models').resolve()
        for path in sorted(root.iterdir(), key=lambda p: (p.name.casefold(), p.name)):
            name = path.name.casefold()
            if path.suffix.casefold() != '.gguf' or 'mmproj' in name or re.search(r'-\d{5}-of-\d{5}\.gguf$', name):
                continue
            try:
                if not path.is_file() or path.resolve().parent != root:
                    continue
                stat = path.stat()
            except (OSError, RuntimeError):
                continue
            data = _metadata(path, stat.st_size, stat.st_mtime_ns)
            if data is None or data.get('split.count', 1) > 1 or data.get('general.architecture') == 'clip':
                continue
            model = known.get(name)
            architecture = data.get('general.architecture', '')
            layers = data.get(architecture + '.block_count')
            layers = layers + 1 if type(layers) is int and 0 < layers < 1000 else None
            template = data.get('tokenizer.chat_template', '')
            key = model or 'gguf-' + sha256(path.name.encode('utf-8')).hexdigest()[:19]
            found[key] = ModelInfo(
                label=model.label if model else path.stem,
                path=path, size=stat.st_size, modified=stat.st_mtime_ns,
                layers=KNOWN_PROFILES[model][0] if model else layers,
                kv_mib=KNOWN_PROFILES[model][1] if model else None,
                thinking=model in THINKING_MODELS,
                tools=bool(model or re.search(r'\btools\b', template)),
            )
    except (OSError, RuntimeError):
        pass
    return dict(sorted(found.items(), key=lambda item: (item[0] != DEFAULT_MODEL, item[1].label.casefold())))
