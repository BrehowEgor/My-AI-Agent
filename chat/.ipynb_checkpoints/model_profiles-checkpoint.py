"""Validated llama.cpp parameters and advisory hardware estimates for the UI."""
from dataclasses import dataclass
from functools import lru_cache
import os
import subprocess

from django.conf import settings

from .model_catalog import MODEL_FILES, THINKING_MODELS, LocalModel

LAYER_COUNTS = {LocalModel.QWEN35: 33, LocalModel.QWEN3: 37, LocalModel.SMALL: 29}
KV_MIB_PER_1024 = {LocalModel.QWEN35: 32, LocalModel.QWEN3: 144, LocalModel.SMALL: 112}
MIN_CONTEXT, MAX_CONTEXT, CONTEXT_STEP = 2048, 32768, 1024
MAX_THREADS = max(1, min(32, os.cpu_count() or 4))


@dataclass(frozen=True)
class ModelProfile:
    context: int
    gpu_layers: int
    threads: int

    @classmethod
    def defaults(cls, model):
        def env_int(name, fallback):
            try:
                return int(os.environ.get(name, fallback))
            except ValueError:
                return fallback

        layers = env_int('NIRS_NGL', 99)
        layers = 99 if layers < 0 or layers >= LAYER_COUNTS[model] else layers
        context = min(MAX_CONTEXT, max(MIN_CONTEXT, env_int('NIRS_CTX', 4096)))
        return cls(context, layers, min(MAX_THREADS, max(1, (os.cpu_count() or 4) // 2)))

    @classmethod
    def parse(cls, model, data):
        if not any(key in data for key in ('context', 'gpu_layers', 'threads')):
            return None
        try:
            profile = cls(*(int(data[key]) for key in ('context', 'gpu_layers', 'threads')))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Укажите контекст, число GPU-слоёв и число потоков.') from exc
        if not MIN_CONTEXT <= profile.context <= MAX_CONTEXT or (
            profile.gpu_layers != 99 and not 0 <= profile.gpu_layers < LAYER_COUNTS[model]
        ) or not 1 <= profile.threads <= MAX_THREADS:
            raise ValueError('Настройки модели выходят за допустимые пределы.')
        return profile


@lru_cache(maxsize=1)
def gpu_memory():
    try:
        query = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=2, check=True,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return int(query.stdout.splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def model_controls():
    profiles = {}
    for model, filename in MODEL_FILES.items():
        default = ModelProfile.defaults(model)
        try:
            weights = round((settings.NIRS_DIR / 'models' / filename).stat().st_size / 2**20)
        except OSError:
            weights = None
        profiles[model] = {'layers': LAYER_COUNTS[model], 'weights': weights, 'kv': KV_MIB_PER_1024[model],
                           'context': default.context, 'gpu_layers': default.gpu_layers, 'threads': default.threads,
                           'thinking': model in THINKING_MODELS}
    return {'models': profiles, 'vram': gpu_memory(), 'minContext': MIN_CONTEXT, 'maxContext': MAX_CONTEXT,
            'contextStep': CONTEXT_STEP, 'maxThreads': MAX_THREADS}
