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
