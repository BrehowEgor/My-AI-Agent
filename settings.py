import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', 'django-insecure-local-preview-only-not-for-deployment')
DEBUG = os.environ.get('DJANGO_DEBUG', '1') == '1'
ALLOWED_HOSTS = os.environ.get('DJANGO_ALLOWED_HOSTS', 'localhost,127.0.0.1,[::1]').split(',')
LOCAL_TEST_CARD = DEBUG and os.environ.get('AI_AGENT_TEST_CARD', '1') == '1'
DOCKER_LOCAL_TEST_CARD = os.environ.get('AI_AGENT_DOCKER_LOCAL_TEST_CARD', '0') == '1'
YOOKASSA_SHOP_ID = os.environ.get('YOOKASSA_SHOP_ID', '').strip()
YOOKASSA_SECRET_KEY = os.environ.get('YOOKASSA_SECRET_KEY', '').strip()
YOOKASSA_RETURN_ORIGIN = os.environ.get('YOOKASSA_RETURN_ORIGIN', 'http://127.0.0.1:8000').rstrip('/')
YOOKASSA_TEST_MODE = os.environ.get('YOOKASSA_TEST_MODE', '1') == '1'
YOOKASSA_SAVE_METHODS = os.environ.get('YOOKASSA_SAVE_METHODS', '0') == '1'
BRAVE_SEARCH_API_KEY = os.environ.get('BRAVE_SEARCH_API_KEY', '').strip()
INSTALLED_APPS = [
    'django.contrib.auth', 'django.contrib.contenttypes', 'django.contrib.sessions',
    'django.contrib.messages', 'django.contrib.staticfiles', 'chat',
]
MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]
ROOT_URLCONF = 'chat.urls'
TEMPLATES = [{
    'BACKEND': 'django.template.backends.django.DjangoTemplates',
    'OPTIONS': {
        # Read HTML on each render without restarting the local model server.
        'loaders': [
            'django.template.loaders.filesystem.Loader',
            'django.template.loaders.app_directories.Loader',
        ],
        'context_processors': [
            'django.template.context_processors.request',
            'django.contrib.auth.context_processors.auth',
            'django.contrib.messages.context_processors.messages',
        ],
    },
}]
DATABASES = {'default': {'ENGINE': 'django.db.backends.sqlite3',
                         'NAME': Path(os.environ.get('DJANGO_DB_PATH', BASE_DIR / 'db.sqlite3'))}}
AUTH_PASSWORD_VALIDATORS = [{'NAME': 'django.contrib.auth.password_validation.' + name} for name in (
    'UserAttributeSimilarityValidator', 'MinimumLengthValidator', 'CommonPasswordValidator', 'NumericPasswordValidator',
)]
LANGUAGE_CODE = 'ru'
TIME_ZONE = 'UTC'
USE_TZ = True
STATIC_URL = '/static/'
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'home'
LOGOUT_REDIRECT_URL = 'home'
NIRS_DIR = Path(os.environ.get('NIRS_DIR', BASE_DIR.parent.parent / 'NIRS')).resolve()
LLAMA_SERVER_PATH = Path(os.environ.get('LLAMA_SERVER_PATH', NIRS_DIR / 'llama' / (
    'llama-server.exe' if os.name == 'nt' else 'llama-server'))).resolve()
