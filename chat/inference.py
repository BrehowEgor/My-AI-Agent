"""Start at most one site-owned llama.cpp process at a time."""
import atexit
from contextlib import contextmanager
import os
import socket
import subprocess
from threading import RLock
import time

import httpx
from django.conf import settings

from .model_catalog import available_models
from .model_profiles import ModelProfile


class ModelUnavailable(RuntimeError):
    pass


def _free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class LocalInference:
    def __init__(self):
        self._lock = RLock()
        self._process = None
        self._model = None
        self._url = None
        self._profile = None
        self._file_signature = None
        self.device = None
        self.active_layers = None

    def close(self):
        with self._lock:
            process = self._process
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            self._process = self._model = self._url = None
            self._profile = None
            self._file_signature = None
            self.device = None
            self.active_layers = None

    @contextmanager
    def session(self, model, profile=None):
        # Do not let another request replace the model mid-generation/tool round.
        with self._lock:
            yield self._ensure(model, profile)

    def loaded_device(self, model):
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if self._model == model and self._process is not None and self._process.poll() is None:
                return self.device
        finally:
            self._lock.release()

    def _ensure(self, model, profile):
        info = available_models().get(model)
        if info is None:
            raise ModelUnavailable('Model is not in the local catalog')
        profile = profile or ModelProfile.defaults(info)
        signature = (info.path, info.size, info.modified)
        if (self._model == model and self._profile == profile and self._file_signature == signature and
                self._process is not None and self._process.poll() is None):
            return self._url
        exe = settings.LLAMA_SERVER_PATH
        weights = info.path
        if not exe.is_file() or not weights.is_file():
            raise ModelUnavailable(f'Missing executable or model: {exe}, {weights}')
        self.close()
        for gpu_layers in dict.fromkeys((profile.gpu_layers, 0)):
            port = _free_port()
            url = f'http://127.0.0.1:{port}/v1'
            try:
                with (settings.BASE_DIR / 'llama-preview.log').open('ab') as log:
                    log.write(f'\n[AI-Agent] {model}: {weights.name}, GPU layers={gpu_layers}, ctx={profile.context}, threads={profile.threads}, port={port}\n'.encode())
                    log.flush()
                    self._process = subprocess.Popen([
                        str(exe), '--model', str(weights), '--alias', str(model),
                        '--host', '127.0.0.1', '--port', str(port), '--jinja', '--no-webui',
                        '--ctx-size', str(profile.context), '--parallel', '1', '--n-gpu-layers', str(gpu_layers),
                        '--threads', str(profile.threads),
                    ], cwd=exe.parent, stdout=log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 120
                with httpx.Client(trust_env=False, timeout=1) as client:
                    while self._process.poll() is None and time.monotonic() < deadline:
                        if self._reports_model(client, url, model) and self._process.poll() is None:
                            self._model, self._url = model, url
                            self._profile = profile
                            self._file_signature = signature
                            self.active_layers = gpu_layers
                            self.device = 'GPU' if gpu_layers else 'CPU'
                            return url
                        time.sleep(.25)
            except OSError as exc:
                self.close()
                raise ModelUnavailable(f'Could not start llama.cpp: {exc}') from exc
            self.close()
        raise ModelUnavailable(f'Could not load {weights.name}; see llama-preview.log')

    @staticmethod
    def _reports_model(client, url, model):
        try:
            response = client.get(url + '/models')
            return response.is_success and any(row.get('id') == model for row in response.json()['data'])
        except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError):
            return False


inference = LocalInference()
atexit.register(inference.close)
