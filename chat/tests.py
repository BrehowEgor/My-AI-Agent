from unittest.mock import ANY, patch
from contextlib import nullcontext
from io import BytesIO
from ipaddress import ip_address
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from langchain_core.messages import ToolMessage

from .agent import workspace_tools
from .inference import ModelUnavailable
from .model_catalog import DEFAULT_MODEL, MODEL_FILES, LocalModel, available_models
from .model_profiles import ModelProfile
from .models import AgentText, Chat, ChatAttachment, DailyUsage, DemoPurchase, Message, Plan, SavedPaymentMethod, Subscription, YooPayment
from . import web_search, yookassa


def write_gguf(path):
    def text(value):
        value = value.encode()
        return struct.pack('<Q', len(value)) + value

    path.write_bytes(struct.pack('<4sIQQ', b'GGUF', 3, 1, 2)
                     + text('general.architecture') + struct.pack('<I', 8) + text('llama')
                     + text('llama.block_count') + struct.pack('<II', 4, 12))


class ModelDiscoveryTests(TestCase):
    @patch('chat.views.generate', return_value='New reply')
    def test_discovers_new_model_without_restart_and_falls_back_after_removal(self, generate):
        with TemporaryDirectory() as temp, self.settings(NIRS_DIR=Path(temp)):
            self.assertContains(self.client.get('/'), 'Модели не найдены')
            models = Path(temp) / 'models'
            models.mkdir()
            (models / 'broken.gguf').write_bytes(b'GGUF')
            write_gguf(models / 'mmproj-test.gguf')
            write_gguf(models / 'shard-00001-of-00002.gguf')
            model = models / 'New-Model.GGUF'
            write_gguf(model)
            (key, info), = available_models().items()
            self.assertEqual(info.layers, 13)
            self.assertFalse(info.thinking)
            self.assertFalse(info.tools)
            self.assertEqual(self.client.get('/').context['selected_model'], key)
            response = self.client.post('/', {'prompt': 'Hello', 'model': key, 'thinking': '1'}, follow=True)
            self.assertContains(response, 'New reply')
            self.assertEqual(generate.call_args.kwargs['model_id'], key)
            self.assertFalse(generate.call_args.kwargs.get('thinking', False))
            write_gguf(models / MODEL_FILES[DEFAULT_MODEL])
            model.unlink()
            self.assertEqual(self.client.get('/').context['selected_model'], DEFAULT_MODEL)


class PreviewFixture(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.enterContext(self.settings(NIRS_DIR=root))
        (root / 'models').mkdir()
        for filename in MODEL_FILES.values():
            write_gguf(root / 'models' / filename)
        self.user = get_user_model().objects.create_user('reader', password='Crane-harbor-957!')


class SearchConversationTests(PreviewFixture):
    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.views.web_search.search')
    @patch('chat.views.needs_web_search')
    @patch('chat.views.generate', return_value='Локальный ответ')
    def test_followup_uses_last_question_locally_even_with_search_enabled(self, generate, route, search):
        settings_url = reverse('search_settings')
        for authenticated in (False, True):
            with self.subTest(authenticated=authenticated):
                client = Client()
                if authenticated:
                    client.force_login(self.user)
                question = 'Почему небо голубое?'
                followup = 'Ответь на предыдущий вопрос'
                url = client.post('/', {'prompt': question}).url
                client.post(settings_url, {'automatic': 'on'})
                client.post(url, {'prompt': followup}, follow=True)
                self.assertEqual(generate.call_args.kwargs['previous_question'], question)
                client.post(url, {'prompt': followup, 'search': '1'}, follow=True)
                self.assertEqual(generate.call_args.kwargs['previous_question'], question)
                self.assertNotIn('search_context', generate.call_args.kwargs)
        route.assert_not_called()
        search.assert_not_called()

    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.views.web_search.search', return_value=[{'title': 'Курс', 'url': 'https://example.org/rate', 'snippet': 'Данные'}])
    @patch('chat.views.generate', return_value='Ответ')
    def test_guest_consent_controls_automatic_search_but_not_manual_search(self, generate, search):
        url = reverse('search_settings')
        prompt = {'prompt': 'Какой курс доллара сегодня?'}
        self.assertContains(self.client.get('/'), 'Разрешить автопоиск?')
        self.client.post('/', prompt)
        search.assert_not_called()
        self.client.post(url, {'automatic': 'off'})
        self.assertNotContains(self.client.get('/'), 'Разрешить автопоиск?')
        self.client.post('/', prompt)
        search.assert_not_called()
        self.client.post('/', {**prompt, 'search': '1'})
        search.assert_called_once_with(prompt['prompt'])
        search.reset_mock()
        self.client.post(url, {'automatic': 'on'})
        self.client.post('/', {'prompt': 'Придумай рассказ про погоду сегодня'})
        self.client.post('/', {**prompt, 'attachment': SimpleUploadedFile('local.txt', b'Private')})
        search.assert_not_called()
        page = self.client.post('/', prompt, follow=True)
        search.assert_called_once_with(prompt['prompt'])
        self.assertContains(page, 'https://example.org/rate')
        self.assertContains(page, 'Автопоиск: вкл.')
        self.assertIn('search_context', generate.call_args.kwargs)

    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.views.web_search.search', return_value=[{'title': 'Источник', 'url': 'https://example.org/proof', 'snippet': 'Обзор доказательства'}])
    @patch('chat.views.needs_web_search', side_effect=[False, True])
    @patch('chat.views.generate', return_value='Математический ответ')
    def test_search_permission_allows_local_reasoning_or_web_assistance(self, generate, route, search):
        prompt = 'Докажи гипотезу Пуанкаре.'
        page = self.client.post('/', {'prompt': prompt, 'search': '1'}, follow=True)
        self.assertContains(page, 'Математический ответ')
        search.assert_not_called()
        self.assertNotIn('search_context', generate.call_args.kwargs)
        self.assertEqual(route.call_args.args, (prompt,))
        page = self.client.post('/', {'prompt': prompt, 'search': '1'}, follow=True)
        search.assert_called_once_with(prompt)
        self.assertIn('Обзор доказательства', generate.call_args.kwargs['search_context'])
        self.assertContains(page, 'https://example.org/proof')

    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.web_search._state', ('ready', 0))
    @patch('chat.web_search.httpx.get', side_effect=httpx.ConnectError('offline'))
    @patch('chat.views.generate', return_value='Локальный ответ')
    def test_account_opt_in_persists_and_falls_back_offline(self, generate, api):
        self.client.force_login(self.user)
        self.client.post(reverse('search_settings'), {'automatic': 'on'})
        other_session = Client()
        other_session.force_login(self.user)
        page = other_session.post('/', {'prompt': 'Актуальные новости'}, follow=True)
        self.assertContains(page, 'Автопоиск не выполнен: Нет сети')
        self.assertContains(page, 'Локальный ответ')
        api.assert_called_once()
        self.assertNotIn('search_context', generate.call_args.kwargs)

    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.web_search._state', ('offline', float('inf')))
    @patch('chat.web_search.httpx.get')
    @patch('chat.views.generate', return_value='Вот источник [1]')
    def test_automatic_link_request_calls_brave_even_with_stale_offline_status(self, generate, api):
        api.return_value = httpx.Response(200, request=httpx.Request('GET', web_search.API), json={
            'web': {'results': [{'title': 'Django', 'url': 'https://www.djangoproject.com/'}]},
        })
        self.client.post(reverse('search_settings'), {'automatic': 'on'})
        query = 'Можешь дать ссылку на документацию Django?'
        page = self.client.post('/', {'prompt': query}, follow=True)
        api.assert_called_once()
        self.assertEqual(api.call_args.args[0], web_search.API)
        self.assertEqual(api.call_args.kwargs['params']['q'], query)
        self.assertIn('search_context', generate.call_args.kwargs)
        self.assertContains(page, 'https://www.djangoproject.com/')

    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.web_search._state', ('ready', 0))
    @patch('chat.web_search.httpx.get')
    @patch('chat.views.generate', return_value='Ответ [1]')
    def test_search_is_opt_in_and_sends_only_current_question(self, generate, api):
        self.client.force_login(self.user)
        self.client.post('/', {'prompt': 'Приватная история'})
        api.assert_not_called()
        chat = Chat.objects.get(user=self.user)
        api.return_value = httpx.Response(200, request=httpx.Request('GET', web_search.API), json={
            'web': {'results': [{'title': 'Документация', 'url': 'https://example.org/doc', 'description': '<b>Выдержка</b>'},
                                {'title': 'Bad', 'url': 'javascript:alert(1)'}]},
        })
        url = reverse('conversation', args=[chat.pk])
        page = self.client.post(url, {'prompt': 'Поищи документацию Django', 'search': '1',
                                     'attachment': SimpleUploadedFile('local.txt', b'Private attachment')}, follow=True)
        self.assertEqual(api.call_args.kwargs['params']['q'], 'Поищи документацию Django')
        self.assertIn('Выдержка', generate.call_args.kwargs['search_context'])
        self.assertIn('Private attachment', generate.call_args.args[1])
        self.assertContains(page, 'https://example.org/doc')
        self.assertNotContains(page, 'javascript:alert(1)')
        self.assertEqual(chat.entries.last().search_sources[0]['title'], 'Документация')

    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.web_search._state', ('ready', 0))
    @patch('chat.web_search.httpx.get', side_effect=httpx.ConnectError('offline'))
    @patch('chat.views.generate', return_value='Локальный ответ')
    def test_manual_search_disconnect_falls_back_with_notice(self, generate, api):
        response = self.client.post('/', {'prompt': 'Поищи информацию', 'search': '1'}, follow=True)
        self.assertContains(response, 'Веб-поиск не выполнен: Нет сети')
        self.assertContains(response, 'Локальный ответ')
        self.assertEqual(self.client.get(reverse('search_status')).json()['state'], 'offline')
        self.assertNotIn('search_context', generate.call_args.kwargs)


class SearchStatusTests(TestCase):
    @override_settings(BRAVE_SEARCH_API_KEY='fake-key')
    @patch('chat.web_search._state', ('ready', 0))
    @patch('chat.web_search.monotonic', side_effect=[100, 100, 109, 109])
    @patch('chat.web_search.httpx.head', side_effect=[httpx.ConnectError('offline'), httpx.Response(404)])
    def test_status_recovers_after_probe_cache_expires(self, probe, clock):
        url = reverse('search_status')
        self.assertEqual(self.client.get(url).json(), {'state': 'offline', 'label': 'Нет сети'})
        self.assertEqual(self.client.get(url).json()['state'], 'ready')

    @override_settings(BRAVE_SEARCH_API_KEY='')
    @patch('chat.web_search.httpx.head')
    def test_unconfigured_status_performs_no_network_request(self, probe):
        self.assertEqual(self.client.get(reverse('search_status')).json()['state'], 'unconfigured')
        probe.assert_not_called()


class PreviewTests(PreviewFixture):

    @patch('chat.views.generate', return_value='Ответ')
    def test_home_resumes_selected_chat_until_new_chat_is_requested(self, generate):
        self.client.force_login(self.user)
        old = Chat.objects.create(user=self.user, title='Старый чат')
        self.assertIsNone(self.client.get('/').context['chat'])
        created = self.client.post('/', {'prompt': 'Новый вопрос'})
        self.assertRedirects(self.client.get('/'), created.url)
        self.client.get(reverse('search_settings'))
        self.assertRedirects(self.client.post(reverse('search_settings'), {'automatic': 'off', 'from_chat': '1'}), '/', fetch_redirect_response=False)
        self.assertRedirects(self.client.get('/'), created.url)
        old_url = reverse('conversation', args=[old.pk])
        self.client.get(old_url)
        self.client.get(reverse('plans'))
        self.assertRedirects(self.client.get('/'), old_url)
        self.assertRedirects(self.client.post(reverse('new_chat')), '/')
        self.assertIsNone(self.client.get('/').context['chat'])
        self.assertEqual(Chat.objects.filter(user=self.user).count(), 2)

    @patch('chat.views.generate', return_value='OK')
    def test_deepthink_only_for_supported_models_and_on_request(self, generate):
        cases = [(LocalModel.QWEN35, '1', True), (LocalModel.SMALL, '1', True),
                 (LocalModel.QWEN3, '1', False), (LocalModel.SMALL, '0', False)]
        for model, value, expected in cases:
            with self.subTest(model=model, value=value):
                result = self.client.post('/', {'prompt': 'Hello', 'model': model, 'thinking': value})
                self.assertEqual(result.status_code, 302)
                self.assertEqual(generate.call_args.kwargs.get('thinking', False), expected)

    @patch('chat.views.generate', return_value='Attachment reply')
    def test_guest_text_attachment_and_context(self, generate):
        upload = SimpleUploadedFile('sample.txt', b'Meet by the lighthouse.')
        page = self.client.post('/', {'prompt': 'Read it', 'attachment': upload}, follow=True)
        self.assertContains(page, 'sample.txt')
        self.assertNotContains(page, '<h1 class="chat-title">')
        self.assertIn('Meet by the lighthouse.', generate.call_args.args[1])
        item = ChatAttachment.objects.get()
        self.assertEqual(AgentText.objects.get().text, 'Meet by the lighthouse.')
        url = reverse('attachment_content', args=[item.pk])
        self.assertEqual(self.client.get(url).content, b'Meet by the lighthouse.')
        self.assertEqual(Client().get(url).status_code, 404)
        self.client.post('/', {'prompt': 'And then?'})
        self.assertIn('Meet by the lighthouse.', generate.call_args.args[0][0][0])

    @patch('chat.attachments._ocr', return_value='')
    @patch('chat.views.generate', return_value='Image reply')
    def test_image_preview_and_attachment_only(self, generate, _ocr):
        from PIL import Image

        data = BytesIO()
        Image.new('RGB', (12, 12), 'red').save(data, 'PNG')
        self.client.force_login(self.user)
        page = self.client.post('/', {'attachment': SimpleUploadedFile('photo.png', data.getvalue())}, follow=True)
        self.assertContains(page, 'photo.jpg')
        item = ChatAttachment.objects.get()
        url = reverse('attachment_content', args=[item.pk])
        response = self.client.get(url)
        self.assertEqual(response['Content-Type'], 'image/jpeg')
        self.assertTrue(response['Content-Disposition'].startswith('inline'))
        self.assertEqual(Client().get(url).status_code, 404)
        generate.assert_called_once()

    @patch('chat.views.generate')
    def test_model_preload_does_not_generate(self, generate):
        with patch('chat.views.inference') as manager:
            manager.device = 'GPU'
            manager.session.return_value = nullcontext()
            result = self.client.post(reverse('preload_model'), {'model': LocalModel.SMALL})
            self.assertEqual(result.json(), {'model': LocalModel.SMALL, 'device': 'GPU'})
            manager.session.assert_called_once_with(LocalModel.SMALL)
            self.assertEqual(self.client.post(reverse('preload_model'), {'model': 'bad'}).status_code, 400)
        generate.assert_not_called()

    @patch('chat.views.generate')
    def test_async_chat_reports_steps_and_applies_same_profile_as_preload(self, generate):
        def finish(*args, **kwargs):
            self.assertEqual(kwargs['profile'], ModelProfile(8192, 4, 1))
            kwargs['progress']('Генерация ответа')
            return 'Ready'

        generate.side_effect = finish
        self.client.get('/')
        run = str(uuid4())
        profile = {'model': LocalModel.SMALL, 'context': 8192, 'gpu_layers': 4, 'threads': 1}
        with patch('chat.views.inference') as manager:
            manager.device = 'GPU'
            manager.active_layers = 4
            manager.session.return_value = nullcontext()
            self.assertEqual(self.client.post(reverse('preload_model'), profile).json()['gpu_layers'], 4)
            manager.session.assert_called_once_with(LocalModel.SMALL, ModelProfile(8192, 4, 1))
            self.assertEqual(self.client.post(reverse('preload_model'), dict(profile, gpu_layers=90)).status_code, 400)
        result = self.client.post('/', {**profile, 'prompt': 'Hello', 'run_id': run}, headers={'X-Chat-Async': '1'})
        steps = ['Подготовка контекста', 'Генерация ответа', 'Ответ сохранён']
        self.assertEqual(result.json(), {'url': '/', 'steps': steps})
        path = reverse('generation_progress')
        self.assertEqual(self.client.get(path, {'run_id': run}).json()['steps'], steps)
        self.assertEqual(Client().get(path, {'run_id': run}).json()['steps'], [])
        page = self.client.get('/')
        self.assertContains(page, 'Ready')
        self.assertContains(page, 'data-copy-message', count=2)
        self.assertContains(page, 'rows="1"')
        sidebar, history = page.content.decode().split('</aside>', 1)
        self.assertNotIn('data-model-status', sidebar)
        self.assertIn('data-model-status', history)
        self.assertIn('aria-label="Отправить сообщение"', history)
        self.assertNotIn('Генерация ответа', sidebar)
        self.assertLess(history.index('Генерация ответа'), history.index('Ready'))

    def test_registration_login_and_logout(self):
        self.assertContains(self.client.get('/'), 'AI-Agent')
        self.assertContains(self.client.get('/login/'), 'Войти в аккаунт')
        self.assertRedirects(self.client.post('/register/', {'username': 'tester', 'password1': 'Orange-stars-432!',
                                                             'password2': 'Orange-stars-432!'}), '/')
        self.assertRedirects(self.client.post('/logout/'), '/')
        self.assertRedirects(self.client.post('/login/', {'username': 'tester', 'password': 'Orange-stars-432!'}), '/')

    @patch('chat.views.generate', return_value='Ответ Qwen')
    def test_generation_history_and_isolation(self, generate):
        self.client.force_login(self.user)
        first = self.client.post('/', {'prompt': 'Привет'})
        chat = Chat.objects.get(user=self.user)
        url = reverse('conversation', args=[chat.pk])
        self.assertRedirects(first, url)
        self.client.post(url, {'prompt': 'Продолжай'})
        generate.assert_called_with([('Привет', 'Ответ Qwen')], 'Продолжай', model_id=DEFAULT_MODEL, detailed=False, workspace=f'user:{self.user.pk}')
        self.assertContains(self.client.get(url), 'Ответ Qwen', count=2)
        self.assertEqual(Message.objects.count(), 4)
        other = get_user_model().objects.create_user('another')
        self.client.force_login(other)
        self.assertNotContains(self.client.get('/'), 'Привет')
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post(reverse('delete_chat', args=[chat.pk])).status_code, 404)

    @patch('chat.views.generate', return_value='Ответ Qwen')
    def test_demo_plan(self, generate):
        self.client.force_login(self.user)
        self.assertContains(self.client.get('/plans/'), 'Выбрать тариф', count=2)
        self.assertContains(self.client.get('/plans/'), 'Безлимитные ответы', count=3)
        checkout = reverse('checkout', args=[Plan.PLUS])
        self.assertRedirects(self.client.post(checkout), checkout)
        self.assertFalse(DemoPurchase.objects.exists())
        self.assertRedirects(self.client.post('/plans/payment/', {'method': 'invalid', 'plan': Plan.PLUS}), checkout)
        self.assertEqual(Subscription.objects.get(user=self.user).demo_method, '')
        self.assertRedirects(self.client.post('/plans/payment/', {'method': 'card', 'plan': Plan.PLUS}), checkout)
        self.assertContains(self.client.get(checkout), '4242')
        self.assertRedirects(self.client.post(checkout), '/plans/')
        self.assertEqual(Subscription.objects.get(user=self.user).plan, Plan.PLUS)
        self.assertEqual(DemoPurchase.objects.get().amount, 299)
        self.assertContains(self.client.get('/plans/'), 'Списание: 0 ₽')
        self.assertRedirects(self.client.post(checkout), checkout)
        self.assertEqual(DemoPurchase.objects.count(), 1)
        self.assertEqual(self.client.post('/', {'prompt': 'Привет'}).status_code, 302)
        generate.assert_called_once()

    @patch('chat.views.generate', side_effect=RuntimeError('offline'))
    def test_failed_generation_does_not_save_chat(self, generate):
        self.client.force_login(self.user)
        with self.assertLogs('chat.views', level='ERROR'):
            self.assertContains(self.client.post('/', {'prompt': 'Сохрани ввод'}), 'Не удалось получить ответ AI-Agent')
        self.assertFalse(Chat.objects.exists())

    @patch('chat.views.generate', return_value='Гостевой ответ')
    def test_guest_context_clear_and_unlimited_generation(self, generate):
        self.assertContains(self.client.get('/'), 'ГОСТЕВОЙ РЕЖИМ')
        self.assertContains(self.client.get('/plans/'), 'AI-Agent')
        self.assertRedirects(self.client.get('/plans/checkout/plus/'), '/login/?next=/plans/checkout/plus/')
        for i in range(6):
            self.assertRedirects(self.client.post('/', {'prompt': f'Запрос {i}'}), '/')
        self.assertEqual(len(generate.call_args.args[0]), 5)
        self.assertContains(self.client.get('/'), 'Гостевой ответ', count=6)
        self.assertNotContains(Client().get('/'), 'Гостевой ответ')
        self.assertRedirects(self.client.post('/guest/clear/'), '/')
        self.assertNotContains(self.client.get('/'), 'Гостевой ответ')
        self.assertRedirects(self.client.post('/', {'prompt': 'Ещё'}), '/')
        self.assertEqual(generate.call_count, 7)
        self.assertFalse(Chat.objects.exists())

    @patch('chat.views.generate', return_value='Ответ без квоты')
    def test_all_plans_ignore_legacy_counters(self, generate):
        self.client.force_login(self.user)
        usage = DailyUsage.objects.create(user=self.user, day=timezone.localdate(), count=200)
        for plan in Plan:
            with self.subTest(plan=plan):
                Subscription.objects.update_or_create(user=self.user, defaults={'plan': plan})
                page = self.client.get('/', follow=True)
                self.assertContains(page, f'<span class="pill">{plan.label}</span>', html=True)
                self.assertNotContains(page, 'Безлимитные ответы')
                self.assertEqual(self.client.post(page.request['PATH_INFO'], {'prompt': 'Ещё'}).status_code, 302)
        usage.refresh_from_db()
        self.assertEqual(usage.count, 200)
        self.assertEqual(generate.call_count, 3)

    @patch('chat.views.generate', return_value='Развёрнутый текст')
    def test_paid_features_are_checked_server_side(self, generate):
        self.client.force_login(self.user)
        self.client.post('/', {'prompt': 'Тема', 'mode': 'detailed'})
        generate.assert_called_with([], 'Тема', model_id=DEFAULT_MODEL, detailed=False, workspace=f'user:{self.user.pk}')
        chat = Chat.objects.get(user=self.user)
        export = reverse('export_chat', args=[chat.pk])
        self.assertEqual(self.client.get(export).status_code, 403)
        subscription = Subscription.objects.create(user=self.user, plan=Plan.PLUS)
        download = self.client.get(export)
        self.assertContains(download, 'Развёрнутый текст')
        self.assertIn('attachment', download['Content-Disposition'])
        url = reverse('conversation', args=[chat.pk])
        self.assertNotContains(self.client.get(url), 'Развёрнутый ответ')
        subscription.plan = Plan.PRO
        subscription.save()
        self.assertContains(self.client.get(url), 'Развёрнутый ответ')
        self.client.post(url, {'prompt': 'Подробнее', 'mode': 'detailed'})
        generate.assert_called_with([('Тема', 'Развёрнутый текст')], 'Подробнее', model_id=DEFAULT_MODEL, detailed=True, workspace=f'user:{self.user.pk}')
        other = get_user_model().objects.create_user('paid-other')
        Subscription.objects.create(user=other, plan=Plan.PRO)
        self.client.force_login(other)
        self.assertEqual(self.client.get(export).status_code, 404)

    @patch('chat.views.generate', side_effect=['ОК', '7319', '7319'])
    def test_selected_model_changes_without_losing_account_history(self, generate):
        self.client.force_login(self.user)
        first = self.client.post('/', {'prompt': 'Запомни 7319', 'model': LocalModel.SMALL})
        url = first['Location']
        self.assertRedirects(self.client.post(url, {'prompt': 'Какой код?', 'model': LocalModel.QWEN3}), url)
        generate.assert_called_with([('Запомни 7319', 'ОК')], 'Какой код?', model_id=LocalModel.QWEN3, detailed=False, workspace=f'user:{self.user.pk}')
        self.assertRedirects(self.client.post(url, {'prompt': 'Повтори'}), url)
        self.assertEqual(generate.call_args.kwargs['model_id'], LocalModel.QWEN3)
        self.assertEqual(Chat.objects.get().model_id, LocalModel.QWEN3)
        self.assertEqual(list(Message.objects.filter(role=Message.Role.AI).values_list('model_id', flat=True)),
                         [LocalModel.SMALL, LocalModel.QWEN3, LocalModel.QWEN3])
        self.assertContains(self.client.get(url), 'AI-Agent · Qwen3 0.6B')

    @patch('chat.views.generate', return_value='Ответ')
    def test_chat_navigation_keeps_manually_loaded_model_and_profile(self, generate):
        self.client.force_login(self.user)
        urls = [reverse('conversation', args=[Chat.objects.create(user=self.user, title=str(saved), model_id=saved).pk])
                for saved in (LocalModel.QWEN35, LocalModel.QWEN3)]
        profile = {'context': 4096, 'gpu_layers': 0, 'threads': 2}
        with patch('chat.views.inference.session', return_value=nullcontext()) as start:
            self.assertEqual(self.client.post(reverse('preload_model'), {'model': LocalModel.SMALL, **profile}).status_code, 200)
            for url in urls:
                self.assertEqual(self.client.get(url).context['selected_model'], LocalModel.SMALL)
                self.client.post(url, {'prompt': 'Привет'})
                self.assertEqual(generate.call_args.kwargs['model_id'], LocalModel.SMALL)
                self.assertEqual(generate.call_args.kwargs['profile'], ModelProfile(**profile))
            self.client.post(reverse('new_chat'))
            self.assertEqual(self.client.get('/').context['selected_model'], LocalModel.SMALL)
            start.assert_called_once()

    @patch('chat.views.generate', return_value='Гостевой ответ')
    def test_guest_model_switch_preserves_context(self, generate):
        self.client.post('/', {'prompt': 'Привет', 'model': LocalModel.SMALL})
        workspace = generate.call_args.kwargs['workspace']
        self.client.post('/', {'prompt': 'Продолжай', 'model': LocalModel.QWEN35})
        generate.assert_called_with([('Привет', 'Гостевой ответ')], 'Продолжай', model_id=LocalModel.QWEN35, detailed=False, workspace=workspace)
        self.assertContains(self.client.get('/'), 'AI-Agent · Qwen3.5 4B')
        Client().post('/', {'prompt': 'Другой гость'})
        self.assertNotEqual(generate.call_args.kwargs['workspace'], workspace)

    @patch('chat.views.generate', side_effect=ModelUnavailable('missing weights'))
    def test_invalid_or_unavailable_model_never_falls_back_to_another_model(self, generate):
        self.assertContains(self.client.post('/', {'prompt': 'Привет', 'model': 'unknown'}), 'Выберите одну из доступных моделей')
        generate.assert_not_called()
        with self.assertLogs('chat.views', level='ERROR'):
            page = self.client.post('/', {'prompt': 'Продолжай', 'model': LocalModel.SMALL})
        self.assertContains(page, 'Не удалось загрузить Qwen3 0.6B')
        generate.assert_called_once_with([], 'Продолжай', model_id=LocalModel.SMALL, detailed=False, workspace=ANY)
        self.assertNotIn('guest_turns', self.client.session)


@override_settings(YOOKASSA_SHOP_ID='123456', YOOKASSA_SECRET_KEY='fake-test-only',
                   YOOKASSA_RETURN_ORIGIN='http://127.0.0.1:8000', YOOKASSA_TEST_MODE=True, YOOKASSA_SAVE_METHODS=True)
class YooKassaTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user('payer')
        self.client.force_login(self.user)

    @patch('chat.yookassa._request')
    def test_return_verifies_payment_and_duplicate_submission_does_not_charge(self, api):
        def result(order_id, status, amount='299.00'):
            return {'id': 'provider-123', 'status': status, 'paid': status == 'succeeded',
                    'amount': {'value': amount, 'currency': 'RUB'}, 'test': True,
                    'recipient': {'account_id': '123456'}, 'metadata': {'order_id': order_id},
                    'confirmation': {'confirmation_url': 'https://yoomoney.ru/checkout/example'},
                    'payment_method': {'type': 'bank_card', 'saved': True, 'id': 'method-123', 'card': {'last4': '1234'}}}

        def initial(method, **kwargs):
            self.assertEqual(method, 'POST')
            self.assertEqual(kwargs['headers']['Idempotence-Key'], kwargs['json']['metadata']['order_id'])
            return result(kwargs['json']['metadata']['order_id'], 'pending')

        api.side_effect = initial
        checkout = reverse('checkout', args=[Plan.PLUS])
        intent = self.client.get(checkout).context['payment_intent']
        payload = {'channel': 'yookassa', 'intent': intent}
        self.assertRedirects(self.client.post(checkout, payload), 'https://yoomoney.ru/checkout/example', fetch_redirect_response=False)
        order = YooPayment.objects.get()
        self.assertFalse(Subscription.objects.exists())
        url = reverse('payment_status', args=[order.pk])
        api.side_effect = None
        api.return_value = result(str(order.pk), 'succeeded', amount='1.00')
        self.client.get(url)
        self.assertFalse(Subscription.objects.exists())
        api.return_value = result(str(order.pk), 'succeeded')
        self.assertContains(self.client.get(url), 'ЮKassa подтвердила платёж')
        subscription = Subscription.objects.get(user=self.user)
        expiry = subscription.paid_until
        self.assertEqual(subscription.plan, Plan.PLUS)
        self.assertEqual(SavedPaymentMethod.objects.get().label, 'Карта •••• 1234')
        count = api.call_count
        self.assertRedirects(self.client.post(checkout, payload), url)
        self.assertEqual(api.call_count, count)
        subscription.refresh_from_db()
        self.assertEqual(subscription.paid_until, expiry)

    @override_settings(LOCAL_TEST_CARD=False)
    def test_local_entitlement_and_card_are_blocked_when_disabled(self):
        Subscription.objects.create(user=self.user, plan=Plan.PRO, demo_method='card')
        self.assertEqual(self.client.get('/plans/').context['active'], Plan.START)
        self.assertEqual(self.client.post(reverse('checkout', args=[Plan.PLUS])).status_code, 403)
        self.assertEqual(self.client.post(reverse('payment_method'), {'method': 'card'}).status_code, 403)

    @override_settings(LOCAL_TEST_CARD=True, DOCKER_LOCAL_TEST_CARD=True)
    @patch('chat.views.docker_gateway', return_value=ip_address('172.19.0.1'))
    def test_compose_test_card_only_trusts_local_host_through_bridge_gateway(self, gateway):
        local = {'HTTP_HOST': '127.0.0.1:8001', 'REMOTE_ADDR': '172.19.0.1'}
        self.assertContains(self.client.get(reverse('plans'), **local), '4242')
        self.assertEqual(self.client.post(reverse('payment_method'), {'method': 'card'}, **local).status_code, 302)
        self.assertEqual(self.client.post(reverse('payment_method'), {'method': 'card'},
                                         **dict(local, REMOTE_ADDR='172.19.0.2')).status_code, 403)
        self.assertEqual(self.client.post(reverse('payment_method'), {'method': 'card'},
                                         **dict(local, HTTP_X_FORWARDED_FOR='192.0.2.10')).status_code, 403)


class WorkspaceToolTests(TestCase):
    def setUp(self):
        tools, self.archive = workspace_tools('user:1', lambda text: 'summary: ' + text[:20])
        self.tools = {tool.name: tool for tool in tools}

    def invoke(self, name, **kwargs):
        return self.tools[name].invoke(kwargs)

    def test_create_read_edit_and_summarize(self):
        name = 'notes/todo.txt'
        self.assertIn('Создан', self.invoke('create_text_file', relative_path=name, content='first\nold\nlast'))
        self.assertIn('уже существует', self.invoke('create_text_file', relative_path=name, content='overwrite'))
        part = self.invoke('read_text_file', relative_path=name, start_line=2, max_lines=1)
        self.assertIn('old', part)
        self.assertNotIn('first', part)
        self.assertIn('изменён', self.invoke('replace_text_in_file', relative_path=name, old_text='old', new_text='new'))
        self.assertIn('first\nnew\nlast', self.invoke('summarize_text_file', relative_path='todo.txt'))

    def test_archive_ownership_and_file_boundaries(self):
        import re

        other, _ = workspace_tools('guest:other', lambda text: text)
        other = {tool.name: tool for tool in other}
        for path in ('../private.txt', 'C:\\private.txt', '/private.txt', 'secret.py'):
            self.assertIn('относительное имя', self.invoke('create_text_file', relative_path=path, content='test'))
        self.invoke('create_text_file', relative_path='private.txt', content='private')
        self.assertIn('не найден', other['read_text_file'].invoke({'relative_path': 'private.txt'}))
        message = self.archive(ToolMessage(content='0' * 1000 + 'tail', name='read_text_file', tool_call_id='id'))
        result_id = re.search(r'result_id=([0-9a-f]{32})', message.text)[1]
        self.assertEqual(message.tool_call_id, 'id')
        self.assertTrue(self.invoke('read_tool_result', result_id=result_id, start_char=1000).startswith('tail'))
        self.assertIn('не найден', other['read_tool_result'].invoke({'result_id': result_id}))
