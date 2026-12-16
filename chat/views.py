from dataclasses import asdict
from functools import lru_cache
import logging
from ipaddress import ip_address
from pathlib import Path
import json
from threading import Lock
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from openai import APITimeoutError

from django.contrib import messages
from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.core import signing
from django.db import transaction
from django.http import Http404, HttpResponse, HttpResponseForbidden, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods, require_POST
from django.utils.http import content_disposition_header

from .agent import generate, needs_web_search, refers_to_previous_question
from .attachments import model_input_for, parse_upload
from .inference import ModelUnavailable, inference
from .model_catalog import DEFAULT_MODEL, LocalModel, available_models
from .model_profiles import ModelProfile, model_controls
from .models import AgentText, Chat, ChatAttachment, DemoMethod, DemoPurchase, Message, Plan, PLAN_PRICES, SavedPaymentMethod, SearchPreference, Subscription, YooPayment
from . import web_search, yookassa
from .progress import events_for, key_for, record

log = logging.getLogger(__name__)
# The bundled llama.cpp starts with one inference slot; the preview runs in one process.
generation_slot = Lock()
MAX_PROMPT_BYTES = 2300
GUEST_HISTORY = 8


def register(request):
    if request.user.is_authenticated:
        return redirect('home')
    form = UserCreationForm(request.POST if request.method == 'POST' else None)
    if request.method == 'POST' and form.is_valid():
        login(request, form.save())
        return redirect('home')
    return render(request, 'chat/auth.html', {'form': form, 'signup': True})


@lru_cache(maxsize=1)
def docker_gateway():
    """The loopback-only Compose port appears as the bridge gateway in Django."""
    try:
        for line in Path('/proc/net/route').read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) >= 4 and fields[1] == '00000000' and int(fields[3], 16) & 2:
                return ip_address(bytes.fromhex(fields[2])[::-1])
    except (OSError, ValueError):
        return None
    return None


def test_card_allowed(request):
    if not settings.LOCAL_TEST_CARD or request.META.get('HTTP_X_FORWARDED_FOR') or request.META.get('HTTP_FORWARDED'):
        return False
    try:
        host = urlsplit('//' + request.get_host()).hostname
        address = ip_address(request.META.get('REMOTE_ADDR', ''))
        if host not in {'localhost', '127.0.0.1', '::1', 'testserver'}:
            return False
        return address.is_loopback or (settings.DOCKER_LOCAL_TEST_CARD and host != 'testserver'
                                      and address.is_private and address == docker_gateway())
    except ValueError:
        return False


def active_plan(subscription, allow_test):
    if not subscription:
        return Plan.START
    if subscription.paid_until is not None:
        if subscription.paid_until > timezone.now() and (not subscription.paid_test or settings.YOOKASSA_TEST_MODE):
            return subscription.plan
        return Plan.START
    return subscription.plan if allow_test else Plan.START


def current_plan(request):
    return active_plan(Subscription.objects.filter(user=request.user).first(), test_card_allowed(request))


def automatic_search_preference(request):
    if request.user.is_authenticated:
        return SearchPreference.objects.filter(user=request.user).values_list('automatic', flat=True).first()
    return request.session.get('automatic_search')


def remember_model(request, model, profile):
    selection = {'model': model, 'profile': asdict(profile) if profile is not None else {}}
    if request.session.get('model_selection') != selection:
        request.session['model_selection'] = selection


@require_http_methods(['GET', 'POST'])
def search_settings(request):
    if request.method == 'POST':
        choice = request.POST.get('automatic')
        if choice not in {'on', 'off'}:
            return HttpResponse(status=400)
        enabled = choice == 'on'
        if request.user.is_authenticated:
            SearchPreference.objects.update_or_create(user=request.user, defaults={'automatic': enabled})
        else:
            request.session['automatic_search'] = enabled
        messages.success(request, 'Автопоиск включён.' if enabled else 'Автопоиск выключен. Search можно включать вручную.')
        return redirect('home' if request.POST.get('from_chat') == '1' else 'search_settings')
    return render(request, 'chat/search_settings.html', {
        'automatic_search': automatic_search_preference(request), 'search_configured': bool(settings.BRAVE_SEARCH_API_KEY),
    })


@require_http_methods(['GET', 'POST'])
def conversation(request, chat_id=None):
    guest = not request.user.is_authenticated
    if guest and chat_id is not None:
        raise Http404
    owned = Chat.objects.none() if guest else Chat.objects.filter(user=request.user)
    if not guest and chat_id is None and request.method == 'GET':
        active_id = request.session.get('active_chat_id')
        if active_id is not None:
            if not owned.filter(pk=active_id).exists():
                active_id = owned.values_list('pk', flat=True).first()
                if active_id is None:
                    request.session.pop('active_chat_id', None)
                else:
                    request.session['active_chat_id'] = active_id
            if active_id is not None:
                return redirect('conversation', chat_id=active_id)
    chat = get_object_or_404(owned, pk=chat_id) if chat_id is not None else None
    if chat and request.method == 'GET' and request.session.get('active_chat_id') != chat.pk:
        request.session['active_chat_id'] = chat.pk
    prompt = ''
    error = ''
    automatic_search = automatic_search_preference(request)
    plan = None if guest else current_plan(request)
    guest_turns = request.session.get('guest_turns', []) if guest else []
    catalog = available_models()
    selection = request.session.get('model_selection', {})
    selected_model = selection.get('model', request.session.get('guest_model', DEFAULT_MODEL) if guest else DEFAULT_MODEL)
    if selected_model not in catalog:
        selected_model = next(iter(catalog), '')
    detailed_allowed = plan == Plan.PRO
    detailed = detailed_allowed and request.POST.get('mode') == 'detailed'
    async_chat = request.headers.get('X-Chat-Async') == '1'
    run_key = key_for(request, request.POST.get('run_id')) if async_chat else None

    def report(step):
        record(run_key, step)

    def complete(destination):
        report('Ответ сохранён')
        return JsonResponse({'url': destination.url, 'steps': events_for(run_key)}) if async_chat else destination

    if request.method == 'POST':
        prompt = request.POST.get('prompt', '').strip()
        upload = request.FILES.get('attachment')
        wants_search = request.POST.get('search') == '1'
        automatic_allowed = (not wants_search and automatic_search is True and bool(settings.BRAVE_SEARCH_API_KEY)
                             and not upload)
        requested_model = request.POST.get('model', selected_model)
        valid_model = requested_model in catalog
        if valid_model:
            selected_model = requested_model
        profile = None
        if valid_model:
            try:
                profile = ModelProfile.parse(catalog[selected_model], request.POST)
                if profile is None and selected_model == selection.get('model'):
                    try:
                        profile = ModelProfile.parse(catalog[selected_model], selection.get('profile', {}))
                    except ValueError:
                        pass  # The file behind this catalog entry may have changed.
            except ValueError as exc:
                error = str(exc)
        if error:
            pass
        elif not valid_model:
            error = 'Выберите одну из доступных моделей.'
        elif wants_search and not prompt:
            error = 'Введите текст запроса для Search.'
        elif not prompt and not upload:
            error = 'Введите сообщение.'
        elif len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
            error = 'Сообщение слишком длинное для локальной модели. Попробуйте сократить текст.'
        elif not generation_slot.acquire(blocking=False):
            error = 'AI-Agent уже отвечает на другой запрос. Попробуйте ещё раз через несколько секунд.'
        else:
            try:
                report('Подготовка контекста')
                # Most recent 12 exchanges, in chronological order.
                recent = [row.model_input or row.text for row in reversed(list(chat.entries.order_by('-pk')[:24]))] if chat else []
                attachment = None
                virtual_file = None
                stored_input = ''
                sources = []
                try:
                    history = [(turn[4] if len(turn) > 4 and turn[4] else turn[0], turn[1]) for turn in guest_turns] if guest else list(zip(recent[::2], recent[1::2]))
                    if guest:
                        if 'agent_workspace' not in request.session:
                            request.session['agent_workspace'] = uuid4().hex
                        workspace = f"guest:{request.session['agent_workspace']}"
                    else:
                        workspace = f'user:{request.user.pk}'
                    if upload:
                        report('Обработка вложения')
                        try:
                            attachment, text = parse_upload(upload)
                        except ValueError as exc:
                            error = str(exc)
                        else:
                            if text:
                                virtual_file = AgentText.objects.create(workspace=workspace, key=f'file/uploads/{attachment.id.hex}.txt', text=text)
                            stored_input = model_input_for(prompt or 'Опиши вложение.', attachment, text)
                    if not error:
                        params = {'profile': profile} if profile is not None else {}
                        if request.POST.get('thinking') == '1' and catalog[selected_model].thinking:
                            params['thinking'] = True
                        if async_chat:
                            params['progress'] = report
                        fallback_notice = ''
                        lookup = False
                        if refers_to_previous_question(prompt):
                            previous = next((text for text, _ in reversed(history)
                                             if text.strip() and not refers_to_previous_question(text)), '')
                            if previous:
                                params['previous_question'] = previous
                                report('Использование предыдущего вопроса из чата')
                        elif wants_search or automatic_allowed:
                            report('Проверка необходимости веб-поиска')
                            lookup = web_search.search_hint(prompt)
                            if lookup is None:
                                lookup = needs_web_search(prompt, model_id=selected_model, profile=profile)
                            if not lookup:
                                report('Веб-поиск не нужен · локальный ответ')
                        if lookup:
                            report('Автопоиск · Brave Search' if automatic_allowed else 'Веб-поиск · Brave Search')
                            try:
                                sources = web_search.search(prompt)
                            except web_search.SearchError as exc:
                                label = 'Автопоиск' if automatic_allowed else 'Веб-поиск'
                                fallback_notice = f'{label} не выполнен: {exc} Ответ дан без веб-поиска.'
                                report('Веб-поиск недоступен · локальный ответ')
                            else:
                                params['search_context'] = web_search.model_context(sources)
                        answer = generate(history, stored_input or prompt, model_id=selected_model, detailed=detailed, workspace=workspace, **params)
                        if fallback_notice:
                            messages.info(request, fallback_notice)
                except ModelUnavailable:
                    log.exception('Could not load selected model')
                    error = f'Не удалось загрузить {catalog[selected_model].label}. Проверьте llama-preview.log или выберите другую модель.'
                except APITimeoutError:
                    log.exception('Local Qwen timed out')
                    error = 'Модель не успела ответить. Попробуйте меньшую модель, больше GPU-слоёв или более короткий запрос.'
                except Exception:
                    log.exception('Local Qwen generation failed')
                    error = 'Не удалось получить ответ AI-Agent. Проверьте запуск модели и попробуйте снова.'
                else:
                    if not error:
                        remember_model(request, selected_model, profile)
                    if error:
                        pass
                    elif guest:
                        if attachment:
                            attachment.guest_workspace = request.session['agent_workspace']
                            attachment.save()
                        steps = events_for(run_key)
                        turns = [*guest_turns, [prompt, answer, selected_model, str(attachment.pk) if attachment else None, stored_input, steps, sources]]
                        if len(turns) > GUEST_HISTORY and len(turns[0]) > 3 and turns[0][3]:
                            ChatAttachment.objects.filter(pk=turns[0][3], guest_workspace=request.session['agent_workspace']).delete()
                        request.session['guest_turns'] = turns[-GUEST_HISTORY:]
                        return complete(redirect('home'))
                    else:
                        with transaction.atomic():
                            if chat is None:
                                chat = Chat.objects.create(user=request.user, title=(' '.join(prompt.split()) or attachment.name)[:72])
                            human = Message.objects.create(chat=chat, role=Message.Role.HUMAN, text=prompt, model_input=stored_input)
                            Message.objects.create(chat=chat, role=Message.Role.AI, text=answer, model_id=selected_model,
                                                    processing_steps=events_for(run_key), search_sources=sources)
                            if attachment:
                                attachment.message = human
                                attachment.save()
                            chat.model_id = selected_model
                            chat.save(update_fields=['updated_at', 'model_id'])
                        if request.session.get('active_chat_id') != chat.pk:
                            request.session['active_chat_id'] = chat.pk
                        return complete(redirect('conversation', chat_id=chat.pk))
            finally:
                try:
                    if error and virtual_file:
                        virtual_file.delete()
                finally:
                    generation_slot.release()
        if async_chat and error:
            report('Ответ не получен')
            return JsonResponse({'error': error, 'steps': events_for(run_key)}, status=400)
    if guest:
        entries = []
        ids = [turn[3] for turn in guest_turns if len(turn) > 3 and turn[3]]
        attachments = {str(item.pk): item for item in ChatAttachment.objects.filter(
            pk__in=ids, guest_workspace=request.session.get('agent_workspace', '')).defer('data')}
        for turn in guest_turns:
            human = Message(role=Message.Role.HUMAN, text=turn[0])
            if len(turn) > 3 and turn[3] in attachments:
                human.attachment = attachments[turn[3]]
            entries.append(human)
            entries.append(Message(role=Message.Role.AI, text=turn[1], model_id=turn[2] if len(turn) > 2 else '',
                                    processing_steps=turn[5] if len(turn) > 5 else [],
                                    search_sources=turn[6] if len(turn) > 6 else []))
    else:
        entries = chat.entries.all() if chat else []
    for entry in entries:
        if entry.model_id:
            info = catalog.get(entry.model_id)
            entry.model_label = info.label if info else dict(LocalModel.choices).get(entry.model_id, 'Модель недоступна')
    return render(request, 'chat/conversation.html', {
        'threads': owned, 'chat': chat, 'entries': entries, 'guest': guest,
        'prompt': prompt, 'error': error, 'plan_label': 'Гость' if guest else Plan(plan).label,
        'can_export': plan in (Plan.PLUS, Plan.PRO),
        'detailed_allowed': detailed_allowed, 'detailed': detailed,
        'model_choices': [(key, info.label) for key, info in catalog.items()], 'selected_model': selected_model,
        'model_device': inference.loaded_device(selected_model),
        'model_controls': model_controls(catalog),
        'search_configured': bool(settings.BRAVE_SEARCH_API_KEY),
        'automatic_search': automatic_search,
    })


@require_http_methods(['GET'])
def search_status(request):
    state = web_search.status()
    response = JsonResponse({'state': state, 'label': web_search.LABELS[state]})
    response['Cache-Control'] = 'no-store'
    return response


@require_POST
def clear_guest(request):
    if not request.user.is_authenticated:
        request.session.pop('guest_turns', None)
        workspace = request.session.get('agent_workspace')
        if workspace:
            ChatAttachment.objects.filter(guest_workspace=workspace, message__isnull=True).delete()
    return redirect('home')


@login_required
@require_POST
def new_chat(request):
    request.session.pop('active_chat_id', None)
    return redirect('home')


@require_http_methods(['GET'])
def attachment_content(request, attachment_id):
    if request.user.is_authenticated:
        allowed = ChatAttachment.objects.filter(message__chat__user=request.user)
    else:
        workspace = request.session.get('agent_workspace')
        allowed = ChatAttachment.objects.filter(guest_workspace=workspace, message__isnull=True) if workspace else ChatAttachment.objects.none()
    item = get_object_or_404(allowed, pk=attachment_id)
    response = HttpResponse(bytes(item.data), content_type=item.content_type)
    response['Content-Disposition'] = content_disposition_header(not item.is_image, item.name)
    response['Cache-Control'] = 'private, no-store'
    return response


@require_POST
def preload_model(request):
    model_id = request.POST.get('model')
    info = available_models().get(model_id)
    if info is None:
        return JsonResponse({'error': 'Неизвестная модель.'}, status=400)
    try:
        profile = ModelProfile.parse(info, request.POST)
    except ValueError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    try:
        with (inference.session(model_id, profile) if profile is not None else inference.session(model_id)):
            device = inference.device
            applied_layers = inference.active_layers
    except ModelUnavailable:
        log.exception('Could not preload model')
        return JsonResponse({'error': 'Не удалось загрузить модель. Проверьте llama-preview.log.'}, status=503)
    remember_model(request, model_id, profile)
    result = {'model': model_id, 'device': device}
    if profile is not None:
        result['gpu_layers'] = applied_layers
    return JsonResponse(result)


@require_http_methods(['GET'])
def generation_progress(request):
    response = JsonResponse({'steps': events_for(key_for(request, request.GET.get('run_id')))})
    response['Cache-Control'] = 'no-store'
    return response


@login_required
@require_POST
def delete_chat(request, chat_id):
    chat = get_object_or_404(Chat, pk=chat_id, user=request.user)
    if not generation_slot.acquire(blocking=False):
        messages.error(request, 'Дождитесь окончания генерации перед удалением чата.')
        return redirect('conversation', chat_id=chat.pk)
    try:
        chat.delete()
    finally:
        generation_slot.release()
    return redirect('home')


@login_required
@require_http_methods(['GET'])
def export_chat(request, chat_id):
    chat = get_object_or_404(Chat, pk=chat_id, user=request.user)
    if current_plan(request) not in (Plan.PLUS, Plan.PRO):
        return HttpResponseForbidden('Экспорт доступен на тарифах «Плюс» и «Про».')
    content = '\n\n'.join(f'{entry.get_role_display()}:\n{entry.text}' for entry in chat.entries.all())
    response = HttpResponse(f'{chat.title}\n\n{content}', content_type='text/plain; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="ai-agent-chat-{chat.pk}.txt"'
    return response


@require_http_methods(['GET'])
def plans(request):
    subscription = Subscription.objects.filter(user=request.user).first() if request.user.is_authenticated else None
    local_card = test_card_allowed(request)
    return render(request, 'chat/plans.html', {
        'active': active_plan(subscription, local_card) if request.user.is_authenticated else None,
        'cards': [(plan, plan.label, PLAN_PRICES[plan]) for plan in Plan],
        'subscription': subscription, 'local_card': local_card, 'yookassa_enabled': yookassa.configured(),
        'saved_methods': SavedPaymentMethod.objects.filter(user=request.user, **yookassa.scope()) if request.user.is_authenticated else [],
        'real_purchases': YooPayment.objects.filter(user=request.user, **yookassa.scope())[:10] if request.user.is_authenticated else [],
        'purchases': DemoPurchase.objects.filter(user=request.user)[:10] if request.user.is_authenticated and local_card else [],
    })


@login_required
@require_POST
def payment_method(request):
    if not test_card_allowed(request):
        return HttpResponseForbidden()
    method = request.POST.get('method')
    if method not in ('', DemoMethod.CARD):
        messages.error(request, 'Выберите один из тестовых способов оплаты.')
    else:
        Subscription.objects.update_or_create(user=request.user, defaults={'demo_method': method})
        messages.success(request, 'Тестовый способ оплаты добавлен.' if method else 'Тестовый способ оплаты удалён.')
    plan = request.POST.get('plan')
    return redirect('checkout', plan=plan) if plan in Plan.values else redirect('plans')


@login_required
@require_http_methods(['GET', 'POST'])
def checkout(request, plan):
    if plan not in Plan.values:
        raise Http404
    label, price = Plan(plan).label, PLAN_PRICES[plan]
    local_card = test_card_allowed(request)
    if request.method == 'POST':
        if request.POST.get('channel') == 'yookassa' and price:
            return start_yookassa(request, plan, price)
        if price and not local_card:
            return HttpResponseForbidden()
        with transaction.atomic():
            subscription, _ = Subscription.objects.get_or_create(user=request.user)
            if active_plan(subscription, local_card) == plan:
                messages.info(request, 'Этот тариф уже активен.')
            elif subscription.paid_until and subscription.paid_until > timezone.now() and not subscription.paid_test:
                messages.error(request, 'Оплаченный тариф останется активен до окончания срока.')
            elif price and subscription.demo_method != DemoMethod.CARD:
                messages.error(request, 'Сначала добавьте тестовую карту.')
            else:
                subscription.plan = plan
                subscription.paid_until = None
                subscription.paid_test = False
                subscription.save(update_fields=['plan', 'paid_until', 'paid_test', 'updated_at'])
                if price:
                    DemoPurchase.objects.create(user=request.user, plan=plan, method=subscription.demo_method, amount=price)
                messages.success(request, f'Тариф «{label}» активирован. Деньги не списаны.')
                return redirect('plans')
        return redirect('checkout', plan=plan)
    subscription = Subscription.objects.filter(user=request.user).first()
    return render(request, 'chat/checkout.html', {
        'plan': plan, 'label': label, 'price': price,
        'subscription': subscription, 'local_card': local_card, 'yookassa_enabled': yookassa.configured(),
        'yookassa_test': settings.YOOKASSA_TEST_MODE, 'save_methods': settings.YOOKASSA_SAVE_METHODS,
        'payment_intent': signing.dumps([request.user.pk, plan, str(uuid4())], salt='yookassa-intent'),
        'saved_methods': SavedPaymentMethod.objects.filter(user=request.user, **yookassa.scope()) if settings.YOOKASSA_SAVE_METHODS else [],
        'already_active': active_plan(subscription, local_card) == plan,
    })


def start_yookassa(request, plan, price):
    if not yookassa.configured():
        messages.error(request, 'Оплата через ЮKassa пока не настроена.')
        return redirect('checkout', plan=plan)
    scope = yookassa.scope()
    try:
        owner, intended_plan, order_id = signing.loads(request.POST.get('intent', ''), salt='yookassa-intent', max_age=3600)
        order_id = UUID(order_id)
        if owner != request.user.pk or intended_plan != plan:
            raise ValueError
    except (signing.BadSignature, TypeError, ValueError):
        messages.error(request, 'Форма оплаты устарела. Откройте её заново.')
        return redirect('checkout', plan=plan)
    order = YooPayment.objects.filter(pk=order_id, user=request.user, **scope).first()
    if order and order.status != YooPayment.Status.PENDING:
        return redirect('payment_status', payment_id=order.pk)
    method = request.POST.get('saved_method', '')
    token = ''
    if method:
        if not settings.YOOKASSA_SAVE_METHODS or not method.isascii() or not method.isdecimal() or len(method) > 18:
            raise Http404
        token = get_object_or_404(SavedPaymentMethod, pk=int(method), user=request.user, **scope).provider_id
    if order is None:
        with transaction.atomic():
            order, _ = YooPayment.objects.get_or_create(user=request.user, status=YooPayment.Status.PENDING,
                **scope, defaults={'id': order_id, 'plan': plan, 'amount': price, 'saved_method_id': token,
                'return_url': settings.YOOKASSA_RETURN_ORIGIN + reverse('payment_status', args=[order_id])})
    if order.plan != plan or order.saved_method_id != token:
        messages.info(request, 'Сначала завершите предыдущий платёж или проверьте его статус.')
        return redirect('payment_status', payment_id=order.pk)
    try:
        order = yookassa.begin(order)
    except yookassa.PaymentError:
        messages.error(request, 'Не удалось создать или проверить платёж ЮKassa. Проверьте статус перед повторной попыткой.')
        return redirect('payment_status', payment_id=order.pk)
    return redirect(order.confirmation_url) if order.confirmation_url else redirect('payment_status', payment_id=order.pk)


@login_required
@require_http_methods(['GET', 'POST'])
def payment_status(request, payment_id):
    order = get_object_or_404(YooPayment, pk=payment_id, user=request.user)
    if order.status == YooPayment.Status.PENDING and yookassa.configured() and order.shop_id == settings.YOOKASSA_SHOP_ID and order.test == settings.YOOKASSA_TEST_MODE:
        try:
            order = yookassa.begin(order) if request.method == 'POST' and not order.provider_id else yookassa.refresh(order)
        except yookassa.PaymentError:
            messages.error(request, 'ЮKassa сейчас не подтвердила статус. Попробуйте проверить его позже.')
    return render(request, 'chat/payment_status.html', {'payment': order})


@login_required
@require_POST
def remove_saved_payment(request, method_id):
    get_object_or_404(SavedPaymentMethod, pk=method_id, user=request.user).delete()
    messages.success(request, 'Способ оплаты удалён из аккаунта AI-Agent.')
    return redirect('plans')


@csrf_exempt
@require_POST
def yookassa_webhook(request):
    if not yookassa.configured():
        raise Http404
    try:
        if len(request.body) > 16384:
            return HttpResponse(status=400)
        data = json.loads(request.body)
        if data['event'] not in {'payment.succeeded', 'payment.canceled'}:
            return HttpResponse(status=200)
        provider_id = data['object']['id']
    except (ValueError, KeyError, TypeError):
        return HttpResponse(status=400)
    if not yookassa.valid_id(provider_id):
        return HttpResponse(status=400)
    order = YooPayment.objects.filter(provider_id=provider_id, **yookassa.scope()).first()
    if order:
        try:
            yookassa.refresh(order)  # Trust the authenticated API, never the webhook body for settlement.
        except yookassa.PaymentError:
            return HttpResponse(status=503)
    return HttpResponse(status=200)
