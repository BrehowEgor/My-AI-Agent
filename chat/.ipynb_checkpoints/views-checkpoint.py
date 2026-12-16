import logging
from threading import Lock

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.db import transaction
from django.http import Http404, HttpResponse, HttpResponseForbidden
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods, require_POST

from .agent import generate
from .models import Chat, DemoMethod, DemoPurchase, Message, Plan, PLAN_PRICES, Subscription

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


def current_plan(user):
    return Subscription.objects.filter(user=user).values_list('plan', flat=True).first() or Plan.START


@require_http_methods(['GET', 'POST'])
def conversation(request, chat_id=None):
    guest = not request.user.is_authenticated
    if guest and chat_id is not None:
        raise Http404
    owned = Chat.objects.none() if guest else Chat.objects.filter(user=request.user)
    chat = get_object_or_404(owned, pk=chat_id) if chat_id is not None else None
    prompt = ''
    error = ''
    plan = None if guest else current_plan(request.user)
    guest_turns = request.session.get('guest_turns', []) if guest else []
    detailed_allowed = plan == Plan.PRO
    detailed = detailed_allowed and request.POST.get('mode') == 'detailed'
    if request.method == 'POST':
        prompt = request.POST.get('prompt', '').strip()
        if not prompt:
            error = 'Введите сообщение.'
        elif len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
            error = 'Сообщение слишком длинное для локальной модели. Попробуйте сократить текст.'
        elif not generation_slot.acquire(blocking=False):
            error = 'AI-Agent уже отвечает на другой запрос. Попробуйте ещё раз через несколько секунд.'
        else:
            try:
                # Most recent 12 exchanges, in chronological order.
                recent = list(reversed(list(chat.entries.order_by('-pk').values_list('text', flat=True)[:24]))) if chat else []
                try:
                    history = guest_turns if guest else list(zip(recent[::2], recent[1::2]))
                    answer = generate(history, prompt, detailed=True) if detailed else generate(history, prompt)
                except Exception:
                    log.exception('Local Qwen generation failed')
                    error = 'Не удалось получить ответ AI-Agent. Проверьте запуск модели и попробуйте снова.'
                else:
                    if guest:
                        request.session['guest_turns'] = [*guest_turns, [prompt, answer]][-GUEST_HISTORY:]
                        return redirect('home')
                    with transaction.atomic():
                        if chat is None:
                            chat = Chat.objects.create(user=request.user, title=' '.join(prompt.split())[:72])
                        Message.objects.bulk_create([
                            Message(chat=chat, role=Message.Role.HUMAN, text=prompt),
                            Message(chat=chat, role=Message.Role.AI, text=answer),
                        ])
                        chat.save(update_fields=['updated_at'])
                    return redirect('conversation', chat_id=chat.pk)
            finally:
                generation_slot.release()
    entries = ([Message(role=role, text=text) for pair in guest_turns for role, text in zip(Message.Role.values, pair)]
               if guest else chat.entries.all() if chat else [])
    return render(request, 'chat/conversation.html', {
        'threads': owned, 'chat': chat, 'entries': entries, 'guest': guest,
        'prompt': prompt, 'error': error, 'plan_label': 'Гость' if guest else Plan(plan).label,
        'can_export': plan in (Plan.PLUS, Plan.PRO),
        'detailed_allowed': detailed_allowed, 'detailed': detailed,
    })


@require_POST
def clear_guest(request):
    if not request.user.is_authenticated:
        request.session.pop('guest_turns', None)
    return redirect('home')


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
    if current_plan(request.user) not in (Plan.PLUS, Plan.PRO):
        return HttpResponseForbidden('Экспорт доступен на тарифах «Плюс» и «Про».')
    content = '\n\n'.join(f'{entry.get_role_display()}:\n{entry.text}' for entry in chat.entries.all())
    response = HttpResponse(f'{chat.title}\n\n{content}', content_type='text/plain; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="ai-agent-chat-{chat.pk}.txt"'
    return response


@require_http_methods(['GET'])
def plans(request):
    subscription = Subscription.objects.filter(user=request.user).first() if request.user.is_authenticated else None
    return render(request, 'chat/plans.html', {
        'active': subscription.plan if subscription else Plan.START if request.user.is_authenticated else None,
        'cards': [(plan, plan.label, PLAN_PRICES[plan]) for plan in Plan],
        'subscription': subscription, 'methods': DemoMethod.choices,
        'purchases': DemoPurchase.objects.filter(user=request.user)[:10] if request.user.is_authenticated else [],
    })


@login_required
@require_POST
def payment_method(request):
    method = request.POST.get('method')
    if method not in ['', *DemoMethod.values]:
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
    if request.method == 'POST':
        with transaction.atomic():
            subscription, _ = Subscription.objects.get_or_create(user=request.user)
            if subscription.plan == plan:
                messages.info(request, 'Этот тариф уже активен.')
            elif price and subscription.demo_method not in DemoMethod.values:
                messages.error(request, 'Сначала добавьте тестовый способ оплаты.')
            else:
                subscription.plan = plan
                subscription.save(update_fields=['plan', 'updated_at'])
                if price:
                    DemoPurchase.objects.create(user=request.user, plan=plan, method=subscription.demo_method, amount=price)
                messages.success(request, f'Тариф «{label}» активирован. Деньги не списаны.')
                return redirect('plans')
        return redirect('checkout', plan=plan)
    subscription = Subscription.objects.filter(user=request.user).first()
    return render(request, 'chat/checkout.html', {
        'plan': plan, 'label': label, 'price': price,
        'subscription': subscription, 'methods': DemoMethod.choices,
        'already_active': (subscription.plan if subscription else Plan.START) == plan,
    })
