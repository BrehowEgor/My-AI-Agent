"""Hosted checkout. The Django app never receives raw card or wallet details."""
from datetime import timedelta
import re
from urllib.parse import urlsplit

import httpx
from django.conf import settings
from django.db import transaction
from django.utils import timezone

from .models import SavedPaymentMethod, Subscription, YooPayment

API = 'https://api.yookassa.ru/v3/payments'


class PaymentError(Exception):
    def __init__(self, *, rejected=False):
        super().__init__('YooKassa payment request could not be verified')
        self.rejected = rejected


def configured():
    if not settings.YOOKASSA_TEST_MODE and (settings.DEBUG or settings.SECRET_KEY.startswith('django-insecure-')):
        return False
    try:
        origin = urlsplit(settings.YOOKASSA_RETURN_ORIGIN)
        valid = not (origin.username or origin.password or origin.path or origin.query or origin.fragment)
        valid = valid and (origin.scheme == 'https' and bool(origin.hostname) or
                           settings.YOOKASSA_TEST_MODE and origin.scheme == 'http' and origin.hostname in {'localhost', '127.0.0.1', '::1'})
    except ValueError:
        return False
    return bool(valid and settings.YOOKASSA_SHOP_ID and settings.YOOKASSA_SECRET_KEY)


def scope():
    return {'shop_id': settings.YOOKASSA_SHOP_ID, 'test': settings.YOOKASSA_TEST_MODE}


def _request(method, suffix='', **kwargs):
    try:
        with httpx.Client(timeout=12, auth=(settings.YOOKASSA_SHOP_ID, settings.YOOKASSA_SECRET_KEY), trust_env=False) as client:
            response = client.request(method, API + suffix, **kwargs)
            response.raise_for_status()
            value = response.json()
            if not isinstance(value, dict):
                raise PaymentError()
            return value
    except httpx.HTTPStatusError as exc:
        raise PaymentError(rejected=method == 'POST' and exc.response.status_code in {400, 401, 403, 422}) from None
    except (httpx.HTTPError, ValueError):
        raise PaymentError() from None


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9-]{1,64}', value) is not None


def _matches(order, value):
    amount = value.get('amount') or {}
    metadata = value.get('metadata') or {}
    recipient = value.get('recipient') or {}
    return (valid_id(value.get('id')) and (not order.provider_id or value['id'] == order.provider_id)
            and amount.get('currency') == 'RUB' and amount.get('value') == f'{order.amount}.00'
            and recipient.get('account_id') == order.shop_id and metadata.get('order_id') == str(order.pk)
            and value.get('test') is order.test)


def begin(order):
    if not configured() or order.shop_id != settings.YOOKASSA_SHOP_ID or order.test != settings.YOOKASSA_TEST_MODE:
        raise PaymentError()
    order.refresh_from_db()
    if order.status != YooPayment.Status.PENDING:
        return order
    if order.provider_id:
        return refresh(order)
    # YooKassa retains an idempotency key for 24 hours; do not silently retry an ambiguous old request.
    if timezone.now() - order.created_at >= timedelta(hours=23):
        raise PaymentError()
    data = {'amount': {'value': f'{order.amount}.00', 'currency': 'RUB'}, 'capture': True,
            'description': f'AI-Agent: {order.get_plan_display()} — 30 дней',
            'metadata': {'order_id': str(order.pk)}}
    if order.saved_method_id:
        data['payment_method_id'] = order.saved_method_id
    else:
        data['confirmation'] = {'type': 'redirect', 'return_url': order.return_url}
    try:
        result = _request('POST', json=data, headers={'Idempotence-Key': str(order.pk)})
    except PaymentError as exc:
        if exc.rejected:
            YooPayment.objects.filter(pk=order.pk, provider_id__isnull=True, status=YooPayment.Status.PENDING).update(status=YooPayment.Status.CANCELED)
        raise
    return _apply(order, result)


def refresh(order):
    if order.status != YooPayment.Status.PENDING or not order.provider_id:
        return order
    if not valid_id(order.provider_id) or not configured() or order.shop_id != settings.YOOKASSA_SHOP_ID or order.test != settings.YOOKASSA_TEST_MODE:
        raise PaymentError()
    return _apply(order, _request('GET', '/' + order.provider_id))


def _confirmation_url(value):
    raw = (value.get('confirmation') or {}).get('confirmation_url') or ''
    if not raw:
        return ''
    try:
        url = urlsplit(raw)
        if url.scheme == 'https' and not url.username and not url.password and url.port in (None, 443) and url.hostname in {
            'yookassa.ru', 'www.yookassa.ru', 'yoomoney.ru', 'www.yoomoney.ru', 'checkout.yookassa.ru', 'checkout.yoomoney.ru',
        }:
            return raw
    except ValueError:
        pass
    raise PaymentError()


def _apply(order, value):
    if not _matches(order, value):
        raise PaymentError()
    external_status = value.get('status')
    if external_status not in {'pending', 'waiting_for_capture', 'succeeded', 'canceled'} or (
        external_status == 'succeeded' and value.get('paid') is not True
    ):
        raise PaymentError()
    provider_id = value['id']
    status = external_status if external_status in {YooPayment.Status.SUCCEEDED, YooPayment.Status.CANCELED} else YooPayment.Status.PENDING
    url = _confirmation_url(value) if status == YooPayment.Status.PENDING else ''
    method = value.get('payment_method') or {}
    last4 = (method.get('card') or {}).get('last4', '')
    label = ('Карта •••• ' + last4 if isinstance(last4, str) and re.fullmatch(r'[0-9]{4}', last4) else 'Банковская карта') if method.get('type') == 'bank_card' else (
        'Кошелёк ЮMoney' if method.get('type') == 'yoo_money' else 'ЮKassa')
    with transaction.atomic():
        pending = YooPayment.objects.filter(pk=order.pk, status=YooPayment.Status.PENDING)
        updates = {'status': status, 'provider_id': provider_id, 'label': label}
        if url or status != YooPayment.Status.PENDING:
            updates['confirmation_url'] = url
        if pending.update(**updates) and status == YooPayment.Status.SUCCEEDED:
            subscription, _ = Subscription.objects.get_or_create(user_id=order.user_id)
            start = timezone.now()
            if subscription.plan == order.plan and subscription.paid_test == order.test and subscription.paid_until:
                start = max(start, subscription.paid_until)
            subscription.plan = order.plan
            subscription.paid_until = start + timedelta(days=30)
            subscription.paid_test = order.test
            subscription.save(update_fields=['plan', 'paid_until', 'paid_test', 'updated_at'])
            if settings.YOOKASSA_SAVE_METHODS and method.get('saved') is True and valid_id(method.get('id')) and method.get('type') in {'bank_card', 'yoo_money'}:
                SavedPaymentMethod.objects.update_or_create(user_id=order.user_id, shop_id=order.shop_id,
                    test=order.test, provider_id=method['id'], defaults={'label': label})
    order.refresh_from_db()
    return order
