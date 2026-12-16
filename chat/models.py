import uuid

from django.conf import settings
from django.db import models

from .model_catalog import DEFAULT_MODEL


class Plan(models.TextChoices):
    START = 'start', 'Старт'
    PLUS = 'plus', 'Плюс'
    PRO = 'pro', 'Про'


PLAN_PRICES = {Plan.START: 0, Plan.PLUS: 299, Plan.PRO: 699}


class DemoMethod(models.TextChoices):
    CARD = 'card', 'Тестовая карта •••• 4242'
    WALLET = 'wallet', 'Тестовый кошелёк'


class Subscription(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    plan = models.CharField(max_length=8, choices=Plan.choices, default=Plan.START)
    demo_method = models.CharField(max_length=8, choices=DemoMethod.choices, blank=True)
    paid_until = models.DateTimeField(null=True, blank=True)
    paid_test = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)


class DemoPurchase(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    plan = models.CharField(max_length=8, choices=Plan.choices)
    method = models.CharField(max_length=8, choices=DemoMethod.choices)
    amount = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-pk']


class SavedPaymentMethod(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    shop_id = models.CharField(max_length=40)
    provider_id = models.CharField(max_length=64)
    label = models.CharField(max_length=64)
    test = models.BooleanField(default=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['user', 'shop_id', 'provider_id', 'test'], name='unique_saved_yookassa_method')]


class YooPayment(models.Model):
    class Status(models.TextChoices):
        PENDING = 'pending', 'Ожидает подтверждения'
        SUCCEEDED = 'succeeded', 'Подтверждён'
        CANCELED = 'canceled', 'Отменён'

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    plan = models.CharField(max_length=8, choices=Plan.choices)
    amount = models.PositiveIntegerField()
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.PENDING)
    provider_id = models.CharField(max_length=64, unique=True, null=True, blank=True)
    confirmation_url = models.URLField(max_length=1000, blank=True)
    shop_id = models.CharField(max_length=40)
    test = models.BooleanField(default=True)
    saved_method_id = models.CharField(max_length=64, blank=True)
    label = models.CharField(max_length=64, blank=True)
    return_url = models.URLField(max_length=500, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        constraints = [models.UniqueConstraint(fields=['user', 'shop_id', 'test'], condition=models.Q(status='pending'), name='one_pending_yookassa_payment')]


class SearchPreference(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    automatic = models.BooleanField(default=False)


class Chat(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    title = models.CharField(max_length=80, default='Новый чат')
    updated_at = models.DateTimeField(auto_now=True)
    model_id = models.CharField(max_length=24, default=DEFAULT_MODEL)

    class Meta:
        ordering = ['-updated_at', '-pk']


class Message(models.Model):
    class Role(models.TextChoices):
        HUMAN = 'human', 'Вы'
        AI = 'ai', 'AI-Agent'

    chat = models.ForeignKey(Chat, on_delete=models.CASCADE, related_name='entries')
    role = models.CharField(max_length=5, choices=Role.choices)
    text = models.TextField()
    model_input = models.TextField(blank=True)
    processing_steps = models.JSONField(default=list, blank=True)
    search_sources = models.JSONField(default=list, blank=True)
    model_id = models.CharField(max_length=24, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['pk']


class DailyUsage(models.Model):
    """Legacy counters kept for existing databases; no longer used for quotas."""
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    day = models.DateField()
    count = models.PositiveIntegerField(default=0)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['user', 'day'], name='one_usage_per_user_day')]


class AgentText(models.Model):
    """Virtual files and archived results, scoped by the web request's owner."""

    workspace = models.CharField(max_length=80)
    key = models.CharField(max_length=240)
    text = models.TextField()

    class Meta:
        constraints = [models.UniqueConstraint(fields=['workspace', 'key'], name='unique_agent_text_in_workspace')]


class ChatAttachment(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    message = models.OneToOneField(Message, null=True, blank=True, on_delete=models.CASCADE, related_name='attachment')
    guest_workspace = models.CharField(max_length=32, blank=True, db_index=True)
    name = models.CharField(max_length=180)
    content_type = models.CharField(max_length=40)
    data = models.BinaryField()

    @property
    def is_image(self):
        return self.content_type.startswith('image/')
