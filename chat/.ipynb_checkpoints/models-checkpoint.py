from django.conf import settings
from django.db import models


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
    updated_at = models.DateTimeField(auto_now=True)


class DemoPurchase(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    plan = models.CharField(max_length=8, choices=Plan.choices)
    method = models.CharField(max_length=8, choices=DemoMethod.choices)
    amount = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-pk']


class Chat(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    title = models.CharField(max_length=80, default='Новый чат')
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at', '-pk']


class Message(models.Model):
    class Role(models.TextChoices):
        HUMAN = 'human', 'Вы'
        AI = 'ai', 'AI-Agent'

    chat = models.ForeignKey(Chat, on_delete=models.CASCADE, related_name='entries')
    role = models.CharField(max_length=5, choices=Role.choices)
    text = models.TextField()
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
