from django.contrib.auth import views as auth
from django.urls import path

from . import views

urlpatterns = [
    path('', views.conversation, name='home'),
    path('guest/clear/', views.clear_guest, name='clear_guest'),
    path('attachments/<uuid:attachment_id>/', views.attachment_content, name='attachment_content'),
    path('model/preload/', views.preload_model, name='preload_model'),
    path('generation/progress/', views.generation_progress, name='generation_progress'),
    path('search/status/', views.search_status, name='search_status'),
    path('settings/', views.search_settings, name='search_settings'),
    path('chat/new/', views.new_chat, name='new_chat'),
    path('chat/<int:chat_id>/', views.conversation, name='conversation'),
    path('chat/<int:chat_id>/delete/', views.delete_chat, name='delete_chat'),
    path('chat/<int:chat_id>/export/', views.export_chat, name='export_chat'),
    path('plans/', views.plans, name='plans'),
    path('plans/payment/', views.payment_method, name='payment_method'),
    path('plans/checkout/<str:plan>/', views.checkout, name='checkout'),
    path('plans/payments/<uuid:payment_id>/', views.payment_status, name='payment_status'),
    path('plans/methods/<int:method_id>/remove/', views.remove_saved_payment, name='remove_saved_payment'),
    path('payments/yookassa/webhook/', views.yookassa_webhook, name='yookassa_webhook'),
    path('register/', views.register, name='register'),
    path('login/', auth.LoginView.as_view(template_name='chat/auth.html', redirect_authenticated_user=True), name='login'),
    path('logout/', auth.LogoutView.as_view(), name='logout'),
]
