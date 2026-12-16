from django.contrib.auth import views as auth
from django.urls import path

from . import views

urlpatterns = [
    path('', views.conversation, name='home'),
    path('guest/clear/', views.clear_guest, name='clear_guest'),
    path('chat/<int:chat_id>/', views.conversation, name='conversation'),
    path('chat/<int:chat_id>/delete/', views.delete_chat, name='delete_chat'),
    path('chat/<int:chat_id>/export/', views.export_chat, name='export_chat'),
    path('plans/', views.plans, name='plans'),
    path('plans/payment/', views.payment_method, name='payment_method'),
    path('plans/checkout/<str:plan>/', views.checkout, name='checkout'),
    path('register/', views.register, name='register'),
    path('login/', auth.LoginView.as_view(template_name='chat/auth.html', redirect_authenticated_user=True), name='login'),
    path('logout/', auth.LogoutView.as_view(), name='logout'),
]
