"""Local LangGraph graph adapted from agent_qwen3_langgraph.ipynb.

This web version exposes only tools that do not access the filesystem.
"""
import ast
import math
import operator
import re
from datetime import datetime
from typing import Annotated, TypedDict

import httpx
from django.conf import settings
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.UAdd: operator.pos, ast.USub: operator.neg}


def _arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        value = OPERATORS[type(node.op)](_arithmetic(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
        value = OPERATORS[type(node.op)](_arithmetic(node.left), _arithmetic(node.right))
    else:
        raise ValueError('unsupported arithmetic')
    if not math.isfinite(value) or abs(value) > 10**30:
        raise ValueError('value out of range')
    return value


@tool
def calculator(expression: str) -> str:
    """Вычислить арифметическое выражение: цифры, +, -, *, / и скобки."""
    if len(expression) > 120 or not re.fullmatch(r'[0-9+.\-*/() \t]+', expression):
        return 'Введите арифметическое выражение длиной до 120 символов.'
    try:
        return str(_arithmetic(ast.parse(expression.strip(), mode='eval').body))
    except (SyntaxError, ValueError, ArithmeticError):
        return 'Не удалось вычислить выражение.'


@tool
def current_time() -> str:
    """Вернуть текущие дату и время локального часового пояса."""
    return datetime.now().astimezone().isoformat(timespec='seconds')


@tool
def word_count(text: str) -> str:
    """Посчитать количество слов в переданном тексте."""
    return str(len(text.split()))


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


TOOLS = [calculator, current_time, word_count]
PROMPT = SystemMessage('Ты — локальный текстовый ассистент. Отвечай на языке пользователя. '
                       'Используй доступные инструменты для точных вычислений, подсчёта слов и текущего времени. '
                       'Затем дай итоговый ответ. Доступа к файлам и интернету нет.')


def generate(history, prompt, *, detailed=False):
    # Keep full history in SQLite; send only recent complete exchanges to the model.
    context = []
    budget = max(0, (2000 if detailed else 2300) - len(prompt.encode('utf-8')))
    for user_text, agent_text in reversed(history):
        cost = len(user_text.encode('utf-8')) + len(agent_text.encode('utf-8')) + 32
        if cost > budget:
            break
        context[:0] = [HumanMessage(user_text), AIMessage(agent_text)]
        budget -= cost

    with httpx.Client(trust_env=False, timeout=90) as client:
        llm = ChatOpenAI(base_url=settings.QWEN_BASE_URL, api_key='local', model=settings.QWEN_MODEL,
                         temperature=0.1, max_tokens=1024 if detailed else 512,
                         timeout=90, max_retries=0, http_client=client)
        system = SystemMessage(PROMPT.content + ' Дай развёрнутый, структурированный ответ с примерами, где это уместно.') if detailed else PROMPT
        with_tools = llm.bind_tools(TOOLS)

        def call_model(state):
            messages = state['messages']
            # After two tool rounds, request a final text answer without more tools.
            model = llm.bind_tools(TOOLS, tool_choice='none') if sum(
                isinstance(m, AIMessage) and bool(m.tool_calls) for m in messages
            ) >= 2 else with_tools
            return {'messages': [model.invoke([system, *messages])]}

        graph = StateGraph(State)
        graph.add_node('assistant', call_model)
        graph.add_node('tools', ToolNode(TOOLS))
        graph.add_edge(START, 'assistant')
        graph.add_conditional_edges('assistant', lambda s: 'tools' if s['messages'][-1].tool_calls else END,
                                    {'tools': 'tools', END: END})
        graph.add_edge('tools', 'assistant')
        result = graph.compile().invoke({'messages': [*context, HumanMessage(prompt)]},
                                        config={'recursion_limit': 8})
    answer = result['messages'][-1].text.strip()
    if not answer:
        raise ValueError('Qwen returned an empty answer')
    return answer
