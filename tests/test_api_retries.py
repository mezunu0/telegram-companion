"""Retries of transient xAI errors.

Run from the repository root: python tests/test_api_retries.py
No network: the client and time.sleep are replaced.
"""

import asyncio
import io
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace

import httpx2
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    ConflictError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common

RETRY_ENV = (
    "API_MAX_RETRIES",
    "API_RETRY_BASE_SECONDS",
    "API_RETRY_MAX_SECONDS",
)
PATH_ATTRS = (
    "DATA_DIR",
    "SUMMARY_PATH",
    "HISTORY_PATH",
    "FACTS_PATH",
    "EMBEDDINGS_CACHE_PATH",
    "ARCHIVE_DIR",
    "ARCHIVE_EMBEDDINGS_PATH",
    "USAGE_LOG_PATH",
)
USER_ERROR = "Something went wrong. Try again in a little while."


def tree_state(root):
    state = {}
    if not os.path.exists(root):
        return state
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            with open(path, "rb") as handle:
                state[path] = handle.read()
    return state


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class Clock:
    def __init__(self):
        self.sleeps = []
        self.threads = []


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.threads = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        self.threads.append(threading.current_thread().name)
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, outcomes):
        self.completions_api = FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions_api)


def api_request():
    return httpx2.Request("POST", "https://api.x.ai/v1/chat/completions")


def status_error(cls, status, message, headers=None):
    request = api_request()
    response = httpx2.Response(status, headers=headers or {}, request=request)
    return cls(message, response=response, body=None)


def connection_error(message):
    return APIConnectionError(message=message, request=api_request())


def timeout_error():
    return APITimeoutError(api_request())


def llm_response(content, prompt=3, completion=1, cached=0):
    message = SimpleNamespace(content=content)
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def summary_response(text="дневник после повтора"):
    content = "\n".join([
        "===SUMMARY===",
        text,
        "===FACTS===",
        "===END===",
    ])
    return llm_response(content, prompt=20, completion=8, cached=2)


def make_history():
    history = []
    for index in range(memory_common.SUMMARIZE_THRESHOLD):
        role = "user" if index % 2 == 0 else "assistant"
        history.append({"role": role, "content": f"реплика {index}"})
    return history


def read_usage(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def warnings(records):
    return [
        record.getMessage()
        for record in records
        if record.levelno == logging.WARNING
    ]


@contextmanager
def retry_env(**overrides):
    saved = {key: os.environ.get(key) for key in RETRY_ENV}
    for key in RETRY_ENV:
        os.environ.pop(key, None)
    for key, value in overrides.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def patched_clock(jitter=0.0, forbid_jitter=False):
    clock = Clock()
    original_sleep = time.sleep
    original_uniform = random.uniform

    def fake_sleep(seconds):
        clock.sleeps.append(seconds)
        clock.threads.append(threading.current_thread().name)

    def fake_uniform(low, high):
        if forbid_jitter:
            raise AssertionError("no jitter: Retry-After set the pause")
        return low + (high - low) * jitter

    time.sleep = fake_sleep
    random.uniform = fake_uniform
    try:
        yield clock
    finally:
        time.sleep = original_sleep
        random.uniform = original_uniform


@contextmanager
def capture_logs():
    handler = Capture()
    memory.logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        memory.logger.removeHandler(handler)


@contextmanager
def sandbox():
    temp = tempfile.mkdtemp(prefix="api-retries-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_client = memory_common._client
    memory_common.DATA_DIR = temp
    memory_common.SUMMARY_PATH = os.path.join(temp, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common.USAGE_LOG_PATH = os.path.join(temp, "usage_log.jsonl")
    memory_common._client = None
    try:
        yield temp
    finally:
        memory_common._client = saved_client
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        shutil.rmtree(temp, ignore_errors=True)


def test_transient_then_success_returns_result():
    cases = [
        ("connection", connection_error("обрыв")),
        ("timeout", timeout_error()),
        ("rate", status_error(RateLimitError, 429, "лимит")),
        ("internal", status_error(InternalServerError, 500, "пятьсот")),
        ("status", status_error(APIStatusError, 502, "шлюз")),
    ]
    with retry_env():
        for name, error in cases:
            sentinel = {"ok": name}
            calls = {"n": 0}

            def func(error=error, sentinel=sentinel):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise error
                return sentinel

            started = time.monotonic()
            with patched_clock() as clock, capture_logs() as records:
                result = memory.call_with_retry(func)
            assert time.monotonic() - started < 0.5
            assert result is sentinel
            assert calls["n"] == 2
            assert clock.sleeps == [1.0]
            assert clock.threads == [threading.main_thread().name]
            logged = warnings(records)
            assert len(logged) == 1
            assert "retry 1 of 2" in logged[0]
            assert "in 1.00 s" in logged[0]
            assert type(error).__name__ in logged[0]
    print("transient then success ok")


def test_non_retryable_raises_immediately():
    cases = [
        status_error(BadRequestError, 400, "плохой запрос", {"Retry-After": "1"}),
        status_error(AuthenticationError, 401, "ключ"),
        status_error(PermissionDeniedError, 403, "запрещено"),
        status_error(NotFoundError, 404, "нет"),
        status_error(ConflictError, 409, "конфликт"),
        status_error(UnprocessableEntityError, 422, "схема"),
        status_error(APIStatusError, 418, "клиент"),
        RuntimeError("network unavailable"),
    ]
    with retry_env():
        for error in cases:
            calls = {"n": 0}

            def func(error=error):
                calls["n"] += 1
                raise error

            with patched_clock() as clock, capture_logs() as records:
                try:
                    memory.call_with_retry(func)
                except Exception as exc:
                    assert exc is error
                else:
                    raise AssertionError("the error should surface immediately")
            assert calls["n"] == 1
            assert clock.sleeps == []
            assert warnings(records) == []
    print("non-retryable ok")


def test_all_attempts_reraise_last_error():
    errors = [
        connection_error("первый"),
        timeout_error(),
        status_error(InternalServerError, 503, "третий"),
    ]
    calls = {"n": 0}

    def func():
        error = errors[calls["n"]]
        calls["n"] += 1
        raise error

    started = time.monotonic()
    with retry_env(), patched_clock() as clock, capture_logs() as records:
        try:
            memory.call_with_retry(func)
        except InternalServerError as exc:
            assert exc is errors[-1]
        else:
            raise AssertionError("the last error should surface")
    assert time.monotonic() - started < 0.5
    assert calls["n"] == 3
    assert clock.sleeps == [1.0, 3.0]
    logged = warnings(records)
    assert len(logged) == 2
    assert "retry 1 of 2" in logged[0]
    assert "retry 2 of 2" in logged[1]
    assert "третий" not in logged[0]
    assert "третий" not in logged[1]
    print("exhausted retries ok")


def test_retry_after_is_honored_and_capped():
    soon = datetime.now(timezone.utc) + timedelta(seconds=5)
    past = datetime.now(timezone.utc) - timedelta(seconds=60)
    cases = [
        ({"Retry-After": "4"}, [4.0]),
        ({"Retry-After": "  4.5  "}, [4.5]),
        ({"Retry-After": "30"}, [10.0]),
        ({"retry-after": "0"}, [0.0]),
        ({"Retry-After": format_datetime(past, usegmt=True)}, [0.0]),
        ({"retry-after-ms": "2500"}, [2.5]),
    ]
    with retry_env():
        for headers, expected in cases:
            error = status_error(RateLimitError, 429, "лимит", headers)
            calls = {"n": 0}

            def func(error=error):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise error
                return "ok"

            with patched_clock(forbid_jitter=True) as clock:
                assert memory.call_with_retry(func) == "ok"
            assert calls["n"] == 2
            assert clock.sleeps == expected

        future = status_error(
            RateLimitError,
            429,
            "позже",
            {"Retry-After": format_datetime(soon, usegmt=True)},
        )
        calls = {"n": 0}

        def func_future():
            calls["n"] += 1
            if calls["n"] == 1:
                raise future
            return "ok"

        with patched_clock(forbid_jitter=True) as clock:
            assert memory.call_with_retry(func_future) == "ok"
        assert len(clock.sleeps) == 1
        assert 4.0 <= clock.sleeps[0] <= 5.2

        broken = status_error(InternalServerError, 500, "битый", {"Retry-After": "soon"})
        calls = {"n": 0}

        def func_broken():
            calls["n"] += 1
            if calls["n"] == 1:
                raise broken
            return "ok"

        with patched_clock() as clock:
            assert memory.call_with_retry(func_broken) == "ok"
        assert clock.sleeps == [1.0]
    print("retry-after ok")


def test_env_overrides_and_safe_defaults():
    error = connection_error("обрыв")

    def run(outcomes):
        calls = {"n": 0}

        def func():
            item = outcomes[calls["n"]]
            calls["n"] += 1
            if isinstance(item, BaseException):
                raise item
            return item

        with patched_clock(jitter=1.0) as clock, capture_logs() as records:
            try:
                result = memory.call_with_retry(func)
            except Exception as exc:
                result = exc
        return result, calls["n"], clock.sleeps, warnings(records)

    with retry_env(API_MAX_RETRIES="0"):
        result, count, sleeps, logged = run([error, "нельзя"])
        assert result is error
        assert count == 1
        assert sleeps == []
        assert logged == []

    with retry_env(API_MAX_RETRIES="1"):
        second = status_error(InternalServerError, 500, "второй")
        result, count, sleeps, logged = run([error, second, "нельзя"])
        assert result is second
        assert count == 2
        assert sleeps == [1.25]
        assert len(logged) == 1

    with retry_env(API_RETRY_BASE_SECONDS="2"):
        third = status_error(APIStatusError, 500, "третий")
        result, count, sleeps, logged = run([error, timeout_error(), third])
        assert result is third
        assert count == 3
        assert sleeps == [2.5, 6.5]

    with retry_env(API_RETRY_BASE_SECONDS="2", API_RETRY_MAX_SECONDS="4"):
        result, count, sleeps, logged = run([error, timeout_error(), "готово"])
        assert result == "готово"
        assert sleeps == [2.5, 4.0]

    with retry_env(
        API_MAX_RETRIES="nope",
        API_RETRY_BASE_SECONDS="-1",
        API_RETRY_MAX_SECONDS="inf",
    ):
        result, count, sleeps, logged = run([error, error, "готово"])
        assert result == "готово"
        assert count == 3
        assert sleeps == [1.25, 3.25]

    with retry_env(API_MAX_RETRIES="  2  ", API_RETRY_BASE_SECONDS="1.5"):
        result, count, sleeps, logged = run([error, "готово"])
        assert result == "готово"
        assert sleeps == [1.875]
    print("env ok")


def test_sleep_is_refused_on_event_loop():
    error = connection_error("обрыв")

    async def direct():
        def fail():
            raise error

        with patched_clock() as clock:
            try:
                memory.call_with_retry(fail)
            except RuntimeError as exc:
                assert "event loop" in str(exc)
            else:
                raise AssertionError("sleep on the event loop is refused")
            assert clock.sleeps == []

    asyncio.run(direct())

    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        raise error

    saved_client = memory_common._client

    async def via_client():
        memory_common._client = FakeClient([])
        memory_common._client.chat.completions.create = create
        with patched_clock() as clock:
            try:
                memory.call_with_retry(
                    lambda: memory.get_client().chat.completions.create()
                )
            except RuntimeError as exc:
                assert "event loop" in str(exc)
                assert "LLM request" in str(exc)
            else:
                raise AssertionError("get_client on the event loop should refuse")
            assert clock.sleeps == []
            assert calls["n"] == 0

    try:
        asyncio.run(via_client())
    finally:
        memory_common._client = saved_client
    print("event loop ok")


def test_summary_retries_then_logs_usage_once():
    with sandbox() as temp, retry_env(), patched_clock() as clock, capture_logs() as records:
        history = make_history()
        diary = "старый дневник"
        with open(memory_common.SUMMARY_PATH, "w", encoding="utf-8") as handle:
            handle.write(diary)
        client = FakeClient([
            connection_error("обрыв саммари"),
            summary_response("новый дневник"),
        ])
        memory_common._client = client
        result = memory.auto_summarize(history)

        assert result == history[-memory_common.KEEP_AFTER_SUMMARY:]
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "новый дневник"
        assert len(client.completions_api.calls) == 2
        assert client.completions_api.calls[0] == client.completions_api.calls[1]
        assert client.completions_api.calls[0]["temperature"] == 0.8
        assert client.completions_api.calls[0]["extra_headers"]["x-grok-conv-id"] == "companion-summary"
        rows = read_usage(memory_common.USAGE_LOG_PATH)
        assert len(rows) == 1
        assert rows[0]["call_type"] == "summary"
        assert rows[0]["prompt_tokens"] == 20
        assert rows[0]["cached_tokens"] == 2
        assert rows[0]["completion_tokens"] == 8
        assert clock.sleeps == [1.0]
        assert any("retry 1 of 2" in message for message in warnings(records))

        failed = make_history()
        failed_original = json.loads(json.dumps(failed))
        with open(memory_common.SUMMARY_PATH, "w", encoding="utf-8") as handle:
            handle.write(diary)
        os.remove(memory_common.USAGE_LOG_PATH)
        shutil.rmtree(memory_common.ARCHIVE_DIR)
        last = status_error(InternalServerError, 503, "саммари недоступно")
        client = FakeClient([
            connection_error("раз"),
            timeout_error(),
            last,
        ])
        memory_common._client = client
        result = memory.auto_summarize(failed)
        assert result is failed
        assert failed == failed_original
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == diary
        assert not os.path.isdir(memory_common.ARCHIVE_DIR)
        assert read_usage(memory_common.USAGE_LOG_PATH) == []
        assert len(client.completions_api.calls) == 3
        assert any(
            "Error while updating memory" in message and "саммари недоступно" in message
            for message in warnings(records)
        )
    print("summary retry ok")


def test_reply_logs_usage_once_and_keeps_error_text():
    with sandbox(), retry_env(), patched_clock() as clock:
        client = FakeClient([
            status_error(RateLimitError, 429, "лимит", {"Retry-After": "2"}),
            status_error(InternalServerError, 500, "ещё раз"),
            llm_response("ответ компаньона", prompt=11, completion=4, cached=6),
        ])
        memory_common._client = client
        history = [{"role": "user", "content": "привет"}]
        reply = bot.request_reply(history, [{"role": "user", "content": "привет"}])
        assert reply == "ответ компаньона"
        assert len(client.completions_api.calls) == 3
        assert client.completions_api.calls[0] == client.completions_api.calls[-1]
        assert client.completions_api.calls[0]["temperature"] == 0.85
        assert client.completions_api.calls[0]["extra_headers"]["x-grok-conv-id"] == "companion-main"
        assert clock.sleeps == [2.0, 3.0]
        rows = read_usage(memory_common.USAGE_LOG_PATH)
        assert len(rows) == 1
        assert rows[0]["call_type"] == "reply"
        assert rows[0]["prompt_tokens"] == 11
        assert rows[0]["cached_tokens"] == 6
        assert rows[0]["completion_tokens"] == 4
        stored = json.load(open(memory_common.HISTORY_PATH, encoding="utf-8"))
        assert stored[-1]["content"] == "ответ компаньона"

        last = status_error(APIStatusError, 502, "последний сбой")
        client = FakeClient([
            connection_error("первый"),
            timeout_error(),
            last,
        ])
        memory_common._client = client
        if os.path.exists(memory_common.USAGE_LOG_PATH):
            os.remove(memory_common.USAGE_LOG_PATH)
        if os.path.exists(memory_common.HISTORY_PATH):
            os.remove(memory_common.HISTORY_PATH)
        untouched = [{"role": "user", "content": "одно"}]
        snapshot = json.loads(json.dumps(untouched))
        try:
            bot.request_reply(untouched, [{"role": "user", "content": "одно"}])
        except APIStatusError as exc:
            assert exc is last
        else:
            raise AssertionError("the reply should fail with the last error")
        assert untouched == snapshot
        assert not os.path.exists(memory_common.HISTORY_PATH)
        assert read_usage(memory_common.USAGE_LOG_PATH) == []
        assert len(client.completions_api.calls) == 3
    print("reply retry ok")


class FakeFrom:
    def __init__(self, user_id):
        self.id = user_id


class FakeChat:
    def __init__(self, chat_id):
        self.id = chat_id


class FakeMessage:
    def __init__(self, text, user_id=7, chat_id=70):
        self.text = text
        self.from_user = FakeFrom(user_id)
        self.chat = FakeChat(chat_id)
        self.answers = []

    async def answer(self, text, parse_mode=None):
        self.answers.append((text, parse_mode))


def test_user_message_stays_after_exhausted_retries():
    saved_allowed = os.environ.get("ALLOWED_USER_ID")
    saved_prepare = bot.prepare_context
    saved_client = memory_common._client
    os.environ["ALLOWED_USER_ID"] = "7"
    history = [{"role": "user", "content": "пока не записано"}]
    snapshot = json.loads(json.dumps(history))
    last = status_error(InternalServerError, 503, "последний")
    client = FakeClient([
        connection_error("первый"),
        timeout_error(),
        last,
    ])
    memory_common._client = client

    def prepare(text):
        return history, [{"role": "user", "content": text}]

    bot.prepare_context = prepare
    bot._user_locks.clear()
    message = FakeMessage("привет")
    output = io.StringIO()
    try:
        with retry_env(), patched_clock() as clock:
            with redirect_stdout(output):
                asyncio.run(bot.handle_message(message))
        assert message.answers == [(USER_ERROR, "Markdown")]
        assert history == snapshot
        assert client.completions_api.threads
        assert clock.threads
        main = threading.main_thread().name
        assert all(name != main for name in client.completions_api.threads)
        assert all(name != main for name in clock.threads)
        assert len(client.completions_api.calls) == 3
        assert clock.sleeps == [1.0, 3.0]
        printed = output.getvalue()
        assert printed.count("Error:") == 1
        assert "последний" in printed
    finally:
        bot.prepare_context = saved_prepare
        memory_common._client = saved_client
        bot._user_locks.clear()
        if saved_allowed is None:
            os.environ.pop("ALLOWED_USER_ID", None)
        else:
            os.environ["ALLOWED_USER_ID"] = saved_allowed
    print("user message ok")


def test_keyboard_interrupt_is_not_retried():
    calls = {"n": 0}

    def func():
        calls["n"] += 1
        raise KeyboardInterrupt()

    with retry_env(), patched_clock() as clock:
        try:
            memory.call_with_retry(func)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("KeyboardInterrupt should surface")
    assert calls["n"] == 1
    assert clock.sleeps == []
    print("interrupt ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_transient_then_success_returns_result()
    test_non_retryable_raises_immediately()
    test_all_attempts_reraise_last_error()
    test_retry_after_is_honored_and_capped()
    test_env_overrides_and_safe_defaults()
    test_sleep_is_refused_on_event_loop()
    test_summary_retries_then_logs_usage_once()
    test_reply_logs_usage_once_and_keeps_error_text()
    test_user_message_stays_after_exhausted_retries()
    test_keyboard_interrupt_is_not_retried()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
