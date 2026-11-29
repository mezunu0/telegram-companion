"""Background summarization only when COMPANION_BACKGROUND_SUMMARY is 1 or true.

Run from the repository root: python tests/test_background_summary.py
No network, Telegram, or a live diary.
"""

import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common
import companion.memory_diary as memory_diary
import companion.memory_usage as memory_usage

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
ENV_KEYS = (
    memory.BACKGROUND_SUMMARY_ENV,
    memory.DIARY_MAX_CHARS_ENV,
    "ALLOWED_USER_ID",
    "XAI_API_KEY",
    "TELEGRAM_TOKEN",
)


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class FakeMessage:
    def __init__(self, text, user_id=7, chat_id=70):
        self.text = text
        self.from_user = SimpleNamespace(id=user_id)
        self.chat = SimpleNamespace(id=chat_id)
        self.answers = []
        self.answered = threading.Event()

    async def answer(self, text, parse_mode=None):
        self.answers.append(text)
        self.answered.set()


class FakeBot:
    async def send_chat_action(self, **kwargs):
        return None


class FakeCompletions:
    def __init__(self, script):
        self.script = script
        self.calls = []
        self._lock = threading.Lock()

    def create(self, **kwargs):
        header = (kwargs.get("extra_headers") or {}).get("x-grok-conv-id")
        with self._lock:
            self.calls.append(header)
        action = self.script.get(header)
        if action is None:
            action = self.script.get("reply")
        if callable(action):
            action = action(kwargs)
        if isinstance(action, BaseException):
            raise action
        if isinstance(action, str):
            content = action
        else:
            content = action
        message = SimpleNamespace(content=content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(
                prompt_tokens=3,
                completion_tokens=2,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )


class FakeClient:
    def __init__(self, script):
        self.completions_api = FakeCompletions(script)
        self.chat = SimpleNamespace(completions=self.completions_api)


def summary_text(summary, facts=None):
    lines = ["===SUMMARY===", summary, "===FACTS==="]
    for fact in facts or []:
        lines.append(f"- {fact}")
    lines.append("===END===")
    return "\n".join(lines)


def make_history(count, prefix="реплика"):
    history = []
    for index in range(count):
        history.append({
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"{prefix}-{index}",
            "timestamp": f"2026-04-01T00:{index // 60:02d}:{index % 60:02d}+03:00",
        })
    return history


def write_text(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


@contextmanager
def sandbox():
    temp = tempfile.mkdtemp(prefix="bg-summary-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_env = {key: os.environ.get(key) for key in ENV_KEYS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
        "_reply_context_metrics": memory_usage._reply_context_metrics,
        "_summary_gate": memory_diary._summary_gate,
    }
    saved_tasks = set(memory._background_tasks)
    saved_bot = bot.bot
    memory_common.DATA_DIR = temp
    memory_common.SUMMARY_PATH = os.path.join(temp, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common.USAGE_LOG_PATH = os.path.join(temp, "usage_log.jsonl")
    memory_common._client = None
    memory_common._embedder = None
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None
    memory._archive_files_cache.clear()
    memory_usage._reply_context_metrics = None
    memory_diary._summary_gate = memory._SummaryGate()
    memory._background_tasks.clear()
    bot._user_locks.clear()
    bot.bot = FakeBot()
    os.environ["ALLOWED_USER_ID"] = "7"
    os.environ["XAI_API_KEY"] = "xai-test"
    os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
    os.environ.pop(memory.BACKGROUND_SUMMARY_ENV, None)
    os.environ.pop(memory.DIARY_MAX_CHARS_ENV, None)
    capture = Capture()
    memory.logger.addHandler(capture)
    try:
        yield temp, capture
    finally:
        memory.logger.removeHandler(capture)
        for task in list(memory._background_tasks):
            if not task.done():
                task.cancel()
        memory._background_tasks.clear()
        memory._background_tasks.update(saved_tasks)
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        for name, value in saved_runtime.items():
            if name == "_archive_files_cache":
                memory._archive_files_cache.clear()
                memory._archive_files_cache.update(value)
            else:
                memory_slots.write(name, value)
        bot.bot = saved_bot
        bot._user_locks.clear()
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(temp, ignore_errors=True)


def set_flag(value):
    if value is None:
        os.environ.pop(memory.BACKGROUND_SUMMARY_ENV, None)
    else:
        os.environ[memory.BACKGROUND_SUMMARY_ENV] = value


def test_flag_parser_matches_archive_bool():
    assert memory.BACKGROUND_SUMMARY_ENV == "COMPANION_BACKGROUND_SUMMARY"
    saved = os.environ.get(memory.BACKGROUND_SUMMARY_ENV)
    try:
        for value in (None, "", "0", "false", "False", "no", "yes", "2", "1.0", " truee "):
            set_flag(value)
            assert memory.background_summary_enabled() is False, value
            assert memory.background_summary_enabled() == memory._archive_bool_enabled(
                memory.BACKGROUND_SUMMARY_ENV
            )
        for value in ("1", " 1 ", "true", "TRUE", " True\t"):
            set_flag(value)
            assert memory.background_summary_enabled() is True, value
    finally:
        if saved is None:
            os.environ.pop(memory.BACKGROUND_SUMMARY_ENV, None)
        else:
            os.environ[memory.BACKGROUND_SUMMARY_ENV] = saved
    print("flag parser ok")


def test_off_values_still_summarize_before_reply():
    """Flag off: summarization finishes before the reply and does not move to the background."""
    off_values = (None, "", "0", "false", "yes")
    for value in off_values:
        order = []
        release = threading.Event()
        started = threading.Event()

        def fake_summarize(history, reload_history=False, _release=release, _started=started, _order=order):
            assert reload_history is False
            _order.append("summarize-start")
            _started.set()
            assert _release.wait(3), "синхронную саммаризацию не отпустили"
            _order.append("summarize-end")
            return history

        with sandbox():
            set_flag(value)
            memory.save_history(make_history(memory_common.SUMMARIZE_THRESHOLD - 1))
            write_text(memory_common.SUMMARY_PATH, "старый дневник")
            memory_common._client = FakeClient({
                "companion-main": "ответ компаньона",
            })
            previous = memory.auto_summarize
            memory.auto_summarize = fake_summarize
            memory_diary.auto_summarize = memory.auto_summarize
            message = FakeMessage("реплика порога")
            try:
                async def scenario():
                    task = asyncio.create_task(bot.handle_message(message))
                    assert await asyncio.to_thread(started.wait, 3)
                    await asyncio.sleep(0.05)
                    assert message.answers == [], value
                    assert memory._background_tasks == set()
                    release.set()
                    await task

                asyncio.run(scenario())
            finally:
                memory.auto_summarize = previous
                memory_diary.auto_summarize = memory.auto_summarize
                release.set()
            assert message.answers == ["ответ компаньона"], value
            assert order == ["summarize-start", "summarize-end"], (value, order)
            assert memory_diary._summary_gate.active() is False
    print("sync path still waits ok")


def test_on_sends_reply_before_summary_finishes():
    for value in ("1", "true", " TRUE "):
        release = threading.Event()
        started = threading.Event()
        thread_names = []

        def fake_summarize(history, reload_history=False, _release=release, _started=started):
            assert reload_history is True
            thread_names.append(threading.current_thread().name)
            _started.set()
            assert _release.wait(3)
            return ["хвост"]

        with sandbox() as (_temp, capture):
            set_flag(value)
            memory.save_history(make_history(memory_common.SUMMARIZE_THRESHOLD))
            memory_common._client = FakeClient({"companion-main": "ответ компаньона"})
            previous = memory.auto_summarize
            memory.auto_summarize = fake_summarize
            memory_diary.auto_summarize = memory.auto_summarize
            message = FakeMessage("реплика после порога")
            try:
                async def scenario():
                    ticks = []

                    async def heartbeat():
                        for _ in range(4):
                            ticks.append(time.monotonic())
                            await asyncio.sleep(0.02)

                    task = asyncio.create_task(bot.handle_message(message))
                    assert await asyncio.to_thread(started.wait, 3)
                    assert message.answers == ["ответ компаньона"]
                    pulse = asyncio.create_task(heartbeat())
                    await pulse
                    assert len(ticks) == 4
                    assert not release.is_set()
                    release.set()
                    await task
                    await memory.drain_background_summary()

                asyncio.run(scenario())
            finally:
                memory.auto_summarize = previous
                memory_diary.auto_summarize = memory.auto_summarize
                release.set()
            assert any("Background summarization started" in line for line in capture.lines), capture.lines
            assert any("Background summarization finished" in line for line in capture.lines)
            assert thread_names
            assert all(name != threading.main_thread().name for name in thread_names), thread_names
            assert memory_diary._summary_gate.active() is False
    print("reply before summary ok")


def test_message_during_summary_survives_and_diary_commits():
    release = threading.Event()
    started = threading.Event()
    summary_threads = []

    def on_summary(_kwargs):
        summary_threads.append(threading.current_thread().name)
        started.set()
        assert release.wait(3), "саммаризацию не отпустили"
        return summary_text("дневник со снимка", ["факт из снимка"])

    def on_reply(kwargs):
        last_user = ""
        for item in kwargs.get("messages") or []:
            if item.get("role") == "user":
                last_user = item.get("content") or ""
        if "свежая реплика" in last_user:
            return "ответ на свежую"
        return "ответ на первую"

    with sandbox() as (_temp, capture):
        set_flag("1")
        memory.save_history(make_history(memory_common.SUMMARIZE_THRESHOLD - 1))
        write_text(memory_common.SUMMARY_PATH, "прежний дневник")
        client = FakeClient({
            "companion-summary": on_summary,
            "reply": on_reply,
        })
        memory_common._client = client
        first = FakeMessage("первая реплика порога")
        second = FakeMessage("свежая реплика во время саммари")

        async def scenario():
            first_task = asyncio.create_task(bot.handle_message(first))
            assert await asyncio.to_thread(started.wait, 3)
            assert first.answers == ["ответ на первую"]
            assert client.completions_api.calls.count("companion-summary") == 1
            second_task = asyncio.create_task(bot.handle_message(second))
            await second_task
            assert second.answers == ["ответ на свежую"]
            assert client.completions_api.calls.count("companion-summary") == 1
            assert any(
                "Background summarization skipped: already running" in line
                for line in capture.lines
            )
            release.set()
            await first_task
            await memory.drain_background_summary()

        try:
            asyncio.run(scenario())
        finally:
            release.set()

        assert client.completions_api.calls.count("companion-summary") == 1
        assert "companion-summary-cap" not in client.completions_api.calls
        history = memory.load_history()
        contents = [item.get("content") for item in history]
        assert "первая реплика порога" in contents
        assert "ответ на первую" in contents
        assert "свежая реплика во время саммари" in contents
        assert "ответ на свежую" in contents
        assert len(history) == memory_common.KEEP_AFTER_SUMMARY + 2
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "дневник со снимка"
        facts = json.load(open(memory_common.FACTS_PATH, encoding="utf-8"))
        assert facts == ["факт из снимка"]
        archived = []
        for name in os.listdir(memory_common.ARCHIVE_DIR):
            if name.endswith(".json"):
                archived.extend(json.load(open(os.path.join(memory_common.ARCHIVE_DIR, name), encoding="utf-8")))
        archived_text = [item.get("content") for item in archived]
        assert "реплика-0" in archived_text
        assert "свежая реплика во время саммари" not in archived_text
        assert "ответ на свежую" not in archived_text
        assert not os.path.exists(memory._commit_path())
        assert summary_threads
        assert all(name != threading.main_thread().name for name in summary_threads)
        assert any("Background summarization finished" in line for line in capture.lines)
    print("concurrent message kept ok")


def test_overlapping_triggers_do_not_run_two_jobs_or_follow_up():
    release = threading.Event()
    started = threading.Event()
    state = {"current": 0, "max": 0, "calls": 0}
    guard = threading.Lock()

    def fake_summarize(history, reload_history=False):
        assert reload_history is True
        with guard:
            state["calls"] += 1
            state["current"] += 1
            state["max"] = max(state["max"], state["current"])
        started.set()
        assert release.wait(3)
        with guard:
            state["current"] -= 1
        # History on disk is not trimmed: the threshold stays, and a repeat does not start on its own.
        return ["не-снимок"]

    with sandbox() as (_temp, capture):
        set_flag("true")
        memory.save_history(make_history(memory_common.SUMMARIZE_THRESHOLD))
        memory_common._client = FakeClient({"companion-main": "ответ компаньона"})
        previous = memory.auto_summarize
        memory.auto_summarize = fake_summarize
        memory_diary.auto_summarize = memory.auto_summarize
        first = FakeMessage("первая")
        second = FakeMessage("вторая")
        third = FakeMessage("третья")
        try:
            async def scenario():
                first_task = asyncio.create_task(bot.handle_message(first))
                assert await asyncio.to_thread(started.wait, 3)
                second_task = asyncio.create_task(bot.handle_message(second))
                await second_task
                assert state["calls"] == 1
                assert state["current"] == 1
                assert state["max"] == 1
                release.set()
                await first_task
                await memory.drain_background_summary()
                assert state["calls"] == 1
                assert state["current"] == 0
                await asyncio.sleep(0.05)
                assert state["calls"] == 1
                await bot.handle_message(third)
                await memory.drain_background_summary()

            asyncio.run(scenario())
        finally:
            memory.auto_summarize = previous
            memory_diary.auto_summarize = memory.auto_summarize
            release.set()
        assert state["calls"] == 2
        assert state["max"] == 1
        history = memory.load_history()
        contents = [item.get("content") for item in history]
        assert "первая" in contents
        assert "вторая" in contents
        assert "третья" in contents
        json.dumps(history)
        assert any(
            "Background summarization skipped: already running" in line
            for line in capture.lines
        )
    print("single flight ok")


def test_failed_summary_keeps_diary_and_archive():
    archive_dir = None
    with sandbox() as (temp, capture):
        set_flag("1")
        archive_dir = memory_common.ARCHIVE_DIR
        os.makedirs(archive_dir)
        archive_path = os.path.join(archive_dir, "2026-01.json")
        archive_bytes = json.dumps(
            [{"role": "user", "content": "уже в архиве", "timestamp": "2026-01-02T00:00:00+03:00"}],
            ensure_ascii=False,
        ).encode("utf-8")
        with open(archive_path, "wb") as handle:
            handle.write(archive_bytes)
        embed_bytes = b"keep-embeddings"
        with open(memory_common.ARCHIVE_EMBEDDINGS_PATH, "wb") as handle:
            handle.write(embed_bytes)
        diary = "прежний полный дневник"
        write_text(memory_common.SUMMARY_PATH, diary)
        history = make_history(memory_common.SUMMARIZE_THRESHOLD)
        memory.save_history(history)
        memory_common._client = FakeClient({
            "companion-summary": RuntimeError("сеть саммари недоступна"),
        })
        memory.run_background_summary()
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == diary
        assert open(archive_path, "rb").read() == archive_bytes
        assert open(memory_common.ARCHIVE_EMBEDDINGS_PATH, "rb").read() == embed_bytes
        assert memory.load_history() == history
        assert not os.path.exists(memory._commit_path())
        assert any("Background summarization failed" in line for line in capture.lines)
        assert not any("Background summarization finished" in line for line in capture.lines)
        assert temp
    print("failed summary keeps files ok")


def test_commit_recovery_does_not_call_the_model_again():
    with sandbox():
        set_flag("1")
        write_text(memory_common.SUMMARY_PATH, "прежний полный дневник")
        history = make_history(memory_common.SUMMARIZE_THRESHOLD)
        memory.save_history(history)
        client = FakeClient({
            "companion-summary": summary_text("дневник после фиксации", ["факт фиксации"]),
        })
        memory_common._client = client
        real_save = memory.save_summary

        def fail_save(_text):
            raise RuntimeError("diary write failed")

        memory.save_summary = fail_save
        memory_diary.save_summary = memory.save_summary
        try:
            memory.run_background_summary()
        finally:
            memory.save_summary = real_save
            memory_diary.save_summary = memory.save_summary
        assert len(client.completions_api.calls) == 1
        assert client.completions_api.calls[0] == "companion-summary"
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "прежний полный дневник"
        assert os.path.exists(memory._commit_path())
        arrived = memory.stamp_message({
            "role": "user",
            "content": "пришло пока фиксация лежала",
        })
        memory.append_turn_message(arrived)
        restored, busy = memory.recover_memory_commit(memory.load_history())
        assert busy is True
        assert len(client.completions_api.calls) == 1
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "дневник после фиксации"
        contents = [item.get("content") for item in restored]
        assert contents[-1] == "пришло пока фиксация лежала"
        assert len(restored) == memory_common.KEEP_AFTER_SUMMARY + 1
        disk = memory.load_history()
        assert [item.get("content") for item in disk] == contents
        assert not os.path.exists(memory._commit_path())
    print("commit recovery ok")


def test_cap_still_runs_on_background_path():
    seen = []
    original = memory._enforce_diary_cap

    def spy(summary_part):
        seen.append(summary_part)
        return original(summary_part)

    long_diary = "длинный дневник " + ("а" * 40)
    short_diary = "короткий дневник"
    with sandbox():
        set_flag("1")
        os.environ[memory.DIARY_MAX_CHARS_ENV] = "20"
        write_text(memory_common.SUMMARY_PATH, "старый дневник")
        memory.save_history(make_history(memory_common.SUMMARIZE_THRESHOLD))
        client = FakeClient({
            "companion-summary": summary_text(long_diary, ["факт"]),
            "companion-summary-cap": "===SUMMARY===\n" + short_diary + "\n===END===",
        })
        memory_common._client = client
        memory._enforce_diary_cap = spy
        memory_diary._enforce_diary_cap = memory._enforce_diary_cap
        try:
            memory.run_background_summary()
        finally:
            memory._enforce_diary_cap = original
            memory_diary._enforce_diary_cap = memory._enforce_diary_cap
        assert seen == [long_diary]
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == short_diary
        assert client.completions_api.calls == ["companion-summary", "companion-summary-cap"]
    print("background cap ok")


def test_new_gate_is_not_stuck_after_restart():
    with sandbox() as (temp, capture):
        stuck = memory._SummaryGate()
        assert stuck.try_begin() is True
        assert stuck.try_begin() is False
        assert stuck.active() is True
        fresh = memory._SummaryGate()
        assert fresh.active() is False
        assert fresh.try_begin() is True
        assert not os.path.exists(os.path.join(temp, "summary.lock"))
        assert not os.path.exists(os.path.join(memory_common.DATA_DIR, "background_summary.lock"))

        set_flag("1")
        memory_diary._summary_gate = stuck
        memory.save_history(make_history(memory_common.SUMMARIZE_THRESHOLD))
        memory_common._client = FakeClient({"companion-main": "ответ"})
        previous = memory.auto_summarize

        def fast(history, reload_history=False):
            assert reload_history is True
            return ["готово"]

        memory.auto_summarize = fast
        memory_diary.auto_summarize = memory.auto_summarize
        try:
            async def scenario():
                message = FakeMessage("реплика")
                await bot.handle_message(message)
                assert message.answers == ["ответ"]
                assert any(
                    "skipped: already running" in line for line in capture.lines
                )
                assert memory._background_tasks == set()
                memory_diary._summary_gate = memory._SummaryGate()
                capture.lines.clear()
                again = FakeMessage("после рестарта")
                await bot.handle_message(again)
                await memory.drain_background_summary()
                assert again.answers == ["ответ"]
                assert any("Background summarization started" in line for line in capture.lines)
                assert memory_diary._summary_gate.active() is False

            asyncio.run(scenario())
        finally:
            memory.auto_summarize = previous
            memory_diary.auto_summarize = memory.auto_summarize
    print("fresh gate ok")


def main():
    test_flag_parser_matches_archive_bool()
    test_off_values_still_summarize_before_reply()
    test_on_sends_reply_before_summary_finishes()
    test_message_during_summary_survives_and_diary_commits()
    test_overlapping_triggers_do_not_run_two_jobs_or_follow_up()
    test_failed_summary_keeps_diary_and_archive()
    test_commit_recovery_does_not_call_the_model_again()
    test_cap_still_runs_on_background_path()
    test_new_gate_is_not_stuck_after_restart()
    print("all background summary checks passed")


if __name__ == "__main__":
    main()
