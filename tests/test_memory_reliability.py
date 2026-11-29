"""Freshness, dates, diary snapshots, a commit after a failure, and context sizes.

Run from the repository root: python tests/test_memory_reliability.py
No network, xAI, or embedding model.
"""

import asyncio
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager, redirect_stderr
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import memory_slots
import companion.memory_diary as memory_diary
import companion.memory_common as memory_common
import companion.memory_facts as memory_facts
import companion.memory_archive as memory_archive
import companion.memory_usage as memory_usage
import companion.memory_history as memory_history

SECRET = "секрет-для-лога-xyz"
UTC = ZoneInfo("UTC")
PATH_ATTRS = (
    "DATA_DIR",
    "SUMMARY_PATH",
    "HISTORY_PATH",
    "FACTS_PATH",
    "EMBEDDINGS_CACHE_PATH",
    "ARCHIVE_DIR",
    "ARCHIVE_EMBEDDINGS_PATH",
    "USAGE_LOG_PATH",
    "SYSTEM_PROMPT_PATH",
    "PERSONALITY_PATH",
)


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


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, responses):
        self.completions_api = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions_api)


def summary_response(summary, facts=None, prompt=20, completion=8, cached=2):
    lines = ["===SUMMARY===", summary, "===FACTS==="]
    for fact in facts or []:
        lines.append(f"- {fact}")
    lines.append("===END===")
    message = SimpleNamespace(content="\n".join(lines))
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def make_history(count, prefix="реплика"):
    history = []
    for index in range(count):
        role = "user" if index % 2 == 0 else "assistant"
        history.append({
            "role": role,
            "content": f"{prefix}-{index}",
            "timestamp": f"2026-11-01T10:{index % 60:02d}:00+03:00",
        })
    return history


def read_archive():
    if not os.path.isdir(memory_common.ARCHIVE_DIR):
        return []
    messages = []
    for name in sorted(os.listdir(memory_common.ARCHIVE_DIR)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(memory_common.ARCHIVE_DIR, name), encoding="utf-8") as handle:
            messages.extend(json.load(handle))
    return messages


def read_usage():
    if not os.path.exists(memory_common.USAGE_LOG_PATH):
        return []
    rows = []
    with open(memory_common.USAGE_LOG_PATH, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def snapshot_files():
    directory = os.path.join(memory_common.DATA_DIR, "summary_snapshots")
    if not os.path.isdir(directory):
        return []
    found = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                found.append((name, handle.read()))
    return found


@contextmanager
def sandbox():
    temp = tempfile.mkdtemp(prefix="memory-reliability-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_reply_context_metrics": memory_usage._reply_context_metrics,
        "get_relevant_facts": memory.get_relevant_facts,
        "get_relevant_archive": memory.get_relevant_archive,
        "get_embedder": memory.get_embedder,
    }
    saved_zone = os.environ.get("BOT_TIMEZONE")
    memory_common.DATA_DIR = temp
    memory_common.SUMMARY_PATH = os.path.join(temp, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common.USAGE_LOG_PATH = os.path.join(temp, "usage_log.jsonl")
    memory_common.SYSTEM_PROMPT_PATH = os.path.join(temp, "system_prompt.txt")
    memory_common.PERSONALITY_PATH = os.path.join(temp, "personality.txt")
    memory_common._client = None
    memory_common._embedder = None
    memory_usage._reply_context_metrics = None
    os.environ["BOT_TIMEZONE"] = "UTC"
    try:
        yield temp
    finally:
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        for name, value in saved_runtime.items():
            memory_slots.write(name, value)
        if saved_zone is None:
            os.environ.pop("BOT_TIMEZONE", None)
        else:
            os.environ["BOT_TIMEZONE"] = saved_zone
        shutil.rmtree(temp, ignore_errors=True)


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def test_recency_handles_aware_naive_bad_and_future():
    now = datetime(2026, 11, 9, 0, 0, tzinfo=UTC)
    with sandbox():
        assert memory.recency_bonus("2026-11-06T03:00:00+03:00", now=now) == 0.20
        assert memory.recency_bonus("2026-11-01T01:00:00+03:00", now=now) == 0.10
        # A stamp with no zone is read as the configured zone (UTC).
        assert memory.recency_bonus("2026-11-01T01:00:00", now=now) == 0.20
        assert memory.recency_bonus("2026-11-01T01:00:00+00:00", now=now) == 0.20
        assert memory.recency_bonus("2026-10-31T22:00:00+00:00", now=now) == 0.10
        assert memory.recency_bonus("2026-09-30T03:00:00+03:00", now=now) == 0.05
        assert memory.recency_bonus("2026-07-01T03:00:00+03:00", now=now) == 0.0
        assert memory.recency_bonus("not-a-date", now=now) == 0.0
        assert memory.recency_bonus("", now=now) == 0.0
        assert memory.recency_bonus(None, now=now) == 0.0
        assert memory.recency_bonus("   ", now=now) == 0.0
        assert memory.recency_bonus("2026-11-10T03:00:00+03:00", now=now) == 0.20
        assert memory.recency_bonus("2027-06-01T00:00:00+03:00", now=now) == 0.20
    print("recency ok")


def test_summary_and_archive_keep_event_dates():
    with sandbox():
        legacy = {"role": "user", "content": "без метки"}
        aware = {
            "role": "assistant",
            "content": "с меткой",
            "timestamp": "2026-11-04T18:30:00+03:00",
        }
        utc = {
            "role": "user",
            "content": "из UTC",
            "timestamp": "2026-10-31T22:00:00+00:00",
        }
        broken = {"role": "user", "content": "битая", "timestamp": "вчера"}
        assert memory.format_summary_dialogue([legacy, aware, utc, broken]) == "\n".join([
            "user: без метки",
            "[2026-11-04 15:30] assistant: с меткой",
            "[2026-10-31 22:00] user: из UTC",
            "user: битая",
        ])
        assert memory.archive_fragment_text(legacy) == "User: без метки"
        assert memory.archive_fragment_text(aware) == "Companion (2026-11-04): с меткой"
        assert memory.archive_fragment_text(utc) == "User (2026-10-31): из UTC"
        assert memory.archive_fragment_text(broken) == "User: битая"
        assert memory.archive_fragment_text({"role": "user", "content": "  "}) is None

        history = make_history(memory_common.SUMMARIZE_THRESHOLD)
        memory_common._client = FakeClient([summary_response("новый дневник целиком")])
        memory.auto_summarize(history)
        user = memory_common._client.completions_api.calls[0]["messages"][1]["content"]
        system = memory_common._client.completions_api.calls[0]["messages"][0]["content"]
        assert "[2026-11-01 07:00] user: реплика-0" in user
        assert "If there is no prefix, do not invent a date for that turn." in system
        assert "Put the ### line on the run date" in system
        assert "Limit for the whole summary file" in system
        assert "full summary text" in system
        assert memory.MODEL == "grok-4.20-0309-non-reasoning"
        assert memory_common.SUMMARIZE_THRESHOLD == 55
        assert memory_common.KEEP_AFTER_SUMMARY == 25
    print("event dates ok")


def test_snapshot_collision_and_failure_and_long_diary():
    with sandbox():
        write_text(memory_common.SUMMARY_PATH, "прежний дневник")

        class FrozenDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 11, 7, 12, 0, 0)

        saved_datetime = memory_common.datetime
        memory_common.datetime = FrozenDateTime
        try:
            first = memory.snapshot_previous_diary()
            second = memory.snapshot_previous_diary()
        finally:
            memory_common.datetime = saved_datetime
        files = dict(snapshot_files())
        assert set(files) == {
            "20261107T120000000000.txt",
            "20261107T120000000000-1.txt",
        }
        assert first == "20261107T120000000000.txt"
        assert second == "20261107T120000000000-1.txt"
        assert files[first] == files[second] == "прежний дневник".encode("utf-8")

        def broken_snapshot():
            raise OSError("no space")

        saved_snapshot = memory.snapshot_previous_diary
        memory.snapshot_previous_diary = broken_snapshot
        memory_diary.snapshot_previous_diary = memory.snapshot_previous_diary
        history = make_history(memory_common.SUMMARIZE_THRESHOLD)
        long_diary = "Д" * 13000
        memory_common._client = FakeClient([summary_response(long_diary, facts=["новый факт"])])
        try:
            try:
                memory.auto_summarize(history)
            except memory.MemoryCommitError:
                pass
            else:
                raise AssertionError("a snapshot failure should stop the diary replacement")
        finally:
            memory.snapshot_previous_diary = saved_snapshot
            memory_diary.snapshot_previous_diary = memory.snapshot_previous_diary
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "прежний дневник"
        assert read_archive() == []
        assert not os.path.exists(memory_common.FACTS_PATH)
        assert len(memory_common._client.completions_api.calls) == 1

        result = memory.auto_summarize(history)
        assert len(memory_common._client.completions_api.calls) == 1
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == long_diary
        assert len(result) == memory_common.KEEP_AFTER_SUMMARY
        assert [item["content"] for item in result] == [
            item["content"] for item in history[-memory_common.KEEP_AFTER_SUMMARY:]
        ]
        archived = read_archive()
        departed = history[:-memory_common.KEEP_AFTER_SUMMARY]
        assert [item["content"] for item in archived] == [item["content"] for item in departed]
        assert len(archived) == len(departed)
        facts = json.load(open(memory_common.FACTS_PATH, encoding="utf-8"))
        assert facts == ["новый факт"]
        payloads = [payload.decode("utf-8") for _name, payload in snapshot_files()]
        assert "прежний дневник" in payloads
        assert not os.path.exists(memory._commit_path())
    print("snapshot ok")


def test_commit_survives_summary_archive_and_history_interruptions():
    with sandbox():
        write_text(memory_common.SUMMARY_PATH, "старый дневник")
        history = make_history(memory_common.SUMMARIZE_THRESHOLD)
        memory.save_history(history[:-1])
        memory_common._client = FakeClient([
            summary_response("дневник после сбоя", facts=["факт один"]),
        ])
        real_archive = memory.save_to_archive

        def fail_archive(messages, month=None):
            raise RuntimeError("failed before the archive")

        memory.save_to_archive = fail_archive
        memory_archive.save_to_archive = memory.save_to_archive
        try:
            try:
                memory.auto_summarize(list(history))
            except memory.MemoryCommitError:
                pass
            else:
                raise AssertionError("an archive failure should surface")
        finally:
            memory.save_to_archive = real_archive
            memory_archive.save_to_archive = memory.save_to_archive

        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "дневник после сбоя"
        assert json.load(open(memory_common.FACTS_PATH, encoding="utf-8")) == ["факт один"]
        assert read_archive() == []
        assert len(json.load(open(memory_common.HISTORY_PATH, encoding="utf-8"))) == (
            memory_common.SUMMARIZE_THRESHOLD - 1
        )
        assert len(memory_common._client.completions_api.calls) == 1

        disk = memory.load_history()
        restored, busy = memory.recover_memory_commit(disk)
        assert busy is True
        assert len(memory_common._client.completions_api.calls) == 1
        assert [item["content"] for item in restored] == [
            item["content"] for item in history[-memory_common.KEEP_AFTER_SUMMARY:]
        ]
        assert restored[-1]["content"] == history[-1]["content"]
        archived = read_archive()
        assert len(archived) == memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
        assert [item["content"] for item in archived] == [
            item["content"] for item in history[:-memory_common.KEEP_AFTER_SUMMARY]
        ]
        again, busy_again = memory.recover_memory_commit(memory.load_history())
        assert busy_again is False
        assert again == memory.load_history()
        assert len(read_archive()) == len(archived)
        assert json.load(open(memory_common.FACTS_PATH, encoding="utf-8")) == ["факт один"]

        # A second successful pass over the same source is not called:
        # the history is already short, and the model stays quiet.
        assert memory.auto_summarize(memory.load_history()) == memory.load_history()
        assert len(memory_common._client.completions_api.calls) == 1
    print("resume after summary ok")


def test_archive_and_history_interruption_do_not_duplicate():
    with sandbox():
        history = make_history(memory_common.SUMMARIZE_THRESHOLD, prefix="кусок")
        memory_common._client = FakeClient([summary_response("дневник")])
        real_history = memory.save_history
        state = {"raised": False}

        def fail_once(items):
            real_history(items)
            if not state["raised"]:
                state["raised"] = True
                raise RuntimeError("failed after history")

        memory.save_history = fail_once
        memory_history.save_history = memory.save_history
        try:
            try:
                memory.auto_summarize(list(history))
            except memory.MemoryCommitError:
                pass
            else:
                raise AssertionError("a failure after writing history should surface")
        finally:
            memory.save_history = real_history
            memory_history.save_history = memory.save_history

        assert len(read_archive()) == memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
        stored = memory.load_history()
        assert [item["content"] for item in stored] == [
            item["content"] for item in history[-memory_common.KEEP_AFTER_SUMMARY:]
        ]
        memory.auto_summarize(list(history))
        assert len(memory_common._client.completions_api.calls) == 1
        assert len(read_archive()) == memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
        assert [item["content"] for item in memory.load_history()] == [
            item["content"] for item in stored
        ]
    print("resume after history ok")


def test_corrupt_archive_is_not_overwritten():
    with sandbox():
        os.makedirs(memory_common.ARCHIVE_DIR)
        month = os.path.join(
            memory_common.ARCHIVE_DIR,
            datetime.now().strftime("%Y-%m") + ".json",
        )
        garbage = b"\xff\xfe not-json"
        with open(month, "wb") as handle:
            handle.write(garbage)
        history = make_history(memory_common.SUMMARIZE_THRESHOLD, prefix="архив")
        memory_common._client = FakeClient([summary_response("дневник архива")])
        memory.auto_summarize(history)
        assert open(month, "rb").read() != garbage
        preserved = [
            name for name in os.listdir(memory_common.ARCHIVE_DIR) if ".corrupt-" in name
        ]
        assert len(preserved) == 1
        with open(os.path.join(memory_common.ARCHIVE_DIR, preserved[0]), "rb") as handle:
            assert handle.read() == garbage
        archived = read_archive()
        assert [item["content"] for item in archived] == [
            item["content"] for item in history[:-memory_common.KEEP_AFTER_SUMMARY]
        ]
    print("corrupt archive ok")


def test_reply_failure_keeps_user_message_and_does_not_rearchive():
    with sandbox():
        memory.get_relevant_facts = lambda *args, **kwargs: ""
        memory_facts.get_relevant_facts = memory.get_relevant_facts
        memory.get_relevant_archive = lambda *args, **kwargs: ""
        memory_archive.get_relevant_archive = memory.get_relevant_archive
        prior = make_history(memory_common.SUMMARIZE_THRESHOLD - 1, prefix="было")
        memory.save_history(prior)
        memory_common._client = FakeClient([
            summary_response("после ответа"),
            RuntimeError("ответ не записан"),
        ])
        history, _messages = bot.prepare_context("новая реплика")
        try:
            bot.request_reply(history, [{"role": "user", "content": "новая реплика"}])
        except RuntimeError as exc:
            assert "ответ не записан" in str(exc)
        else:
            raise AssertionError("a reply failure should surface")

        stored = memory.load_history()
        assert stored[-1]["content"] == "новая реплика"
        assert stored[-1]["role"] == "user"
        assert len(stored) == memory_common.KEEP_AFTER_SUMMARY
        assert len(read_archive()) == memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
        calls = len(memory_common._client.completions_api.calls)
        bot.prepare_context("ещё реплика")
        assert len(memory_common._client.completions_api.calls) == calls
        assert len(read_archive()) == memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
        kept = memory.load_history()
        assert kept[-2]["content"] == "новая реплика"
        assert kept[-1]["content"] == "ещё реплика"
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "после ответа"
    print("reply failure ok")


def test_short_reply_failure_keeps_user_text():
    with sandbox():
        memory.get_relevant_facts = lambda *args, **kwargs: ""
        memory_facts.get_relevant_facts = memory.get_relevant_facts
        memory.get_relevant_archive = lambda *args, **kwargs: ""
        memory_archive.get_relevant_archive = memory.get_relevant_archive
        memory.save_history([{
            "role": "user",
            "content": "раньше",
            "timestamp": "2026-11-01T10:00:00+03:00",
        }])
        memory_common._client = FakeClient([RuntimeError("нет ответа")])
        history, _messages = bot.prepare_context("только что")
        try:
            bot.request_reply(history, [])
        except RuntimeError:
            pass
        else:
            raise AssertionError("a reply failure should surface")
        stored = memory.load_history()
        assert [item["content"] for item in stored] == ["раньше", "только что"]
        assert read_archive() == []
        assert not os.path.exists(memory_common.SUMMARY_PATH)
        assert len(memory_common._client.completions_api.calls) == 1
    print("short reply failure ok")


def test_context_metrics_are_char_counts_without_text():
    with sandbox():
        diary = "### 2026-11-01\n" + ("а" * 12001)
        write_text(memory_common.SYSTEM_PROMPT_PATH, "система")
        write_text(memory_common.PERSONALITY_PATH, "личность")
        write_text(memory_common.SUMMARY_PATH, diary)
        memory.get_relevant_facts = lambda *args, **kwargs: "факты " + SECRET
        memory_facts.get_relevant_facts = memory.get_relevant_facts
        memory.get_relevant_archive = lambda *args, **kwargs: "архив " + SECRET
        memory_archive.get_relevant_archive = memory.get_relevant_archive
        history = [
            {"role": "user", "content": SECRET, "timestamp": "2026-11-01T10:00:00+03:00"},
            {"role": "assistant", "content": "ответ", "timestamp": "2026-11-01T10:01:00+03:00"},
            {"role": "user", "content": "хвост"},
        ]
        messages = memory.build_messages(history, user_message="хвост", now=datetime(2026, 11, 7, 9, 0, tzinfo=UTC))
        assert [item["content"] for item in messages if item["role"] != "system"] == [
            SECRET,
            "ответ",
            "хвост",
        ]
        assert all("timestamp" not in item for item in messages)
        assert SECRET in messages[0]["content"]
        response = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=11,
                completion_tokens=4,
                prompt_tokens_details=SimpleNamespace(cached_tokens=6),
            )
        )
        memory.log_token_usage("reply", response)
        row = read_usage()[0]
        assert row["call_type"] == "reply"
        assert row["prompt_tokens"] == 11
        assert row["cached_tokens"] == 6
        assert row["completion_tokens"] == 4
        assert row["system_chars"] == len("система")
        assert row["personality_chars"] == len("личность")
        assert row["diary_chars"] == len(diary)
        assert row["diary_sections"] == 1
        assert row["diary_over_12000"] is True
        assert row["facts_chars"] == len("факты " + SECRET)
        assert row["archive_chars"] == len("архив " + SECRET)
        assert row["history_messages"] == 3
        assert row["history_chars"] == len(SECRET) + len("ответ") + len("хвост")
        assert isinstance(row["time_note_chars"], int) and row["time_note_chars"] > 0
        assert isinstance(row["variety_note_chars"], int)
        blob = json.dumps(row, ensure_ascii=False)
        assert SECRET not in blob
        assert "система" not in blob
        assert "личность" not in blob
        for key in (
            "timestamp",
            "call_type",
            "prompt_tokens",
            "cached_tokens",
            "completion_tokens",
        ):
            assert key in row

        memory.log_token_usage(
            "bare",
            SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=1,
                    completion_tokens=1,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                )
            ),
        )
        bare = read_usage()[-1]
        assert set(bare) == {
            "timestamp",
            "call_type",
            "prompt_tokens",
            "cached_tokens",
            "completion_tokens",
        }

        memory_common._embedder = None

        def forbid_embedder():
            raise AssertionError("telemetry should not load embeddings")

        memory.get_embedder = forbid_embedder
        memory_common.get_embedder = memory.get_embedder
        memory.log_token_usage("reply", response, context_chars={"diary_chars": 3, "note": SECRET})
        extra = read_usage()[-1]
        assert extra["diary_chars"] == 3
        assert "note" not in extra
        assert SECRET not in json.dumps(extra, ensure_ascii=False)
    print("metrics ok")


def test_missing_files_still_build_and_legacy_history_summarizes():
    with sandbox():
        memory.get_relevant_facts = lambda *args, **kwargs: ""
        memory_facts.get_relevant_facts = memory.get_relevant_facts
        memory.get_relevant_archive = lambda *args, **kwargs: ""
        memory_archive.get_relevant_archive = memory.get_relevant_archive
        history = memory.load_history()
        assert history == []
        messages = memory.build_messages(
            [{"role": "user", "content": "пусто"}],
            user_message="пусто",
        )
        assert messages[-1]["content"] == "пусто"
        plain = [
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"старое-{index}"}
            for index in range(memory_common.SUMMARIZE_THRESHOLD)
        ]
        memory_common._client = FakeClient([summary_response("из старой истории")])
        result = memory.auto_summarize(plain)
        user = memory_common._client.completions_api.calls[0]["messages"][1]["content"]
        assert "user: старое-0" in user
        assert "[20" not in user.split("Dialogue tail", 1)[1]
        assert len(result) == memory_common.KEEP_AFTER_SUMMARY
        assert result[0]["content"] == plain[-memory_common.KEEP_AFTER_SUMMARY]["content"]
        assert snapshot_files() == []
    print("legacy ok")


def _write_commit(state):
    memory._write_commit(state)


def _sample_plan(batch, kept, month="2026-03", batch_id="ab" * 16, phase="facts_saved"):
    return {
        "version": 1,
        "phase": phase,
        "summary": "новый дневник",
        "facts": [],
        "archive_batch": batch,
        "kept": kept,
        "archive_month": month,
        "archive_batch_id": batch_id,
        "snapshot": None,
    }


def test_snapshot_short_write_is_complete_or_discarded():
    with sandbox():
        diary = "дневник-" + ("аб" * 80)
        write_text(memory_common.SUMMARY_PATH, diary)
        real_write = os.write

        def one_byte(fd, data):
            raw = bytes(data)
            if not raw:
                return 0
            return real_write(fd, raw[:1])

        os.write = one_byte
        try:
            name = memory.snapshot_previous_diary()
        finally:
            os.write = real_write
        files = dict(snapshot_files())
        assert files[name].decode("utf-8") == diary
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == diary

        def fail_after_byte(fd, data):
            raw = bytes(data)
            if raw:
                real_write(fd, raw[:1])
            raise OSError("write failed")

        os.write = fail_after_byte
        try:
            try:
                memory.snapshot_previous_diary()
            except OSError:
                pass
            else:
                raise AssertionError("a short-write failure should surface")
        finally:
            os.write = real_write
        assert len(snapshot_files()) == 1
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == diary
    print("short write ok")


def test_repeated_text_and_month_boundary_keep_batch_identity():
    with sandbox():
        lookalike = {
            "role": "user",
            "content": "повтор",
            "timestamp": "2026-03-01T09:00:00+03:00",
        }
        episode = {
            "role": "user",
            "content": "повтор",
            "timestamp": "2026-03-02T09:00:00+03:00",
        }
        later = {
            "role": "user",
            "content": "повтор",
            "timestamp": "2026-03-03T09:00:00+03:00",
        }
        kept = [{
            "role": "assistant",
            "content": "хвост",
            "timestamp": "2026-03-02T10:00:00+03:00",
        }]
        os.makedirs(memory_common.ARCHIVE_DIR)
        month_path = os.path.join(memory_common.ARCHIVE_DIR, "2026-03.json")
        with open(month_path, "w", encoding="utf-8") as handle:
            json.dump([lookalike], handle)
        before = open(month_path, "rb").read()
        memory.save_history([episode] + kept)
        _write_commit(_sample_plan([episode], kept, batch_id="a" * 32))
        memory.finish_pending_commit()
        stored = json.load(open(month_path, encoding="utf-8"))
        assert [item["timestamp"] for item in stored] == [
            lookalike["timestamp"],
            episode["timestamp"],
        ]
        assert stored[0].get("archive_batch_id") is None
        assert stored[1]["archive_batch_id"] == "a" * 32
        assert open(month_path, "rb").read() != before

        memory.save_history([later] + kept)
        _write_commit(_sample_plan([later], kept, batch_id="b" * 32))
        memory.finish_pending_commit()
        stored = json.load(open(month_path, encoding="utf-8"))
        assert [item["timestamp"] for item in stored] == [
            lookalike["timestamp"],
            episode["timestamp"],
            later["timestamp"],
        ]

        # An id that is already stored is not appended again, even in another month of the clock.
        memory.save_history([episode] + kept)
        _write_commit(_sample_plan([episode], kept, batch_id="a" * 32, phase="facts_saved"))
        class February(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 2, 1, 0, 30, 0)

        saved_datetime = memory_common.datetime
        memory_common.datetime = February
        try:
            memory.finish_pending_commit()
        finally:
            memory_common.datetime = saved_datetime
        assert not os.path.exists(os.path.join(memory_common.ARCHIVE_DIR, "2026-02.json"))
        stored = json.load(open(month_path, encoding="utf-8"))
        assert [item.get("archive_batch_id") for item in stored].count("a" * 32) == 1
    print("batch identity ok")


def test_archive_retry_stays_in_the_planned_month():
    with sandbox():
        class Clock(datetime):
            current = datetime(2026, 1, 31, 23, 40, 0)

            @classmethod
            def now(cls, tz=None):
                return cls.current

        history = make_history(memory_common.SUMMARIZE_THRESHOLD, prefix="январь")
        memory_common._client = FakeClient([summary_response("январский дневник")])
        real_archive = memory.save_to_archive
        saved_datetime = memory_common.datetime
        memory_common.datetime = Clock

        def archive_then_crash(messages, month=None):
            real_archive(messages, month=month)
            raise RuntimeError("after the archive bytes")

        memory.save_to_archive = archive_then_crash
        memory_archive.save_to_archive = memory.save_to_archive
        try:
            try:
                memory.auto_summarize(list(history))
            except memory.MemoryCommitError:
                pass
            else:
                raise AssertionError("a failure after the archive should surface")
            january = os.path.join(memory_common.ARCHIVE_DIR, "2026-01.json")
            assert os.path.isfile(january)
            once = json.load(open(january, encoding="utf-8"))
            assert len(once) == memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
            batch_ids = {item["archive_batch_id"] for item in once}
            assert len(batch_ids) == 1
            Clock.current = datetime(2026, 2, 1, 0, 5, 0)
            memory.save_to_archive = real_archive
            memory_archive.save_to_archive = memory.save_to_archive
            memory.auto_summarize(list(history))
        finally:
            memory.save_to_archive = real_archive
            memory_archive.save_to_archive = memory.save_to_archive
            memory_common.datetime = saved_datetime
        assert not os.path.exists(os.path.join(memory_common.ARCHIVE_DIR, "2026-02.json"))
        again = json.load(open(january, encoding="utf-8"))
        assert again == once
        assert len(memory_common._client.completions_api.calls) == 1
    print("month retry ok")


def test_diverged_or_malformed_plan_does_not_touch_memory():
    with sandbox():
        write_text(memory_common.SUMMARY_PATH, "старый дневник")
        with open(memory_common.FACTS_PATH, "w", encoding="utf-8") as handle:
            json.dump(["старый факт"], handle)
        os.makedirs(memory_common.ARCHIVE_DIR)
        month_path = os.path.join(memory_common.ARCHIVE_DIR, "2026-03.json")
        original_archive = [{"role": "user", "content": "уже в архиве", "timestamp": "2026-03-01T00:00:00+03:00"}]
        with open(month_path, "w", encoding="utf-8") as handle:
            json.dump(original_archive, handle)
        diary_bytes = open(memory_common.SUMMARY_PATH, "rb").read()
        facts_bytes = open(memory_common.FACTS_PATH, "rb").read()
        archive_bytes = open(month_path, "rb").read()
        memory.save_history([{"role": "user", "content": "чужая история"}])

        batch = [{"role": "user", "content": "уходящее", "timestamp": "2026-03-02T00:00:00+03:00"}]
        kept = [{"role": "assistant", "content": "хвост", "timestamp": "2026-03-02T01:00:00+03:00"}]
        _write_commit(_sample_plan(batch, kept, phase="planned"))
        try:
            memory.recover_memory_commit(memory.load_history())
        except memory.MemoryCommitError as exc:
            assert str(exc) == "history diverged"
        else:
            raise AssertionError("foreign history should stop the plan")
        assert open(memory_common.SUMMARY_PATH, "rb").read() == diary_bytes
        assert open(memory_common.FACTS_PATH, "rb").read() == facts_bytes
        assert open(month_path, "rb").read() == archive_bytes
        assert snapshot_files() == []

        memory.save_history(batch + kept)
        bad_summary = _sample_plan(batch, kept, phase="planned")
        bad_summary["summary"] = {"не": "строка"}
        _write_commit(bad_summary)
        try:
            memory.recover_memory_commit(memory.load_history())
        except memory.MemoryCommitError as exc:
            assert str(exc) == "commit summary"
        else:
            raise AssertionError("a broken summary should stop the plan")
        assert open(memory_common.SUMMARY_PATH, "rb").read() == diary_bytes
        assert snapshot_files() == []

        bad_facts = _sample_plan(batch, kept, phase="summary_saved")
        bad_facts["facts"] = {"факт": "не список"}
        _write_commit(bad_facts)
        try:
            memory.recover_memory_commit(memory.load_history())
        except memory.MemoryCommitError as exc:
            assert str(exc) == "commit facts"
        else:
            raise AssertionError("broken facts should stop the plan")
        assert open(memory_common.FACTS_PATH, "rb").read() == facts_bytes
        assert open(memory_common.SUMMARY_PATH, "rb").read() == diary_bytes
    print("divergence ok")


class _AnswerMessage:
    def __init__(self, text, user_id=7):
        self.text = text
        self.from_user = SimpleNamespace(id=user_id)
        self.chat = SimpleNamespace(id=70)
        self.answers = []

    async def answer(self, text, parse_mode=None):
        self.answers.append(text)


def test_commit_error_notifies_user_and_keeps_new_text():
    with sandbox():
        write_text(memory_common.SUMMARY_PATH, "нельзя потерять")
        memory.save_history([{"role": "user", "content": "старое"}])
        _write_commit({
            "version": 1,
            "phase": "planned",
            "summary": ["не строка"],
            "facts": [],
            "archive_batch": [{"role": "user", "content": "кусок"}],
            "kept": [{"role": "assistant", "content": "хвост"}],
            "archive_month": "2026-03",
            "archive_batch_id": "c" * 32,
        })
        saved_bot = bot.bot
        bot.bot = SimpleNamespace(send_chat_action=lambda **kwargs: _async_none())
        saved_allowed = os.environ.get("ALLOWED_USER_ID")
        os.environ["ALLOWED_USER_ID"] = "7"
        message = _AnswerMessage("новая реплика")
        error = io.StringIO()
        try:
            with redirect_stderr(error):
                asyncio.run(bot.handle_message(message))
        finally:
            bot.bot = saved_bot
            if saved_allowed is None:
                os.environ.pop("ALLOWED_USER_ID", None)
            else:
                os.environ["ALLOWED_USER_ID"] = saved_allowed
        assert message.answers == ["Something went wrong. Try again in a little while."]
        logged = error.getvalue()
        assert "MemoryCommitError" in logged
        assert "новая реплика" not in logged
        assert "нельзя потерять" not in logged
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "нельзя потерять"
        stored = memory.load_history()
        assert [item["content"] for item in stored] == ["старое", "новая реплика"]
    print("notify ok")


def _async_none():
    async def inner():
        return None
    return inner()


def test_startup_finishes_pending_commit_without_a_new_message():
    with sandbox():
        batch = [{"role": "user", "content": "ушло", "timestamp": "2026-04-01T10:00:00+03:00"}]
        kept = [{"role": "assistant", "content": "осталось", "timestamp": "2026-04-01T11:00:00+03:00"}]
        memory.save_history(batch + kept)
        os.makedirs(memory_common.ARCHIVE_DIR)
        tagged = dict(batch[0])
        tagged["archive_batch_id"] = "d" * 32
        with open(os.path.join(memory_common.ARCHIVE_DIR, "2026-04.json"), "w", encoding="utf-8") as handle:
            json.dump([tagged], handle)
        _write_commit(_sample_plan(batch, kept, month="2026-04", batch_id="d" * 32, phase="archive_saved"))
        assert memory.finish_pending_commit() is True
        assert not os.path.exists(memory._commit_path())
        assert [item["content"] for item in memory.load_history()] == ["осталось"]
        assert len(json.load(open(
            os.path.join(memory_common.ARCHIVE_DIR, "2026-04.json"),
            encoding="utf-8",
        ))) == 1

        memory.save_history([{"role": "user", "content": "не тот хвост"}])
        write_text(memory_common.SUMMARY_PATH, "дневнику рано меняться")
        _write_commit(_sample_plan(batch, kept, month="2026-04", batch_id="e" * 32, phase="planned"))
        saved = {
            "TELEGRAM_TOKEN": os.environ.get("TELEGRAM_TOKEN"),
            "XAI_API_KEY": os.environ.get("XAI_API_KEY"),
            "ALLOWED_USER_ID": os.environ.get("ALLOWED_USER_ID"),
        }
        os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
        os.environ["XAI_API_KEY"] = "xai-test"
        os.environ["ALLOWED_USER_ID"] = "7"
        error = io.StringIO()
        try:
            with redirect_stderr(error):
                try:
                    asyncio.run(bot.main())
                except SystemExit as exc:
                    assert exc.code == 1
                else:
                    raise AssertionError("a broken plan should stop startup")
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        assert "дневнику рано меняться" not in error.getvalue()
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "дневнику рано меняться"
        assert os.path.exists(memory._commit_path())
    print("startup recovery ok")


def test_failed_reply_drops_stale_context_metrics():
    with sandbox():
        memory.get_relevant_facts = lambda *args, **kwargs: ""
        memory_facts.get_relevant_facts = memory.get_relevant_facts
        memory.get_relevant_archive = lambda *args, **kwargs: ""
        memory_archive.get_relevant_archive = memory.get_relevant_archive
        write_text(memory_common.SUMMARY_PATH, "дневниковый маркер")
        history = [{"role": "user", "content": "вопрос"}]
        memory.build_messages(history, user_message="вопрос")
        assert memory_usage._reply_context_metrics["diary_chars"] == len("дневниковый маркер")
        memory_common._client = FakeClient([RuntimeError("нет сети")])
        try:
            bot.request_reply(list(history), [{"role": "user", "content": "вопрос"}])
        except RuntimeError:
            pass
        assert memory_usage._reply_context_metrics is None
        memory.log_token_usage(
            "reply",
            SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=3,
                    completion_tokens=1,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                )
            ),
        )
        row = read_usage()[-1]
        assert "diary_chars" not in row
        assert row["prompt_tokens"] == 3
    print("stale metrics ok")


def test_summary_metric_failure_still_commits_diary():
    with sandbox():
        write_text(memory_common.SUMMARY_PATH, "прежний")
        history = make_history(memory_common.SUMMARIZE_THRESHOLD, prefix="метрика")
        memory_common._client = FakeClient([summary_response("дневник несмотря на метрики")])

        def broken(diary_text, departed):
            raise RuntimeError("metrics failed")

        saved = memory._summary_char_metrics
        memory._summary_char_metrics = broken
        memory_diary._summary_char_metrics = memory._summary_char_metrics
        try:
            result = memory.auto_summarize(history)
        finally:
            memory._summary_char_metrics = saved
            memory_diary._summary_char_metrics = memory._summary_char_metrics
        assert [item["content"] for item in result] == [
            item["content"] for item in history[-memory_common.KEEP_AFTER_SUMMARY:]
        ]
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == (
            "дневник несмотря на метрики"
        )
        assert len(read_archive()) == memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
        row = read_usage()[-1]
        assert row["call_type"] == "summary"
        assert row["prompt_tokens"] == 20
        assert "diary_chars" not in row
    print("metric failure ok")


def test_archive_fragment_keeps_date_and_limits_text():
    with sandbox():
        # A future stamp still gets the "<= 7 days" bonus: that is how the naive comparison behaved.
        now = datetime(2026, 11, 9, 0, 0, tzinfo=UTC)
        assert memory.recency_bonus("2027-01-01T00:00:00+03:00", now=now) == 0.20
        line = memory.archive_fragment_text({
            "role": "user",
            "content": "я" * 400,
            "timestamp": "2026-11-04T18:30:00+03:00",
        })
        assert line.startswith("User (2026-11-04): ")
        assert line.split(": ", 1)[1] == "я" * 350
    print("fragment limit ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_recency_handles_aware_naive_bad_and_future()
    test_summary_and_archive_keep_event_dates()
    test_snapshot_collision_and_failure_and_long_diary()
    test_snapshot_short_write_is_complete_or_discarded()
    test_repeated_text_and_month_boundary_keep_batch_identity()
    test_archive_retry_stays_in_the_planned_month()
    test_diverged_or_malformed_plan_does_not_touch_memory()
    test_commit_error_notifies_user_and_keeps_new_text()
    test_startup_finishes_pending_commit_without_a_new_message()
    test_failed_reply_drops_stale_context_metrics()
    test_archive_fragment_keeps_date_and_limits_text()
    test_summary_metric_failure_still_commits_diary()
    test_commit_survives_summary_archive_and_history_interruptions()
    test_archive_and_history_interruption_do_not_duplicate()
    test_corrupt_archive_is_not_overwritten()
    test_reply_failure_keeps_user_message_and_does_not_rearchive()
    test_short_reply_failure_keeps_user_text()
    test_context_metrics_are_char_counts_without_text()
    test_missing_files_still_build_and_legacy_history_summarizes()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
