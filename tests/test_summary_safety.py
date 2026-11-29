"""Fact dedup, a safe summary failure, and the usage log.

Run from the repository root: python tests/test_summary_safety.py
No network: the LLM and the embedding model are replaced.
"""

import json
import logging
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common

SECRET = "секретная-реплика-не-для-лога"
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


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        raise AssertionError("the embedding model is not called in this test")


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


def llm_response(content, usage=None, include_usage=True):
    message = SimpleNamespace(content=content)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    if include_usage:
        response.usage = usage
    return response


def summary_text(summary, facts=None):
    lines = ["===SUMMARY===", summary, "===FACTS==="]
    for fact in facts or []:
        lines.append(f"- {fact}")
    lines.append("===END===")
    return "\n".join(lines)


def summary_response(summary, facts=None, usage=None, include_usage=True):
    return llm_response(
        summary_text(summary, facts),
        usage=usage,
        include_usage=include_usage,
    )


def make_history(count=None):
    total = memory_common.SUMMARIZE_THRESHOLD if count is None else count
    history = []
    for index in range(total):
        role = "user" if index % 2 == 0 else "assistant"
        history.append({"role": role, "content": f"{SECRET} #{index}"})
    return history


def read_archive(archive_dir):
    if not os.path.isdir(archive_dir):
        return []
    messages = []
    for name in sorted(os.listdir(archive_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(archive_dir, name), encoding="utf-8") as handle:
            messages.extend(json.load(handle))
    return messages


def read_usage(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def info_line(record):
    for handler in memory.logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, Capture):
            return handler.format(record)
    raise AssertionError("no log handler")


def assert_secret_absent(capture, usage_path):
    if os.path.exists(usage_path):
        with open(usage_path, encoding="utf-8") as handle:
            assert SECRET not in handle.read()
    for record in capture.records:
        assert SECRET not in record.getMessage()


@contextmanager
def sandbox():
    temp = tempfile.mkdtemp(prefix="summary-safety-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
    }
    memory_common.DATA_DIR = temp
    memory_common.SUMMARY_PATH = os.path.join(temp, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common.USAGE_LOG_PATH = os.path.join(temp, "usage_log.jsonl")
    memory_common._client = None
    memory_common._embedder = FakeEmbedder()
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None
    memory._archive_files_cache.clear()
    capture = Capture()
    memory.logger.addHandler(capture)
    try:
        yield temp, capture
    finally:
        memory.logger.removeHandler(capture)
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        for name, value in saved_runtime.items():
            if name == "_archive_files_cache":
                memory._archive_files_cache.clear()
                memory._archive_files_cache.update(value)
            else:
                memory_slots.write(name, value)
        shutil.rmtree(temp, ignore_errors=True)


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def test_normalize_and_unique_facts():
    assert memory._normalize_fact("  Любит   чай. ") == "любит чай"
    assert memory._normalize_fact("Любит\tчай!") == "любит чай"
    assert memory._normalize_fact("ЧАЙ") == "чай"
    assert memory._normalize_fact("чай…") == "чай"
    assert memory._normalize_fact("чай !") == "чай"
    assert memory._normalize_fact("любит чай") != memory._normalize_fact("любит зелёный чай")
    assert memory._normalize_fact("...") == ""

    existing = ["Любит чай.", "  Живёт   у моря"]
    extracted = [
        "любит чай",
        "любит   чай!",
        "Живёт у моря",
        "Играет на гитаре.",
        "играет на гитаре",
        "Любит зелёный чай",
    ]
    assert memory._unique_new_facts(existing, extracted) == [
        "Играет на гитаре.",
        "Любит зелёный чай",
    ]
    assert memory._unique_new_facts(existing, ["любит\u00a0чай."]) == []
    assert existing == ["Любит чай.", "  Живёт   у моря"]
    print("normalize ok")


def test_fact_dedup_keeps_existing_file():
    with sandbox() as (temp, capture):
        existing = ["Любит чай.", "  Живёт   у моря"]
        with open(memory_common.FACTS_PATH, "w", encoding="utf-8") as handle:
            json.dump(existing, handle, ensure_ascii=False, indent=2)
        before = open(memory_common.FACTS_PATH, "rb").read()
        write_text(memory_common.SUMMARY_PATH, "старый дневник")
        memory_common._facts_cache = ["sentinel"]
        history = make_history()
        memory_common._client = FakeClient([
            summary_response(
                "дневниковая запись после прохода",
                facts=[
                    "любит чай",
                    "любит   чай!",
                    "Живёт у моря",
                    "Играет на гитаре.",
                    "играет на гитаре",
                    "Любит зелёный чай",
                ],
            )
        ])
        result = memory.auto_summarize(history)
        saved = json.load(open(memory_common.FACTS_PATH, encoding="utf-8"))
        assert saved == [
            "Любит чай.",
            "  Живёт   у моря",
            "Играет на гитаре.",
            "Любит зелёный чай",
        ]
        assert saved[:2] == existing
        assert len(result) == memory_common.KEEP_AFTER_SUMMARY
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == (
            "дневниковая запись после прохода"
        )

        # Every new line is a duplicate: the facts file is not rewritten.
        memory_common._facts_cache = ["sentinel"]
        with open(memory_common.FACTS_PATH, "w", encoding="utf-8") as handle:
            json.dump(existing, handle, ensure_ascii=False, indent=2)
        before = open(memory_common.FACTS_PATH, "rb").read()
        short = make_history()
        memory_common._client = FakeClient([
            summary_response("другая запись дневника", facts=["ЛЮБИТ ЧАЙ...", "живёт у моря"])
        ])
        memory.auto_summarize(short)
        assert open(memory_common.FACTS_PATH, "rb").read() == before
        assert memory_common._facts_cache == ["sentinel"]
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "другая запись дневника"
        assert_secret_absent(capture, memory_common.USAGE_LOG_PATH)
    print("dedup ok")


def test_parse_failure_keeps_history_and_skips_archive():
    with sandbox() as (temp, capture):
        history = make_history()
        original = json.loads(json.dumps(history))
        diary = "дневник не должен пропасть"
        write_text(memory_common.SUMMARY_PATH, diary)
        memory_common._client = FakeClient([
            llm_response(
                "просто текст без маркеров " + SECRET,
                usage=SimpleNamespace(
                    prompt_tokens=12,
                    completion_tokens=3,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=1),
                ),
            )
        ])
        result = memory.auto_summarize(history)
        assert result is history
        assert history == original
        assert read_archive(memory_common.ARCHIVE_DIR) == []
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == diary
        assert not os.path.exists(memory_common.FACTS_PATH)
        warnings = [
            record.getMessage()
            for record in capture.records
            if record.levelno == logging.WARNING
        ]
        assert any("Summary was not parsed" in message for message in warnings)
        rows = read_usage(memory_common.USAGE_LOG_PATH)
        assert rows[0]["call_type"] == "summary"
        assert rows[0]["cached_tokens"] == 1
        assert_secret_absent(capture, memory_common.USAGE_LOG_PATH)

        history = make_history()
        original = json.loads(json.dumps(history))
        memory_common._client = FakeClient([
            llm_response("===SUMMARY===\n   \n===FACTS===\n- не записывать\n===END===")
        ])
        result = memory.auto_summarize(history)
        assert result is history
        assert history == original
        assert read_archive(memory_common.ARCHIVE_DIR) == []
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == diary
        assert not os.path.exists(memory_common.FACTS_PATH)
    print("parse failure ok")


def test_api_error_keeps_history_and_skips_archive():
    with sandbox() as (temp, capture):
        history = make_history()
        original = json.loads(json.dumps(history))
        diary = "дневник на месте"
        write_text(memory_common.SUMMARY_PATH, diary)
        memory_common._client = FakeClient([RuntimeError("network unavailable")])
        result = memory.auto_summarize(history)
        assert result is history
        assert history == original
        assert read_archive(memory_common.ARCHIVE_DIR) == []
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == diary
        assert not os.path.exists(memory_common.FACTS_PATH)
        assert not os.path.exists(memory_common.USAGE_LOG_PATH)
        warnings = [
            record.getMessage()
            for record in capture.records
            if record.levelno == logging.WARNING
        ]
        assert any("Error while updating memory" in message for message in warnings)
        assert any("network unavailable" in message for message in warnings)
        assert_secret_absent(capture, memory_common.USAGE_LOG_PATH)
    print("api error ok")


def test_success_archives_once_and_rewrites_diary():
    with sandbox() as (temp, capture):
        history = make_history()
        old_diary = "СТАРЫЙ-ДНЕВНИК-" + ("с" * 500)
        write_text(memory_common.SUMMARY_PATH, old_diary)
        with open(memory_common.FACTS_PATH, "w", encoding="utf-8") as handle:
            json.dump(["любит дождь"], handle, ensure_ascii=False, indent=2)
        new_diary = "Д" * 13000
        client = FakeClient([
            summary_response(
                new_diary,
                facts=["зовёт кота Барсиком"],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=50,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=80),
                ),
            )
        ])
        memory_common._client = client
        result = memory.auto_summarize(history)

        assert result == history[-memory_common.KEEP_AFTER_SUMMARY:]
        assert len(result) == memory_common.KEEP_AFTER_SUMMARY
        saved_diary = open(memory_common.SUMMARY_PATH, encoding="utf-8").read()
        assert saved_diary == new_diary
        assert old_diary not in saved_diary
        assert len(saved_diary) == 13000
        facts = json.load(open(memory_common.FACTS_PATH, encoding="utf-8"))
        assert facts == ["любит дождь", "зовёт кота Барсиком"]

        departed = history[:-memory_common.KEEP_AFTER_SUMMARY]
        archived = read_archive(memory_common.ARCHIVE_DIR)
        assert [item["content"] for item in archived] == [item["content"] for item in departed]
        assert [item["role"] for item in archived] == [item["role"] for item in departed]
        assert all("timestamp" in item for item in archived)

        call = client.completions_api.calls[0]
        assert call["temperature"] == 0.8
        assert call["model"] == memory.MODEL
        assert call["extra_headers"]["x-grok-conv-id"] == "companion-summary"
        system = call["messages"][0]["content"]
        user = call["messages"][1]["content"]
        assert system.startswith("You keep long-term memory")
        assert "Limit for the whole summary file" in system
        assert "Size of the new piece" in system
        assert old_diary in user
        assert SECRET in user
        rows = read_usage(memory_common.USAGE_LOG_PATH)
        assert rows[0]["call_type"] == "summary"
        assert rows[0]["prompt_tokens"] == 100
        assert rows[0]["cached_tokens"] == 80
        assert rows[0]["completion_tokens"] == 50
        assert rows[0]["diary_chars"] == 13000
        assert rows[0]["diary_over_12000"] is True
        assert "timestamp" in rows[0]
        datetime.fromisoformat(rows[0]["timestamp"])
        assert_secret_absent(capture, memory_common.USAGE_LOG_PATH)

        # History that was already trimmed does not enter the archive a second time.
        again = memory.auto_summarize(result)
        assert again is result
        assert len(client.completions_api.calls) == 1
        assert len(read_archive(memory_common.ARCHIVE_DIR)) == len(departed)
        assert len(read_usage(memory_common.USAGE_LOG_PATH)) == 1
    print("success ok")


def test_retry_does_not_duplicate_archive():
    with sandbox() as (temp, capture):
        history = make_history()
        departed = [item["content"] for item in history[:-memory_common.KEEP_AFTER_SUMMARY]]
        memory_common._client = FakeClient([
            llm_response("мусор без маркеров"),
            RuntimeError("timeout"),
            summary_response("дневник после удачной попытки", facts=["новый факт"]),
        ])
        first = memory.auto_summarize(history)
        assert first is history
        assert read_archive(memory_common.ARCHIVE_DIR) == []
        second = memory.auto_summarize(history)
        assert second is history
        assert read_archive(memory_common.ARCHIVE_DIR) == []
        third = memory.auto_summarize(history)
        assert [item["content"] for item in third] == [
            item["content"] for item in history[-memory_common.KEEP_AFTER_SUMMARY:]
        ]
        archived = read_archive(memory_common.ARCHIVE_DIR)
        assert [item["content"] for item in archived] == departed
        assert len(archived) == len(set(departed))
        assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == (
            "дневник после удачной попытки"
        )
        facts = json.load(open(memory_common.FACTS_PATH, encoding="utf-8"))
        assert facts == ["новый факт"]
        assert_secret_absent(capture, memory_common.USAGE_LOG_PATH)
    print("retry ok")


def test_usage_logging_tolerates_missing_fields():
    with sandbox() as (temp, capture):
        secret_content = SECRET
        cases = [
            (
                "no-attr",
                llm_response(secret_content, include_usage=False),
                None,
                None,
                None,
            ),
            (
                "none",
                llm_response(secret_content, usage=None),
                None,
                None,
                None,
            ),
            (
                "no-details",
                llm_response(
                    secret_content,
                    usage=SimpleNamespace(
                        prompt_tokens=3,
                        completion_tokens=1,
                        prompt_tokens_details=None,
                    ),
                ),
                3,
                None,
                1,
            ),
            (
                "no-cached",
                llm_response(
                    secret_content,
                    usage=SimpleNamespace(
                        prompt_tokens=4,
                        completion_tokens=2,
                        prompt_tokens_details=SimpleNamespace(),
                    ),
                ),
                4,
                None,
                2,
            ),
            (
                "zero-cache",
                llm_response(
                    secret_content,
                    usage=SimpleNamespace(
                        prompt_tokens=5,
                        completion_tokens=2,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                    ),
                ),
                5,
                0,
                2,
            ),
            (
                "full",
                llm_response(
                    secret_content,
                    usage=SimpleNamespace(
                        prompt_tokens=9,
                        completion_tokens=6,
                        cached_tokens=111,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=7),
                    ),
                ),
                9,
                7,
                6,
            ),
            (
                "dict",
                llm_response(
                    secret_content,
                    usage={
                        "prompt_tokens": 8,
                        "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": 5},
                    },
                ),
                8,
                5,
                3,
            ),
        ]
        for call_type, response, prompt, cached, completion in cases:
            memory.log_token_usage(call_type, response)

        class Boom:
            @property
            def usage(self):
                raise RuntimeError("usage broken")

        memory.log_token_usage("boom", Boom())

        rows = read_usage(memory_common.USAGE_LOG_PATH)
        assert len(rows) == len(cases)
        for row, (call_type, _, prompt, cached, completion) in zip(rows, cases):
            assert set(row) == {
                "timestamp",
                "call_type",
                "prompt_tokens",
                "cached_tokens",
                "completion_tokens",
            }
            datetime.fromisoformat(row["timestamp"])
            assert row["call_type"] == call_type
            assert row["prompt_tokens"] == prompt
            assert row["cached_tokens"] == cached
            assert row["completion_tokens"] == completion

        infos = [
            record
            for record in capture.records
            if record.levelno == logging.INFO and record.getMessage().startswith("usage ")
        ]
        assert len(infos) == len(cases)
        assert "cached_tokens=null" in infos[0].getMessage()
        assert "prompt_tokens=null" in infos[0].getMessage()
        assert "cached_tokens=0" in infos[4].getMessage()
        assert "cached_tokens=7" in infos[5].getMessage()
        formatted = info_line(infos[0])
        assert formatted == (
            "INFO usage call=no-attr prompt_tokens=null "
            "cached_tokens=null completion_tokens=null"
        )
        assert "\n" not in formatted
        assert any(
            record.levelno == logging.WARNING and "usage broken" in record.getMessage()
            for record in capture.records
        )
        assert_secret_absent(capture, memory_common.USAGE_LOG_PATH)

        # Both real calls: the summary and the reply. Empty usage does not drop them.
        history = make_history()
        memory_common._client = FakeClient([
            summary_response("короткий дневник", facts=["факт"], include_usage=False)
        ])
        summarized = memory.auto_summarize(history)
        assert len(summarized) == memory_common.KEEP_AFTER_SUMMARY

        reply_history = [{"role": "user", "content": SECRET}]
        memory_common._client = FakeClient([
            llm_response(
                "ответ компаньона",
                usage=SimpleNamespace(
                    prompt_tokens=11,
                    completion_tokens=4,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=6),
                ),
            )
        ])
        reply = bot.request_reply(
            reply_history,
            [
                {"role": "system", "content": SECRET},
                {"role": "user", "content": SECRET},
            ],
        )
        assert reply == "ответ компаньона"
        assert set(reply_history[-1]) == {"role", "content", "timestamp"}
        assert reply_history[-1]["role"] == "assistant"
        assert reply_history[-1]["content"] == "ответ компаньона"
        datetime.fromisoformat(reply_history[-1]["timestamp"])
        stored = json.load(open(memory_common.HISTORY_PATH, encoding="utf-8"))
        assert stored[-1]["content"] == "ответ компаньона"
        assert stored[-1]["timestamp"] == reply_history[-1]["timestamp"]
        call = memory_common._client.completions_api.calls[0]
        assert call["temperature"] == 0.85
        assert call["extra_headers"]["x-grok-conv-id"] == "companion-main"

        rows = read_usage(memory_common.USAGE_LOG_PATH)
        assert [row["call_type"] for row in rows[-2:]] == ["summary", "reply"]
        assert rows[-2]["prompt_tokens"] is None
        assert rows[-2]["cached_tokens"] is None
        assert rows[-2]["completion_tokens"] is None
        assert rows[-1]["prompt_tokens"] == 11
        assert rows[-1]["cached_tokens"] == 6
        assert rows[-1]["completion_tokens"] == 4
        assert_secret_absent(capture, memory_common.USAGE_LOG_PATH)
    print("usage ok")


def test_short_history_is_not_summarized():
    with sandbox() as (temp, capture):
        history = make_history(memory_common.SUMMARIZE_THRESHOLD - 1)
        memory_common._client = FakeClient([])
        result = memory.auto_summarize(history)
        assert result is history
        assert memory_common._client.completions_api.calls == []
        assert read_archive(memory_common.ARCHIVE_DIR) == []
        assert capture.records == []
    print("short history ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_normalize_and_unique_facts()
    test_fact_dedup_keeps_existing_file()
    test_parse_failure_keeps_history_and_skips_archive()
    test_api_error_keeps_history_and_skips_archive()
    test_success_archives_once_and_rewrites_diary()
    test_retry_does_not_duplicate_archive()
    test_usage_logging_tolerates_missing_fields()
    test_short_history_is_not_summarized()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
