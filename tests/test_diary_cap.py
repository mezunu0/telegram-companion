"""The COMPANION_DIARY_MAX_CHARS limit applies only at summarization time.

Run from the repository root: python tests/test_diary_cap.py
No network: the model reply is replaced. The examples have no live diary.
"""

import json
import logging
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common
import companion.memory_usage as memory_usage

SECRET = "секрет-реплики-нет-в-логе"
MARKER = "МЕТКА-ДНЕВНИКА"
FACT = "зовёт кота Мурзиком"
DECOY_FACT = "чужой-факт-из-повторной-перезаписи"
OLD_DIARY = "прежний дневник до прохода"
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
DAY = f"### 2026-01-02\n{MARKER}. Сегодня говорили про новый вечер."
_OLD_DAYS = ("давний разговор " * 29) + "давний разговор"
_MID_DAYS = ("давний разговор " * 7) + "давний разговор"
LONG_DIARY = DAY + "\n### 2026-01-01\n" + _OLD_DAYS
SHORT_DIARY = DAY
MID_DIARY = DAY + "\n" + _MID_DAYS
LONGER_DIARY = LONG_DIARY + "\n### 2026-01-03\nЕщё один целый день, без обрыва посередине."
HUGE_DIARY = "Д" * 13000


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
        if not self.responses:
            raise AssertionError("an extra model call")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, responses):
        self.completions_api = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions_api)


def llm_response(content, prompt=20, completion=8, cached=2):
    message = SimpleNamespace(content=content)
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def summary_text(summary, facts=None):
    lines = ["===SUMMARY===", summary, "===FACTS==="]
    for fact in facts or []:
        lines.append(f"- {fact}")
    lines.append("===END===")
    return "\n".join(lines)


def summary_response(summary, facts=None):
    return llm_response(summary_text(summary, facts))


def shrink_response(summary, facts=None):
    """A second rewrite. Facts in this reply, if any, must not be taken."""
    return llm_response(summary_text(summary, facts), prompt=11, completion=4, cached=1)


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


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


@contextmanager
def diary_cap(value):
    key = memory.DIARY_MAX_CHARS_ENV
    saved = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved


@contextmanager
def sandbox():
    temp = tempfile.mkdtemp(prefix="diary-cap-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
        "_reply_context_metrics": memory_usage._reply_context_metrics,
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
    memory_usage._reply_context_metrics = None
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


def summarize(cap, responses, old=OLD_DIARY):
    with diary_cap(cap), sandbox() as (temp, capture):
        write_text(memory_common.SUMMARY_PATH, old)
        client = FakeClient(responses)
        memory_common._client = client
        history = make_history()
        result = memory.auto_summarize(history)
        saved = open(memory_common.SUMMARY_PATH, encoding="utf-8").read()
        facts = None
        if os.path.exists(memory_common.FACTS_PATH):
            with open(memory_common.FACTS_PATH, encoding="utf-8") as handle:
                facts = json.load(handle)
        return {
            "result_len": len(result),
            "same_history": result is history,
            "saved": saved,
            "calls": client.completions_api.calls,
            "facts": facts,
            "archive_len": len(read_archive(memory_common.ARCHIVE_DIR)),
            "usage": read_usage(memory_common.USAGE_LOG_PATH),
            "messages": [record.getMessage() for record in capture.records],
        }


def assert_logs_clean(messages):
    blob = "\n".join(messages)
    assert SECRET not in blob
    assert MARKER not in blob
    assert OLD_DIARY not in blob


def assert_committed(out, diary):
    assert out["saved"] == diary
    assert out["result_len"] == memory_common.KEEP_AFTER_SUMMARY
    assert out["same_history"] is False
    assert out["facts"] == [FACT]
    departed = memory_common.SUMMARIZE_THRESHOLD - memory_common.KEEP_AFTER_SUMMARY
    assert out["archive_len"] == departed
    assert_logs_clean(out["messages"])


def test_closed_summary_stops_at_the_first_marker():
    assert memory._closed_summary_text("===SUMMARY===\nдень\n===END===") == "день"
    assert memory._closed_summary_text(
        "===SUMMARY===\nдень\n===END===\n===FACTS===\n- лишнее"
    ) == "день"
    assert memory._closed_summary_text(
        "===SUMMARY===\nдень\n===FACTS===\n- лишнее\n===END==="
    ) == "день"
    assert memory._closed_summary_text("===SUMMARY===\n   \n===END===") == ""
    assert memory._closed_summary_text("===SUMMARY===\nдень без конца") == ""
    assert memory._closed_summary_text("день\n===END===") == ""
    assert memory._closed_summary_text("") == ""
    assert memory._closed_summary_text(None) == ""
    print("markers ok")


def test_cap_parser_is_off_for_empty_zero_and_garbage():
    assert memory.DIARY_MAX_CHARS_ENV == "COMPANION_DIARY_MAX_CHARS"
    invalid = [
        "",
        "0",
        "00",
        "000",
        "12,000",
        "12.000",
        "12000.0",
        "nan",
        "NaN",
        "NAN",
        "-1",
        "-12000",
        "длинно",
        "twelve",
        "+12000",
        "12_000",
        "1e4",
        "  ",
        "true",
        "False",
        "12 000",
        "nan" * 8,
    ]
    with diary_cap(None):
        assert memory.diary_max_chars() is None
    for value in invalid:
        with diary_cap(value):
            assert memory.diary_max_chars() is None, value
    with diary_cap("12000"):
        assert memory.diary_max_chars() == 12000
    with diary_cap("  12000\n"):
        assert memory.diary_max_chars() == 12000
    with diary_cap("00012000"):
        assert memory.diary_max_chars() == 12000
    with diary_cap(None):
        assert memory.diary_max_chars() is None
    print("parser ok")


def test_cap_off_does_not_call_again_or_truncate():
    off_values = [
        None,
        "",
        "0",
        "00",
        "12,000",
        "nan",
        "NaN",
        "-5",
        "длинно",
        "12000.0",
        "+12000",
        "12_000",
        "1e4",
        "  ",
        "true",
    ]
    baseline = None
    for value in off_values:
        out = summarize(value, [summary_response(HUGE_DIARY, facts=[FACT])])
        assert len(out["calls"]) == 1, value
        assert out["saved"] == HUGE_DIARY
        assert len(out["saved"]) == 13000
        call = out["calls"][0]
        assert call["extra_headers"]["x-grok-conv-id"] == "companion-summary"
        assert call["temperature"] == 0.8
        assert call["model"] == memory.MODEL
        system = call["messages"][0]["content"]
        user = call["messages"][1]["content"]
        assert system.startswith("You keep long-term memory")
        assert "Limit for the whole summary file" in system
        assert "Not an addition, not a delta" not in system
        assert "Rewrite it in full" not in user
        assert OLD_DIARY in user
        if baseline is None:
            baseline = (system, user)
        else:
            assert (system, user) == baseline
        assert [row["call_type"] for row in out["usage"]] == ["summary"]
        assert out["usage"][0]["diary_chars"] == 13000
        assert out["usage"][0]["diary_over_12000"] is True
        assert out["facts"] == [FACT]
        assert_logs_clean(out["messages"])
        assert not any("Shorter diary rewrite" in message for message in out["messages"])
    print("cap off ok")


def test_over_cap_rewrites_once_and_saves_shorter_diary():
    assert len(SHORT_DIARY) < len(LONG_DIARY)
    cap = f"  {len(SHORT_DIARY)}  "
    out = summarize(
        cap,
        [
            summary_response(LONG_DIARY, facts=[FACT]),
            shrink_response(SHORT_DIARY, facts=[DECOY_FACT]),
        ],
    )
    assert_committed(out, SHORT_DIARY)
    assert len(out["calls"]) == 2
    assert DECOY_FACT not in out["saved"]
    assert out["facts"] == [FACT]
    first, second = out["calls"]
    assert first["extra_headers"]["x-grok-conv-id"] == "companion-summary"
    assert "Limit for the whole summary file" in first["messages"][0]["content"]
    assert "Not an addition, not a delta" not in first["messages"][0]["content"]
    assert second["model"] == memory.MODEL
    assert second["temperature"] == 0.8
    assert second["extra_headers"]["x-grok-conv-id"] == "companion-summary-cap"
    shrink_system = second["messages"][0]["content"]
    shrink_user = second["messages"][1]["content"]
    assert "This is a full rewrite" in shrink_system
    assert "Not an addition, not a delta" in shrink_system
    assert f"fit in {len(SHORT_DIARY)} characters" in shrink_system
    assert shrink_user.endswith(LONG_DIARY)
    assert LONG_DIARY in shrink_user
    assert [row["call_type"] for row in out["usage"]] == ["summary", "summary_cap"]
    assert out["usage"][0]["diary_chars"] == len(LONG_DIARY)
    assert out["usage"][1]["diary_chars"] == len(SHORT_DIARY)
    assert any("Diary rewritten under the cap" in message for message in out["messages"])
    assert not any("still longer" in message for message in out["messages"])
    print("shorter rewrite ok")


def test_second_call_failure_keeps_first_rewrite():
    errors = [
        RuntimeError("network unavailable"),
        llm_response(None),
        llm_response("   "),
        llm_response("не дневник, а комментарий"),
        llm_response("===SUMMARY===\n   \n===END==="),
        llm_response("===SUMMARY===\n" + ("х" * 12)),
    ]
    for error in errors:
        out = summarize(
            str(len(SHORT_DIARY)),
            [summary_response(LONG_DIARY, facts=[FACT]), error],
        )
        assert_committed(out, LONG_DIARY)
        assert len(out["calls"]) == 2
        assert ("х" * 12) not in out["saved"]
        assert OLD_DIARY not in out["saved"]
        assert any("Shorter diary rewrite" in message for message in out["messages"])
        assert not any("still longer" in message for message in out["messages"])
        kinds = [row["call_type"] for row in out["usage"]]
        assert kinds[0] == "summary"
        assert out["usage"][0]["diary_chars"] == len(LONG_DIARY)
        if isinstance(error, Exception):
            assert kinds == ["summary"]
            assert any("Shorter diary rewrite failed" in message for message in out["messages"])
        else:
            assert kinds == ["summary", "summary_cap"]
            assert any("empty or incomplete" in message for message in out["messages"])
    print("second failure ok")


def test_second_still_over_is_not_truncated():
    assert len(SHORT_DIARY) < len(MID_DIARY) < len(LONG_DIARY)
    assert len(LONG_DIARY) < len(LONGER_DIARY)
    cap = str(len(SHORT_DIARY))

    shorter = summarize(
        cap,
        [summary_response(LONG_DIARY, facts=[FACT]), shrink_response(MID_DIARY)],
    )
    assert_committed(shorter, MID_DIARY)
    assert len(shorter["saved"]) > int(cap)
    assert shorter["saved"] != MID_DIARY[: int(cap)]
    assert len(shorter["calls"]) == 2
    assert any("still longer" in message for message in shorter["messages"])
    assert any("was not cut" in message for message in shorter["messages"])

    longer = summarize(
        cap,
        [summary_response(LONG_DIARY, facts=[FACT]), shrink_response(LONGER_DIARY)],
    )
    assert_committed(longer, LONG_DIARY)
    assert LONGER_DIARY not in longer["saved"]
    assert longer["saved"] != LONGER_DIARY[: int(cap)]
    assert len(longer["calls"]) == 2
    assert any("was not cut" in message for message in longer["messages"])

    same_a = "### 2026-01-01\n" + ("а" * 40)
    same_b = "### 2026-01-01\n" + ("б" * 40)
    assert len(same_a) == len(same_b) > 10
    same = summarize(
        "10",
        [summary_response(same_a, facts=[FACT]), shrink_response(same_b)],
    )
    assert same["saved"] == same_a
    assert same["saved"] != same_b
    assert len(same["calls"]) == 2
    assert ("а" * 20) not in "\n".join(same["messages"])
    assert ("б" * 20) not in "\n".join(same["messages"])
    assert any("was not cut" in message for message in same["messages"])
    print("still over ok")


def test_first_fit_skips_second_call():
    assert len(SHORT_DIARY) < 12000
    for cap in (str(len(SHORT_DIARY)), str(len(SHORT_DIARY) + 25), "12000"):
        out = summarize(cap, [summary_response(SHORT_DIARY, facts=[FACT])])
        assert_committed(out, SHORT_DIARY)
        assert len(out["calls"]) == 1
        assert [row["call_type"] for row in out["usage"]] == ["summary"]
        assert not any("Shorter diary rewrite" in message for message in out["messages"])
    print("already fits ok")


def test_short_history_and_bad_summary_do_not_ask_again():
    with diary_cap("12000"), sandbox() as (temp, capture):
        history = make_history(memory_common.SUMMARIZE_THRESHOLD - 1)
        memory_common._client = FakeClient([])
        result = memory.auto_summarize(history)
        assert result is history
        assert memory_common._client.completions_api.calls == []
        assert capture.records == []

    out = summarize("12000", [llm_response("просто текст без маркеров " + SECRET)])
    assert out["same_history"] is True
    assert out["result_len"] == memory_common.SUMMARIZE_THRESHOLD
    assert out["saved"] == OLD_DIARY
    assert len(out["calls"]) == 1
    assert out["facts"] is None
    assert out["archive_len"] == 0
    assert_logs_clean(out["messages"])
    print("no rewrite ok")


def test_chat_request_keeps_an_existing_long_diary():
    diary = "### 2026-01-01\n" + ("я помню этот день. " * 799) + "я помню этот день."
    assert len(diary) > 12000
    assert diary == diary.strip()
    with diary_cap("12000"), sandbox() as (temp, capture):
        write_text(memory_common.SUMMARY_PATH, diary)
        memory_common._client = FakeClient([])
        messages = memory.build_messages([], user_message="")
        assert diary in messages[0]["content"]
        assert messages[0]["content"].count(diary) == 1
        assert memory_common._client.completions_api.calls == []
        metrics = memory_usage._reply_context_metrics
        assert metrics["diary_chars"] == len(diary)
        assert metrics["diary_over_12000"] is True
        assert capture.records == [] or all(
            "Shorter diary rewrite" not in record.getMessage() for record in capture.records
        )
    print("chat diary ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    assert len(SHORT_DIARY) < len(MID_DIARY) < len(LONG_DIARY) < len(LONGER_DIARY)
    test_closed_summary_stops_at_the_first_marker()
    test_cap_parser_is_off_for_empty_zero_and_garbage()
    test_cap_off_does_not_call_again_or_truncate()
    test_over_cap_rewrites_once_and_saves_shorter_diary()
    test_second_call_failure_keeps_first_rewrite()
    test_second_still_over_is_not_truncated()
    test_first_fit_skips_second_call()
    test_short_history_and_bad_summary_do_not_ask_again()
    test_chat_request_keeps_an_existing_long_diary()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
