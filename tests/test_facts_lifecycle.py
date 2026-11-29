"""Fact lifecycle only when COMPANION_FACTS_LIFECYCLE is 1 or true.

Run from the repository root: python tests/test_facts_lifecycle.py
No network: the LLM and the embedding model are replaced. The texts are made up.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common
import companion.memory_diary as memory_diary
import companion.memory_facts as memory_facts

FLAG = memory.FACTS_LIFECYCLE_ENV
PROMPT_SHA = "2f2a234741df4adca9e281fbb89641237f4722beee8531f3afa0680caa62cf13"
NOW = datetime(2026, 11, 13, 17, 28, 0)
NOW_ISO = "2026-11-13T17:28:00"
LATER = datetime(2026, 11, 13, 18, 5, 0)
LATER_ISO = "2026-11-13T18:05:00"
SECRET = "секрет-факта-не-для-лога"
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

PLAIN = [
    "Компаньон высокий и темноволосый",
    "Он пьёт чай с сахаром",
    "Он любит долгие разговоры",
    "Он любит говорить подолгу",
    "Он живёт в Казани",
]
OPS = "\n".join([
    "UPDATE 2: Он пьёт чай без сахара",
    "MERGE 3 4: Он любит долгие разговоры",
    "RETIRE 5",
    "ADD: Я зову его по имени",
])


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return NOW.replace(tzinfo=None)
        return NOW.astimezone(tz)


class LaterDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return LATER.replace(tzinfo=None)
        return LATER.astimezone(tz)


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class FakeEmbedder:
    def __init__(self):
        self.batches = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        batch = list(texts)
        self.batches.append(batch)
        vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.stack([vector for _ in batch])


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


def llm_response(content):
    message = SimpleNamespace(content=content)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    response.usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=4,
        prompt_tokens_details=SimpleNamespace(cached_tokens=1),
    )
    return response


def summary_text(summary, facts_block):
    return "\n".join([
        "===SUMMARY===",
        summary,
        "===FACTS===",
        facts_block,
        "===END===",
    ])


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


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@contextmanager
def env_set(updates):
    saved = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def sandbox(embedder=None):
    temp = tempfile.mkdtemp(prefix="facts-lifecycle-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
        "datetime": memory_common.datetime,
    }
    saved_flag = os.environ.get(FLAG)
    os.environ.pop(FLAG, None)
    memory_common.DATA_DIR = temp
    memory_common.SUMMARY_PATH = os.path.join(temp, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common.USAGE_LOG_PATH = os.path.join(temp, "usage_log.jsonl")
    memory_common._client = None
    memory_common._embedder = embedder if embedder is not None else FakeEmbedder()
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None
    memory._archive_files_cache.clear()
    memory_common.datetime = FrozenDateTime
    capture = Capture()
    memory.logger.addHandler(capture)
    try:
        yield temp, capture
    finally:
        memory.logger.removeHandler(capture)
        if saved_flag is None:
            os.environ.pop(FLAG, None)
        else:
            os.environ[FLAG] = saved_flag
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        for name, value in saved_runtime.items():
            if name == "_archive_files_cache":
                memory._archive_files_cache.clear()
                memory._archive_files_cache.update(value)
            else:
                memory_slots.write(name, value)
        shutil.rmtree(temp, ignore_errors=True)


def test_flag_parser_matches_other_companion_flags():
    assert memory.FACTS_LIFECYCLE_ENV == "COMPANION_FACTS_LIFECYCLE"
    with env_set({FLAG: None}):
        assert memory.facts_lifecycle_enabled() is False
    for raw in ("1", "true", "TRUE", " 1 ", " True "):
        with env_set({FLAG: raw}):
            assert memory.facts_lifecycle_enabled() is True, raw
    for raw in ("", "  ", "0", "false", "FALSE", "yes", "on", "2", "1.0", "да", "ture"):
        with env_set({FLAG: raw}):
            assert memory.facts_lifecycle_enabled() is False, raw
    print("flag parsing ok")


def test_parse_ops_and_reject_garbage():
    parsed = memory._parse_fact_ops(OPS)
    assert parsed == [
        {"op": "update", "id": "2", "text": "Он пьёт чай без сахара"},
        {"op": "merge", "ids": ["3", "4"], "text": "Он любит долгие разговоры"},
        {"op": "retire", "id": "5"},
        {"op": "add", "text": "Я зову его по имени"},
    ]
    assert memory._parse_fact_ops("add: Я помню новое\n\nretire 3\n") == [
        {"op": "add", "text": "Я помню новое"},
        {"op": "retire", "id": "3"},
    ]
    assert memory._parse_fact_ops("") == []
    assert memory._parse_fact_ops("\n  \n") == []
    merge = memory._parse_fact_ops("MERGE 1 2 4: один текст")
    assert merge == [{"op": "merge", "ids": ["1", "2", "4"], "text": "один текст"}]
    for garbage in (
        "ADD:",
        "UPDATE 2",
        "UPDATE: текст",
        "RETIRE",
        "RETIRE 1 лишнее",
        "MERGE 1: только один номер",
        "ADD: нормальный\nэто не операция\nRETIRE 1",
        "- старая строка факта",
        "просто текст",
    ):
        assert memory._parse_fact_ops(garbage) is None, garbage
    print("parse ok")


def test_plan_is_conservative():
    raw = list(PLAIN)
    planned = memory._plan_fact_ops(raw, memory._parse_fact_ops(OPS), now=NOW_ISO)
    assert planned["changed"] is True
    assert planned["counts"] == {
        "facts_added": 1,
        "facts_updated": 1,
        "facts_merged": 1,
        "facts_retired": 1,
    }
    assert planned["added_texts"] == ["Я зову его по имени"]
    by_id = {item["id"]: item for item in planned["records"]}
    assert by_id["1"]["text"] == PLAIN[0]
    assert by_id["1"]["status"] == "active"
    assert by_id["2"]["text"] == "Он пьёт чай без сахара"
    assert by_id["2"]["status"] == "active"
    assert by_id["3"]["status"] == "active"
    assert by_id["3"]["text"] == "Он любит долгие разговоры"
    assert by_id["4"]["status"] == "retired"
    assert by_id["4"]["text"] == PLAIN[3]
    assert by_id["5"]["status"] == "retired"
    assert by_id["6"]["text"] == "Я зову его по имени"
    assert by_id["6"]["created"] == NOW_ISO
    assert len(planned["records"]) == len(PLAIN) + 1
    assert raw == PLAIN

    assert memory._plan_fact_ops(raw, [{"op": "retire", "id": "99"}]) is None
    assert memory._plan_fact_ops(raw, [{"op": "merge", "ids": ["3", "9"], "text": "x"}]) is None
    same = memory._plan_fact_ops(
        raw,
        [{"op": "update", "id": "2", "text": "он пьёт чай с сахаром."}],
        now=NOW_ISO,
    )
    assert same["changed"] is False
    assert same["counts"]["facts_updated"] == 0
    duplicate = memory._plan_fact_ops(
        raw,
        [{"op": "add", "text": "ОН ПЬЁТ ЧАЙ С САХАРОМ"}],
        now=NOW_ISO,
    )
    assert duplicate["changed"] is False
    assert duplicate["counts"]["facts_added"] == 0

    retired = [
        {"id": "1", "text": "старое", "created": "2020-01-01T00:00:00", "updated": "2020-01-01T00:00:00", "status": "retired"},
        {"id": "2", "text": "живое", "created": "2020-01-01T00:00:00", "updated": "2020-01-01T00:00:00", "status": "active"},
    ]
    already = memory._plan_fact_ops(retired, [{"op": "retire", "id": "1"}], now=NOW_ISO)
    assert already["changed"] is False
    assert already["counts"]["facts_retired"] == 0
    again = memory._plan_fact_ops(
        retired,
        [{"op": "add", "text": "старое."}],
        now=NOW_ISO,
    )
    assert again["changed"] is False
    print("plan ok")


def test_flag_off_appends_strings_and_keeps_prompt():
    with sandbox() as (temp, capture):
        with env_set({FLAG: "yes"}):
            assert memory.facts_lifecycle_enabled() is False
            write_json(memory_common.FACTS_PATH, ["Любит чай."])
            before = open(memory_common.FACTS_PATH, "rb").read()
            memory_common._client = FakeClient([
                llm_response(summary_text("дневник как раньше", "- Любит чай.\n- Играет на гитаре")),
            ])
            seen = []
            real_write = memory._write_commit

            def spy(state):
                seen.append(json.loads(json.dumps(state)))
                return real_write(state)

            memory._write_commit = spy
            memory_diary._write_commit = memory._write_commit
            try:
                result = memory.auto_summarize(make_history())
            finally:
                memory._write_commit = real_write
                memory_diary._write_commit = memory._write_commit
            assert len(result) == memory_common.KEEP_AFTER_SUMMARY
            assert read_json(memory_common.FACTS_PATH) == ["Любит чай.", "Играет на гитаре"]
            assert not os.path.exists(memory_common.FACTS_PATH + ".bak")
            assert seen and "facts_ops" not in seen[0]
            assert set(seen[0]) == {
                "version",
                "phase",
                "summary",
                "facts",
                "archive_batch",
                "kept",
                "archive_month",
                "archive_batch_id",
                "snapshot",
            }
            call = memory_common._client.completions_api.calls[0]
            assert call["messages"][0]["content"] == memory._SUMMARY_SYSTEM_PROMPT
            assert hashlib.sha256(memory._SUMMARY_SYSTEM_PROMPT.encode()).hexdigest() == PROMPT_SHA
            assert "RETIRE" not in call["messages"][0]["content"]
            assert "- Любит чай." in call["messages"][1]["content"]
            assert "1:" not in call["messages"][1]["content"].split("Current facts:\n", 1)[1].split("\n\n", 1)[0]
            row = read_usage(memory_common.USAGE_LOG_PATH)[0]
            assert "facts_added" not in row
            assert "facts_retired" not in row

            memory_common._facts_cache = ["sentinel"]
            memory_common._client = FakeClient([
                llm_response(summary_text("другой дневник", "- любит чай")),
            ])
            untouched = open(memory_common.FACTS_PATH, "rb").read()
            memory.auto_summarize(make_history())
            assert open(memory_common.FACTS_PATH, "rb").read() == untouched
            assert memory_common._facts_cache == ["sentinel"]
            assert not os.path.exists(memory_common.FACTS_PATH + ".bak")
            assert before != untouched
    print("flag off ok")


def test_migration_backup_retrieval_and_metrics():
    embedder = FakeEmbedder()
    with sandbox(embedder) as (temp, capture):
        with env_set({FLAG: "1"}):
            write_json(memory_common.FACTS_PATH, PLAIN)
            original = open(memory_common.FACTS_PATH, "rb").read()
            memory_common._client = FakeClient([
                llm_response(summary_text("дневник после операций", OPS)),
            ])
            result = memory.auto_summarize(make_history())
            assert len(result) == memory_common.KEEP_AFTER_SUMMARY
            assert open(memory_common.SUMMARY_PATH, encoding="utf-8").read() == "дневник после операций"
            backup = memory_common.FACTS_PATH + ".bak"
            assert open(backup, "rb").read() == original
            saved = read_json(memory_common.FACTS_PATH)
            by_id = {item["id"]: item for item in saved}
            assert by_id["1"]["text"] == PLAIN[0]
            assert by_id["1"]["status"] == "active"
            assert by_id["1"]["created"] == NOW_ISO
            assert by_id["2"]["text"] == "Он пьёт чай без сахара"
            assert by_id["2"]["updated"] == NOW_ISO
            assert by_id["4"]["status"] == "retired"
            assert by_id["5"]["status"] == "retired"
            assert by_id["5"]["text"] == PLAIN[4]
            assert by_id["6"] == {
                "id": "6",
                "text": "Я зову его по имени",
                "created": NOW_ISO,
                "updated": NOW_ISO,
                "status": "active",
            }
            assert memory.load_facts() == [
                PLAIN[0],
                "Он пьёт чай без сахара",
                "Он любит долгие разговоры",
                "Я зову его по имени",
            ]
            call = memory_common._client.completions_api.calls[0]
            system = call["messages"][0]["content"]
            user = call["messages"][1]["content"]
            assert system.startswith("You keep long-term memory")
            assert "Step 5." in system
            assert "RETIRE id" in system
            assert "static appearance" in system
            assert "character card" in system
            assert "companion's first person" in system
            assert "1: Компаньон высокий и темноволосый" in user
            assert "5: Он живёт в Казани" in user
            row = read_usage(memory_common.USAGE_LOG_PATH)[0]
            assert row["facts_added"] == 1
            assert row["facts_updated"] == 1
            assert row["facts_merged"] == 1
            assert row["facts_retired"] == 1
            blob = open(memory_common.USAGE_LOG_PATH, encoding="utf-8").read()
            assert "Я зову его по имени" not in blob
            assert "Казани" not in blob
            for record in capture.records:
                assert "Я зову его по имени" not in record.getMessage()
                assert "Казани" not in record.getMessage()

            embedder.batches.clear()
            memory_common._facts_cache = None
            memory_common._facts_embeddings_cache = None
            found = memory.get_relevant_facts("чай и разговоры")
            encoded = " ".join(" ".join(batch) for batch in embedder.batches)
            assert "Он живёт в Казани" not in encoded
            assert "Он любит говорить подолгу" not in encoded
            assert "Он живёт в Казани" not in found
            assert "Он любит говорить подолгу" not in found
            assert found.count("\n- ") == 4
            assert "Я зову его по имени" in found

            # Repeating the same operations does not rewrite the file or overwrite the copy.
            after = open(memory_common.FACTS_PATH, "rb").read()
            memory._append_facts_once([], memory._parse_fact_ops(OPS))
            assert open(memory_common.FACTS_PATH, "rb").read() == after
            assert open(backup, "rb").read() == original

            memory_common.datetime = LaterDateTime
            memory._append_facts_once(
                [],
                [{"op": "update", "id": "2", "text": "Он пьёт чай с молоком"}],
            )
            updated = read_json(memory_common.FACTS_PATH)
            tea = next(item for item in updated if item["id"] == "2")
            assert tea["text"] == "Он пьёт чай с молоком"
            assert tea["created"] == NOW_ISO
            assert tea["updated"] == LATER_ISO
            assert next(item for item in updated if item["id"] == "5")["status"] == "retired"
            assert open(backup, "rb").read() == original
    print("migration ok")


def test_garbage_falls_back_without_wiping():
    with sandbox() as (temp, capture):
        with env_set({FLAG: "true"}):
            write_json(memory_common.FACTS_PATH, ["Он любит чай", "Он живёт в Казани"])
            original = open(memory_common.FACTS_PATH, "rb").read()
            memory_common._client = FakeClient([
                llm_response(summary_text(
                    "дневник без операций",
                    "ADD: Я помню новое\nэто не операция\nRETIRE 1",
                )),
            ])
            memory.auto_summarize(make_history())
            assert open(memory_common.FACTS_PATH, "rb").read() == original
            assert not os.path.exists(memory_common.FACTS_PATH + ".bak")
            warnings = [
                record.getMessage()
                for record in capture.records
                if record.levelno >= logging.WARNING
            ]
            assert any("were not parsed" in message for message in warnings)
            assert all("Я помню новое" not in message for message in warnings)
            row = read_usage(memory_common.USAGE_LOG_PATH)[0]
            assert row["facts_added"] == 0
            assert row["facts_retired"] == 0

            memory_common._client = FakeClient([
                llm_response(summary_text(
                    "дневник со старой строкой",
                    "RETIRE 1\n- Я помню его день рождения",
                )),
            ])
            memory.auto_summarize(make_history())
            assert read_json(memory_common.FACTS_PATH) == [
                "Он любит чай",
                "Он живёт в Казани",
                "Я помню его день рождения",
            ]
            assert not os.path.exists(memory_common.FACTS_PATH + ".bak")

            memory_common._client = FakeClient([
                llm_response(summary_text(
                    "дневник с чужим номером",
                    "RETIRE 99\nADD: Я помню его сестру",
                )),
            ])
            memory.auto_summarize(make_history())
            assert read_json(memory_common.FACTS_PATH) == [
                "Он любит чай",
                "Он живёт в Казани",
                "Я помню его день рождения",
                "Я помню его сестру",
            ]
            assert not os.path.exists(memory_common.FACTS_PATH + ".bak")
            assert all(
                not isinstance(item, dict)
                for item in read_json(memory_common.FACTS_PATH)
            )
    print("fallback ok")


def test_failed_write_keeps_original_and_replay_applies_once():
    with sandbox() as (temp, capture):
        with env_set({FLAG: "1"}):
            write_json(memory_common.FACTS_PATH, ["Он любит чай"])
            original = open(memory_common.FACTS_PATH, "rb").read()
            memory_common._client = FakeClient([
                llm_response(summary_text("дневник до обрыва", "ADD: Я зову его по имени")),
            ])
            real_save = memory.save_facts

            def boom(facts):
                raise RuntimeError("disk")

            memory.save_facts = boom
            memory_facts.save_facts = memory.save_facts
            history = make_history()
            try:
                try:
                    memory.auto_summarize(history)
                except memory.MemoryCommitError:
                    pass
                else:
                    raise AssertionError("a facts write failure should surface")
            finally:
                memory.save_facts = real_save
                memory_facts.save_facts = memory.save_facts
            assert open(memory_common.FACTS_PATH, "rb").read() == original
            assert open(memory_common.FACTS_PATH + ".bak", "rb").read() == original
            assert len(memory_common._client.completions_api.calls) == 1
            recovered = memory.auto_summarize(history)
            assert len(memory_common._client.completions_api.calls) == 1
            assert len(recovered) == memory_common.KEEP_AFTER_SUMMARY
            saved = read_json(memory_common.FACTS_PATH)
            assert [item["text"] for item in saved] == ["Он любит чай", "Я зову его по имени"]
            assert all(item["status"] == "active" for item in saved)
            again = open(memory_common.FACTS_PATH, "rb").read()
            memory.auto_summarize(recovered)
            assert open(memory_common.FACTS_PATH, "rb").read() == again
            assert open(memory_common.FACTS_PATH + ".bak", "rb").read() == original
    print("replay ok")


def test_flag_off_reads_records_and_does_not_drop_them():
    embedder = FakeEmbedder()
    with sandbox(embedder) as (temp, capture):
        with env_set({FLAG: "false"}):
            records = [
                {
                    "id": "1",
                    "text": "Он любит чай",
                    "created": "2026-01-01T00:00:00",
                    "updated": "2026-01-01T00:00:00",
                    "status": "active",
                    "note": "оставить",
                },
                {
                    "id": "2",
                    "text": "Компаньон высокий",
                    "created": "2026-01-01T00:00:00",
                    "updated": "2026-02-01T00:00:00",
                    "status": "retired",
                },
                "уже строка",
            ]
            write_json(memory_common.FACTS_PATH, records)
            assert memory.load_facts() == ["Он любит чай", "уже строка"]
            embedder.batches.clear()
            found = memory.get_relevant_facts("чай")
            encoded = " ".join(" ".join(batch) for batch in embedder.batches)
            assert "Компаньон высокий" not in encoded
            assert "Компаньон высокий" not in found
            assert "Он любит чай" in found
            assert "уже строка" in found

            memory_common._client = FakeClient([
                llm_response(summary_text(
                    "дневник без флага",
                    "- Компаньон высокий\n- Я помню его сестру",
                )),
            ])
            memory.auto_summarize(make_history())
            saved = read_json(memory_common.FACTS_PATH)
            assert saved[:3] == records
            assert saved[3] == "Я помню его сестру"
            assert not os.path.exists(memory_common.FACTS_PATH + ".bak")
            assert memory.load_facts() == [
                "Он любит чай",
                "уже строка",
                "Я помню его сестру",
            ]
            call = memory_common._client.completions_api.calls[0]
            assert call["messages"][0]["content"] == memory._SUMMARY_SYSTEM_PROMPT
            facts_block = call["messages"][1]["content"].split("Current facts:\n", 1)[1]
            assert "- Он любит чай" in facts_block
            assert "Компаньон высокий" not in facts_block
    print("flag off reads records ok")


def test_retrieval_skips_retired_and_keeps_top_k():
    embedder = FakeEmbedder()
    with sandbox(embedder):
        with env_set({FLAG: None}):
            records = []
            for index in range(1, 6):
                records.append({
                    "id": str(index),
                    "text": f"активный факт {index}",
                    "created": NOW_ISO,
                    "updated": NOW_ISO,
                    "status": "active",
                })
            records.append({
                "id": "6",
                "text": "снятый факт",
                "created": NOW_ISO,
                "updated": NOW_ISO,
                "status": "Retired",
            })
            records.append({
                "id": "7",
                "text": "без статуса тоже активен",
                "created": NOW_ISO,
                "updated": NOW_ISO,
            })
            write_json(memory_common.FACTS_PATH, records)
            found = memory.get_relevant_facts("вопрос", top_k=4)
            passages = embedder.batches[0]
            assert all(not text.endswith("снятый факт") for text in passages)
            assert "passage: снятый факт" not in passages
            assert "снятый факт" not in found
            assert found.count("\n- ") == 4
            assert memory.load_facts()[-1] == "без статуса тоже активен"
    print("retrieval ok")


def main():
    test_flag_parser_matches_other_companion_flags()
    test_parse_ops_and_reject_garbage()
    test_plan_is_conservative()
    test_flag_off_appends_strings_and_keeps_prompt()
    test_migration_backup_retrieval_and_metrics()
    test_garbage_falls_back_without_wiping()
    test_failed_write_keeps_original_and_replay_applies_once()
    test_flag_off_reads_records_and_does_not_drop_them()
    test_retrieval_skips_retired_and_keeps_top_k()
    print("facts lifecycle ok")


if __name__ == "__main__":
    main()
