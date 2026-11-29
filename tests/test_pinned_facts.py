"""Pinned facts only when COMPANION_PINNED_FACTS is 1 or true.

Run from the repository root: python tests/test_pinned_facts.py
No network: embeddings and the LLM are replaced. The texts are made up.
"""

import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import companion.memory_common as memory_common
import companion.memory_facts as memory_facts
import memory_slots
import companion.memory_usage as memory_usage

FLAG = memory.PINNED_FACTS_ENV
LIFECYCLE = memory.FACTS_LIFECYCLE_ENV
NOW = datetime(2026, 11, 21, 9, 0, tzinfo=ZoneInfo("UTC"))
NOW_NAIVE = datetime(2026, 11, 13, 17, 28, 0)
NOW_ISO = "2026-11-13T17:28:00"
NAME = "Его зовут Алекс"
HISTORY = [{
    "role": "user",
    "content": "что на ужин",
    "timestamp": "2026-11-21T10:00:00+03:00",
}]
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


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return NOW_NAIVE.replace(tzinfo=None)
        return NOW_NAIVE.astimezone(tz)


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class FlatEmbedder:
    def __init__(self):
        self.batches = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        self.batches.append(list(texts))
        vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.stack([vector for _ in texts])


class RankedEmbedder:
    """The cosine with the query [1, 0] equals the given number. An unexpected text fails the test."""

    def __init__(self, scores):
        self.scores = scores
        self.batches = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        self.batches.append(list(texts))
        rows = []
        for text in texts:
            if text.startswith(memory.QUERY_PREFIX):
                rows.append([1.0, 0.0])
                continue
            assert text.startswith(memory.PASSAGE_PREFIX), text
            body = text[len(memory.PASSAGE_PREFIX):]
            assert body in self.scores, body
            score = float(self.scores[body])
            rest = max(0.0, 1.0 - score * score) ** 0.5
            rows.append([score, rest])
        return np.array(rows, dtype=np.float32)


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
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


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def file_mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def record(fid, text, pinned=None, status="active"):
    item = {
        "id": fid,
        "text": text,
        "created": "2026-01-01T00:00:00",
        "updated": "2026-01-01T00:00:00",
        "status": status,
    }
    if pinned is not None:
        item["pinned"] = pinned
    return item


def without_pinned(records):
    cleaned = []
    for item in records:
        if isinstance(item, dict):
            cleaned.append({key: value for key, value in item.items() if key != "pinned"})
        else:
            cleaned.append(item)
    return cleaned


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
    temp = tempfile.mkdtemp(prefix="pinned-facts-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory_common._archive_files_cache),
        "datetime": memory_common.datetime,
    }
    saved_flags = {name: os.environ.get(name) for name in (FLAG, LIFECYCLE)}
    os.environ.pop(FLAG, None)
    os.environ.pop(LIFECYCLE, None)
    memory_common.DATA_DIR = temp
    memory_common.SUMMARY_PATH = os.path.join(temp, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common.USAGE_LOG_PATH = os.path.join(temp, "usage_log.jsonl")
    memory_common._client = None
    memory_common._embedder = embedder if embedder is not None else FlatEmbedder()
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None
    memory_common._archive_files_cache.clear()
    memory_common.datetime = FrozenDateTime
    try:
        yield temp
    finally:
        for name, value in saved_flags.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        for name, value in saved_runtime.items():
            if name == "_archive_files_cache":
                memory_common._archive_files_cache.clear()
                memory_common._archive_files_cache.update(value)
            else:
                memory_slots.write(name, value)
        shutil.rmtree(temp, ignore_errors=True)


def clear_fact_cache():
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None


def render(user_message):
    clear_fact_cache()
    messages = memory.build_messages(HISTORY, user_message=user_message, now=NOW)
    metrics = dict(memory_usage._reply_context_metrics)
    return messages, metrics


def system_text(messages):
    return messages[0]["content"]


def test_flag_parser_matches_other_companion_flags():
    assert memory.PINNED_FACTS_ENV == "COMPANION_PINNED_FACTS"
    with env_set({FLAG: None}):
        assert memory.pinned_facts_enabled() is False
    for raw in ("1", "true", "TRUE", " 1 ", " True "):
        with env_set({FLAG: raw}):
            assert memory.pinned_facts_enabled() is True, raw
    for raw in ("", "  ", "0", "false", "FALSE", "yes", "on", "2", "1.0", "да"):
        with env_set({FLAG: raw}):
            assert memory.pinned_facts_enabled() is False, raw
    print("flag parsing ok")


def test_pinned_fact_reaches_unrelated_prompt_once():
    tea = "Он пьёт утренний чай"
    rain = "Он смотрит осенний дождь"
    disguised = "Строка не закрепление"
    retired = "Снятое имя не показывать"
    scores = {NAME: 0.0, tea: 0.95, rain: 0.1, disguised: 0.99}
    embedder = RankedEmbedder(scores)
    facts = [
        record("1", NAME, pinned=True),
        record("2", tea),
        record("3", rain),
        record("4", retired, pinned=True, status="retired"),
        record("5", disguised, pinned="true"),
    ]
    with sandbox(embedder):
        write_json(memory_common.FACTS_PATH, facts)
        with env_set({FLAG: "1"}):
            messages, metrics = render("что на ужин")
            system = system_text(messages)
            relevant = memory.get_relevant_facts("что на ужин")
            block = memory_facts.pinned_facts_block()
            assert NAME in system
            assert system.count(NAME) == 1
            assert NAME not in relevant
            assert tea in relevant
            assert rain not in relevant
            assert rain not in system
            assert retired not in system
            assert disguised in relevant
            assert system.count(disguised) == 1
            assert block and NAME in block and block in system
            assert metrics["facts_chars"] == len(block) + len(relevant)
            assert metrics["facts_chars"] > len(relevant)
    print("unrelated prompt ok")


def test_pinned_fact_does_not_take_a_retrieval_slot():
    strong = [
        ("Он пьёт утренний чай", 0.90),
        ("Он читает длинные книги", 0.80),
        ("Он гуляет в городском парке", 0.70),
        ("Он пишет бумажные письма", 0.60),
    ]
    dropped = ("Он смотрит осенний дождь", 0.50)
    scores = {NAME: 0.99}
    scores.update(dict(strong))
    scores[dropped[0]] = dropped[1]
    embedder = RankedEmbedder(scores)
    facts = [record("1", NAME, pinned=True)]
    for index, (text, _score) in enumerate(strong + [dropped], start=2):
        facts.append(record(str(index), text))
    with sandbox(embedder):
        write_json(memory_common.FACTS_PATH, facts)
        with env_set({FLAG: "1"}):
            messages, metrics = render("что на ужин")
            system = system_text(messages)
            relevant = memory.get_relevant_facts("что на ужин", top_k=4)
            assert relevant.count("\n- ") == 4
            assert NAME not in relevant
            assert system.count(NAME) == 1
            for text, _score in strong:
                assert text in relevant
            assert dropped[0] not in relevant
            block = memory_facts.pinned_facts_block()
            assert metrics["facts_chars"] == len(block) + len(relevant)
            encoded = " ".join(" ".join(batch) for batch in embedder.batches)
            assert (memory.PASSAGE_PREFIX + NAME) not in encoded
    print("no slot consumed ok")


def test_flag_off_prompt_matches_facts_without_the_key():
    facts = [
        record("1", NAME, pinned=True),
        record("2", "Он пьёт утренний чай"),
        record("3", "Он читает длинные книги"),
    ]
    plain = [record("1", NAME), record("2", "Он пьёт утренний чай"), record("3", "Он читает длинные книги")]
    with sandbox():
        write_json(memory_common.FACTS_PATH, facts)
        off = {}
        for raw in (None, "0", "false", "yes"):
            with env_set({FLAG: raw}):
                messages, metrics = render("что на ужин")
                off[raw] = (messages, metrics["facts_chars"])
        first_messages, first_chars = off[None]
        for raw, (messages, chars) in off.items():
            assert messages == first_messages, raw
            assert chars == first_chars, raw

        write_json(memory_common.FACTS_PATH, plain)
        with env_set({FLAG: None}):
            plain_messages, plain_metrics = render("что на ужин")
        assert plain_messages == first_messages
        assert plain_metrics["facts_chars"] == first_chars
        with env_set({FLAG: "1"}):
            no_pin_messages, no_pin_metrics = render("что на ужин")
        assert no_pin_messages == first_messages
        assert no_pin_metrics["facts_chars"] == first_chars

        write_json(memory_common.FACTS_PATH, facts)
        with env_set({FLAG: "1"}):
            on_messages, _on_metrics = render("что на ужин")
        assert on_messages != first_messages
        assert NAME in system_text(on_messages)
    print("flag off prompt ok")


def _lifecycle_facts():
    return [
        record("1", NAME, pinned=True),
        record("2", "Он пьёт чай с сахаром"),
        record("3", "Он любит долгие разговоры"),
        record("4", "Он любит говорить подолгу"),
        record("5", "Он живёт в Казани"),
        record("6", "Он любит кошек"),
    ]


def _lifecycle_ops():
    return "\n".join([
        "UPDATE 1: Его зовут иначе",
        "MERGE 1 2: Слитый текст",
        "RETIRE 1",
        "RETIRE 6",
        "UPDATE 5: Он живёт в Уфе",
        "MERGE 3 4: Он любит долгие разговоры",
        "ADD: Его зовут Алекс",
        "ADD: Я помню его день рождения",
    ])


def _run_summary(facts, pinned_flag):
    embedder = FlatEmbedder()
    capture = Capture()
    memory.logger.addHandler(capture)
    try:
        with sandbox(embedder):
            with env_set({LIFECYCLE: "1", FLAG: pinned_flag}):
                write_json(memory_common.FACTS_PATH, facts)
                memory_common._client = FakeClient([
                    llm_response(summary_text("дневник после операций", _lifecycle_ops())),
                ])
                memory.auto_summarize(make_history())
                saved = read_json(memory_common.FACTS_PATH)
                call = memory_common._client.completions_api.calls[0]
                summary = open(memory_common.SUMMARY_PATH, encoding="utf-8").read()
                with open(memory_common.USAGE_LOG_PATH, encoding="utf-8") as handle:
                    usage = json.loads(handle.readline())
                warnings = [
                    record.getMessage()
                    for record in capture.records
                    if record.levelno >= logging.WARNING
                ]
                return {
                    "saved": saved,
                    "messages": call["messages"],
                    "summary": summary,
                    "usage": usage,
                    "warnings": warnings,
                }
    finally:
        memory.logger.removeHandler(capture)


def test_lifecycle_cannot_change_pinned_facts():
    original = _lifecycle_facts()[0]
    result = _run_summary(_lifecycle_facts(), "1")
    saved = result["saved"]
    by_id = {item["id"]: item for item in saved}
    assert by_id["1"] == original
    assert by_id["2"]["text"] == "Он пьёт чай с сахаром"
    assert by_id["2"]["status"] == "active"
    assert by_id["4"]["status"] == "retired"
    assert by_id["5"]["text"] == "Он живёт в Уфе"
    assert by_id["6"]["status"] == "retired"
    added = [item for item in saved if item["text"] == "Я помню его день рождения"]
    assert len(added) == 1
    assert "pinned" not in added[0]
    assert added[0]["status"] == "active"
    assert [item["text"] for item in saved].count(NAME) == 1
    assert result["usage"]["facts_added"] == 1
    assert result["usage"]["facts_updated"] == 1
    assert result["usage"]["facts_merged"] == 1
    assert result["usage"]["facts_retired"] == 1
    blob = json.dumps(result["usage"], ensure_ascii=False)
    assert NAME not in blob
    assert any("update" in message and "1" in message for message in result["warnings"])
    assert any("merge" in message and "1" in message for message in result["warnings"])
    assert any("retire" in message and "1" in message for message in result["warnings"])
    assert all(NAME not in message for message in result["warnings"])

    retired = [
        record("1", NAME, pinned=True, status="retired"),
        record("2", "Он пьёт чай"),
    ]
    with env_set({FLAG: "1"}):
        planned = memory._plan_fact_ops(
            retired,
            [
                {"op": "update", "id": "1", "text": "Другое имя"},
                {"op": "update", "id": "2", "text": "Он пьёт кофе"},
            ],
            now=NOW_ISO,
        )
    assert planned["changed"] is True
    assert planned["records"][0]["text"] == NAME
    assert planned["records"][0]["status"] == "retired"
    assert planned["records"][0]["pinned"] is True
    assert planned["records"][1]["text"] == "Он пьёт кофе"
    print("lifecycle protects pinned ok")


def test_flag_off_lifecycle_matches_unpinned_file():
    pinned_run = _run_summary(_lifecycle_facts(), None)
    plain = [record(item["id"], item["text"]) for item in _lifecycle_facts()]
    plain_run = _run_summary(plain, "0")
    assert pinned_run["messages"] == plain_run["messages"]
    assert pinned_run["summary"] == plain_run["summary"]
    assert without_pinned(pinned_run["saved"]) == plain_run["saved"]
    changed = next(item for item in pinned_run["saved"] if item["id"] == "1")
    assert changed["status"] == "retired"
    assert changed["text"] != NAME
    for key in ("facts_added", "facts_updated", "facts_merged", "facts_retired"):
        assert pinned_run["usage"][key] == plain_run["usage"][key]
    print("flag off lifecycle ok")


def test_legacy_string_list_still_loads():
    strings = ["Он любит чай", "Он живёт в Казани"]
    ops = [
        {"op": "retire", "id": "2"},
        {"op": "add", "text": "Я помню новый факт"},
    ]
    with sandbox():
        write_json(memory_common.FACTS_PATH, strings)
        with env_set({FLAG: "1"}):
            assert memory.load_facts() == strings
            found = memory.get_relevant_facts("чай")
            assert isinstance(found, str)
            assert "Он любит чай" in found
            messages, _metrics = render("чай")
            assert isinstance(system_text(messages), str)
            block = memory_facts.pinned_facts_block()
            assert block == ""
        with env_set({FLAG: None}):
            off = memory._plan_fact_ops(list(strings), ops, now=NOW_ISO)
        with env_set({FLAG: "1"}):
            on = memory._plan_fact_ops(list(strings), ops, now=NOW_ISO)
        assert off == on
        assert off["records"][1]["status"] == "retired"
        assert "pinned" not in off["records"][-1]

        odd = [
            record("1", "булево нет", pinned=False),
            record("2", "строка да", pinned="true"),
            record("3", "число да", pinned=1),
        ]
        write_json(memory_common.FACTS_PATH, odd)
        clear_fact_cache()
        with env_set({FLAG: "1"}):
            assert memory.load_facts() == ["булево нет", "строка да", "число да"]
            memory.get_relevant_facts("вопрос")
            encoded = " ".join(
                " ".join(batch) for batch in memory_common._embedder.batches
            )
            assert "булево нет" in encoded
            assert "строка да" in encoded
            assert "число да" in encoded
            assert memory_facts.pinned_facts_block() == ""
    print("legacy list ok")


def run_pin(temp, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT
    env["COMPANION_ROOT"] = temp
    env.pop(FLAG, None)
    return subprocess.run(
        [sys.executable, "-m", "companion.scripts.pin_fact", *args],
        cwd=temp,
        env=env,
        capture_output=True,
        text=True,
    )


def write_bytes(path, data, mode=0o640):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    fd = os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, mode)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def test_cli_pins_fact_and_writes_group_readable_file():
    temp = tempfile.mkdtemp(prefix="pin-cli-")
    try:
        created = run_pin(temp, NAME)
        assert created.returncode == 0, created.stderr
        path = os.path.join(temp, "data", "facts.json")
        assert file_mode(path) == 0o640
        saved = read_json(path)
        assert len(saved) == 1
        assert saved[0]["text"] == NAME
        assert saved[0]["status"] == "active"
        assert saved[0]["pinned"] is True
        assert saved[0]["id"] == "1"
        first_bytes = open(path, "rb").read()

        again = run_pin(temp, NAME + ".")
        assert again.returncode == 0, again.stderr
        assert open(path, "rb").read() == first_bytes
        assert len(read_json(path)) == 1

        tea = run_pin(temp, "Он пьёт чай")
        assert tea.returncode == 0, tea.stderr
        two = read_json(path)
        assert [item["text"] for item in two] == [NAME, "Он пьёт чай"]
        assert all(item["pinned"] is True and item["status"] == "active" for item in two)
        assert file_mode(path) == 0o640

        two.append(record("3", "Он живёт в Казани"))
        write_bytes(path, two)
        pinned = run_pin(temp, "--id", "3")
        assert pinned.returncode == 0, pinned.stderr
        after = read_json(path)
        assert [item["id"] for item in after] == ["1", "2", "3"]
        assert after[2]["text"] == "Он живёт в Казани"
        assert after[2]["pinned"] is True
        assert after[0]["text"] == NAME
        assert file_mode(path) == 0o640

        before_missing = open(path, "rb").read()
        missing = run_pin(temp, "--id", "9")
        assert missing.returncode == 1
        assert open(path, "rb").read() == before_missing
        usage = run_pin(temp)
        assert usage.returncode == 2

        legacy = tempfile.mkdtemp(prefix="pin-cli-legacy-")
        try:
            legacy_path = os.path.join(legacy, "data", "facts.json")
            write_bytes(legacy_path, ["Он пьёт чай", "Он живёт в Казани"])
            matched = run_pin(legacy, "он пьёт чай")
            assert matched.returncode == 0, matched.stderr
            mixed = read_json(legacy_path)
            assert mixed[0]["text"] == "Он пьёт чай"
            assert mixed[0]["pinned"] is True
            assert mixed[0]["status"] == "active"
            assert mixed[1] == "Он живёт в Казани"
            assert file_mode(legacy_path) == 0o640
            added = run_pin(legacy, NAME)
            assert added.returncode == 0, added.stderr
            mixed = read_json(legacy_path)
            assert mixed[1] == "Он живёт в Казани"
            assert mixed[-1]["text"] == NAME
            assert mixed[-1]["pinned"] is True
            saved_path = memory_common.FACTS_PATH
            memory_common.FACTS_PATH = legacy_path
            memory_common._facts_cache = None
            try:
                loaded = memory.load_facts()
            finally:
                memory_common.FACTS_PATH = saved_path
                memory_common._facts_cache = None
                memory_common._facts_embeddings_cache = None
            assert loaded == ["Он пьёт чай", "Он живёт в Казани", NAME]
        finally:
            shutil.rmtree(legacy, ignore_errors=True)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    print("cli ok")


def main():
    test_flag_parser_matches_other_companion_flags()
    test_pinned_fact_reaches_unrelated_prompt_once()
    test_pinned_fact_does_not_take_a_retrieval_slot()
    test_flag_off_prompt_matches_facts_without_the_key()
    test_lifecycle_cannot_change_pinned_facts()
    test_flag_off_lifecycle_matches_unpinned_file()
    test_legacy_string_list_still_loads()
    test_cli_pins_fact_and_writes_group_readable_file()
    print("pinned facts ok")


if __name__ == "__main__":
    main()
