"""Atomic writes, a broken archive, and embedding indexes.

Run from the repository root: python tests/test_storage_safety.py
No network or sentence-transformers.
"""

import io
import json
import logging
import math
import os
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common
import companion.memory_facts as memory_facts

NOW = datetime(2026, 11, 4, 10, 2, 3)
NOW_ISO = NOW.isoformat(timespec="seconds")
OLD = "2020-01-01T00:00:00"
QUERY = "вопрос"
LONG = "длинный " + ("ы" * 600)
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


def json_bytes(data):
    """The same bytes as the previous json.dump(..., ensure_ascii=False, indent=2)."""
    buf = io.StringIO()
    json.dump(data, buf, ensure_ascii=False, indent=2)
    return buf.getvalue().encode("utf-8")


def npy_bytes(payload):
    buf = io.BytesIO()
    np.save(buf, payload)
    return buf.getvalue()


def read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def filenames(root):
    found = []
    for dirpath, _, names in os.walk(root):
        for name in names:
            found.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(found)


def assert_no_temp_files(root):
    for name in filenames(root):
        base = os.path.basename(name)
        assert not base.startswith(".tmp-"), name
        assert not base.endswith(".npy.npy"), name
        assert not base.endswith(".tmp"), name


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is not None:
            return NOW.replace(tzinfo=tz)
        return NOW


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def embedding(semantic):
    rest = math.sqrt(1.0 - semantic * semantic)
    vector = np.array([semantic, rest, 0.0, 0.0], dtype=np.float64)
    vector /= np.linalg.norm(vector)
    return vector.astype(np.float32)


def catalog():
    vectors = {
        "первый": embedding(0.50),
        LONG[:500]: embedding(0.95),
        "третий": embedding(0.99),
        QUERY: np.array([1, 0, 0, 0], dtype=np.float32),
    }
    return vectors


CATALOG = catalog()


def _unprefixed(text):
    for prefix in (memory.QUERY_PREFIX, memory.PASSAGE_PREFIX):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def passage_batch(texts):
    return [memory.PASSAGE_PREFIX + text for text in texts]


def query_batch(text):
    return [memory.QUERY_PREFIX + text]


class FakeEmbedder:
    def __init__(self):
        self.log = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        batch = list(texts)
        self.log.append(batch)
        return np.stack([CATALOG[_unprefixed(text)] for text in batch])


@contextmanager
def sandbox():
    temp = tempfile.mkdtemp(prefix="storage-safety-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "datetime": memory_common.datetime,
        "json_dump": memory.json.dump,
        "os_replace": memory.os.replace,
        "np_save": memory.np.save,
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
    memory_common._embedder = None
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None
    memory._archive_files_cache.clear()
    try:
        yield temp
    finally:
        memory.json.dump = saved_runtime["json_dump"]
        memory.os.replace = saved_runtime["os_replace"]
        memory.np.save = saved_runtime["np_save"]
        memory_common.datetime = saved_runtime["datetime"]
        memory_common._embedder = saved_runtime["_embedder"]
        memory_common._facts_cache = saved_runtime["_facts_cache"]
        memory_common._facts_embeddings_cache = saved_runtime["_facts_embeddings_cache"]
        memory_common._archive_cache = saved_runtime["_archive_cache"]
        memory_common._archive_embeddings_cache = saved_runtime["_archive_embeddings_cache"]
        memory._archive_files_cache.clear()
        memory._archive_files_cache.update(saved_runtime["_archive_files_cache"])
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        shutil.rmtree(temp, ignore_errors=True)


def test_atomic_writes_match_previous_bytes():
    history = [
        {"role": "user", "content": "Компаньон — привет, ёж"},
        {"role": "assistant", "content": "я здесь"},
    ]
    facts = ["любит чай", "живёт у моря"]
    archive_messages = [
        {"role": "user", "content": "со штампом", "timestamp": "2025-06-07T08:09:10"},
        {"role": "assistant", "content": "без штампа"},
    ]
    embeddings = np.arange(8, dtype=np.float32).reshape(2, 4)
    embedded_texts = ["Компаньон", "архив"]
    payload = {
        "texts": embedded_texts,
        "embeddings": embeddings,
        "cache_key": memory.EMBEDDING_CACHE_KEY,
    }
    expected_npy = npy_bytes(payload)
    seen_saves = []
    real_save = memory.np.save

    def spy_save(file, arr, *args, **kwargs):
        assert not isinstance(file, (str, bytes, os.PathLike))
        assert hasattr(file, "write")
        seen_saves.append("handle")
        return real_save(file, arr, *args, **kwargs)

    with sandbox():
        memory_common.datetime = FrozenDateTime
        memory.np.save = spy_save
        memory.save_to_archive([])
        assert not os.path.exists(memory_common.ARCHIVE_DIR)

        memory.save_history(history)
        memory.save_facts(facts)
        memory.save_summary("  \nКомпаньон помнит\n  ")
        memory.save_archive_embeddings_cache(embedded_texts, embeddings)
        memory.save_to_archive(archive_messages)

        assert read_bytes(memory_common.HISTORY_PATH) == json_bytes(history)
        assert read_bytes(memory_common.FACTS_PATH) == json_bytes(facts)
        assert read_bytes(memory_common.SUMMARY_PATH) == "Компаньон помнит".encode("utf-8")
        assert b"\\u" not in read_bytes(memory_common.HISTORY_PATH)
        assert "ёж".encode("utf-8") in read_bytes(memory_common.HISTORY_PATH)

        saved_npy = read_bytes(memory_common.ARCHIVE_EMBEDDINGS_PATH)
        assert saved_npy == expected_npy
        loaded = np.load(memory_common.ARCHIVE_EMBEDDINGS_PATH, allow_pickle=True).item()
        assert loaded["texts"] == embedded_texts
        assert loaded["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert np.array_equal(loaded["embeddings"], embeddings)
        assert seen_saves == ["handle"]
        assert not os.path.exists(memory_common.ARCHIVE_EMBEDDINGS_PATH + ".npy")

        expected_archive = [
            {"role": "user", "content": "со штампом", "timestamp": "2025-06-07T08:09:10"},
            {
                "role": "assistant",
                "content": "без штампа",
                "timestamp": NOW_ISO,
            },
        ]
        month = os.path.join(memory_common.ARCHIVE_DIR, "2026-11.json")
        assert read_bytes(month) == json_bytes(expected_archive)
        assert filenames(memory_common.DATA_DIR) == [
            "archive/2026-11.json",
            "archive_embeddings.npy",
            "facts.json",
            "history.json",
            "summary.txt",
        ]
        assert_no_temp_files(memory_common.DATA_DIR)
    print("atomic writes ok")


def file_mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_saved_files_are_group_readable():
    """A new file is mode 0640. A mode looser than 0600 is kept. 0600 is raised to 0640."""
    history = [{"role": "user", "content": "права файла"}]
    rewritten = history + [{"role": "assistant", "content": "на месте"}]
    with sandbox():
        memory.save_history(history)
        memory.save_facts(["чай"])
        memory.save_summary("дневник")
        assert file_mode(memory_common.HISTORY_PATH) == 0o640
        assert file_mode(memory_common.FACTS_PATH) == 0o640
        assert file_mode(memory_common.SUMMARY_PATH) == 0o640

        os.chmod(memory_common.HISTORY_PATH, 0o644)
        memory.save_history(rewritten)
        assert file_mode(memory_common.HISTORY_PATH) == 0o644
        assert read_bytes(memory_common.HISTORY_PATH) == json_bytes(rewritten)

        os.chmod(memory_common.HISTORY_PATH, 0o600)
        memory.save_history(history)
        assert file_mode(memory_common.HISTORY_PATH) == 0o640
        assert read_bytes(memory_common.HISTORY_PATH) == json_bytes(history)

        os.chmod(memory_common.FACTS_PATH, 0o400)
        memory.save_facts(["ещё"])
        assert file_mode(memory_common.FACTS_PATH) == 0o640

        os.chmod(memory_common.SUMMARY_PATH, 0o664)
        memory.save_summary("шире")
        assert file_mode(memory_common.SUMMARY_PATH) == 0o664
        assert read_bytes(memory_common.SUMMARY_PATH) == "шире".encode("utf-8")

        source = read_bytes(memory_common.SUMMARY_PATH)
        first = memory.snapshot_previous_diary()
        second = memory.snapshot_previous_diary()
        assert first and second and first != second
        snap_dir = os.path.join(memory_common.DATA_DIR, "summary_snapshots")
        for name in (first, second):
            snap = os.path.join(snap_dir, name)
            assert file_mode(snap) == 0o640, oct(file_mode(snap))
            assert read_bytes(snap) == source

        facts_bytes = read_bytes(memory_common.FACTS_PATH)
        memory_facts._backup_facts_file()
        backup = memory_common.FACTS_PATH + ".bak"
        assert file_mode(backup) == 0o640
        assert read_bytes(backup) == facts_bytes
        os.chmod(backup, 0o644)
        memory_facts._backup_facts_file()
        assert file_mode(backup) == 0o644
        assert read_bytes(backup) == facts_bytes

        os.chmod(memory_common.HISTORY_PATH, 0o644)
        before = read_bytes(memory_common.HISTORY_PATH)
        real_replace = memory.os.replace

        def boom(src, dst):
            raise OSError("replace failed")

        memory.os.replace = boom
        try:
            try:
                memory.save_history([{"role": "user", "content": "обрыв"}])
            except OSError as exc:
                assert "replace failed" in str(exc)
            else:
                raise AssertionError("save_history should have failed")
            assert file_mode(memory_common.HISTORY_PATH) == 0o644
            assert read_bytes(memory_common.HISTORY_PATH) == before
            assert_no_temp_files(memory_common.DATA_DIR)
        finally:
            memory.os.replace = real_replace
    print("file mode ok")


def test_failed_write_leaves_original():
    original_facts = ["старый факт", "ёж"]
    original_history = [{"role": "user", "content": "не терять"}]
    original_summary = "дневник на месте"
    original_archive = [{"role": "user", "content": "уже лежит", "timestamp": OLD}]
    embeddings = np.ones((1, 4), dtype=np.float32)

    with sandbox():
        memory_common.datetime = FrozenDateTime
        memory.save_facts(original_facts)
        memory.save_history(original_history)
        memory.save_summary(original_summary)
        memory.save_to_archive(original_archive)
        memory.save_archive_embeddings_cache(["уже"], embeddings)
        facts_bytes = read_bytes(memory_common.FACTS_PATH)
        history_bytes = read_bytes(memory_common.HISTORY_PATH)
        summary_bytes = read_bytes(memory_common.SUMMARY_PATH)
        month = os.path.join(memory_common.ARCHIVE_DIR, "2026-11.json")
        archive_bytes = read_bytes(month)
        npy_before = read_bytes(memory_common.ARCHIVE_EMBEDDINGS_PATH)
        names_before = filenames(memory_common.DATA_DIR)

        real_dump = memory.json.dump

        def interrupted_dump(data, handle, **kwargs):
            handle.write("{")
            raise RuntimeError("dump interrupted")

        memory.json.dump = interrupted_dump
        try:
            try:
                memory.save_facts(["новый факт"])
            except RuntimeError as exc:
                assert "dump interrupted" in str(exc)
            else:
                raise AssertionError("save_facts should have failed")
            assert read_bytes(memory_common.FACTS_PATH) == facts_bytes
            assert_no_temp_files(memory_common.DATA_DIR)
        finally:
            memory.json.dump = real_dump

        def boom(src, dst):
            raise OSError("replace failed")

        real_replace = memory.os.replace
        memory.os.replace = boom
        try:
            try:
                memory.save_history([{"role": "user", "content": "обрыв"}])
            except OSError as exc:
                assert "replace failed" in str(exc)
            else:
                raise AssertionError("save_history should have failed")
            assert read_bytes(memory_common.HISTORY_PATH) == history_bytes

            try:
                memory.save_summary("новый дневник")
            except OSError:
                pass
            else:
                raise AssertionError("save_summary should have failed")
            assert read_bytes(memory_common.SUMMARY_PATH) == summary_bytes

            try:
                memory.save_to_archive([{"role": "assistant", "content": "ещё"}])
            except OSError:
                pass
            else:
                raise AssertionError("save_to_archive should have failed")
            assert read_bytes(month) == archive_bytes

            try:
                memory.save_archive_embeddings_cache(["другие"], embeddings)
            except OSError:
                pass
            else:
                raise AssertionError("save_archive_embeddings_cache should have failed")
            assert read_bytes(memory_common.ARCHIVE_EMBEDDINGS_PATH) == npy_before
            assert filenames(memory_common.DATA_DIR) == names_before
            assert_no_temp_files(memory_common.DATA_DIR)
        finally:
            memory.os.replace = real_replace
    print("failed write ok")


def test_corrupt_archive_is_preserved():
    garbage_one = b"\xff\xfe{broken-archive"
    garbage_two = b"{"
    kept = {"role": "user", "content": "со штампом", "timestamp": "2025-06-07T08:09:10"}
    fresh = {"role": "assistant", "content": "новое"}
    later = {"role": "user", "content": "после второго сбоя"}

    with sandbox():
        memory_common.datetime = FrozenDateTime
        os.makedirs(memory_common.ARCHIVE_DIR)
        month = os.path.join(memory_common.ARCHIVE_DIR, "2026-11.json")
        with open(month, "wb") as handle:
            handle.write(garbage_one)
        capture = Capture()
        memory.logger.addHandler(capture)
        try:
            memory.save_to_archive([kept, fresh])
            stamp = NOW.strftime("%Y%m%dT%H%M%S%f")
            backup = f"{month}.corrupt-{stamp}"
            assert os.path.isfile(backup)
            assert read_bytes(backup) == garbage_one
            expected = [
                {
                    "role": "user",
                    "content": "со штампом",
                    "timestamp": "2025-06-07T08:09:10",
                },
                {"role": "assistant", "content": "новое", "timestamp": NOW_ISO},
            ]
            assert read_bytes(month) == json_bytes(expected)
            assert kept["timestamp"] == "2025-06-07T08:09:10"
            assert "timestamp" not in fresh
            memory._archive_files_cache.clear()
            assert memory.load_archive() == expected

            with open(month, "wb") as handle:
                handle.write(garbage_two)
            memory.save_to_archive([dict(later)])
            second = f"{month}.corrupt-{stamp}-1"
            assert read_bytes(backup) == garbage_one
            assert read_bytes(second) == garbage_two
            second_expected = [
                {"role": "user", "content": "после второго сбоя", "timestamp": NOW_ISO}
            ]
            assert read_bytes(month) == json_bytes(second_expected)
            memory._archive_files_cache.clear()
            assert memory.load_archive() == second_expected

            warnings = [
                record.getMessage()
                for record in capture.records
                if record.levelno == logging.WARNING
            ]
            assert len(warnings) == 2
            assert all("corrupt" in message and ".corrupt-" in message for message in warnings)
            assert_no_temp_files(memory_common.DATA_DIR)
        finally:
            memory.logger.removeHandler(capture)

        real_replace = memory.os.replace

        def boom(src, dst):
            raise OSError("replace failed")

        memory.os.replace = boom
        try:
            with open(month, "wb") as handle:
                handle.write(garbage_one)
            try:
                memory.save_to_archive([{"role": "user", "content": "не затирать"}])
            except OSError:
                pass
            else:
                raise AssertionError("quarantine should have failed together with replace")
            assert read_bytes(month) == garbage_one
            assert read_bytes(backup) == garbage_one
            assert read_bytes(second) == garbage_two
            assert not os.path.exists(f"{month}.corrupt-{stamp}-2")
        finally:
            memory.os.replace = real_replace
    print("corrupt archive ok")


def test_archive_keeps_existing_timestamps():
    already = {"role": "user", "content": "уже в архиве", "timestamp": "2024-01-01T00:00:00"}
    kept = {"role": "user", "content": "со штампом", "timestamp": "2025-06-07T08:09:10"}
    blank = {"role": "assistant", "content": "пустая метка", "timestamp": ""}
    spaced = {"role": "user", "content": "пробел в метке", "timestamp": "  "}
    fresh = {"role": "assistant", "content": "без штампа"}
    originals = [dict(kept), dict(blank), dict(spaced), dict(fresh)]

    with sandbox():
        memory_common.datetime = FrozenDateTime
        os.makedirs(memory_common.ARCHIVE_DIR)
        month = os.path.join(memory_common.ARCHIVE_DIR, "2026-11.json")
        with open(month, "w", encoding="utf-8") as handle:
            json.dump([already], handle, ensure_ascii=False, indent=2)
        capture = Capture()
        memory.logger.addHandler(capture)
        try:
            memory.save_to_archive([kept, blank, spaced, fresh])
            assert kept == originals[0]
            assert blank == originals[1]
            assert spaced == originals[2]
            assert fresh == originals[3]
            expected = [
                already,
                kept,
                {
                    "role": "assistant",
                    "content": "пустая метка",
                    "timestamp": NOW_ISO,
                },
                spaced,
                {
                    "role": "assistant",
                    "content": "без штампа",
                    "timestamp": NOW_ISO,
                },
            ]
            assert read_bytes(month) == json_bytes(expected)
            assert filenames(memory_common.ARCHIVE_DIR) == ["2026-11.json"]
            warnings = [
                record.getMessage()
                for record in capture.records
                if record.levelno == logging.WARNING
            ]
            assert warnings == []
            assert_no_temp_files(memory_common.DATA_DIR)
        finally:
            memory.logger.removeHandler(capture)
    print("timestamps ok")


def test_empty_content_scores_stay_aligned():
    """A hole in the archive does not shift the scores or break the embedding-cache tail."""
    archive = [
        {"role": "user", "content": "первый", "timestamp": OLD},
        {"role": "assistant", "content": "", "timestamp": NOW_ISO},
        {"role": "user", "content": None},
        {"role": "assistant", "content": LONG, "timestamp": OLD},
    ]
    long_line = "- Companion (2020-01-01): " + LONG[:350]
    first_lines = [
        "Similar moments from the archive:",
        long_line,
        "- User (2020-01-01): первый",
    ]
    embedder = FakeEmbedder()

    with sandbox():
        memory_common._embedder = embedder
        os.makedirs(memory_common.ARCHIVE_DIR)
        month = os.path.join(memory_common.ARCHIVE_DIR, "2026-11.json")
        with open(month, "w", encoding="utf-8") as handle:
            json.dump(archive, handle, ensure_ascii=False, indent=2)

        embedded = ["первый", LONG[:500]]
        first = memory.get_relevant_archive(QUERY)
        assert first.splitlines() == first_lines
        assert embedder.log == [passage_batch(embedded), query_batch(QUERY)]
        saved = np.load(memory_common.ARCHIVE_EMBEDDINGS_PATH, allow_pickle=True).item()
        assert saved["texts"] == embedded
        assert saved["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert saved["embeddings"].shape == (len(embedded), 4)
        prefix = saved["embeddings"][:2].copy()
        cache_mtime = os.stat(memory_common.ARCHIVE_EMBEDDINGS_PATH).st_mtime_ns

        embedder.log.clear()
        again = memory.get_relevant_archive(QUERY)
        assert again == first
        assert embedder.log == [query_batch(QUERY)]
        assert os.stat(memory_common.ARCHIVE_EMBEDDINGS_PATH).st_mtime_ns == cache_mtime

        grown = archive + [{"role": "user", "content": "третий", "timestamp": OLD}]
        with open(month, "w", encoding="utf-8") as handle:
            json.dump(grown, handle, ensure_ascii=False, indent=2)
        embedder.log.clear()
        third = memory.get_relevant_archive(QUERY)
        assert third.splitlines() == [
            "Similar moments from the archive:",
            "- User (2020-01-01): третий",
            long_line,
            "- User (2020-01-01): первый",
        ]
        assert embedder.log == [passage_batch(["третий"]), query_batch(QUERY)]
        updated = np.load(memory_common.ARCHIVE_EMBEDDINGS_PATH, allow_pickle=True).item()
        assert updated["texts"] == embedded + ["третий"]
        assert np.array_equal(updated["embeddings"][:2], prefix)
        assert_no_temp_files(memory_common.DATA_DIR)
    print("archive scores ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_atomic_writes_match_previous_bytes()
    test_saved_files_are_group_readable()
    test_failed_write_leaves_original()
    test_corrupt_archive_is_preserved()
    test_archive_keeps_existing_timestamps()
    test_empty_content_scores_stay_aligned()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
