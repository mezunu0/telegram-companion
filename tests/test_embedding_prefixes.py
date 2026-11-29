"""e5 prefixes and a one-time rebuild of the embedding cache.

Run from the repository root: python tests/test_embedding_prefixes.py
The embedding model is replaced. No network.
"""

import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
FACTS = ["любит чай", "живёт у моря"]
ARCHIVE_TEXTS = ["первый разговор", "второй разговор", "третий разговор"]
PATH_ATTRS = (
    "DATA_DIR",
    "FACTS_PATH",
    "EMBEDDINGS_CACHE_PATH",
    "ARCHIVE_DIR",
    "ARCHIVE_EMBEDDINGS_PATH",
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


def read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def zeros(rows):
    return np.zeros((rows, 4), dtype=np.float32)


class RecordingEmbedder:
    def __init__(self):
        self.batches = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        batch = list(texts)
        self.batches.append(batch)
        vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.stack([vector for _ in batch])


@contextmanager
def sandbox(embedder):
    temp = tempfile.mkdtemp(prefix="e5-prefix-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
    }
    memory_common.DATA_DIR = temp
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common._embedder = embedder
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None
    memory._archive_files_cache.clear()
    try:
        yield temp
    finally:
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        for name, value in saved_runtime.items():
            if name == "_archive_files_cache":
                memory._archive_files_cache.clear()
                memory._archive_files_cache.update(value)
            else:
                memory_slots.write(name, value)
        shutil.rmtree(temp, ignore_errors=True)


def assert_prefix_constants():
    assert memory.QUERY_PREFIX == QUERY_PREFIX
    assert memory.PASSAGE_PREFIX == PASSAGE_PREFIX
    assert memory.EMBEDDING_CACHE_KEY == (
        f"{memory.EMBEDDING_MODEL}|{QUERY_PREFIX}|{PASSAGE_PREFIX}"
    )


def test_facts_cache_rebuilds_once_on_version_mismatch():
    embedder = RecordingEmbedder()
    with sandbox(embedder) as temp:
        facts_path = memory_common.FACTS_PATH
        cache_path = memory_common.EMBEDDINGS_CACHE_PATH
        with open(facts_path, "w", encoding="utf-8") as handle:
            json.dump(FACTS, handle, ensure_ascii=False, indent=2)
        facts_bytes = read_bytes(facts_path)

        stale_payloads = (
            {"facts": list(FACTS), "embeddings": zeros(len(FACTS))},
            {
                "facts": list(FACTS),
                "embeddings": zeros(len(FACTS)),
                "cache_key": "old",
            },
        )
        for stale in stale_payloads:
            np.save(cache_path, stale)
            assert os.path.exists(cache_path)
            memory_common._facts_cache = ["sentinel"]
            memory_common._facts_embeddings_cache = zeros(1)
            memory.load_embeddings_cache()
            assert memory_common._facts_cache is None
            assert memory_common._facts_embeddings_cache is None
            assert os.path.exists(cache_path)

            embedder.batches.clear()
            result = memory.get_relevant_facts("хочу чай")
            assert embedder.batches == [
                [PASSAGE_PREFIX + fact for fact in FACTS],
                [QUERY_PREFIX + "хочу чай"],
            ]
            assert result.startswith("Relevant facts:\n")
            assert "любит чай" in result
            assert "живёт у моря" in result
            assert "passage:" not in result
            assert "query:" not in result

            saved = np.load(cache_path, allow_pickle=True).item()
            assert set(saved) == {"facts", "embeddings", "cache_key"}
            assert saved["cache_key"] == memory.EMBEDDING_CACHE_KEY
            assert saved["facts"] == FACTS
            assert read_bytes(facts_path) == facts_bytes

            memory_common._facts_cache = None
            memory_common._facts_embeddings_cache = None
            memory.load_embeddings_cache()
            assert memory_common._facts_cache == FACTS
            embedder.batches.clear()
            again = memory.get_relevant_facts("ещё вопрос")
            assert embedder.batches == [[QUERY_PREFIX + "ещё вопрос"]]
            assert "любит чай" in again
            embedder.batches.clear()
            memory.get_relevant_facts("третий")
            assert embedder.batches == [[QUERY_PREFIX + "третий"]]
            assert read_bytes(facts_path) == facts_bytes

        assert sorted(os.listdir(temp)) == ["facts.json", "facts_embeddings.npy"]
    print("facts prefixes ok")


def write_archive(path, texts):
    messages = [
        {"role": "user", "content": text, "timestamp": "2026-10-01T10:00:00"}
        for text in texts
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(messages, handle, ensure_ascii=False, indent=2)


def test_archive_cache_rebuilds_once_then_stays_incremental():
    embedder = RecordingEmbedder()
    with sandbox(embedder) as temp:
        month = os.path.join(memory_common.ARCHIVE_DIR, "2026-10.json")
        cache_path = memory_common.ARCHIVE_EMBEDDINGS_PATH
        write_archive(month, ARCHIVE_TEXTS)
        month_bytes = read_bytes(month)

        # The cache covers only the start of the archive and was built without prefixes.
        # The tail cannot be appended to those vectors.
        np.save(cache_path, {
            "texts": ARCHIVE_TEXTS[:2],
            "embeddings": zeros(2),
        })
        memory_common._archive_cache = ["sentinel"]
        memory_common._archive_embeddings_cache = zeros(1)
        memory._archive_files_cache.clear()
        memory.load_archive_embeddings_cache()
        assert memory_common._archive_cache is None
        assert memory_common._archive_embeddings_cache is None
        assert os.path.exists(cache_path)

        embedder.batches.clear()
        result = memory.get_relevant_archive("вопрос")
        assert embedder.batches == [
            [PASSAGE_PREFIX + text for text in ARCHIVE_TEXTS],
            [QUERY_PREFIX + "вопрос"],
        ]
        for text in ARCHIVE_TEXTS:
            assert text in result
        assert result.startswith("Similar moments from the archive:\n")
        assert "passage:" not in result
        assert "query:" not in result
        assert read_bytes(month) == month_bytes

        saved = np.load(cache_path, allow_pickle=True).item()
        assert saved["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert saved["texts"] == ARCHIVE_TEXTS

        memory_common._archive_cache = None
        memory_common._archive_embeddings_cache = None
        memory._archive_files_cache.clear()
        memory.load_archive_embeddings_cache()
        assert memory_common._archive_cache == ARCHIVE_TEXTS
        embedder.batches.clear()
        memory.get_relevant_archive("снова")
        assert embedder.batches == [[QUERY_PREFIX + "снова"]]
        assert read_bytes(month) == month_bytes

        np.save(cache_path, {
            "texts": list(ARCHIVE_TEXTS),
            "embeddings": zeros(len(ARCHIVE_TEXTS)),
            "cache_key": "без-префиксов",
        })
        memory_common._archive_cache = list(ARCHIVE_TEXTS)
        memory_common._archive_embeddings_cache = zeros(len(ARCHIVE_TEXTS))
        memory.load_archive_embeddings_cache()
        assert memory_common._archive_cache is None
        embedder.batches.clear()
        memory.get_relevant_archive("после ключа")
        assert embedder.batches == [
            [PASSAGE_PREFIX + text for text in ARCHIVE_TEXTS],
            [QUERY_PREFIX + "после ключа"],
        ]
        embedder.batches.clear()
        memory.get_relevant_archive("ещё")
        assert embedder.batches == [[QUERY_PREFIX + "ещё"]]
        assert read_bytes(month) == month_bytes

        grown = ARCHIVE_TEXTS + ["четвёртое сообщение"]
        write_archive(month, grown)
        embedder.batches.clear()
        memory.get_relevant_archive("хвост")
        assert embedder.batches == [
            [PASSAGE_PREFIX + "четвёртое сообщение"],
            [QUERY_PREFIX + "хвост"],
        ]
        saved = np.load(cache_path, allow_pickle=True).item()
        assert saved["texts"] == grown
        assert saved["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert "passage:" not in "".join(saved["texts"])
        embedder.batches.clear()
        memory.get_relevant_archive("хвост снова")
        assert embedder.batches == [[QUERY_PREFIX + "хвост снова"]]

        names = []
        for dirpath, _, filenames in os.walk(temp):
            for name in filenames:
                names.append(os.path.relpath(os.path.join(dirpath, name), temp))
        assert sorted(names) == [
            "archive/2026-10.json",
            "archive_embeddings.npy",
        ]
    print("archive prefixes ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    assert_prefix_constants()
    test_facts_cache_rebuilds_once_on_version_mismatch()
    test_archive_cache_rebuilds_once_then_stays_incremental()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
