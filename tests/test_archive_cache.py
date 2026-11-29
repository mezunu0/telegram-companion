"""Archive search: the same result, without a full re-encode.

Run from the repository root: python tests/test_archive_cache.py
The embedding model is replaced. No network.
"""

import builtins
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import companion.memory_common as memory_common

NOW = datetime(2026, 11, 2, 12, 0, 0)
QUERY_TEA = "хочу чай"
QUERY_OTHER = "другая тема"
LONG = "длинный " + ("х" * 600)
NEW_TEXT = "новое сообщение про дорогу"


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


def embedding(semantic):
    rest = math.sqrt(1.0 - semantic * semantic)
    vector = np.array([semantic, rest, 0.0, 0.0], dtype=np.float64)
    vector /= np.linalg.norm(vector)
    return vector.astype(np.float32)


def catalog():
    items = {
        "очень похожее старое": 0.90,
        "почти похоже": 0.44,
        "осенний разговор": 0.52,
        LONG[:500]: 0.70,
        "месяц назад про чай": 0.36,
        "говорили про свежий чай": 0.40,
        "недавнее но слабее": 0.30,
        "мимо": 0.20,
        "битая дата": 0.42,
        NEW_TEXT: 0.95,
    }
    vectors = {text: embedding(score) for text, score in items.items()}
    vectors[QUERY_TEA] = np.array([1, 0, 0, 0], dtype=np.float32)
    vectors[QUERY_OTHER] = np.array([0, 1, 0, 0], dtype=np.float32)
    return vectors


CATALOG = catalog()


def _unprefixed(text):
    """The stub vector depends on the text, not on the e5 prefix."""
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
        self.record = True
        self.log = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        batch = list(texts)
        if self.record:
            self.log.append(batch)
        return np.stack([CATALOG[_unprefixed(text)] for text in batch])


def message(role, content, days=None, bad_timestamp=False):
    item = {"role": role, "content": content}
    if bad_timestamp:
        item["timestamp"] = "not-a-date"
    elif days is not None:
        item["timestamp"] = (NOW - timedelta(days=days)).isoformat(timespec="seconds")
    return item


def sample_archive():
    early = [
        message("user", "очень похожее старое", days=120),
        message("assistant", "почти похоже", days=100),
        message("user", "осенний разговор", days=60),
    ]
    later = [
        message("assistant", LONG, days=15),
        message("user", "месяц назад про чай", days=20),
        message("user", "говорили про свежий чай", days=3),
        message("assistant", "недавнее но слабее", days=6),
        message("user", "мимо"),
        message("user", "битая дата", bad_timestamp=True),
    ]
    return early, later


def read_archive(archive_dir):
    messages = []
    for name in sorted(os.listdir(archive_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(archive_dir, name), encoding="utf-8") as handle:
            messages.extend(json.load(handle))
    return messages


def archive_texts(archive):
    return [item.get("content", "")[:500] for item in archive if item.get("content")]


def legacy_relevant_archive(archive, user_message, encode, top_k=3):
    """The previous get_relevant_archive: it encodes every text on each call."""
    if not user_message:
        return ""
    if not archive:
        return ""

    texts = archive_texts(archive)
    if not texts:
        return ""

    embeddings = encode(texts, normalize_embeddings=True)
    query_embedding = encode([user_message], normalize_embeddings=True)
    semantic_scores = np.dot(embeddings, query_embedding.T).flatten()

    now = memory_common.datetime.now()
    final_scores = []
    for i, msg in enumerate(archive):
        semantic = float(semantic_scores[i])
        recency_bonus = 0.0
        ts = msg.get("timestamp")
        if ts:
            try:
                msg_time = datetime.fromisoformat(ts)
                days_ago = (now - msg_time).days
                if days_ago <= 7:
                    recency_bonus = 0.20
                elif days_ago <= 30:
                    recency_bonus = 0.10
                elif days_ago <= 90:
                    recency_bonus = 0.05
            except Exception:
                pass
        final_scores.append(semantic + recency_bonus)

    final_scores = np.array(final_scores)
    top_indices = np.argsort(final_scores)[-top_k:][::-1]

    fragments = []
    for idx in top_indices:
        if final_scores[idx] > 0.45:
            text = memory.archive_fragment_text(archive[idx])
            if text:
                fragments.append(text)

    if not fragments:
        return ""
    return "Similar moments from the archive:\n" + "\n".join(f"- {f}" for f in fragments)


def test_archive_retrieval_matches_and_encodes_incrementally():
    embedder = FakeEmbedder()
    temp_dir = tempfile.mkdtemp(prefix="archive-cache-")
    archive_dir = os.path.join(temp_dir, "archive")
    os.makedirs(archive_dir)
    early, later = sample_archive()
    early_path = os.path.join(archive_dir, "2026-06.json")
    later_path = os.path.join(archive_dir, "2026-10.json")
    cache_path = os.path.join(temp_dir, "archive_embeddings.npy")
    with open(early_path, "w", encoding="utf-8") as handle:
        json.dump(early, handle, ensure_ascii=False, indent=2)
    with open(later_path, "w", encoding="utf-8") as handle:
        json.dump(later, handle, ensure_ascii=False, indent=2)

    opened = []
    real_open = builtins.open

    def tracking_open(file, *args, **kwargs):
        name = file if isinstance(file, (str, os.PathLike)) else ""
        if str(name).endswith(".json"):
            opened.append(os.fspath(name))
        return real_open(file, *args, **kwargs)

    original = {
        "DATA_DIR": memory_common.DATA_DIR,
        "ARCHIVE_DIR": memory_common.ARCHIVE_DIR,
        "ARCHIVE_EMBEDDINGS_PATH": memory_common.ARCHIVE_EMBEDDINGS_PATH,
        "datetime": memory_common.datetime,
        "_embedder": memory_common._embedder,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
    }

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    def legacy(archive, user_message):
        embedder.record = False
        try:
            return legacy_relevant_archive(archive, user_message, embedder.encode)
        finally:
            embedder.record = True

    try:
        memory_common.DATA_DIR = temp_dir
        memory_common.ARCHIVE_DIR = archive_dir
        memory_common.ARCHIVE_EMBEDDINGS_PATH = cache_path
        memory_common.datetime = FrozenDateTime
        memory_common._embedder = embedder
        memory_common._archive_cache = None
        memory_common._archive_embeddings_cache = None
        memory._archive_files_cache.clear()
        builtins.open = tracking_open

        archive = read_archive(archive_dir)
        texts = archive_texts(archive)
        def fragment(msg):
            return "- " + memory.archive_fragment_text(msg)

        long_line = fragment({"role": "assistant", "content": LONG, "timestamp": later[0]["timestamp"]})
        tea_lines = [
            "Similar moments from the archive:",
            fragment(early[0]),
            long_line,
            fragment(later[2]),
        ]
        other_lines = [
            "Similar moments from the archive:",
            fragment(later[3]),
            fragment(later[2]),
            fragment(later[1]),
        ]

        opened.clear()
        embedder.log.clear()
        first = memory.get_relevant_archive(QUERY_TEA)
        assert first == legacy(archive, QUERY_TEA)
        assert first.splitlines() == tea_lines
        assert embedder.log == [passage_batch(texts), query_batch(QUERY_TEA)]
        assert opened == [early_path, later_path]

        saved = np.load(cache_path, allow_pickle=True).item()
        assert set(saved) == {"texts", "embeddings", "cache_key"}
        assert saved["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert saved["texts"] == texts
        assert saved["embeddings"].shape == (len(texts), 4)
        cache_mtime = os.stat(cache_path).st_mtime_ns
        early_bytes = real_open(early_path, "rb").read()
        later_bytes = real_open(later_path, "rb").read()

        opened.clear()
        embedder.log.clear()
        second = memory.get_relevant_archive(QUERY_OTHER)
        assert second == legacy(archive, QUERY_OTHER)
        assert second.splitlines() == other_lines
        assert embedder.log == [query_batch(QUERY_OTHER)]
        assert opened == []
        assert os.stat(cache_path).st_mtime_ns == cache_mtime
        assert real_open(early_path, "rb").read() == early_bytes
        assert real_open(later_path, "rb").read() == later_bytes

        later.append(message("user", NEW_TEXT, days=1))
        with real_open(later_path, "w", encoding="utf-8") as handle:
            json.dump(later, handle, ensure_ascii=False, indent=2)
        grown = read_archive(archive_dir)
        grown_bytes = real_open(later_path, "rb").read()
        new_lines = [
            "Similar moments from the archive:",
            fragment(later[-1]),
            fragment(early[0]),
            long_line,
        ]

        opened.clear()
        embedder.log.clear()
        third = memory.get_relevant_archive(QUERY_TEA)
        assert third == legacy(grown, QUERY_TEA)
        assert third.splitlines() == new_lines
        assert embedder.log == [passage_batch([NEW_TEXT]), query_batch(QUERY_TEA)]
        assert opened == [later_path]
        assert real_open(early_path, "rb").read() == early_bytes
        assert real_open(later_path, "rb").read() == grown_bytes

        # As on the next launch: the old .npy is read, and the archive is not re-encoded.
        memory_common._archive_cache = None
        memory_common._archive_embeddings_cache = None
        memory._archive_files_cache.clear()
        memory.load_archive_embeddings_cache()
        assert memory_common._archive_cache == archive_texts(grown)
        opened.clear()
        embedder.log.clear()
        reloaded = memory.get_relevant_archive(QUERY_TEA)
        assert reloaded == third
        assert embedder.log == [query_batch(QUERY_TEA)]

        # The cache did not match the archive: one full rebuild, then only the query again.
        memory_common._archive_cache = ["не тот текст"] + list(memory_common._archive_cache[1:])
        opened.clear()
        embedder.log.clear()
        rebuilt = memory.get_relevant_archive(QUERY_OTHER)
        assert rebuilt == legacy(grown, QUERY_OTHER)
        assert embedder.log == [passage_batch(archive_texts(grown)), query_batch(QUERY_OTHER)]
        embedder.log.clear()
        opened.clear()
        again = memory.get_relevant_archive(QUERY_TEA)
        assert again == third
        assert embedder.log == [query_batch(QUERY_TEA)]
        assert real_open(early_path, "rb").read() == early_bytes
        assert real_open(later_path, "rb").read() == grown_bytes
        print("archive cache ok")
    finally:
        builtins.open = real_open
        memory_common.DATA_DIR = original["DATA_DIR"]
        memory_common.ARCHIVE_DIR = original["ARCHIVE_DIR"]
        memory_common.ARCHIVE_EMBEDDINGS_PATH = original["ARCHIVE_EMBEDDINGS_PATH"]
        memory_common.datetime = original["datetime"]
        memory_common._embedder = original["_embedder"]
        memory_common._archive_cache = original["_archive_cache"]
        memory_common._archive_embeddings_cache = original["_archive_embeddings_cache"]
        memory._archive_files_cache.clear()
        memory._archive_files_cache.update(original["_archive_files_cache"])
        shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_archive_retrieval_matches_and_encodes_incrementally()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
