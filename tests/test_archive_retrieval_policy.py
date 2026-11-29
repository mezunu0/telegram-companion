"""Archive recency weight and skipping short turns.

Run from the repository root: python tests/test_archive_retrieval_policy.py
The embedding model is replaced. No network.
By default the bonus is the previous one, and short turns still search the archive.
"""

import io
import json
import math
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import companion.memory_archive as memory_archive
import companion.memory_common as memory_common

NOW = datetime(2026, 11, 12, 9, 0, tzinfo=ZoneInfo("UTC"))
OCTOBER = datetime(2026, 10, 5, 9, 0, tzinfo=ZoneInfo("UTC"))
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "archive_eval_synthetic.json")
WEIGHT = memory.ARCHIVE_RECENCY_WEIGHT_ENV
SKIP = memory.ARCHIVE_SKIP_GREETINGS_ENV
CHUNKS = memory.ARCHIVE_CHUNKS_ENV
EVAL_CASES = memory.ARCHIVE_EVAL_CASES_ENV
POLICY_ENV = (WEIGHT, SKIP, EVAL_CASES, CHUNKS)

# One word, a particle with a greeting, the other keyboard layout.
SHORT_MESSAGES = (
    "привет",
    "Привет",
    "ПРИВЕТ",
    "привет!",
    "привет...",
    "  привет  ",
    "ку",
    "хай",
    "йо",
    "здарова",
    "ну привет",
    "и привет",
    "привет же",
    "ghbdtn",
    "Ghbdtn!",
    "GhBdTn",
    "re",
    "!!!",
    "👋",
    "вопрос",
)
# Two or more content words: the archive is not skipped.
REAL_QUERIES = (
    "как дела",
    "не помнишь",
    "доброе утро",
    "привет, как дела?",
    "ghbdtn как дела",
    "что ты помнишь про чай в октябре",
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


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9), (actual, expected)


def stamp(days):
    return (NOW - timedelta(days=days)).isoformat()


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


def cleared_policy():
    return env_set({key: None for key in POLICY_ENV})


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return NOW.replace(tzinfo=None)
        return NOW.astimezone(tz)


def embedding(semantic):
    rest = math.sqrt(max(0.0, 1.0 - semantic * semantic))
    vector = np.array([semantic, rest, 0.0, 0.0], dtype=np.float64)
    vector /= np.linalg.norm(vector)
    return vector.astype(np.float32)


class ScoreEmbedder:
    def __init__(self, scores):
        self.scores = scores
        self.log = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        batch = list(texts)
        self.log.append(batch)
        vectors = []
        for text in batch:
            raw = text
            for prefix in (memory.QUERY_PREFIX, memory.PASSAGE_PREFIX):
                if raw.startswith(prefix):
                    raw = raw[len(prefix):]
                    break
            if raw in self.scores:
                vectors.append(embedding(self.scores[raw]))
            else:
                vectors.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        return np.stack(vectors)


class OnesEmbedder:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        self.calls += 1
        vector = np.array([1.0, 0.0], dtype=np.float32)
        return np.stack([vector for _ in list(texts)])


@contextmanager
def sandbox(embedder):
    temp = tempfile.mkdtemp(prefix="archive-policy-")
    original = {
        "DATA_DIR": memory_common.DATA_DIR,
        "ARCHIVE_DIR": memory_common.ARCHIVE_DIR,
        "ARCHIVE_EMBEDDINGS_PATH": memory_common.ARCHIVE_EMBEDDINGS_PATH,
        "datetime": memory_common.datetime,
        "_embedder": memory_common._embedder,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_cache_mode": memory_common._archive_cache_mode,
        "_archive_files_cache": dict(memory._archive_files_cache),
    }
    saved_env = {key: os.environ.get(key) for key in POLICY_ENV}
    try:
        memory_common.DATA_DIR = temp
        memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
        memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
        os.makedirs(memory_common.ARCHIVE_DIR)
        memory_common.datetime = FrozenDateTime
        memory_common._embedder = embedder
        memory_common._archive_cache = None
        memory_common._archive_embeddings_cache = None
        memory_common._archive_cache_mode = None
        memory._archive_files_cache.clear()
        for key in POLICY_ENV:
            os.environ.pop(key, None)
        yield temp
    finally:
        memory_common.DATA_DIR = original["DATA_DIR"]
        memory_common.ARCHIVE_DIR = original["ARCHIVE_DIR"]
        memory_common.ARCHIVE_EMBEDDINGS_PATH = original["ARCHIVE_EMBEDDINGS_PATH"]
        memory_common.datetime = original["datetime"]
        memory_common._embedder = original["_embedder"]
        memory_common._archive_cache = original["_archive_cache"]
        memory_common._archive_embeddings_cache = original["_archive_embeddings_cache"]
        memory_common._archive_cache_mode = original["_archive_cache_mode"]
        memory._archive_files_cache.clear()
        memory._archive_files_cache.update(original["_archive_files_cache"])
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(temp, ignore_errors=True)


def write_month(name, messages):
    path = os.path.join(memory_common.ARCHIVE_DIR, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(messages, handle, ensure_ascii=False, indent=2)


def ranked_contents(text):
    contents = []
    for line in text.splitlines():
        if not line.startswith("- "):
            continue
        body = line[2:]
        if ": " in body:
            body = body.split(": ", 1)[1]
        contents.append(body)
    return contents


def test_default_weight_matches_current_bonuses():
    assert memory.ARCHIVE_RECENCY_WEIGHT_ENV == "COMPANION_ARCHIVE_RECENCY_WEIGHT"
    assert (NOW - OCTOBER).days == 38
    with cleared_policy():
        assert memory.archive_recency_weight() == 1.0
        assert memory.recency_bonus(stamp(0), now=NOW) == 0.20
        assert memory.recency_bonus(stamp(7), now=NOW) == 0.20
        assert memory.recency_bonus(stamp(8), now=NOW) == 0.10
        assert memory.recency_bonus(stamp(30), now=NOW) == 0.10
        assert memory.recency_bonus(stamp(31), now=NOW) == 0.05
        assert memory.recency_bonus(stamp(90), now=NOW) == 0.05
        assert memory.recency_bonus(stamp(91), now=NOW) == 0.0
        assert memory.recency_bonus(stamp(120), now=NOW) == 0.0
        assert memory.recency_bonus(OCTOBER.isoformat(), now=NOW) == 0.05
        # A future stamp still falls inside the "<= 7" window.
        assert memory.recency_bonus(stamp(-3), now=NOW) == 0.20
    with env_set({WEIGHT: "1"}):
        assert memory.recency_bonus(stamp(3), now=NOW) == 0.20
    with env_set({WEIGHT: "1.0"}):
        assert memory.recency_bonus(stamp(20), now=NOW) == 0.10
    print("default weight ok")


def test_weight_zero_and_tenth():
    with env_set({WEIGHT: "0"}):
        assert memory.archive_recency_weight() == 0.0
        for days in (0, 7, 8, 30, 31, 90, 91, 120):
            assert memory.recency_bonus(stamp(days), now=NOW) == 0.0
        assert memory.recency_bonus(OCTOBER.isoformat(), now=NOW) == 0.0
    with env_set({WEIGHT: "0.1"}):
        assert memory.archive_recency_weight() == 0.1
        close(memory.recency_bonus(stamp(7), now=NOW), 0.02)
        close(memory.recency_bonus(stamp(8), now=NOW), 0.01)
        close(memory.recency_bonus(stamp(30), now=NOW), 0.01)
        close(memory.recency_bonus(stamp(31), now=NOW), 0.005)
        close(memory.recency_bonus(stamp(90), now=NOW), 0.005)
        assert memory.recency_bonus(stamp(91), now=NOW) == 0.0
        close(memory.recency_bonus(OCTOBER.isoformat(), now=NOW), 0.005)
    # An explicit weight beats the variable: search passes one snapshot for the whole archive.
    with env_set({WEIGHT: "0"}):
        assert memory.recency_bonus(stamp(1), now=NOW, weight=1.0) == 0.20
        close(memory.recency_bonus(stamp(1), now=NOW, weight=0.1), 0.02)
    print("scaled weight ok")


def test_invalid_weight_keeps_default():
    invalid = ("", "   ", "abc", "none", "-1", "-0.1", "nan", "inf", "Infinity", "0,1", "1.0.0")
    for raw in invalid:
        with env_set({WEIGHT: raw}):
            assert memory.archive_recency_weight() == 1.0, raw
            assert memory.recency_bonus(stamp(1), now=NOW) == 0.20, raw
            assert memory.recency_bonus(stamp(20), now=NOW) == 0.10, raw
            assert memory.recency_bonus(stamp(40), now=NOW) == 0.05, raw
            assert memory.recency_bonus(stamp(120), now=NOW) == 0.0, raw
    with cleared_policy():
        assert memory.recency_bonus(stamp(1), now=NOW) == 0.20
    print("invalid weight ok")


def test_missing_timestamp_has_no_bonus():
    undated = {"role": "user", "content": "октябрьская запись"}
    dated = {
        "role": "user",
        "content": "октябрь с датой",
        "timestamp": OCTOBER.isoformat(),
    }
    for raw in (None, "0", "0.1", "3"):
        with env_set({WEIGHT: raw}):
            assert memory.recency_bonus(undated.get("timestamp"), now=NOW) == 0.0
            assert memory.recency_bonus(None, now=NOW) == 0.0
            assert memory.recency_bonus("", now=NOW) == 0.0
            assert memory.recency_bonus("   ", now=NOW) == 0.0
            assert memory.recency_bonus("вчера", now=NOW) == 0.0
            assert memory.recency_bonus("not-a-date", now=NOW) == 0.0
    with cleared_policy():
        assert memory.recency_bonus(dated["timestamp"], now=NOW) == 0.05
    with env_set({WEIGHT: "0.1"}):
        close(memory.recency_bonus(dated["timestamp"], now=NOW), 0.005)
        assert memory.recency_bonus(undated.get("timestamp"), now=NOW) == 0.0
    with env_set({WEIGHT: "0"}):
        assert memory.recency_bonus(dated["timestamp"], now=NOW) == 0.0
    print("undated bonus ok")


def test_weight_reorders_archive_without_touching_similarity():
    scores = {
        "старый точный": 0.90,
        "октябрь без метки": 0.86,
        "свежий слабее": 0.75,
    }
    embedder = ScoreEmbedder(scores)
    query = "хочу вспомнить"
    with sandbox(embedder):
        write_month("2026-08.json", [{
            "role": "user",
            "content": "старый точный",
            "timestamp": stamp(100),
        }])
        write_month("2026-10.json", [{
            "role": "user",
            "content": "октябрь без метки",
        }])
        write_month("2026-11.json", [{
            "role": "user",
            "content": "свежий слабее",
            "timestamp": stamp(1),
        }])
        loaded = memory.load_archive()
        october = next(item for item in loaded if item["content"] == "октябрь без метки")
        assert "timestamp" not in october
        assert memory.recency_bonus(october.get("timestamp"), now=NOW) == 0.0

        def order():
            text = memory.get_relevant_archive(query, top_k=3)
            return ranked_contents(text)

        with cleared_policy():
            assert order() == ["свежий слабее", "старый точный", "октябрь без метки"]
            default_order = order()
        with env_set({WEIGHT: "1.0"}):
            assert order() == default_order
        with env_set({WEIGHT: "0"}):
            assert order() == ["старый точный", "октябрь без метки", "свежий слабее"]
        with env_set({WEIGHT: "0.1"}):
            assert order() == ["старый точный", "октябрь без метки", "свежий слабее"]
        with env_set({WEIGHT: "0,1"}):
            assert order() == default_order
        with env_set({WEIGHT: "nope"}):
            assert order() == default_order
        # The 0.45 threshold did not move: equality fails, a little above it passes.
        assert memory._format_ranked_archive(
            [{"role": "user", "content": "ровно порог"}],
            [0.45],
            now=NOW,
        ) == ""
        assert "чуть выше" in memory._format_ranked_archive(
            [{"role": "user", "content": "чуть выше"}],
            [0.46],
            now=NOW,
        )
        passage_calls = [
            batch for batch in embedder.log
            if batch and batch[0].startswith(memory.PASSAGE_PREFIX)
        ]
        assert len(passage_calls) == 1
    print("ranking ok")


def test_greeting_filter_off_still_queries():
    assert memory.ARCHIVE_SKIP_GREETINGS_ENV == "COMPANION_ARCHIVE_SKIP_GREETINGS"
    embedder = OnesEmbedder()
    with sandbox(embedder):
        write_month("2026-11.json", [{
            "role": "user",
            "content": "синтетическая архивная строка",
            "timestamp": stamp(1),
        }])
        with cleared_policy():
            assert memory.archive_skip_greetings_enabled() is False
            for text in SHORT_MESSAGES:
                found = memory.get_relevant_archive(text)
                assert "синтетическая архивная строка" in found, text
        for raw in ("0", "false", "FALSE", "yes", "no", "2", "", "  "):
            embedder.calls = 0
            with env_set({SKIP: raw}):
                assert memory.archive_skip_greetings_enabled() is False, raw
                found = memory.get_relevant_archive("привет")
                assert "синтетическая архивная строка" in found, raw
                assert embedder.calls > 0, raw
    print("filter off ok")


def test_greeting_filter_on_skips_short_and_keeps_questions():
    embedder = OnesEmbedder()
    with sandbox(embedder):
        write_month("2026-11.json", [{
            "role": "user",
            "content": "синтетическая архивная строка",
            "timestamp": stamp(1),
        }])
        for raw in ("1", "true", "TRUE", " 1 "):
            with env_set({SKIP: raw}):
                assert memory.archive_skip_greetings_enabled() is True, raw
        with env_set({SKIP: "1"}):
            assert memory.archive_content_words("ghbdtn") == ["привет"]
            assert memory.archive_content_words("re") == ["ку"]
            assert memory.archive_content_words("ну привет") == ["привет"]
            assert memory.archive_content_words("что ты помнишь про чай в октябре") == [
                "что", "ты", "помнишь", "про", "чай", "октябре",
            ]
            for text in SHORT_MESSAGES:
                before = embedder.calls
                assert memory.get_relevant_archive(text) == "", text
                assert embedder.calls == before, text
            for text in REAL_QUERIES:
                found = memory.get_relevant_archive(text)
                assert "синтетическая архивная строка" in found, text
    print("filter on ok")


def statuses(path):
    report = memory.evaluate_archive_cases(path)
    return {item["id"]: item["status"] for item in report["cases"]}, report


def test_synthetic_eval_follows_current_settings():
    with open(FIXTURE, encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["synthetic"] is True
    assert isinstance(payload["cases"], list) and payload["cases"]
    with cleared_policy():
        by_id, report = statuses(FIXTURE)
        assert by_id == {
            "close-october": "miss",
            "undated-october": "miss",
            "greeting-privet": "miss",
            "greeting-ku": "miss",
            "greeting-keyboard": "miss",
            "recall-tea": "hit",
            "short-question": "hit",
            "unrelated-noise": "hit",
            "excerpt-cap": "hit",
            "recency-message-time": "hit",
        }
        assert report["errors"] == 0
        assert report["hits"] == 5
    with env_set({WEIGHT: "0.1", SKIP: "1"}):
        by_id, report = statuses(FIXTURE)
        assert by_id["recency-message-time"] == "miss"
        assert by_id["unrelated-noise"] == "hit"
        assert by_id["excerpt-cap"] == "hit"
        assert by_id["close-october"] == "hit"
        assert report["errors"] == 0
    with env_set({WEIGHT: "0", SKIP: "1"}):
        by_id, _report = statuses(FIXTURE)
        assert by_id["recency-message-time"] == "miss"
        assert by_id["recall-tea"] == "hit"
        assert by_id["unrelated-noise"] == "hit"
    with env_set({WEIGHT: "0,1", SKIP: "yes"}):
        by_id, _report = statuses(FIXTURE)
        assert by_id["close-october"] == "miss"
        assert by_id["greeting-privet"] == "miss"
        assert by_id["recall-tea"] == "hit"
        assert by_id["recency-message-time"] == "hit"
        assert by_id["unrelated-noise"] == "hit"
    print("eval fixture ok")


def test_eval_cli_jsonl_and_errors():
    with cleared_policy():
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = memory.main(["eval-archive", FIXTURE])
        output = buf.getvalue()
        assert code == 1
        assert "miss\tclose-october" in output
        assert "hit\trecall-tea" in output
        assert "сенча" not in output
        assert "корицу" not in output
    with env_set({WEIGHT: "0.1", SKIP: "1"}):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = memory.main(["eval-archive", FIXTURE])
        assert code == 1
        text = buf.getvalue()
        assert "miss\trecency-message-time" in text
        assert "hit\trecall-tea" in text
    with env_set({EVAL_CASES: FIXTURE, WEIGHT: None, SKIP: None}):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = memory.main(["eval-archive"])
        assert code == 1
        assert "miss\tgreeting-keyboard" in buf.getvalue()

    temp = tempfile.mkdtemp(prefix="archive-eval-")
    try:
        jsonl = os.path.join(temp, "cases.jsonl")
        bad = os.path.join(temp, "bad.json")
        empty = os.path.join(temp, "empty.json")
        with open(jsonl, "w", encoding="utf-8") as handle:
            handle.write("# комментарий\n")
            handle.write(json.dumps({
                "id": "jsonl-greeting",
                "query": "привет",
                "now": "2026-11-12T12:00:00+03:00",
                "expect_empty": True,
                "messages": [{
                    "role": "user",
                    "content": "выдумка",
                    "score": 0.9,
                }],
            }, ensure_ascii=False) + "\n")
            handle.write(json.dumps({
                "id": "jsonl-broken",
                "query": "как дела",
                "messages": [{"content": "без оценки"}],
            }, ensure_ascii=False) + "\n")
        with cleared_policy():
            by_id, report = statuses(jsonl)
            assert by_id["jsonl-greeting"] == "miss"
            assert by_id["jsonl-broken"] == "error"
            assert report["errors"] == 1
        with env_set({SKIP: "1"}):
            by_id, _report = statuses(jsonl)
            assert by_id["jsonl-greeting"] == "hit"
            assert by_id["jsonl-broken"] == "error"
        with open(bad, "w", encoding="utf-8") as handle:
            handle.write("{это не json\n")
        with open(empty, "w", encoding="utf-8") as handle:
            handle.write("\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert memory.main(["eval-archive", bad]) == 2
            assert memory.main(["eval-archive", empty]) == 2
            assert memory.main(["eval-archive", os.path.join(temp, "missing.json")]) == 2
            assert memory.main([]) == 2
            assert memory.main(["eval-archive", FIXTURE, "extra"]) == 2
        text = buf.getvalue()
        assert "Invalid cases file" in text
        assert "Could not read the cases file." in text
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    print("eval cli ok")


def test_unrelated_query_does_not_bloat_block():
    """An unrelated query does not inflate the block. A long text with a low score stays out."""
    long = "длинный чужой рассказ " * 30
    assert len(long) > 384
    scores = {long[:500]: 0.2, "короткий сосед": 0.2}
    with sandbox(ScoreEmbedder(scores)):
        write_month("2026-11.json", [
            {
                "role": "user",
                "content": long,
                "timestamp": stamp(1),
            },
            {
                "role": "user",
                "content": "короткий сосед",
                "timestamp": stamp(1),
            },
        ])
        with cleared_policy():
            assert memory.archive_chunks_enabled() is False
            found = memory.get_relevant_archive("вопрос ни о чём из этого архива")
        assert found == ""
        assert len(found) < 162
    print("unrelated budget ok")


def test_flags_off_cap_excerpt_and_hide_tail_marker():
    """Flags off: the first 350 go into the request, and a stamp past 500 is not indexed."""
    with open(FIXTURE, encoding="utf-8") as handle:
        payload = json.load(handle)
    case = next(item for item in payload["cases"] if item["id"] == "excerpt-cap")
    message = case["messages"][0]
    content = message["content"]
    assert "МЕТКАПОСЛЕ350" not in content[:350]
    assert "МЕТКАПОСЛЕ500" not in content[:500]
    assert "МЕТКАПОСЛЕ500" in content[500:]
    text = memory_archive._archive_text_from_scores(
        case["query"],
        [message],
        [message["score"]],
        now=memory.parse_timestamp(case["now"]),
    )
    assert "видимыйзачин" in text
    assert "МЕТКАПОСЛЕ350" not in text
    assert "МЕТКАПОСЛЕ500" not in text
    shown = text.split(": ", 1)[1]
    assert len(shown) <= 350
    assert shown == content[:350]

    scores = {content[:500]: 0.9}
    embedder = ScoreEmbedder(scores)
    with sandbox(embedder):
        write_month("2026-11.json", [{
            "role": "user",
            "content": content,
            "timestamp": "2026-11-11T12:00:00+03:00",
        }])
        os.utime(
            os.path.join(memory_common.ARCHIVE_DIR, "2026-11.json"),
            (NOW.timestamp(), NOW.timestamp()),
        )
        with cleared_policy():
            found = memory.get_relevant_archive(case["query"])
        assert "видимыйзачин" in found
        assert "МЕТКАПОСЛЕ350" not in found
        assert "МЕТКАПОСЛЕ500" not in found
        passages = [
            batch for batch in embedder.log
            if batch and batch[0].startswith(memory.PASSAGE_PREFIX)
        ]
        assert passages
        for batch in passages:
            for encoded in batch:
                raw = encoded[len(memory.PASSAGE_PREFIX):]
                assert "МЕТКАПОСЛЕ500" not in raw
                assert len(raw) <= 500
    print("excerpt cap ok")


def test_recency_winner_follows_message_time_not_archive_write():
    """At weight 1 the winner is fixed by the message stamp, not by the archive write time.

    The old message has archived_at of "now", and the month file is fresh too.
    Without the bonus for the message stamp, the fresh piece is under the threshold
    and does not enter the block. If the bonus were taken from archived_at or mtime,
    the old high score would come first.
    """
    with open(FIXTURE, encoding="utf-8") as handle:
        payload = json.load(handle)
    case = next(item for item in payload["cases"] if item["id"] == "recency-message-time")
    old = case["messages"][0]
    fresh = case["messages"][1]
    assert old["archived_at"] == case["now"]
    assert old["timestamp"] != old["archived_at"]
    moment = memory.parse_timestamp(case["now"])
    text = memory_archive._archive_text_from_scores(
        case["query"],
        case["messages"],
        [item["score"] for item in case["messages"]],
        now=moment,
    )
    assert case["expect"] in text
    assert "старыйточныйякорь" not in text

    # Both are above the threshold, so the order is visible. The newer one is a weaker match, but closer by its stamp.
    ranked_old = "старыйточныйякорь про далёкий день"
    ranked_fresh = "свежийякорь вчерашнего разговора"
    scores = {ranked_old: 0.80, ranked_fresh: 0.70}
    with sandbox(ScoreEmbedder(scores)):
        write_month("2026-11.json", [
            {
                "role": "user",
                "content": ranked_old,
                "timestamp": old["timestamp"],
                "archived_at": old["archived_at"],
            },
            {
                "role": "user",
                "content": ranked_fresh,
                "timestamp": fresh["timestamp"],
            },
        ])
        month = os.path.join(memory_common.ARCHIVE_DIR, "2026-11.json")
        os.utime(month, (NOW.timestamp(), NOW.timestamp()))
        with env_set({WEIGHT: "1"}):
            found = memory.get_relevant_archive("какой разговор свежее")
        assert found.index(ranked_fresh) < found.index(ranked_old)
        with env_set({WEIGHT: "0"}):
            plain = memory.get_relevant_archive("какой разговор свежее")
        assert plain.index(ranked_old) < plain.index(ranked_fresh)
    print("message time wins ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_default_weight_matches_current_bonuses()
    test_weight_zero_and_tenth()
    test_invalid_weight_keeps_default()
    test_missing_timestamp_has_no_bonus()
    test_weight_reorders_archive_without_touching_similarity()
    test_greeting_filter_off_still_queries()
    test_greeting_filter_on_skips_short_and_keeps_questions()
    test_synthetic_eval_follows_current_settings()
    test_eval_cli_jsonl_and_errors()
    test_unrelated_query_does_not_bloat_block()
    test_flags_off_cap_excerpt_and_hide_tail_marker()
    test_recency_winner_follows_message_time_not_archive_write()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
