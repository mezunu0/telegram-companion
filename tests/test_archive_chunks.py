"""Optional archive pieces. Search stays the previous one by default.

Run from the repository root: python tests/test_archive_chunks.py
The embedder is replaced. No network. The texts are made up.
"""

import json
import math
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import companion.memory_common as memory_common
import companion.memory_archive as memory_archive

NOW = datetime(2026, 11, 12, 9, 0, tzinfo=ZoneInfo("UTC"))
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "archive_eval_synthetic.json")
CHUNKS = memory.ARCHIVE_CHUNKS_ENV
WEIGHT = memory.ARCHIVE_RECENCY_WEIGHT_ENV
SKIP = memory.ARCHIVE_SKIP_GREETINGS_ENV
POLICY_ENV = (CHUNKS, WEIGHT, SKIP)

ACTION = "*тихо улыбается и смотрит в окно* "
RELEVANT = ACTION + "я видела синий маяк"
DISTRACTOR = ACTION + "на ужин была каша"
EMPHASIS = "*тихо улыбается* помню *этот* вечер и **важно** осталось"
EMPHASIS_EMBED = "помню *этот* вечер и **важно** осталось"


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


def files_state(root):
    state = {}
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            with open(path, "rb") as handle:
                state[os.path.relpath(path, root)] = handle.read()
    return state


def stamp(days):
    return (NOW - timedelta(days=days)).isoformat()


def repeated(token, count):
    return (token + " ") * count


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return NOW.replace(tzinfo=None)
        return NOW.astimezone(tz)


def embedding(semantic):
    semantic = float(semantic)
    rest = math.sqrt(max(0.0, 1.0 - semantic * semantic))
    vector = np.array([semantic, rest, 0.0, 0.0], dtype=np.float64)
    vector /= np.linalg.norm(vector)
    return vector.astype(np.float32)


class ScoreEmbedder:
    def __init__(self, score_of):
        self.score_of = score_of
        self.passage_batches = []
        self.queries = []

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        batch = list(texts)
        is_query = batch[0].startswith(memory.QUERY_PREFIX)
        raws = []
        vectors = []
        for text in batch:
            raw = text
            if raw.startswith(memory.QUERY_PREFIX):
                raw = raw[len(memory.QUERY_PREFIX):]
            elif raw.startswith(memory.PASSAGE_PREFIX):
                raw = raw[len(memory.PASSAGE_PREFIX):]
            raws.append(raw)
            if is_query:
                vectors.append(embedding(1.0))
            else:
                vectors.append(embedding(self.score_of(raw)))
        if is_query:
            self.queries.append(raws)
        else:
            self.passage_batches.append(raws)
        return np.stack(vectors)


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
def sandbox(embedder):
    temp = tempfile.mkdtemp(prefix="archive-chunks-")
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
        "split_archive_message": memory.split_archive_message,
        "strip_stage_directions": memory.strip_stage_directions,
        "save_to_archive": memory.save_to_archive,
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
        memory.split_archive_message = original["split_archive_message"]
        memory_archive.split_archive_message = memory.split_archive_message
        memory.strip_stage_directions = original["strip_stage_directions"]
        memory_archive.strip_stage_directions = memory.strip_stage_directions
        memory.save_to_archive = original["save_to_archive"]
        memory_archive.save_to_archive = memory.save_to_archive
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
    return path


def message(role, content, days=None):
    item = {"role": role, "content": content}
    if days is not None:
        item["timestamp"] = stamp(days)
    return item


def bodies(text):
    found = []
    for line in text.splitlines():
        if not line.startswith("- "):
            continue
        body = line[2:]
        if ": " in body:
            body = body.split(": ", 1)[1]
        found.append(body)
    return found


def fragment_lines(text):
    return [line[2:] for line in text.splitlines() if line.startswith("- ")]


def load_cache():
    return np.load(memory_common.ARCHIVE_EMBEDDINGS_PATH, allow_pickle=True).item()


def indexed(messages):
    return [item["content"][:500] for item in messages if item.get("content")]


def legacy_result(messages, scores):
    ordered = sorted(range(len(messages)), key=lambda i: scores[i], reverse=True)
    lines = []
    for index in ordered[:3]:
        if scores[index] <= 0.45:
            continue
        line = memory.archive_fragment_text(messages[index])
        if line:
            lines.append("- " + line)
    if not lines:
        return ""
    return "Similar moments from the archive:\n" + "\n".join(lines)


def test_split_and_strip_are_pure():
    assert memory.ARCHIVE_CHUNK_CHARS == 450
    short = "один абзац.\n\nвторой абзац."
    assert len(short) <= 450
    assert memory.split_archive_message(short) == [short]
    assert memory.split_archive_message("") == []
    assert memory.split_archive_message("   ") == []
    assert memory.split_archive_message(None) == []
    assert memory.split_archive_message("а" * 450) == ["а" * 450]
    # A long word is not cut, even when the piece runs past 450.
    assert memory.split_archive_message("я" * 800) == ["я" * 800]
    word = "я" * 800
    long_word = "начало " + word + " конец"
    chunks = memory.split_archive_message(long_word)
    assert word in chunks
    assert sum(chunk == word for chunk in chunks) == 1

    words = [f"w{i:03d}" for i in range(120)]
    text = " ".join(words)
    assert len(text) > 450
    chunks = memory.split_archive_message(text)
    assert len(chunks) > 1
    got = []
    for chunk in chunks:
        got.extend(chunk.split())
        assert len(chunk) <= 450
    assert got == words

    block = repeated("абзац", 50).strip()
    assert 200 <= len(block) <= 450
    paras = "\n\n".join([block, block, block])
    assert memory.split_archive_message(paras) == [block, block, block]

    sentence = "Это целое предложение без разреза."
    many = " ".join([sentence] * 20)
    chunks = memory.split_archive_message(many)
    assert len(chunks) > 1
    assert sum(chunk.count(sentence) for chunk in chunks) == 20
    assert all(chunk.endswith(".") for chunk in chunks)
    assert all(len(chunk) <= 450 for chunk in chunks)

    same = "без звёзд"
    assert memory.strip_stage_directions(same) is same
    assert memory.strip_stage_directions(ACTION + "я помню") == "я помню"
    assert memory.strip_stage_directions("*улыбается* я помню") == "я помню"
    assert memory.strip_stage_directions("я помню *этот* вечер") == "я помню *этот* вечер"
    assert memory.strip_stage_directions("это *не* конец") == "это *не* конец"
    assert memory.strip_stage_directions("**важно** осталось") == "**важно** осталось"
    assert memory.strip_stage_directions("Текст. *кивает* Дальше") == "Текст. Дальше"
    assert memory.strip_stage_directions("*машет рукой* *кивает* слово") == "слово"
    assert memory.strip_stage_directions("*только жест рукой*") == ""
    assert memory.strip_stage_directions("*курсив* и текст") == "и текст"
    assert memory.strip_stage_directions("* пункт списка") == "* пункт списка"
    assert memory.strip_stage_directions("2 * 3 * 4") == "2 * 3 * 4"
    assert memory.strip_stage_directions(EMPHASIS) == EMPHASIS_EMBED
    print("split and strip ok")


def test_flag_parsing():
    assert memory.ARCHIVE_CHUNKS_ENV == "COMPANION_ARCHIVE_CHUNKS"
    with env_set({CHUNKS: None}):
        assert memory.archive_chunks_enabled() is False
        assert memory.archive_embedding_cache_key() == memory.EMBEDDING_CACHE_KEY
    for raw in ("1", "true", "TRUE", " 1 ", " True "):
        with env_set({CHUNKS: raw}):
            assert memory.archive_chunks_enabled() is True, raw
            assert memory.archive_embedding_cache_key() == memory.EMBEDDING_CACHE_KEY + "|chunks"
    for raw in ("", "  ", "0", "false", "FALSE", "yes", "no", "2", "1.0", "chunks", "да", "ture"):
        with env_set({CHUNKS: raw}):
            assert memory.archive_chunks_enabled() is False, raw
            assert memory.archive_embedding_cache_key() == memory.EMBEDDING_CACHE_KEY
    print("flag parsing ok")


def test_default_and_invalid_keep_current_ranking():
    long = repeated("альфа", 90).strip() + " хвостмаркер"
    assert len(long) > 500
    assert "хвостмаркер" not in long[:500]
    acted = "*тихо улыбается и смотрит* я помню *этот* вечер"
    plain = "короткая реплика про чай"
    messages = [
        message("assistant", long, days=30),
        message("user", acted, days=30),
        message("user", plain, days=30),
    ]
    scores = {
        long[:500]: 0.95,
        acted: 0.70,
        plain: 0.60,
    }
    expected = legacy_result(messages, [0.95, 0.70, 0.60])
    assert len(bodies(expected)[0]) == 350
    assert "хвостмаркер" not in expected
    assert "*тихо улыбается" in expected
    assert "*этот*" in expected

    embedder = ScoreEmbedder(lambda raw: scores.get(raw, 0.0))
    with sandbox(embedder):
        path = write_month("2026-10.json", messages)
        before = open(path, "rb").read()
        found = memory.get_relevant_archive("что было")
        assert found == expected
        assert embedder.passage_batches == [indexed(messages)]
        assert embedder.queries == [["что было"]]
        saved = load_cache()
        assert saved["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert saved["texts"] == indexed(messages)
        assert memory_common._archive_cache_mode == "message"
        embedder.passage_batches.clear()
        assert memory.get_relevant_archive("что было") == expected
        assert embedder.passage_batches == []

        invalid = (
            "", "  ", "0", "false", "FALSE", "yes", "no", "2",
            "1.0", "chunks", "да", "ture", "on",
        )
        for raw in invalid:
            embedder.passage_batches.clear()
            with env_set({CHUNKS: raw}):
                assert memory.archive_chunks_enabled() is False, raw
                assert memory.get_relevant_archive("что было") == expected, raw
                assert embedder.passage_batches == [], raw
                assert load_cache()["texts"] == indexed(messages)
                assert load_cache()["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert open(path, "rb").read() == before
    print("default ranking ok")


def test_chunks_show_middle_and_tail():
    head = repeated("альфа", 60).strip()
    middle = head + " уникальный северный маяк " + repeated("бета", 30).strip()
    assert "маяк" not in middle[:350]
    assert "маяк" in middle[:500]
    assert len(middle) > 450

    tail_head = repeated("гамма", 100).strip()
    tail = tail_head + " обсидиан лежит в хвосте"
    assert "обсидиан" not in tail[:500]
    assert len(tail) > 500

    def score_of(raw):
        if "обсидиан" in raw:
            return 0.96
        if "маяк" in raw:
            return 0.94
        return 0.05

    embedder = ScoreEmbedder(score_of)
    with sandbox(embedder):
        path = write_month("2026-08.json", [
            message("assistant", middle, days=40),
            message("user", tail, days=40),
        ])
        before = open(path, "rb").read()
        with env_set({WEIGHT: "0"}):
            hidden = memory.get_relevant_archive("где маяк и обсидиан")
        assert "маяк" not in hidden
        assert "обсидиан" not in hidden
        assert bodies(hidden) == [middle.strip()[:350]]
        assert embedder.passage_batches[0] == [middle[:500], tail[:500]]

        embedder.passage_batches.clear()
        embedder.queries.clear()
        with env_set({CHUNKS: "1", WEIGHT: "0"}):
            found = memory.get_relevant_archive("где маяк и обсидиан")
        shown = bodies(found)
        assert any("маяк" in body and len(body) > 350 for body in shown)
        assert any("обсидиан" in body for body in shown)
        assert all(body != middle.strip()[:350] for body in shown)
        assert embedder.passage_batches
        flat = [part for batch in embedder.passage_batches for part in batch]
        assert any("маяк" in part and part != middle[:500] for part in flat)
        assert any("обсидиан" in part for part in flat)
        assert all("обсидиан" not in part or part != tail[:500] for part in flat)
        saved = load_cache()
        assert saved["cache_key"].endswith("|chunks")
        assert middle[:500] not in saved["texts"]
        assert tail[:500] not in saved["texts"]
        assert open(path, "rb").read() == before
    print("middle and tail ok")


def test_full_short_chunk_is_shown():
    body = repeated("альфа", 70).strip()
    assert 350 < len(body) <= 450
    embedder = ScoreEmbedder(lambda raw: 0.9 if raw == body else 0.0)
    with sandbox(embedder):
        write_month("2026-08.json", [message("user", body, days=10)])
        off = memory.get_relevant_archive("альфа")
        assert bodies(off) == [body[:350]]
        assert embedder.passage_batches == [[body]]
        embedder.passage_batches.clear()
        with env_set({CHUNKS: "1"}):
            on = memory.get_relevant_archive("альфа")
        assert bodies(on) == [body]
        # The text is the same, but the mode is not: the cache is not appended to the old key.
        assert len(embedder.passage_batches) == 1
        assert embedder.passage_batches[0] == [body]
        assert load_cache()["cache_key"].endswith("|chunks")
    print("short chunk ok")


def test_stripping_changes_ranking_and_keeps_emphasis():
    def score_of(raw):
        if "синий маяк" in raw and "*тихо" not in raw:
            return 0.96
        if "каша" in raw and "*тихо" not in raw:
            return 0.12
        if raw == EMPHASIS_EMBED:
            return 0.2
        if "каша" in raw:
            return 0.93
        if "синий маяк" in raw:
            return 0.55
        return 0.05

    messages = [
        message("assistant", RELEVANT, days=10),
        message("assistant", DISTRACTOR, days=10),
        message("user", EMPHASIS, days=10),
    ]
    embedder = ScoreEmbedder(score_of)
    with sandbox(embedder):
        path = write_month("2026-11.json", messages)
        before = open(path, "rb").read()
        with env_set({WEIGHT: "0"}):
            off = memory.get_relevant_archive("где синий маяк")
        assert bodies(off)[:2] == [DISTRACTOR, RELEVANT]
        assert embedder.passage_batches == [[RELEVANT, DISTRACTOR, EMPHASIS]]

        embedder.passage_batches.clear()
        embedder.queries.clear()
        with env_set({CHUNKS: "true", WEIGHT: "0"}):
            on = memory.get_relevant_archive("*машет рукой* где синий маяк")
        assert bodies(on) == [RELEVANT]
        assert "каша" not in on
        assert "*тихо улыбается" in on
        assert embedder.passage_batches == [[
            "я видела синий маяк",
            "на ужин была каша",
            EMPHASIS_EMBED,
        ]]
        assert embedder.queries == [["где синий маяк"]]
        assert "*этот*" in embedder.passage_batches[0][2]
        assert "**важно**" in embedder.passage_batches[0][2]
        assert open(path, "rb").read() == before
        stored = json.loads(open(path, encoding="utf-8").read())
        assert stored[0]["content"] == RELEVANT
        assert "*этот*" in stored[2]["content"]
    print("stripping ok")


def test_recency_weight_and_undated_chunks():
    old = repeated("старое", 80).strip() + " точныйхвост"
    undated = repeated("безметки", 80).strip() + " точныйбезметки"
    fresh = "свежийслабее"
    assert "точныйхвост" not in old[:500]
    assert "точныйбезметки" not in undated[:500]

    def score_of(raw):
        if "точныйхвост" in raw:
            return 0.90
        if "точныйбезметки" in raw:
            return 0.85
        if raw == fresh:
            return 0.75
        return 0.10

    def names(text):
        found = []
        for line in fragment_lines(text):
            if "точныйхвост" in line:
                found.append("old")
            elif "точныйбезметки" in line:
                found.append("undated")
            elif "свежийслабее" in line:
                found.append("fresh")
            else:
                found.append("other")
        return found

    embedder = ScoreEmbedder(score_of)
    with sandbox(embedder):
        write_month("2026-08.json", [
            message("user", old, days=100),
            message("user", undated),
            message("assistant", fresh, days=1),
        ])
        old_day = memory.format_event_day(stamp(100))
        with env_set({CHUNKS: "1"}):
            weighted = memory.get_relevant_archive("хвост")
        assert names(weighted) == ["fresh", "old", "undated"]
        old_line = next(line for line in fragment_lines(weighted) if "точныйхвост" in line)
        undated_line = next(line for line in fragment_lines(weighted) if "точныйбезметки" in line)
        assert old_line.startswith(f"User ({old_day}):")
        assert undated_line.startswith("User:")
        assert "старое" not in undated_line

        with env_set({CHUNKS: "1", WEIGHT: "0"}):
            assert names(memory.get_relevant_archive("хвост")) == ["old", "undated", "fresh"]
        with env_set({CHUNKS: "1", WEIGHT: "0.1"}):
            assert names(memory.get_relevant_archive("хвост")) == ["old", "undated", "fresh"]
        with env_set({CHUNKS: "1", WEIGHT: "0,1"}):
            assert names(memory.get_relevant_archive("хвост")) == ["fresh", "old", "undated"]
        # A weight of 0 does not zero the cosine: the old exact piece stays above the threshold.
        with env_set({CHUNKS: "1", WEIGHT: "0"}):
            assert "точныйхвост" in memory.get_relevant_archive("хвост")
    print("chunk recency ok")


def test_greeting_skip_still_applies():
    embedder = ScoreEmbedder(lambda raw: 0.9)
    with sandbox(embedder):
        write_month("2026-11.json", [
            message("user", "синтетическая архивная строка", days=1),
        ])
        with env_set({CHUNKS: "1"}):
            assert "синтетическая архивная строка" in memory.get_relevant_archive("привет")
        batches = len(embedder.passage_batches)
        with env_set({CHUNKS: "1", SKIP: "1"}):
            assert memory.get_relevant_archive("привет") == ""
            assert memory.get_relevant_archive("ку") == ""
            assert memory.get_relevant_archive("ghbdtn") == ""
            assert len(embedder.passage_batches) == batches
            found = memory.get_relevant_archive("как дела")
            assert "синтетическая архивная строка" in found
        with env_set({CHUNKS: "nope", SKIP: "1"}):
            assert memory.get_relevant_archive("привет") == ""
    print("greeting skip ok")


def test_threshold_and_top_k_count_chunks():
    contents = ["первый", "второй", "третий", "четвёртый", "нижепорога"]
    score = {
        "первый": 0.95,
        "второй": 0.85,
        "третий": 0.75,
        "четвёртый": 0.65,
        "нижепорога": 0.40,
    }
    embedder = ScoreEmbedder(lambda raw: score.get(raw, 0.0))
    with sandbox(embedder):
        write_month("2026-11.json", [
            message("user", text, days=20) for text in contents
        ])
        with env_set({CHUNKS: "1", WEIGHT: "0"}):
            top3 = bodies(memory.get_relevant_archive("вопрос", top_k=3))
            top1 = bodies(memory.get_relevant_archive("вопрос", top_k=1))
            top10 = bodies(memory.get_relevant_archive("вопрос", top_k=10))
        assert top3 == ["первый", "второй", "третий"]
        assert top1 == ["первый"]
        assert top10 == ["первый", "второй", "третий", "четвёртый"]
        assert "нижепорога" not in top10

        long = "я" * 400
        assert memory._format_ranked_archive(
            [{"role": "user", "content": long}],
            [0.45],
            now=NOW,
            show_limit=None,
        ) == ""
        full = memory._format_ranked_archive(
            [{"role": "user", "content": long}],
            [0.46],
            now=NOW,
            show_limit=None,
        )
        assert bodies(full) == [long]
        assert bodies(memory._format_ranked_archive(
            [{"role": "user", "content": long}],
            [0.46],
            now=NOW,
        )) == ["я" * 350]
        fresh = message("user", "свежийпорог", days=1)
        undated = message("user", "бездатыпорог")
        assert "свежийпорог" in memory._format_ranked_archive(
            [fresh], [0.30], now=NOW, show_limit=None,
        )
        assert memory._format_ranked_archive(
            [fresh], [0.30], now=NOW, show_limit=None,
        ).count("свежийпорог") == 1
        with env_set({WEIGHT: "0"}):
            assert memory._format_ranked_archive(
                [fresh], [0.30], now=NOW, show_limit=None,
            ) == ""
        assert memory._format_ranked_archive(
            [undated], [0.30], now=NOW, show_limit=None,
        ) == ""
        assert memory._format_ranked_archive(
            [fresh], [0.25], now=NOW, show_limit=None,
        ) == ""
    print("threshold and top_k ok")


def test_two_chunks_of_one_message_can_both_show():
    first = repeated("альфа", 50).strip()
    second = repeated("бета", 50).strip()
    text = first + "\n\n" + second
    assert memory.split_archive_message(text) == [first, second]

    def score_of(raw):
        if raw == first:
            return 0.91
        if raw == second:
            return 0.81
        return 0.0

    embedder = ScoreEmbedder(score_of)
    with sandbox(embedder):
        write_month("2026-09.json", [message("assistant", text, days=15)])
        with env_set({CHUNKS: "1", WEIGHT: "0"}):
            both = bodies(memory.get_relevant_archive("абзацы", top_k=2))
            one = bodies(memory.get_relevant_archive("абзацы", top_k=1))
        assert both == [first, second]
        assert one == [first]
    print("same message ok")


def test_mode_switch_rebuilds_and_appends():
    long = repeated("дельта", 90).strip() + " конецдлинного"
    assert long[:500] != memory.split_archive_message(long)[0]
    extra = "новое сообщение"
    embedder = ScoreEmbedder(lambda raw: 0.8)
    with sandbox(embedder):
        path = write_month("2026-07.json", [message("user", long, days=50)])
        before = open(path, "rb").read()
        memory.get_relevant_archive("дельта")
        assert embedder.passage_batches == [[long[:500]]]
        assert load_cache()["cache_key"] == memory.EMBEDDING_CACHE_KEY

        embedder.passage_batches.clear()
        with env_set({CHUNKS: "1"}):
            memory.get_relevant_archive("дельта")
            chunks = [
                memory.strip_stage_directions(chunk)
                for chunk in memory.split_archive_message(long)
            ]
            assert embedder.passage_batches == [chunks]
            assert load_cache()["texts"] == chunks
            assert load_cache()["cache_key"].endswith("|chunks")
            embedder.passage_batches.clear()
            memory.get_relevant_archive("дельта")
            assert embedder.passage_batches == []

            grown_path = write_month("2026-07.json", [
                message("user", long, days=50),
                message("user", extra, days=1),
            ])
            memory._archive_files_cache.clear()
            memory.get_relevant_archive("дельта")
            assert embedder.passage_batches == [[extra]]
            assert load_cache()["texts"] == chunks + [extra]
        assert open(grown_path, "rb").read() != before
        stored = json.loads(open(grown_path, encoding="utf-8").read())
        assert stored[0]["content"] == long

        embedder.passage_batches.clear()
        with env_set({CHUNKS: None}):
            memory.get_relevant_archive("дельта")
        assert embedder.passage_batches == [[long[:500], extra[:500]]]
        assert load_cache()["cache_key"] == memory.EMBEDDING_CACHE_KEY
        assert load_cache()["texts"] == [long[:500], extra]
        assert json.loads(open(grown_path, encoding="utf-8").read())[0]["content"] == long
    print("mode switch ok")


def test_failed_or_empty_chunk_does_not_delete_archive():
    real_split = memory.split_archive_message
    kept = message("user", "обычная строка про чай", days=3)
    only_action = message("assistant", "*машет рукой и молчит*", days=3)
    embedder = ScoreEmbedder(lambda raw: 0.9 if "чай" in raw else 0.0)
    with sandbox(embedder):
        path = write_month("2026-11.json", [kept, only_action])
        before = open(path, "rb").read()
        with env_set({CHUNKS: "1"}):
            found = memory.get_relevant_archive("чай")
        assert bodies(found) == ["обычная строка про чай"]
        assert embedder.passage_batches == [["обычная строка про чай"]]
        assert open(path, "rb").read() == before
        cache_bytes = open(memory_common.ARCHIVE_EMBEDDINGS_PATH, "rb").read()

        write_month("2026-11.json", [only_action])
        memory._archive_files_cache.clear()
        empty_bytes = open(path, "rb").read()
        with env_set({CHUNKS: "1"}):
            assert memory.get_relevant_archive("чай") == ""
        assert open(path, "rb").read() == empty_bytes
        assert open(memory_common.ARCHIVE_EMBEDDINGS_PATH, "rb").read() == cache_bytes
        assert "машет" in open(path, encoding="utf-8").read()

        write_month("2026-11.json", [kept])
        memory._archive_files_cache.clear()
        kept_bytes = open(path, "rb").read()
        snapshot = files_state(memory_common.DATA_DIR)

        def boom(_text):
            raise RuntimeError("split failed")

        def forbid_save(*_args, **_kwargs):
            raise AssertionError("search must not rewrite the archive")

        memory.split_archive_message = boom
        memory_archive.split_archive_message = memory.split_archive_message
        memory.save_to_archive = forbid_save
        memory_archive.save_to_archive = memory.save_to_archive
        with env_set({CHUNKS: "1"}):
            assert memory.get_relevant_archive("чай") == ""
        assert files_state(memory_common.DATA_DIR) == snapshot
        assert open(path, "rb").read() == kept_bytes

        # An empty slice after the remark is removed also leaves the files alone.
        memory.split_archive_message = real_split
        memory_archive.split_archive_message = memory.split_archive_message
        memory.strip_stage_directions = lambda _text: ""
        memory_archive.strip_stage_directions = memory.strip_stage_directions
        with env_set({CHUNKS: "1"}):
            assert memory.get_relevant_archive("чай") == ""
        assert open(path, "rb").read() == kept_bytes
        assert files_state(memory_common.DATA_DIR) == snapshot
        names = []
        for dirpath, _, filenames in os.walk(memory_common.DATA_DIR):
            names.extend(filenames)
        assert not any("corrupt" in name for name in names)
    print("failed chunk ok")


def test_empty_query_action_falls_back_without_deleting():
    embedder = ScoreEmbedder(lambda raw: 0.2)
    with sandbox(embedder):
        path = write_month("2026-11.json", [
            message("user", "просто текст", days=2),
        ])
        before = open(path, "rb").read()
        with env_set({CHUNKS: "1"}):
            memory.get_relevant_archive("*только жест*")
        assert embedder.queries == [["*только жест*"]]
        assert open(path, "rb").read() == before
    print("empty query strip ok")


def test_eval_archive_ignores_chunks():
    with env_set({CHUNKS: None, WEIGHT: None, SKIP: None}):
        off = memory.evaluate_archive_cases(FIXTURE)
    with env_set({CHUNKS: "1", WEIGHT: None, SKIP: None}):
        on = memory.evaluate_archive_cases(FIXTURE)
    assert [(item["id"], item["status"]) for item in on["cases"]] == [
        (item["id"], item["status"]) for item in off["cases"]
    ]
    with env_set({CHUNKS: "1", WEIGHT: "0.1", SKIP: "1"}):
        tuned = memory.evaluate_archive_cases(FIXTURE)
    with env_set({CHUNKS: "nope", WEIGHT: "0.1", SKIP: "1"}):
        tuned_off = memory.evaluate_archive_cases(FIXTURE)
    assert [item["status"] for item in tuned["cases"]] == [
        item["status"] for item in tuned_off["cases"]
    ]
    by_id = {item["id"]: item["status"] for item in tuned["cases"]}
    assert by_id["recency-message-time"] == "miss"
    assert by_id["recall-tea"] == "hit"
    assert by_id["excerpt-cap"] == "hit"
    misses = [item["id"] for item in tuned["cases"] if item["status"] != "hit"]
    assert misses == ["recency-message-time"]
    print("eval archive ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_split_and_strip_are_pure()
    test_flag_parsing()
    test_default_and_invalid_keep_current_ranking()
    test_chunks_show_middle_and_tail()
    test_full_short_chunk_is_shown()
    test_stripping_changes_ranking_and_keeps_emphasis()
    test_recency_weight_and_undated_chunks()
    test_greeting_skip_still_applies()
    test_threshold_and_top_k_count_chunks()
    test_two_chunks_of_one_message_can_both_show()
    test_mode_switch_rebuilds_and_appends()
    test_failed_or_empty_chunk_does_not_delete_archive()
    test_empty_query_action_falls_back_without_deleting()
    test_eval_archive_ignores_chunks()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
