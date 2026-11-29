"""A snapshot of the model request with an empty environment.

Run from the repository root: python tests/test_request_snapshot.py
No network and no data/ files. The snapshot was taken from current main:
the time, the old variety note, and emoji stripping are in it. A new phrase
without a flag that is off by default fails this test.
"""

import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import companion.memory_archive as memory_archive
import companion.memory_common as memory_common
import companion.memory_facts as memory_facts
import companion.memory_history as memory_history
import memory_slots

NOW = datetime(2026, 11, 2, 7, 15, tzinfo=ZoneInfo("UTC"))
SNAPSHOT = os.path.join(ROOT, "tests", "fixtures", "empty_env_request.json")
HISTORY = [
    {"role": "user", "content": "как ты", "timestamp": "2026-11-02T09:00:00+03:00"},
    {
        "role": "assistant",
        "content": "😊 Я тихо говорю💕и смотрю к тебе, спокойно.",
        "timestamp": "2026-11-02T09:01:00+03:00",
    },
    {"role": "user", "content": "не спится", "timestamp": "2026-11-02T09:10:00+03:00"},
    {
        "role": "assistant",
        "content": "Я тихо говорю и смотрю к плечу, спокойно.",
        "timestamp": "2026-11-02T09:11:00+03:00",
    },
    {"role": "user", "content": "я тут", "timestamp": "2026-11-02T10:15:00+03:00"},
]
HINT = (
    "The model request with an empty environment changed. "
    "A new phrase is added by a flag that stays off without a line in .env. "
    "The old exceptions are only VARIETY_HINT and STRIP_HISTORY_EMOJI."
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


def clear_documented_env():
    saved = {}
    names = [name for name, _kind, _default in memory_common.ENV_DOCS]
    for name in names:
        saved[name] = os.environ.get(name)
        os.environ.pop(name, None)
    return saved


def restore_env(saved):
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def test_empty_env_request_matches_snapshot():
    with open(SNAPSHOT, encoding="utf-8") as handle:
        expected = json.load(handle)
    saved_env = clear_documented_env()
    previous = {
        "load_text": memory.load_text,
        "get_relevant_facts": memory.get_relevant_facts,
        "get_relevant_archive": memory.get_relevant_archive,
    }

    def load_text(path):
        return {
            memory_common.SYSTEM_PROMPT_PATH: "SYSTEM-PROMPT",
            memory_common.PERSONALITY_PATH: "PERSONALITY",
            memory_common.SUMMARY_PATH: "DIARY",
        }.get(path, "")

    memory.load_text = load_text
    memory_history.load_text = load_text
    memory.get_relevant_facts = lambda user_message, top_k=4: (
        "Relevant facts:\n- стабильный"
    )
    memory_facts.get_relevant_facts = memory.get_relevant_facts
    memory.get_relevant_archive = lambda user_message, top_k=3: (
        "Similar moments from the archive:\n- Companion: архив"
    )
    memory_archive.get_relevant_archive = memory.get_relevant_archive
    try:
        actual = memory.build_messages(HISTORY, user_message="я тут", now=NOW)
    finally:
        for name, value in previous.items():
            memory_slots.write(name, value)
        restore_env(saved_env)

    blob = json.dumps(actual, ensure_ascii=False)
    assert any(
        message.get("content", "").startswith("It is ")
        for message in actual
        if message.get("role") == "system"
    )
    assert memory.VARIETY_NOTE_PREFIX in blob
    assert "говорю и" in blob
    assert "💕" not in blob
    assert "😊" not in blob
    if actual != expected:
        raise AssertionError(HINT + "\n" + blob)
    print("empty env snapshot ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_empty_env_request_matches_snapshot()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
