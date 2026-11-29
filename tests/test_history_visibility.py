"""Every turn is visible to the model: in the request window, or already in the archive.

Run from the repository root: python tests/test_history_visibility.py
No network or embeddings. The diary is still rewritten in full.
The archive is written only after the summary is saved.
"""

import json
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
import companion.memory_facts as memory_facts
import companion.memory_archive as memory_archive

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
# The old window. The gap was exactly here: the threshold of 55 had not fired yet,
# and the last 30 had already cut off the start of the tail.
OLD_WINDOW = 30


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


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        raise AssertionError("embeddings are not needed in this test")


class Script:
    """The summarizer's reply plan: ok, bad (a broken format), error (an exception)."""

    def __init__(self, plan):
        self.plan = list(plan)
        self.outcomes = []
        self.saved = []

    def create(self, **kwargs):
        assert kwargs.get("temperature") == 0.8
        assert (kwargs.get("extra_headers") or {}).get("x-grok-conv-id") == "companion-summary"
        mode = self.plan.pop(0) if self.plan else "ok"
        self.outcomes.append(mode)
        if mode == "error":
            raise RuntimeError("network unavailable")
        if mode == "bad":
            message = SimpleNamespace(content="мусор без маркеров")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])
        text = f"<<<дневник {len(self.saved) + 1}>>>"
        self.saved.append(text)
        content = "\n".join(["===SUMMARY===", text, "===FACTS===", "===END==="])
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, script):
        self.chat = SimpleNamespace(completions=script)


def read_summary():
    if not os.path.exists(memory_common.SUMMARY_PATH):
        return ""
    with open(memory_common.SUMMARY_PATH, encoding="utf-8") as handle:
        return handle.read()


def read_archive():
    if not os.path.isdir(memory_common.ARCHIVE_DIR):
        return []
    messages = []
    for name in sorted(os.listdir(memory_common.ARCHIVE_DIR)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(memory_common.ARCHIVE_DIR, name), encoding="utf-8") as handle:
            messages.extend(json.load(handle))
    return messages


def archive_contents():
    return [item.get("content") for item in read_archive()]


@contextmanager
def sandbox():
    temp = tempfile.mkdtemp(prefix="history-visibility-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
        "get_relevant_facts": memory.get_relevant_facts,
        "get_relevant_archive": memory.get_relevant_archive,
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
    memory.get_relevant_facts = lambda user_message, top_k=4: ""
    memory_facts.get_relevant_facts = memory.get_relevant_facts
    memory.get_relevant_archive = lambda user_message, top_k=3: ""
    memory_archive.get_relevant_archive = memory.get_relevant_archive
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


def assert_visible(seen, history):
    """The live tail is entirely in the request. Everything else is already in the archive.

    The time note stands before the last user turn.
    The opening note, when present, stands right after the time.
    Neither of them replaces a turn.
    """
    built = memory.build_messages(history, user_message="проверка")
    assert built[0]["role"] == "system"
    dialogue = [
        {"role": item["role"], "content": item["content"]}
        for item in history
    ]
    sent = [message for message in built if message["role"] != "system"]
    assert sent == dialogue
    notes = [
        message for message in built[1:]
        if message["role"] == "system"
    ]
    assert notes
    assert notes[0]["content"].startswith("It is ")
    assert all(
        note["content"].startswith("It is ")
        or note["content"].startswith(memory.VARIETY_NOTE_PREFIX)
        for note in notes
    )
    assert sum(note["content"].startswith("It is ") for note in notes) == 1
    assert len(notes) <= 2
    if history and history[-1]["role"] == "user":
        assert built[-(len(notes) + 1):-1] == notes
        assert built[-1] == dialogue[-1]
    else:
        assert built[-len(notes):] == notes

    summary = read_summary()
    if summary:
        assert "\n\n### Memory (summary):\n" + summary in built[0]["content"]

    live = [item["content"] for item in history]
    archived = set(archive_contents())
    missing = [content for content in seen if content not in live and content not in archived]
    assert not missing, missing[:8]
    assert archived == set(seen) - set(live)

    # How many turns a window of 30 would drop while they are not in the archive yet.
    old_gap = [item["content"] for item in history[:-OLD_WINDOW] if item["content"] not in archived]
    return len(old_gap), len(history)


def simulate(label, initial, turns, plan):
    script = Script(plan)
    memory_common._client = FakeClient(script)
    history = [dict(item) for item in initial]
    seen = [item["content"] for item in history]
    live_lengths = set()
    max_gap = 0
    checks = 0

    def check():
        nonlocal max_gap, checks
        gap, live = assert_visible(seen, history)
        checks += 1
        live_lengths.add(live)
        max_gap = max(max_gap, gap)

    for index in range(turns):
        summary_before = read_summary()
        archive_before = archive_contents()
        saved_before = len(script.saved)
        calls_before = len(script.outcomes)

        user_text = f"{label}-user-{index}"
        history.append({"role": "user", "content": user_text})
        seen.append(user_text)
        length_before = len(history)

        history = memory.auto_summarize(history)

        if len(script.outcomes) == calls_before:
            assert length_before < memory_common.SUMMARIZE_THRESHOLD
            assert len(history) == length_before
            assert read_summary() == summary_before
            assert archive_contents() == archive_before
        else:
            assert length_before >= memory_common.SUMMARIZE_THRESHOLD
            outcome = script.outcomes[-1]
            if outcome == "ok":
                assert read_summary() == script.saved[-1]
                if summary_before:
                    assert summary_before not in read_summary()
                departed = length_before - memory_common.KEEP_AFTER_SUMMARY
                assert len(history) == memory_common.KEEP_AFTER_SUMMARY
                assert len(archive_contents()) == len(archive_before) + departed
            else:
                assert len(history) == length_before
                assert read_summary() == summary_before
                assert archive_contents() == archive_before
                assert len(script.saved) == saved_before

        check()
        assistant_text = f"{label}-assistant-{index}"
        history.append({"role": "assistant", "content": assistant_text})
        seen.append(assistant_text)

    check()
    stats = {
        "checks": checks,
        "live_lengths": live_lengths,
        "max_live": max(live_lengths),
        "max_old_gap": max_gap,
        "summaries": len(script.saved),
        "outcomes": list(script.outcomes),
    }
    print(
        f"{label}: turns={turns} checks={checks} summaries={stats['summaries']} "
        f"outcomes={stats['outcomes']} max_live={stats['max_live']} "
        f"max_old_gap={stats['max_old_gap']}"
    )
    return stats


def test_every_message_stays_visible():
    with sandbox():
        steady = simulate(
            label="steady",
            initial=[],
            turns=90,
            plan=["ok", "ok", "ok", "bad", "error"],
        )
    # The old window of 30 at a threshold of 55 hid up to 23 turns. A summary failure
    # stretches the tail further, and those turns are still not in the archive.
    assert steady["outcomes"][:5] == ["ok", "ok", "ok", "bad", "error"]
    assert "ok" in steady["outcomes"][5:]
    assert steady["max_old_gap"] >= 23
    assert steady["max_live"] >= memory_common.SUMMARIZE_THRESHOLD
    assert steady["summaries"] >= 4

    with sandbox():
        odd = simulate(
            label="odd",
            initial=[{"role": "user", "content": "odd-seed"}],
            turns=45,
            plan=[],
        )
    # An odd remainder: 54 messages go into the request before the threshold.
    assert memory_common.SUMMARIZE_THRESHOLD - 1 in odd["live_lengths"]
    assert odd["max_old_gap"] >= (memory_common.SUMMARIZE_THRESHOLD - 1) - OLD_WINDOW
    assert odd["summaries"] >= 1
    print("history visibility ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_every_message_stays_visible()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
