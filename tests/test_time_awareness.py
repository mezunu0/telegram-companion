"""Time in the request: the pause and where the note sits.

Run from the repository root: python tests/test_time_awareness.py
No network, tokens, or sentence-transformers.
"""

import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common
import companion.memory_facts as memory_facts
import companion.memory_archive as memory_archive
import companion.memory_usage as memory_usage
import companion.memory_history as memory_history

NOW = datetime(2026, 11, 2, 7, 15, tzinfo=ZoneInfo("UTC"))
EXPECTED_SYSTEM = (
    "SYSTEM-PROMPT\n\n"
    "### Personality and facts:\n"
    "PERSONALITY\n\n"
    "### Memory (summary):\n"
    "DIARY\n\n"
    "### Relevant facts:\n"
    "- стабильный"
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


@contextmanager
def timezone_env(value):
    saved = os.environ.get("BOT_TIMEZONE")
    if value is None:
        os.environ.pop("BOT_TIMEZONE", None)
    else:
        os.environ["BOT_TIMEZONE"] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("BOT_TIMEZONE", None)
        else:
            os.environ["BOT_TIMEZONE"] = saved


@contextmanager
def stable_prompt():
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
    memory_history.load_text = memory.load_text
    memory.get_relevant_facts = lambda user_message, top_k=4: (
        "Relevant facts:\n- стабильный"
    )
    memory_facts.get_relevant_facts = memory.get_relevant_facts
    memory.get_relevant_archive = lambda user_message, top_k=3: ""
    memory_archive.get_relevant_archive = memory.get_relevant_archive
    try:
        yield
    finally:
        for name, value in previous.items():
            memory_slots.write(name, value)


def iso(moment):
    return moment.isoformat(timespec="seconds")


def split_request(messages):
    """The stable prefix, the time note, and the last user turn.

    The opening note, when present, stands right after the time and is not part of the prefix.
    """
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    tail = len(messages) - 1
    if messages[tail - 1]["content"].startswith(memory.VARIETY_NOTE_PREFIX):
        tail -= 1
    assert messages[tail - 1]["role"] == "system"
    assert messages[tail - 1]["content"].startswith("It is ")
    return messages[: tail - 1], messages[tail - 1], messages[-1]


def assert_timestamps_not_sent(messages, raw_timestamps):
    blob = json.dumps(messages, ensure_ascii=False)
    for message in messages:
        assert set(message) == {"role", "content"}
    for raw in raw_timestamps:
        assert raw not in blob


def test_format_gap():
    assert memory.format_gap(timedelta(minutes=5)) is None
    assert memory.format_gap(timedelta(minutes=59, seconds=59)) is None
    assert memory.format_gap(timedelta(seconds=-10)) is None
    assert memory.format_gap(None) is None
    assert memory.format_gap(timedelta(hours=1)) == (
        "1 hour has passed since the previous message"
    )
    assert memory.format_gap(timedelta(hours=1, minutes=30)) == (
        "1 hour has passed since the previous message"
    )
    assert memory.format_gap(timedelta(hours=2)) == (
        "2 hours have passed since the previous message"
    )
    assert memory.format_gap(timedelta(hours=5)) == (
        "5 hours have passed since the previous message"
    )
    assert memory.format_gap(timedelta(hours=11)) == (
        "11 hours have passed since the previous message"
    )
    assert memory.format_gap(timedelta(hours=21)) == (
        "21 hours have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=1)) == (
        "1 day has passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=2)) == (
        "2 days have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=3)) == (
        "3 days have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=3, hours=5)) == (
        "3 days have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=5)) == (
        "5 days have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=11)) == (
        "11 days have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=21)) == (
        "21 days have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=30)) == (
        "1 month has passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=60)) == (
        "2 months have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=150)) == (
        "5 months have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=365)) == (
        "1 year has passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=365 * 2)) == (
        "2 years have passed since the previous message"
    )
    assert memory.format_gap(timedelta(days=365 * 5)) == (
        "5 years have passed since the previous message"
    )
    print("format_gap ok")


def test_note_mentions_gap_only_when_noticeable():
    with timezone_env(None):
        recent = [
            {"role": "user", "content": "давно", "timestamp": iso(NOW - timedelta(days=3))},
            {"role": "assistant", "content": "я здесь"},
            {"role": "user", "content": "привет", "timestamp": iso(NOW)},
        ]
        long_gap = memory.build_time_note(recent, now=NOW)
        assert long_gap == (
            "It is Monday, 2 November 2026, 07:15 (UTC). "
            "3 days have passed since the previous message. "
            + memory_common.REPLY_LANGUAGE_LINE
        )

        short = [
            {
                "role": "user",
                "content": "только что",
                "timestamp": iso(NOW - timedelta(minutes=5)),
            },
            {"role": "assistant", "content": "слушаю", "timestamp": iso(NOW - timedelta(minutes=5))},
            {"role": "user", "content": "ещё", "timestamp": iso(NOW)},
        ]
        short_gap = memory.build_time_note(short, now=NOW)
        assert short_gap == (
            "It is Monday, 2 November 2026, 07:15 (UTC). "
            + memory_common.REPLY_LANGUAGE_LINE
        )
        assert "since the previous message" not in short_gap

        # The pause is measured from the previous user turn, not from the assistant's reply.
        user_long_ago = [
            {
                "role": "user",
                "content": "раньше",
                "timestamp": iso(NOW - timedelta(days=3)),
            },
            {
                "role": "assistant",
                "content": "недавний ответ",
                "timestamp": iso(NOW - timedelta(minutes=2)),
            },
            {"role": "user", "content": "снова", "timestamp": iso(NOW)},
        ]
        assert "3 days have passed since the previous message." in memory.build_time_note(
            user_long_ago, now=NOW
        )

        legacy = [
            {"role": "user", "content": "без метки"},
            {"role": "assistant", "content": "тоже без метки"},
            {"role": "user", "content": "привет", "timestamp": iso(NOW)},
        ]
        legacy_note = memory.build_time_note(legacy, now=NOW)
        assert "since the previous message" not in legacy_note
        assert legacy_note.startswith("It is ")

        broken = [
            {"role": "user", "content": "битая", "timestamp": "not-a-date"},
            {"role": "user", "content": "привет", "timestamp": iso(NOW)},
        ]
        assert "since the previous message" not in memory.build_time_note(broken, now=NOW)

        first = [{"role": "user", "content": "первый", "timestamp": iso(NOW)}]
        assert memory.build_time_note(first, now=NOW) == (
            "It is Monday, 2 November 2026, 07:15 (UTC). "
            + memory_common.REPLY_LANGUAGE_LINE
        )
    print("time note ok")


def test_timezone_is_configurable():
    moment = datetime(2026, 11, 2, 7, 15, tzinfo=ZoneInfo("UTC"))
    with timezone_env(None):
        note = memory.build_time_note(
            [{"role": "user", "content": "x", "timestamp": iso(moment)}],
            now=moment,
        )
        assert "07:15" in note
        assert "UTC" in note
        assert "2 November 2026" in note

    with timezone_env(""):
        note = memory.build_time_note(
            [{"role": "user", "content": "x"}],
            now=moment,
        )
        assert "07:15" in note
        assert "UTC" in note

    with timezone_env("UTC"):
        note = memory.build_time_note(
            [{"role": "user", "content": "x"}],
            now=moment,
        )
        assert "07:15" in note
        assert "UTC" in note

    with timezone_env("America/New_York"):
        note = memory.build_time_note(
            [{"role": "user", "content": "x"}],
            now=moment,
        )
        assert "02:15" in note
        assert "EST" in note

    with timezone_env("Mars/Olympus"):
        note = memory.build_time_note(
            [{"role": "user", "content": "x"}],
            now=moment,
        )
        assert "07:15" in note
        assert "UTC" in note
    print("timezone ok")


def test_stamp_message_keeps_existing_timestamp():
    with timezone_env(None):
        stamped = memory.stamp_message({"role": "user", "content": "hi"}, now=NOW)
        assert stamped["timestamp"] == "2026-11-02T07:15:00+00:00"
        again = memory.stamp_message(stamped, now=NOW + timedelta(days=3))
        assert again["timestamp"] == "2026-11-02T07:15:00+00:00"
        legacy = {"role": "assistant", "content": "старое"}
        assert "timestamp" not in legacy
    print("stamp ok")


def test_time_note_does_not_change_stable_prefix():
    old = NOW - timedelta(days=4)
    reply_at = NOW + timedelta(seconds=20)
    later = NOW + timedelta(days=3, hours=2)
    raw_timestamps = [
        iso(old),
        iso(old + timedelta(seconds=30)),
        iso(NOW),
        iso(reply_at),
        iso(later),
        "2026-10-01T00:00:00+03:00",
    ]
    turn1 = [
        {"role": "user", "content": "давно", "timestamp": raw_timestamps[0]},
        {"role": "assistant", "content": "помню", "timestamp": raw_timestamps[1]},
        {"role": "user", "content": "привет", "timestamp": raw_timestamps[2]},
    ]
    turn2 = turn1 + [
        {"role": "assistant", "content": "привет", "timestamp": raw_timestamps[3]},
        {"role": "user", "content": "я тут", "timestamp": raw_timestamps[4]},
    ]
    plain = [
        {"role": "user", "content": "давно"},
        {"role": "assistant", "content": "помню"},
        {"role": "user", "content": "привет"},
    ]

    with timezone_env(None), stable_prompt():
        early = memory.build_messages(turn1, user_message="привет", now=NOW)
        same_history_later = memory.build_messages(
            turn1, user_message="привет", now=later
        )
        nxt = memory.build_messages(turn2, user_message="я тут", now=later)
        without_stamps = memory.build_messages(plain, user_message="привет", now=NOW)

        stable_early, note_early, last_early = split_request(early)
        stable_later, note_later, last_later = split_request(same_history_later)
        stable_next, note_next, last_next = split_request(nxt)
        stable_plain, note_plain, last_plain = split_request(without_stamps)

        assert early[0]["content"] == EXPECTED_SYSTEM
        assert same_history_later[0]["content"] == EXPECTED_SYSTEM
        assert nxt[0]["content"] == EXPECTED_SYSTEM
        assert "It is " not in EXPECTED_SYSTEM
        assert "DIARY" in early[0]["content"]
        assert "PERSONALITY" in early[0]["content"]

        # The same turn, a different clock: only the note changes.
        assert stable_early == stable_later
        assert last_early == last_later == {"role": "user", "content": "привет"}
        assert note_early["content"] != note_later["content"]
        assert "4 days have passed since the previous message." in note_early["content"]
        assert "7 days have passed since the previous message." in note_later["content"]

        # The next turn starts from the previous stable prefix.
        # The previous user turn is in that prefix already, without the note and without a timestamp.
        assert stable_next[: len(stable_early)] == stable_early
        assert stable_next == stable_early + [
            {"role": "user", "content": "привет"},
            {"role": "assistant", "content": "привет"},
        ]
        assert last_next == {"role": "user", "content": "я тут"}
        assert "3 days have passed since the previous message." in note_next["content"]
        assert note_early["content"] not in json.dumps(stable_next, ensure_ascii=False)

        # Entries without a stamp do not break the build, and the turn text stays the same.
        assert stable_plain == stable_early
        assert last_plain == last_early
        assert "since the previous message" not in note_plain["content"]

        for messages in (early, same_history_later, nxt, without_stamps):
            assert_timestamps_not_sent(messages, raw_timestamps)

        long = []
        for index in range(40):
            role = "user" if index % 2 == 0 else "assistant"
            long.append({
                "role": role,
                "content": f"m{index}",
                "timestamp": "2026-10-01T00:00:00+03:00",
            })
        long.append({"role": "user", "content": "последнее", "timestamp": iso(NOW)})
        window = memory.build_messages(long, user_message="последнее", now=NOW)
        body = [
            message for message in window
            if not message["content"].startswith("It is ")
            and not message["content"].startswith(memory.VARIETY_NOTE_PREFIX)
        ]
        assert body[0]["content"] == EXPECTED_SYSTEM
        assert [message["content"] for message in body[1:]] == [
            message["content"] for message in long
        ]
        assert_timestamps_not_sent(window, raw_timestamps)
    print("placement ok")


def test_prepare_context_stamps_only_new_message():
    loaded = [
        {"role": "user", "content": "старое"},
        {"role": "assistant", "content": "ответ"},
    ]
    saved_history = []
    previous = {
        "load_history": memory.load_history,
        "save_history": memory.save_history,
        "get_relevant_facts": memory.get_relevant_facts,
        "get_relevant_archive": memory.get_relevant_archive,
        "load_text": memory.load_text,
    }
    memory.load_history = lambda: [dict(item) for item in loaded]
    memory_history.load_history = memory.load_history
    memory.save_history = lambda items: saved_history.append([dict(item) for item in items])
    memory_history.save_history = memory.save_history
    memory.get_relevant_facts = lambda *args, **kwargs: ""
    memory_facts.get_relevant_facts = memory.get_relevant_facts
    memory.get_relevant_archive = lambda *args, **kwargs: ""
    memory_archive.get_relevant_archive = memory.get_relevant_archive
    memory.load_text = lambda path: "STABLE"
    memory_history.load_text = memory.load_text
    try:
        with timezone_env(None):
            history, messages = bot.prepare_context("привет")
    finally:
        for name, value in previous.items():
            memory_slots.write(name, value)

    assert saved_history and saved_history[-1][-1]["content"] == "привет"

    assert history[0] == {"role": "user", "content": "старое"}
    assert history[1] == {"role": "assistant", "content": "ответ"}
    assert "timestamp" not in history[0]
    assert "timestamp" not in history[1]
    assert history[2]["role"] == "user"
    assert history[2]["content"] == "привет"
    datetime.fromisoformat(history[2]["timestamp"])
    assert messages[0]["content"].count("STABLE") == 3
    assert "Сейчас" not in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": "привет"}
    assert messages[-2]["role"] == "system"
    assert messages[-2]["content"].startswith("It is ")
    assert all("timestamp" not in message for message in messages)
    print("prepare_context ok")


def test_request_reply_stamps_assistant_message():
    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ответ компаньона"))],
                usage=None,
            )

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    history = [{"role": "user", "content": "привет", "timestamp": iso(NOW)}]
    saved = []
    previous = {
        "_client": memory_common._client,
        "save_history": memory.save_history,
        "log_token_usage": memory.log_token_usage,
    }
    memory_common._client = FakeClient()
    memory.save_history = lambda items: saved.append([dict(item) for item in items])
    memory_history.save_history = memory.save_history
    memory.log_token_usage = lambda *args, **kwargs: None
    memory_usage.log_token_usage = memory.log_token_usage
    try:
        with timezone_env(None):
            reply = bot.request_reply(history, [{"role": "user", "content": "привет"}])
    finally:
        memory_common._client = previous["_client"]
        memory.save_history = previous["save_history"]
        memory_history.save_history = memory.save_history
        memory.log_token_usage = previous["log_token_usage"]
        memory_usage.log_token_usage = memory.log_token_usage

    assert reply == "ответ компаньона"
    assert history[0]["timestamp"] == iso(NOW)
    assert set(history[-1]) == {"role", "content", "timestamp"}
    assert history[-1]["role"] == "assistant"
    assert history[-1]["content"] == "ответ компаньона"
    datetime.fromisoformat(history[-1]["timestamp"])
    assert saved[-1][-1] == history[-1]
    print("request_reply ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_format_gap()
    test_note_mentions_gap_only_when_noticeable()
    test_timezone_is_configurable()
    test_stamp_message_keeps_existing_timestamp()
    test_time_note_does_not_change_stable_prefix()
    test_prepare_context_stamps_only_new_message()
    test_request_reply_stamps_assistant_message()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
