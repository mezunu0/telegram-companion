"""Emoji from earlier replies do not go into the model request.

Run from the repository root: python tests/test_history_emoji.py
No network, tokens, or sentence-transformers.
"""

import json
import os
import shutil
import sys
import tempfile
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
import companion.memory_diary as memory_diary
import companion.memory_facts as memory_facts
import companion.memory_archive as memory_archive
import companion.memory_usage as memory_usage
import companion.memory_history as memory_history

NOW = datetime(2026, 11, 2, 7, 15, tzinfo=ZoneInfo("UTC"))
LATER = NOW + timedelta(days=3, hours=2)
HEART = "\u2764"
HEART_EMOJI = HEART + "\ufe0f"
ENGLAND = (
    "\U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F"
)
RAINBOW = "\U0001F3F3\ufe0f\u200d\U0001F308"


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
def strip_env(value):
    saved = os.environ.get("STRIP_HISTORY_EMOJI")
    if value is None:
        os.environ.pop("STRIP_HISTORY_EMOJI", None)
    else:
        os.environ["STRIP_HISTORY_EMOJI"] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("STRIP_HISTORY_EMOJI", None)
        else:
            os.environ["STRIP_HISTORY_EMOJI"] = saved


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
        "Relevant facts:\n- стабильный " + HEART_EMOJI
    )
    memory_facts.get_relevant_facts = memory.get_relevant_facts
    memory.get_relevant_archive = lambda user_message, top_k=3: (
        "Архив:\n- фрагмент 💕"
    )
    memory_archive.get_relevant_archive = memory.get_relevant_archive
    try:
        yield
    finally:
        for name, value in previous.items():
            memory_slots.write(name, value)


def plain(text):
    """A string with no emoji must come back as the same object."""
    assert memory.strip_assistant_emoji(text) is text


def test_strip_removes_emoji_sequences():
    cases = {
        "Спокойной ночи " + HEART_EMOJI: "Спокойной ночи",
        "Спокойной ночи " + HEART: "Спокойной ночи",
        "Спокойной ночи " + HEART + "\ufe0e": "Спокойной ночи",
        "Люблю 💕💖💗": "Люблю",
        "огонь ❤️‍🔥": "огонь",
        "пластырь ❤️‍🩹": "пластырь",
        "машем 👋🏻": "машем",
        "семья 👨‍👩‍👧 рядом": "семья рядом",
        "она 👩‍💻": "она",
        "флаг 🇷🇺": "флаг",
        "флаг " + RAINBOW: "флаг",
        "флаг " + ENGLAND: "флаг",
        "смотри \u261d\U0001F3FB": "смотри",
        "готово ✅": "готово",
        "точно ❓": "точно",
        "пункт #1 и 1️⃣": "пункт #1 и",
        "*курсив* и *\ufe0f\u20e3": "*курсив* и",
        "ок  ❤️  ещё": "ок ещё",
        "ок❤️ещё": "ок ещё",
        "ок\t" + HEART_EMOJI: "ок",
        "привет\u00a0" + HEART_EMOJI: "привет",
        HEART_EMOJI + " Привет": "Привет",
        HEART_EMOJI: "",
        HEART_EMOJI + "\n💕": "",
        "*" + HEART_EMOJI + "*": "**",
        "_" + HEART_EMOJI + "_": "__",
        "☺\ufe0f текст": "текст",
        "©️ знак": "знак",
        "туз ♥\ufe0f": "туз",
    }
    for source, expected in cases.items():
        result = memory.strip_assistant_emoji(source)
        assert result == expected, (source, result, expected)
        assert "\u200d" not in result
        assert "\ufe0f" not in result
        assert "\ufe0e" not in result
        assert "\U0001F3FB" not in result
        assert "\U000E0067" not in result
        assert "\U000E007F" not in result
    print("sequences ok")


def test_strip_keeps_text_punctuation_and_markdown():
    untouched = [
        "Привет, как ты?",
        "Ну что, ёжик?.. — «да» … и *курсив*, и _так_!",
        "«цитата» … и точка.",
        "  * пункт\n\n_курсив_\n",
        "# заголовок\n- пункт\n`код`",
        "**жирный** и _курсив_",
        "два  пробела",
        "А\n\n\nБ",
        "точно?",
        "☺ текст",
        "☺\ufe0e текст",
        "смотри \u261d",
        "© 2026",
        "туз ♥",
        "# * _ 0123456789",
        "слово\ufe0f",
        "",
    ]
    for text in untouched:
        plain(text)
    assert memory.strip_assistant_emoji(None) is None
    kept = "Ну что, ёжик?.. — «да» … и *курсив*, и _так_! " + HEART_EMOJI
    assert memory.strip_assistant_emoji(kept) == (
        "Ну что, ёжик?.. — «да» … и *курсив*, и _так_!"
    )
    assert memory.strip_assistant_emoji("  * пункт " + HEART_EMOJI) == "  * пункт"
    assert memory.strip_assistant_emoji("два  пробела " + HEART_EMOJI) == "два  пробела"
    print("text ok")


def test_strip_separates_glued_words_but_not_punctuation():
    """An emoji between letters does not glue the words. Punctuation gets no space."""
    assert memory.strip_assistant_emoji("говорю💕и") == "говорю и"
    assert memory.strip_assistant_emoji("говорю💕💖и") == "говорю и"
    assert memory.strip_assistant_emoji("говорю" + HEART + "и") == "говорю и"
    assert memory.strip_assistant_emoji("говорю" + HEART_EMOJI + "и") == "говорю и"
    assert memory.strip_assistant_emoji("hello❤️world") == "hello world"
    assert memory.strip_assistant_emoji("абзац💕2") == "абзац 2"
    assert memory.strip_assistant_emoji("«говорю💕и»") == "«говорю и»"
    assert memory.strip_assistant_emoji("говорю💕и.") == "говорю и."

    # An emoji at the start or end of a word, right next to punctuation.
    assert memory.strip_assistant_emoji("«💕шепчет»") == "«шепчет»"
    assert memory.strip_assistant_emoji("…💕тихо") == "…тихо"
    assert memory.strip_assistant_emoji("(💕да)") == "(да)"
    assert memory.strip_assistant_emoji("шепчет💕.") == "шепчет."
    assert memory.strip_assistant_emoji("шепчет💕!") == "шепчет!"
    assert memory.strip_assistant_emoji("слово💕,") == "слово,"
    assert memory.strip_assistant_emoji("слово💕»") == "слово»"
    assert memory.strip_assistant_emoji("конец💕, и") == "конец, и"

    # A space was already there: it stays one space, with no second one.
    assert memory.strip_assistant_emoji("ок  ❤️  ещё") == "ок ещё"
    assert memory.strip_assistant_emoji("говорю 💕 и") == "говорю и"
    # Italic marks made of asterisks and underscores are not pushed apart.
    assert memory.strip_assistant_emoji("*" + HEART_EMOJI + "*") == "**"
    assert memory.strip_assistant_emoji("_" + HEART_EMOJI + "_") == "__"
    plain("говорю и")
    plain("«шепчет».")
    print("glued words ok")


def test_strip_keeps_paragraphs_and_drops_empty_last_line():
    assert memory.strip_assistant_emoji(
        "Первый абзац.\n\nВторой " + HEART_EMOJI
    ) == "Первый абзац.\n\nВторой"
    assert memory.strip_assistant_emoji(
        "Первый.\n\n" + HEART_EMOJI + "\n\nВторой."
    ) == "Первый.\n\nВторой."
    assert memory.strip_assistant_emoji(
        "Спокойной ночи\n" + HEART_EMOJI
    ) == "Спокойной ночи"
    assert memory.strip_assistant_emoji(
        "Спокойной ночи " + HEART_EMOJI + "\n"
    ) == "Спокойной ночи"
    assert memory.strip_assistant_emoji(
        "Спокойной ночи " + HEART_EMOJI + "\n\n"
    ) == "Спокойной ночи"
    assert memory.strip_assistant_emoji(
        "А " + HEART_EMOJI + "\n\nБ"
    ) == "А\n\nБ"
    assert memory.strip_assistant_emoji(
        "А\n" + HEART_EMOJI + "\nБ"
    ) == "А\nБ"
    assert memory.strip_assistant_emoji(
        "А\n" + HEART_EMOJI + "\n\nБ"
    ) == "А\n\nБ"
    assert memory.strip_assistant_emoji(
        HEART_EMOJI + "\n\nПривет"
    ) == "Привет"
    assert memory.strip_assistant_emoji(
        "\n\nПривет " + HEART_EMOJI
    ) == "\n\nПривет"
    assert memory.strip_assistant_emoji(
        "А\n\n\nБ " + HEART_EMOJI
    ) == "А\n\n\nБ"
    plain("А\n\nБ")
    print("paragraphs ok")


def dialogue(messages):
    return [message for message in messages if message["role"] != "system"]


def stable_prefix(messages):
    """Everything before the notes in the tail. The time and the opening note are not in the prefix."""
    end = len(messages)
    if messages and messages[-1]["role"] == "user":
        end -= 1
    while end > 1 and messages[end - 1]["role"] == "system":
        end -= 1
    return messages[:end]


def tail_notes(messages):
    end = len(messages)
    if messages and messages[-1]["role"] == "user":
        end -= 1
    notes = []
    while end > 1 and messages[end - 1]["role"] == "system":
        notes.append(messages[end - 1])
        end -= 1
    notes.reverse()
    return notes


def test_build_messages_strips_only_assistant_history():
    user_heart = "я " + HEART_EMOJI
    assistant_plain = "без эмодзи"
    assistant_heart = "и тебе " + HEART_EMOJI
    history = [
        {"role": "user", "content": user_heart, "timestamp": "2026-10-01T00:00:00+03:00"},
        {"role": "assistant", "content": assistant_plain, "timestamp": "2026-10-01T00:00:30+03:00"},
        {"role": "assistant", "content": assistant_heart, "timestamp": "2026-10-01T00:01:00+03:00"},
        {"role": "user", "content": "«ещё» … *так* _и_ 💕", "timestamp": "2026-11-02T10:15:00+03:00"},
    ]
    snapshot = json.dumps(history, ensure_ascii=False)

    with strip_env(None), timezone_env(None), stable_prompt():
        early = memory.build_messages(history, user_message="проверка", now=NOW)
        later = memory.build_messages(history, user_message="проверка", now=LATER)

    assert json.dumps(history, ensure_ascii=False) == snapshot
    assert history[0]["content"] is user_heart
    assert history[2]["content"] is assistant_heart

    assert early[0]["content"].count("SYSTEM-PROMPT") == 1
    assert "PERSONALITY" in early[0]["content"]
    assert "DIARY" in early[0]["content"]
    assert "стабильный " + HEART_EMOJI in early[0]["content"]
    assert "фрагмент 💕" in early[0]["content"]
    assert "Сейчас" not in early[0]["content"]

    assert stable_prefix(early) == stable_prefix(later)
    assert early[-1] == later[-1]
    notes_early = tail_notes(early)
    notes_later = tail_notes(later)
    assert notes_early[0]["content"].startswith("It is ")
    assert notes_later[0]["content"].startswith("It is ")
    assert notes_early[0]["content"] != notes_later[0]["content"]
    assert notes_early[-1]["content"].startswith(memory.VARIETY_NOTE_PREFIX)
    assert notes_early[-1]["content"] == notes_later[-1]["content"]
    assert HEART not in notes_early[-1]["content"]
    assert "💕" not in notes_early[-1]["content"]
    assert all("timestamp" not in message for message in early)

    sent = dialogue(early)
    assert [message["role"] for message in sent] == [
        "user", "assistant", "assistant", "user",
    ]
    assert sent[0]["content"] is user_heart
    assert sent[1]["content"] is assistant_plain
    assert sent[2]["content"] == "и тебе"
    assert HEART not in sent[2]["content"]
    assert sent[3]["content"] == "«ещё» … *так* _и_ 💕"
    assert early[-1] == sent[-1]
    assert notes_early[0]["content"].startswith("It is ")
    print("request ok")


def test_stable_prefix_grows_without_reordering():
    raw_user = "привет «друг» …"
    turn1 = [
        {"role": "user", "content": "давно", "timestamp": "2026-10-28T10:00:00+03:00"},
        {"role": "assistant", "content": "помню " + HEART_EMOJI, "timestamp": "2026-10-28T10:00:30+03:00"},
        {"role": "user", "content": raw_user, "timestamp": "2026-11-02T10:15:00+03:00"},
    ]
    turn2 = turn1 + [
        {"role": "assistant", "content": "и тебе 💕", "timestamp": "2026-11-02T10:15:20+03:00"},
        {"role": "user", "content": "я тут", "timestamp": "2026-11-05T12:15:00+03:00"},
    ]
    with strip_env(None), timezone_env(None), stable_prompt():
        early = memory.build_messages(turn1, user_message=raw_user, now=NOW)
        nxt = memory.build_messages(turn2, user_message="я тут", now=LATER)

    assert stable_prefix(nxt) == stable_prefix(early) + [
        {"role": "user", "content": raw_user},
        {"role": "assistant", "content": "и тебе"},
    ]
    assert nxt[-1] == {"role": "user", "content": "я тут"}
    notes = tail_notes(nxt)
    assert notes[0]["content"].startswith("It is ")
    assert notes[-1]["content"].startswith(memory.VARIETY_NOTE_PREFIX)
    assert HEART not in notes[-1]["content"]
    assert "💕" not in notes[-1]["content"]
    assert "Сейчас" not in json.dumps(stable_prefix(nxt), ensure_ascii=False)
    assert early[2]["content"] == "помню"
    print("prefix ok")


def test_full_unsummarized_history_stays_in_order():
    history = []
    for index in range(54):
        role = "user" if index % 2 == 0 else "assistant"
        heart = " " + HEART_EMOJI if role == "assistant" else ""
        history.append({
            "role": role,
            "content": f"m{index}{heart}",
            "timestamp": "2026-10-01T00:00:00+03:00",
        })
    history.append({
        "role": "user",
        "content": "последнее",
        "timestamp": "2026-11-02T10:15:00+03:00",
    })
    with strip_env(None), timezone_env(None), stable_prompt():
        window = memory.build_messages(history, user_message="последнее", now=NOW)
    sent = dialogue(window)
    notes = tail_notes(window)
    assert len(sent) == len(history)
    assert notes[0]["content"].startswith("It is ")
    assert notes[-1]["content"].startswith(memory.VARIETY_NOTE_PREFIX)
    assert HEART not in notes[-1]["content"]
    assert window[-1] == {"role": "user", "content": "последнее"}
    assert sent[-2]["content"] == "m53"
    assert HEART not in sent[-2]["content"]
    assert sent[0]["content"] == "m0"
    assert sent[2]["content"] == "m2"
    assert [message["content"] for message in sent] == [
        f"m{index}" for index in range(54)
    ] + ["последнее"]
    print("window ok")


def test_toggle_disables_stripping():
    history = [
        {"role": "user", "content": "я " + HEART_EMOJI},
        {"role": "assistant", "content": "и тебе " + HEART_EMOJI},
        {"role": "user", "content": "ещё"},
    ]
    original = history[1]["content"]

    def assistant_text(value):
        with strip_env(value), timezone_env(None), stable_prompt():
            built = memory.build_messages(history, user_message="ещё", now=NOW)
        return dialogue(built)[1]["content"]

    with strip_env(None):
        assert memory._strip_history_emoji_enabled()
    assert assistant_text(None) == "и тебе"
    assert assistant_text("1") == "и тебе"
    assert assistant_text("true") == "и тебе"

    for off in ("0", "false", "False", " FALSE "):
        with strip_env(off):
            assert not memory._strip_history_emoji_enabled()
        assert assistant_text(off) is original

    assert history[1]["content"] is original
    print("toggle ok")


def test_summarizer_archive_and_saved_history_keep_emoji():
    captured = {}

    class Completions:
        def create(self, **kwargs):
            captured["messages"] = kwargs["messages"]
            message = SimpleNamespace(
                content="===SUMMARY===\nновый кусок\n===FACTS===\n===END==="
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=None,
            )

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=Completions())

    history = [
        {"role": "user", "content": "привет " + HEART_EMOJI},
        {"role": "assistant", "content": "и тебе " + HEART_EMOJI},
        {"role": "user", "content": "ещё"},
        {"role": "assistant", "content": "всегда 💕"},
    ]
    temp_dir = tempfile.mkdtemp(prefix="history-emoji-")
    previous = {
        "_client": memory_common._client,
        "log_token_usage": memory.log_token_usage,
        "save_summary": memory.save_summary,
        "save_facts": memory.save_facts,
        "save_to_archive": memory.save_to_archive,
        "SUMMARIZE_THRESHOLD": memory_common.SUMMARIZE_THRESHOLD,
        "KEEP_AFTER_SUMMARY": memory_common.KEEP_AFTER_SUMMARY,
        "DATA_DIR": memory_common.DATA_DIR,
        "SUMMARY_PATH": memory_common.SUMMARY_PATH,
        "HISTORY_PATH": memory_common.HISTORY_PATH,
        "FACTS_PATH": memory_common.FACTS_PATH,
        "ARCHIVE_DIR": memory_common.ARCHIVE_DIR,
        "USAGE_LOG_PATH": memory_common.USAGE_LOG_PATH,
    }
    memory_common.DATA_DIR = temp_dir
    memory_common.SUMMARY_PATH = os.path.join(temp_dir, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp_dir, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp_dir, "facts.json")
    memory_common.ARCHIVE_DIR = os.path.join(temp_dir, "archive")
    memory_common.USAGE_LOG_PATH = os.path.join(temp_dir, "usage_log.jsonl")
    memory_common._client = Client()
    memory.log_token_usage = lambda *args, **kwargs: None
    memory_usage.log_token_usage = memory.log_token_usage
    memory.save_summary = lambda text: captured.setdefault("summary", text)
    memory_diary.save_summary = memory.save_summary
    memory.save_facts = lambda facts: captured.setdefault("facts", facts)
    memory_facts.save_facts = memory.save_facts
    memory.save_to_archive = lambda messages, month=None: captured.setdefault(
        "archive", [dict(item) for item in messages]
    )
    memory_archive.save_to_archive = memory.save_to_archive
    memory_common.SUMMARIZE_THRESHOLD = 4
    memory_common.KEEP_AFTER_SUMMARY = 2
    try:
        recent = memory.auto_summarize([dict(item) for item in history])
    finally:
        for name, value in previous.items():
            memory_slots.write(name, value)
        shutil.rmtree(temp_dir, ignore_errors=True)

    prompt = captured["messages"][1]["content"]
    assert "user: привет " + HEART_EMOJI in prompt
    assert "assistant: и тебе " + HEART_EMOJI in prompt
    assert captured["archive"][1]["content"] == "и тебе " + HEART_EMOJI
    assert recent[-1]["content"] == "всегда 💕"
    assert "facts" not in captured

    stored = [
        {"role": "user", "content": "старое " + HEART_EMOJI},
        {"role": "assistant", "content": "ответ " + HEART_EMOJI},
    ]
    runtime = {
        "load_history": memory.load_history,
        "save_history": memory.save_history,
        "get_relevant_facts": memory.get_relevant_facts,
        "get_relevant_archive": memory.get_relevant_archive,
        "load_text": memory.load_text,
    }
    memory.load_history = lambda: [dict(item) for item in stored]
    memory_history.load_history = memory.load_history
    memory.save_history = lambda items: None
    memory_history.save_history = memory.save_history
    memory.get_relevant_facts = lambda *args, **kwargs: ""
    memory_facts.get_relevant_facts = memory.get_relevant_facts
    memory.get_relevant_archive = lambda *args, **kwargs: ""
    memory_archive.get_relevant_archive = memory.get_relevant_archive
    memory.load_text = lambda path: ""
    memory_history.load_text = memory.load_text
    try:
        with strip_env(None), timezone_env(None):
            kept, messages = bot.prepare_context("новое " + HEART_EMOJI)
    finally:
        for name, value in runtime.items():
            memory_slots.write(name, value)

    assert kept[0]["content"] == "старое " + HEART_EMOJI
    assert kept[1]["content"] == "ответ " + HEART_EMOJI
    assert kept[2]["content"] == "новое " + HEART_EMOJI
    sent = dialogue(messages)
    assert sent[0]["content"] == "старое " + HEART_EMOJI
    assert sent[1]["content"] == "ответ"
    assert sent[2]["content"] == "новое " + HEART_EMOJI
    assert messages[-2]["role"] == "system"
    assert messages[-2]["content"].startswith("It is ")
    print("storage ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    saved_hint = os.environ.get("VARIETY_HINT")
    os.environ.pop("VARIETY_HINT", None)
    try:
        test_strip_removes_emoji_sequences()
        test_strip_keeps_text_punctuation_and_markdown()
        test_strip_separates_glued_words_but_not_punctuation()
        test_strip_keeps_paragraphs_and_drops_empty_last_line()
        test_build_messages_strips_only_assistant_history()
        test_stable_prefix_grows_without_reordering()
        test_full_unsummarized_history_stays_in_order()
        test_toggle_disables_stripping()
        test_summarizer_archive_and_saved_history_keep_emoji()
    finally:
        if saved_hint is None:
            os.environ.pop("VARIETY_HINT", None)
        else:
            os.environ["VARIETY_HINT"] = saved_hint
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
