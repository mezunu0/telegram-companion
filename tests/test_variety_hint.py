"""A note in the request tail: do not copy the openings of the latest replies.

VARIETY_HINT_SOFT replaces it with text that says the words are different
and the pose is the same, only when the new message does not change the situation.

Run from the repository root: python tests/test_variety_hint.py
No network, tokens, or sentence-transformers.
"""

import json
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common
import companion.memory_facts as memory_facts
import companion.memory_archive as memory_archive
import companion.memory_history as memory_history

NOW = datetime(2026, 11, 2, 7, 15, tzinfo=ZoneInfo("UTC"))
LATER = NOW + timedelta(days=2, hours=3)
EXPECTED_SYSTEM = (
    "SYSTEM-PROMPT\n\n"
    "### Personality and facts:\n"
    "PERSONALITY\n\n"
    "### Memory (summary):\n"
    "DIARY\n\n"
    "### Relevant facts:\n"
    "- стабильный\n\n"
    "### Similar moments from the archive:\n"
    "- Companion: архив"
)

OLD = (
    "Древний зачин которого не должно быть видно в цитате дальше ещё слова "
    "голос низкий почти шёпот"
)
FIRST = (
    "😊 Я тихо говорю и смотрю к тебе, спокойно. "
    "Голос низкий почти шёпот и потом смотрит ещё ближе к плечу. "
    "Поясница ноет уже давно. Поясница ноет уже давно."
)
SECOND = (
    "Я тихо говорю и смотрю к плечу, спокойно. "
    "ГОЛОС НИЗКИЙ ПОЧТИ ШЁПОТ и снова смотрит ещё ближе к руке"
)
THIRD = (
    "Я тихо говорю и смотрю ближе, спокойно, сегодня. "
    "Голос низкий почти шёпот и вновь смотрит ещё ближе к спине"
)
OPENINGS = [
    "Я тихо говорю и смотрю к тебе спокойно",
    "Я тихо говорю и смотрю к плечу спокойно",
    "Я тихо говорю и смотрю ближе спокойно сегодня",
]
PHRASES = [
    "голос низкий почти шёпот",
    "смотрит ещё ближе",
]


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


def user(text, **extra):
    message = {"role": "user", "content": text}
    message.update(extra)
    return message


def assistant(text, **extra):
    message = {"role": "assistant", "content": text}
    message.update(extra)
    return message


def sample_history():
    return [
        user("давно"),
        assistant(OLD),
        user("как ты"),
        assistant(FIRST),
        user("не спится"),
        assistant(SECOND),
        user("поясница"),
        assistant(THIRD),
        user("я тут"),
    ]


@contextmanager
def hint_env(value, soft=None, past=None):
    saved = os.environ.get("VARIETY_HINT")
    saved_soft = os.environ.get("VARIETY_HINT_SOFT")
    saved_past = os.environ.get(memory_history.PAST_TENSE_NOTES_ENV)
    if value is None:
        os.environ.pop("VARIETY_HINT", None)
    else:
        os.environ["VARIETY_HINT"] = value
    if soft is None:
        os.environ.pop("VARIETY_HINT_SOFT", None)
    else:
        os.environ["VARIETY_HINT_SOFT"] = soft
    if past is None:
        os.environ.pop(memory_history.PAST_TENSE_NOTES_ENV, None)
    else:
        os.environ[memory_history.PAST_TENSE_NOTES_ENV] = past
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("VARIETY_HINT", None)
        else:
            os.environ["VARIETY_HINT"] = saved
        if saved_soft is None:
            os.environ.pop("VARIETY_HINT_SOFT", None)
        else:
            os.environ["VARIETY_HINT_SOFT"] = saved_soft
        if saved_past is None:
            os.environ.pop(memory_history.PAST_TENSE_NOTES_ENV, None)
        else:
            os.environ[memory_history.PAST_TENSE_NOTES_ENV] = saved_past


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
    memory.get_relevant_archive = lambda user_message, top_k=3: (
        "Similar moments from the archive:\n- Companion: архив"
    )
    memory_archive.get_relevant_archive = memory.get_relevant_archive
    try:
        yield
    finally:
        for name, value in previous.items():
            memory_slots.write(name, value)


def dump(messages):
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def stable_prefix(messages):
    """Everything before the notes in the tail. The last user turn is part of the tail too."""
    end = len(messages)
    if messages[-1]["role"] == "user":
        end -= 1
    while end > 1 and messages[end - 1]["role"] == "system":
        end -= 1
    return messages[:end]


def tail_notes(messages):
    end = len(messages)
    if messages[-1]["role"] == "user":
        end -= 1
    notes = []
    while end > 1 and messages[end - 1]["role"] == "system":
        notes.append(messages[end - 1])
        end -= 1
    notes.reverse()
    return notes


def expected_note(openings, phrases):
    quoted = ", ".join(f"«{item}»" for item in openings)
    note = f"{memory.VARIETY_NOTE_PREFIX} {quoted}. {memory.VARIETY_NOTE_TAIL}"
    if phrases:
        quoted_phrases = ", ".join(f"«{item}»" for item in phrases)
        note += f" Repeated: {quoted_phrases}."
    return note


def test_extraction_uses_last_three_replies_only():
    history = sample_history()
    assert memory.reply_openings(history) == OPENINGS
    assert memory.repeated_phrases(history) == PHRASES
    note = memory.build_variety_note(history)
    assert note == expected_note(OPENINGS, PHRASES)
    assert "Древний зачин" not in note
    assert "Поясница ноет" not in note
    assert "к плечу" not in " ".join(memory.repeated_phrases(history))
    for opening in OPENINGS:
        assert len(opening.split()) == memory.VARIETY_OPENING_WORDS
        assert f"«{opening}»" in note
    assert memory.VARIETY_NOTE_TAIL in note
    assert "first person" in note
    assert "character card" in note
    assert "😊" not in note
    print("extraction ok")


def test_stock_phrase_must_recur_in_two_replies():
    lone = [
        assistant(
            "Раз два три четыре пять шесть семь восемь "
            "поясница ноет уже давно и поясница ноет уже давно"
        ),
        assistant(
            "Другой зачин из восьми слов без повтора шаблона дальше "
            "просто рассказ про чай на столе у окна"
        ),
    ]
    assert memory.repeated_phrases(lone) == []
    assert "Repeated:" not in memory.build_variety_note(lone)

    same_opening = [
        assistant("Я тихо говорю и смотрю к тебе спокойно дальше текст"),
        assistant("Я тихо говорю и смотрю к тебе спокойно другой текст"),
    ]
    assert memory.repeated_phrases(same_opening) == []
    note = memory.build_variety_note(same_opening)
    assert note.startswith(memory.VARIETY_NOTE_PREFIX)
    assert "Repeated:" not in note
    print("stock ok")


def test_note_needs_two_openings_and_ignores_non_replies():
    one = [user("привет"), assistant("Я здесь рядом"), user("спишь")]
    assert memory.reply_openings(one) == []
    assert memory.build_variety_note(one) == ""

    noise = [
        assistant("***"),
        assistant({"content": "не строка"}),
        user("Я тихо говорю и смотрю к тебе спокойно"),
        {"role": "assistant", "content": ["не", "строка"]},
        assistant("одно слово"),
    ]
    # Two replies that have words: "***" yields no words, and a list is not text.
    assert memory.reply_openings(noise) == []
    assert memory.build_variety_note(noise) == ""

    two = noise + [assistant("второе слово и ещё несколько слов в ответе")]
    assert memory.reply_openings(two) == [
        "одно слово",
        "второе слово и ещё несколько слов в ответе",
    ]
    print("gate ok")


def test_toggle():
    history = sample_history()
    with hint_env(None):
        assert memory.variety_hint_enabled()
        assert memory.build_variety_note(history)
    for off in ("0", "false", "False", "FALSE", "  false  "):
        with hint_env(off):
            assert not memory.variety_hint_enabled()
            assert memory.build_variety_note(history) == ""
    for on in ("", "1", "true", "yes", "on"):
        with hint_env(on):
            assert memory.variety_hint_enabled()
            assert memory.build_variety_note(history)
    print("toggle ok")


def test_openings_quote_stripped_assistant_text():
    heart = "💕"
    first = "😊 Я тихо говорю и смотрю к тебе, спокойно."
    second = (
        "Я тихо говорю" + heart + "и смотрю к плечу, спокойно, сегодня вечером."
    )
    history = [
        user("давно"),
        assistant(first),
        user("как ты"),
        assistant(second),
        user("я тут"),
    ]
    saved = os.environ.get("STRIP_HISTORY_EMOJI")
    os.environ.pop("STRIP_HISTORY_EMOJI", None)
    try:
        with hint_env(None), stable_prompt():
            early = memory.build_messages(history, user_message="я тут", now=NOW)
            later = memory.build_messages(history, user_message="я тут", now=LATER)
    finally:
        if saved is None:
            os.environ.pop("STRIP_HISTORY_EMOJI", None)
        else:
            os.environ["STRIP_HISTORY_EMOJI"] = saved

    assert dump(stable_prefix(early)) == dump(stable_prefix(later))
    assert memory.VARIETY_NOTE_PREFIX not in early[0]["content"]
    sent = [message for message in early if message["role"] == "assistant"]
    assert sent[0]["content"] == memory.strip_assistant_emoji(first)
    assert sent[1]["content"] == memory.strip_assistant_emoji(second)
    assert heart not in sent[0]["content"]
    assert heart not in sent[1]["content"]
    assert "😊" not in sent[0]["content"]
    assert "говорю и" in sent[1]["content"]

    note = early[-2]["content"]
    assert note == later[-2]["content"]
    assert note.startswith(memory.VARIETY_NOTE_PREFIX)
    assert early[-3]["content"].startswith("It is ")
    assert early[-1] == {"role": "user", "content": "я тут"}
    assert heart not in note
    assert "😊" not in note
    assert "говорю и" in note
    assert note.encode("utf-8") not in dump(stable_prefix(early))
    openings = memory.reply_openings(sent)
    assert openings
    assert all(heart not in item and "😊" not in item for item in openings)
    assert any("говорю и" in item for item in openings)
    print("stripped openings ok")


def test_note_is_last_tail_and_prefix_stays_put():
    history = sample_history()
    later_history = history + [
        assistant("Совсем новый зачин про окно и дождь за стеклом сегодня вечером"),
        user("я снова тут"),
    ]
    bare = [user("один"), assistant("только один ответ"), user("ещё")]

    with hint_env(None), stable_prompt():
        early = memory.build_messages(history, user_message="я тут", now=NOW)
        same_later = memory.build_messages(history, user_message="я тут", now=LATER)
        nxt = memory.build_messages(later_history, user_message="я снова тут", now=LATER)
        single = memory.build_messages(bare, user_message="ещё", now=NOW)
        no_user_tail = memory.build_messages(history[:-1], user_message="", now=NOW)

        assert early[0]["content"] == EXPECTED_SYSTEM
        assert memory.VARIETY_NOTE_PREFIX not in early[0]["content"]
        assert "Сейчас" not in early[0]["content"]

        prefix_early = stable_prefix(early)
        prefix_later = stable_prefix(same_later)
        assert dump(prefix_early) == dump(prefix_later)
        notes_early = tail_notes(early)
        notes_later = tail_notes(same_later)
        assert [note["role"] for note in notes_early] == ["system", "system"]
        assert notes_early[0]["content"].startswith("It is ")
        assert notes_later[0]["content"].startswith("It is ")
        assert notes_early[0]["content"] != notes_later[0]["content"]
        assert notes_early[1]["content"] == notes_later[1]["content"]
        assert notes_early[1]["content"] == expected_note(OPENINGS, PHRASES)
        assert early[-1] == {"role": "user", "content": "я тут"}
        assert early[-2] == notes_early[1]
        assert early[-3] == notes_early[0]
        assert dump(notes_early[1]["content"]) not in dump(prefix_early)

        prefix_next = stable_prefix(nxt)
        assert dump(prefix_next).startswith(dump(prefix_early)[:-1])
        assert notes_early[1]["content"] not in json.dumps(prefix_next, ensure_ascii=False)
        assert nxt[-1] == {"role": "user", "content": "я снова тут"}
        assert nxt[-2]["content"].startswith(memory.VARIETY_NOTE_PREFIX)
        assert nxt[-3]["content"].startswith("It is ")

        assert len(tail_notes(single)) == 1
        assert tail_notes(single)[0]["content"].startswith("It is ")
        assert memory.VARIETY_NOTE_PREFIX not in json.dumps(single, ensure_ascii=False)
        assert dump(stable_prefix(single)) == dump(single[:-2])

        assert no_user_tail[-1]["content"].startswith(memory.VARIETY_NOTE_PREFIX)
        assert no_user_tail[-2]["content"].startswith("It is ")
        assert dump(stable_prefix(no_user_tail)) == dump(no_user_tail[:-2])

    with hint_env("0"), stable_prompt():
        disabled = memory.build_messages(history, user_message="я тут", now=NOW)
    with hint_env("false"), stable_prompt():
        disabled_word = memory.build_messages(history, user_message="я тут", now=NOW)

    assert dump(stable_prefix(disabled)) == dump(prefix_early)
    assert dump(stable_prefix(disabled_word)) == dump(prefix_early)
    assert tail_notes(disabled) == [notes_early[0]]
    assert disabled[-2] == notes_early[0]
    assert disabled[-1] == early[-1]
    assert memory.VARIETY_NOTE_PREFIX not in json.dumps(disabled, ensure_ascii=False)
    assert memory.VARIETY_NOTE_PREFIX not in json.dumps(disabled_word, ensure_ascii=False)
    print("placement ok")


SOFT_POSE = (
    "only if their new message does not change the situation",
    "do not open the reply with a new setting",
    "If they get up, leave, say they are busy or working, or head somewhere",
    "the scene follows their words",
    "let go, go with them, sit nearby",
    "«when you asked»",
    "«when you said»",
    "«when you heard»",
)
# The hard "hold the pose at any cost" from the previous wording.
DROPPED_POSE = (
    "ровно с той позы",
    "Позу меняй только внутри самого действия",
)
SOFT_VARY = (
    "Change the wording and rhythm",
    "Do not start with the same first words",
    "Do not switch past and present",
    "write in the tense of the previous replies",
    "first person",
)
OLD_MARKERS = (
    "Open differently",
    "action →",
    "Repeated:",
    "Your recent replies opened like this",
)
# Six phrases with no shared word pairs. Italics should push out the last two.
ITALIC_PHRASE = "курсив зачина мягкий шёпот"
BODY_PHRASES = (
    "альфа первая редкая фраза",
    "бета вторая тёплая строка",
    "гамма третья тихая реплика",
    "дельта четвертая мягкая сцена",
    "эховолна пятая долгая пауза",
    "фокстрот шестая новая комната",
)
SCENE_OPENS = (
    "Уникальный зачин альфа браво чарли дельта эхо фокстрот",
    "Другой зачин гамма отель индиа джулиет кило лима",
    "Третий зачин новембер оскар папа квебек ромео",
    "Четвертый зачин танго униформ виктор виски эксре",
)
SCENE_PAD = "Она остаётся щекой у его плеча на диване. "
SCENE_MARKER = "Меткапозыконецдивана"


def assert_soft_core(note, long_gap=False):
    assert note
    for piece in SOFT_VARY:
        assert piece in note, piece
    if long_gap:
        assert memory_history.SOFT_GAP_LINE in note
        for piece in SOFT_POSE:
            assert piece not in note, piece
    else:
        assert memory_history.SOFT_GAP_LINE not in note
        for piece in SOFT_POSE:
            assert piece in note, piece
    for marker in OLD_MARKERS:
        assert marker not in note, marker
    for piece in DROPPED_POSE:
        assert piece not in note, piece
    assert memory.VARIETY_NOTE_TAIL not in note
    assert "→" not in note


def avoid_phrases(note):
    marker = memory_history.SOFT_AVOID_PREFIX
    start = note.find(marker)
    if start < 0:
        return []
    rest = note[start + len(marker):]
    end = rest.find(".")
    body = rest if end < 0 else rest[:end]
    return re.findall(r"«([^»]+)»", body)


def iso(moment):
    return moment.isoformat(timespec="seconds")


def stamped(role, text, moment):
    return {"role": role, "content": text, "timestamp": iso(moment)}


def phrase_reply(index, lone=""):
    parts = [f"*{ITALIC_PHRASE}.*"]
    parts.append(f"уник{index}а мост{index}б связь{index}в между{index}г.")
    for phrase_index, phrase in enumerate(BODY_PHRASES):
        parts.append(phrase + ".")
        parts.append(
            f"мост{index}{phrase_index}а слово{index}{phrase_index}б "
            f"метка{index}{phrase_index}в хвост{index}{phrase_index}г."
        )
    if lone:
        parts.append(lone + ".")
    parts.append("Дальше просто тишина без вопроса.")
    return " ".join(parts)


def scene_reply(index, marker=False):
    ending = SCENE_MARKER if marker else "Другойхвостбезметки."
    middle = "голос низкий с тёплой хрипотцой. рука лежит на столе."
    return f"{SCENE_OPENS[index]} {middle} {SCENE_PAD * 30}{ending}"


def scene_history(age):
    """Four replies at one moment. The last one ends with a pose label."""
    when = NOW - age
    history = []
    for index in range(4):
        history.append(stamped("user", f"реплика {index}", when))
        text = scene_reply(index, marker=(index == 3))
        history.append(stamped("assistant", text, when))
    history.append(stamped("user", "я тут", NOW))
    return history


def test_soft_off_keeps_old_note():
    history = sample_history()
    with hint_env(None):
        assert not memory.variety_hint_soft_enabled()
        assert memory.build_variety_note(history) == expected_note(OPENINGS, PHRASES)
    for off in ("", "0", "false", "False", "yes", "on", "  YES  "):
        with hint_env(None, soft=off):
            assert not memory.variety_hint_soft_enabled()
            assert memory.build_variety_note(history) == expected_note(OPENINGS, PHRASES)
            assert memory.reply_openings(history) == OPENINGS
            assert memory.repeated_phrases(history) == PHRASES
    print("soft off ok")


def test_soft_on_replaces_note_and_names_phrases():
    history = [
        user("раз"),
        assistant(phrase_reply(0, lone="одинокая редкая примета")),
        user("два"),
        assistant(phrase_reply(1)),
    ]
    with hint_env("0", soft="1"):
        assert memory.variety_hint_soft_enabled()
        assert not memory.variety_hint_enabled()
        note = memory.build_variety_note(history)
    assert_soft_core(note)
    phrases = avoid_phrases(note)
    assert phrases == [
        ITALIC_PHRASE,
        BODY_PHRASES[0],
        BODY_PHRASES[1],
        BODY_PHRASES[2],
        BODY_PHRASES[3],
    ], phrases
    assert BODY_PHRASES[4] not in phrases
    assert BODY_PHRASES[5] not in phrases
    assert "одинокая редкая примета" not in note
    assert "do not end with a question" not in note
    assert "Дальше просто тишина" not in " ".join(phrases)
    # Openings are not quoted as a list, even when the soft flag is on top of the old one.
    with hint_env("1", soft="true"):
        again = memory.build_variety_note(history)
    assert again == note
    with hint_env(None, soft="  TRUE  "):
        assert memory.variety_hint_soft_enabled()
        assert memory.build_variety_note(history) == note
    print("soft on ok")


def test_soft_question_rule():
    def replies(*texts):
        history = []
        for index, text in enumerate(texts):
            history.append(user(f"ход {index}"))
            history.append(assistant(text))
        history.append(user("я тут"))
        return history

    questions = replies(
        "Альфа браво говорит спокойно?..",
        "Гамма дельта уточняет тихо?!",
        "Оскар папа ждёт ответа?»",
    )
    mostly = replies(
        "Альфа браво говорит спокойно.",
        "Гамма дельта уточняет тихо?!",
        "Оскар папа ждёт ответа?»",
    )
    barely = replies(
        "Альфа браво говорит спокойно.",
        "Гамма дельта молчит рядом!",
        "Оскар папа ждёт ответа? Середина уже кончилась точкой.",
    )
    old_only = replies(
        "Старый текст кончается вопросом?",
        "Новый первый без вопроса.",
        "Новый второй без вопроса.",
        "Новый третий без вопроса.",
    )
    both = replies(
        "Первый особенный спрашивает?",
        "Второй отдельный уточняет?",
    )
    half = replies(
        "Альфа браво говорит спокойно.",
        "Оскар папа ждёт ответа?",
    )
    with hint_env("0", soft="1"):
        for history in (questions, mostly, both):
            note = memory.build_variety_note(history)
            assert "This time, do not end with a question." in note, note
            assert_soft_core(note)
        for history in (barely, old_only, half):
            note = memory.build_variety_note(history)
            assert "do not end with a question" not in note, note
            assert_soft_core(note)
        assert memory.build_variety_note([user("один")]) == ""
    print("soft questions ok")


def test_soft_scene_tail_skips_long_gap():
    short = scene_history(timedelta(minutes=59))
    exact = scene_history(timedelta(hours=1))
    long = scene_history(timedelta(hours=2))
    recent_pose = [
        stamped("user", "давно", NOW - timedelta(days=3)),
        stamped("assistant", scene_reply(3, marker=True), NOW - timedelta(minutes=2)),
        stamped("user", "снова", NOW),
    ]
    # The reply has no stamp: the pause is taken from the previous user turn.
    unstamped_pose = [
        stamped("user", "давно", NOW - timedelta(hours=2)),
        assistant(scene_reply(3, marker=True)),
        stamped("user", "снова", NOW),
    ]
    asked = []
    quiet = []
    when = NOW - timedelta(hours=14)
    for index, text in enumerate((
        "Альфа браво говорит спокойно?..",
        "Гамма дельта уточняет тихо?!",
        "Оскар папа ждёт ответа?»",
    )):
        asked.append(stamped("user", f"ход {index}", when))
        asked.append(stamped("assistant", text, when))
        quiet.append(stamped("user", f"ход {index}", when))
        quiet.append(stamped("assistant", text.rstrip("?.!»") + ".", when))
    asked.append(stamped("user", "я тут", NOW))
    quiet.append(stamped("user", "я тут", NOW))
    aged = scene_history(timedelta(hours=14))
    with hint_env("0", soft="1"):
        kept = memory.build_variety_note(short, history=short, now=NOW)
        boundary = memory.build_variety_note(exact, history=exact, now=NOW)
        dropped = memory.build_variety_note(long, history=long, now=NOW)
        fresh = memory.build_variety_note(recent_pose, history=recent_pose, now=NOW)
        walked = memory.build_variety_note(
            unstamped_pose, history=unstamped_pose, now=NOW
        )
        asked_note = memory.build_variety_note(asked, history=asked, now=NOW)
        quiet_note = memory.build_variety_note(quiet, history=quiet, now=NOW)
    with hint_env(None):
        old_note = memory.build_variety_note(aged, history=aged, now=NOW)
    assert_soft_core(kept)
    for note in (boundary, dropped, walked, quiet_note):
        assert_soft_core(note, long_gap=True)
    for note in (kept, boundary, dropped):
        assert "рука лежит на столе" in note
        assert "голос низкий" in note
        for opening in SCENE_OPENS:
            assert opening not in note, opening
            assert f"«{opening}»" not in note
    assert "do not end with a question" not in dropped
    assert memory_history.SOFT_HERE_LABEL in kept
    assert SCENE_MARKER in kept
    assert len(SCENE_MARKER) < 250
    assert memory_history.SOFT_HERE_LABEL not in boundary
    assert SCENE_MARKER not in boundary
    assert memory_history.SOFT_HERE_LABEL not in dropped
    assert SCENE_MARKER not in dropped
    # The last message is a reply from two minutes ago, even if the user's turn is old.
    assert_soft_core(fresh)
    assert SCENE_MARKER in fresh
    assert memory_history.SOFT_HERE_LABEL in fresh
    # With no stamp on the reply, the previous user stamp is used.
    assert SCENE_MARKER not in walked
    assert memory_history.SOFT_HERE_LABEL not in walked
    # The question and the repeated phrases do not depend on the pause. A flag that is off does not read the pause.
    assert_soft_core(asked_note, long_gap=True)
    assert memory_history.SOFT_QUESTION_LINE in asked_note
    assert memory_history.SOFT_HERE_LABEL not in asked_note
    assert "do not end with a question" not in quiet_note
    assert old_note.startswith(memory.VARIETY_NOTE_PREFIX)
    assert memory_history.SOFT_GAP_LINE not in old_note
    assert "does not change the situation" not in old_note
    assert "Do not switch past" not in old_note
    print("soft gap ok")


def test_soft_note_placement_and_stripped_tail():
    history = scene_history(timedelta(minutes=10))
    heart = "💕"
    marked = scene_reply(3, marker=True) + heart
    emoji_history = [
        stamped("user", "ты", NOW - timedelta(minutes=5)),
        stamped("assistant", marked, NOW - timedelta(minutes=4)),
        stamped("user", "я тут", NOW),
    ]
    saved = os.environ.get("STRIP_HISTORY_EMOJI")
    os.environ.pop("STRIP_HISTORY_EMOJI", None)
    try:
        with hint_env(None), stable_prompt():
            old = memory.build_messages(history, user_message="я тут", now=NOW)
        with hint_env("0", soft="1"), stable_prompt():
            soft = memory.build_messages(history, user_message="я тут", now=NOW)
            quiet = memory.build_messages(emoji_history, user_message="я тут", now=NOW)
            long = memory.build_messages(
                scene_history(timedelta(hours=3)),
                user_message="я тут",
                now=NOW,
            )
    finally:
        if saved is None:
            os.environ.pop("STRIP_HISTORY_EMOJI", None)
        else:
            os.environ["STRIP_HISTORY_EMOJI"] = saved

    assert dump(stable_prefix(old)) == dump(stable_prefix(soft))
    old_notes = tail_notes(old)
    soft_notes = tail_notes(soft)
    assert [note["role"] for note in soft_notes] == ["system", "system"]
    assert soft_notes[0] == old_notes[0]
    assert soft_notes[0]["content"].startswith("It is ")
    assert soft_notes[1]["content"] != old_notes[1]["content"]
    assert_soft_core(soft_notes[1]["content"])
    assert SCENE_MARKER in soft_notes[1]["content"]
    assert memory.VARIETY_NOTE_PREFIX not in soft_notes[1]["content"]
    assert soft[-1] == {"role": "user", "content": "я тут"}
    assert soft[-2] == soft_notes[1]
    assert "does not change the situation" not in soft[0]["content"]
    assert "Do not switch past" not in soft[0]["content"]
    assert SCENE_MARKER not in soft[0]["content"]

    quiet_note = tail_notes(quiet)[-1]["content"]
    assert heart not in quiet_note
    assert SCENE_MARKER in quiet_note
    sent = [message for message in quiet if message["role"] == "assistant"]
    assert heart not in sent[-1]["content"]

    long_note = tail_notes(long)[-1]["content"]
    assert_soft_core(long_note, long_gap=True)
    assert SCENE_MARKER not in long_note
    assert memory_history.SOFT_HERE_LABEL not in long_note
    assert long[-3]["content"].startswith("It is ")
    assert "since the previous message" in long[-3]["content"]
    print("soft placement ok")


POSE_REPLY = "Я лежу на диване и смотрю в окно. Потом я встала и подошла ближе."
# Longer than 250 characters: the tail gets the end, not an opening in the present tense.
LONG_OPENING = "Я лежу полностью сверху и не двигаюсь совсем."
LONG_ENDING = "Меткаконцаответалежала."
LONG_REPLY = LONG_OPENING + (" слово" * 40) + " " + LONG_ENDING


def pose_history(age, reply=POSE_REPLY):
    when = NOW - age
    return [
        stamped("user", "ты где", when),
        stamped("assistant", reply, when),
        stamped("user", "я тут", NOW),
    ]


def composed_soft_note(long_gap, past, reply=POSE_REPLY):
    """A note built from the constants, in the same order the code assembles."""
    if past:
        scene = memory_history.SOFT_GAP_LINE_PAST if long_gap else memory_history.SOFT_SCENE_LINE_PAST
        vary = memory_history.SOFT_VARY_LINE_PAST
        label = memory_history.SOFT_HERE_LABEL_PAST
    else:
        scene = memory_history.SOFT_GAP_LINE if long_gap else memory_history.SOFT_SCENE_LINE
        vary = memory_history.SOFT_VARY_LINE
        label = memory_history.SOFT_HERE_LABEL
    parts = [scene, vary]
    if not long_gap:
        parts.append(label + " " + reply)
    return " ".join(parts)


def middle_after_vary(note, vary_line, label):
    start = note.find(vary_line)
    assert start >= 0, note
    rest = note[start + len(vary_line):]
    end = rest.rfind(label)
    assert end >= 0, note
    return rest[:end]


def test_past_tense_flag_toggle():
    assert memory_history.PAST_TENSE_NOTES_ENV == "COMPANION_PAST_TENSE_NOTES"
    with hint_env(None):
        assert not memory_history.past_tense_notes_enabled()
    for off in ("", "0", "false", "False", "yes", "on", "  YES  ", "правда"):
        with hint_env(None, past=off):
            assert not memory_history.past_tense_notes_enabled(), off
    for on in ("1", "true", "True", "  TRUE  "):
        with hint_env(None, past=on):
            assert memory_history.past_tense_notes_enabled(), on
    print("past tense flag ok")


def test_past_tense_notes_off_matches_old_strings():
    """Flag off: the same lines as without it. Under an hour, and from an hour on."""
    short = pose_history(timedelta(minutes=59))
    exact = pose_history(timedelta(hours=1))
    long = pose_history(timedelta(hours=2))
    empty = [stamped("user", "я тут", NOW)]
    expected_short = composed_soft_note(False, past=False)
    expected_long = composed_soft_note(True, past=False)
    assert "Do not switch past and present" in expected_short
    assert "write in the tense of the previous replies" in expected_short
    assert memory_history.SOFT_HERE_LABEL + " " + POSE_REPLY in expected_short
    assert memory_history.SOFT_GAP_LINE == (
        "Time has passed since the previous reply; the scene may have moved on naturally."
    )
    assert expected_long.startswith(memory_history.SOFT_GAP_LINE)
    assert memory_history.SOFT_HERE_LABEL not in expected_long
    with hint_env("0", soft="1"):
        unset_short = memory.build_variety_note(short, history=short, now=NOW)
        unset_exact = memory.build_variety_note(exact, history=exact, now=NOW)
        unset_long = memory.build_variety_note(long, history=long, now=NOW)
        assert memory.build_variety_note(empty, history=empty, now=NOW) == ""
    assert unset_short == expected_short
    assert unset_exact == expected_long
    assert unset_long == expected_long
    assert "Я лежу" in unset_short
    assert "Where you are now:" in unset_short
    for off in ("", "0", "false", "yes", "  on  "):
        with hint_env("0", soft="1", past=off):
            assert memory.build_variety_note(short, history=short, now=NOW) == unset_short
            assert memory.build_variety_note(exact, history=exact, now=NOW) == unset_exact
            assert memory.build_variety_note(long, history=long, now=NOW) == unset_long
    # The old note reads neither the pause nor the new flag.
    history = sample_history()
    with hint_env(None, past="1"):
        assert memory.build_variety_note(history) == expected_note(OPENINGS, PHRASES)
    with hint_env("0", past="true"):
        assert memory.build_variety_note(history, history=history, now=NOW) == ""
    print("past tense off ok")


def test_past_tense_notes_on_short_and_long_gap():
    """Flag on: the past tense instead of "write as before", at both pause thresholds."""
    short = pose_history(timedelta(minutes=59))
    exact = pose_history(timedelta(hours=1))
    long = pose_history(timedelta(hours=2))
    fresh = pose_history(timedelta(minutes=2), reply=LONG_REPLY)
    asked = []
    when = NOW - timedelta(minutes=20)
    for index, text in enumerate((
        "Альфа браво говорит спокойно?..",
        "Гамма дельта уточняет тихо?!",
        "Оскар папа ждёт ответа?»",
    )):
        asked.append(stamped("user", f"ход {index}", when))
        asked.append(stamped("assistant", text, when))
    asked.append(stamped("user", "я тут", NOW))
    phrases = [
        user("раз"),
        assistant(phrase_reply(0, lone="одинокая редкая примета")),
        user("два"),
        assistant(phrase_reply(1)),
    ]
    with hint_env("0", soft="1"):
        old_short = memory.build_variety_note(short, history=short, now=NOW)
        old_exact = memory.build_variety_note(exact, history=exact, now=NOW)
        old_phrases = memory.build_variety_note(phrases)
        old_asked = memory.build_variety_note(asked, history=asked, now=NOW)
    with hint_env("0", soft="1", past="1"):
        assert memory_history.past_tense_notes_enabled()
        new_short = memory.build_variety_note(short, history=short, now=NOW)
        new_exact = memory.build_variety_note(exact, history=exact, now=NOW)
        new_long = memory.build_variety_note(long, history=long, now=NOW)
        new_fresh = memory.build_variety_note(fresh, history=fresh, now=NOW)
        new_phrases = memory.build_variety_note(phrases)
        new_asked = memory.build_variety_note(asked, history=asked, now=NOW)
        assert memory.build_variety_note([user("один")]) == ""
    with hint_env("0", soft="true", past="  TRUE  "):
        assert memory.build_variety_note(short, history=short, now=NOW) == new_short
        assert memory.build_variety_note(exact, history=exact, now=NOW) == new_exact

    assert new_short == composed_soft_note(False, past=True)
    assert new_exact == composed_soft_note(True, past=True)
    assert new_long == new_exact
    assert new_short != old_short
    assert new_exact != old_exact

    for note in (new_short, new_exact, new_fresh, new_phrases, new_asked):
        assert "Do not switch past and present" not in note
        assert "write in the tense of the previous replies" not in note
        assert "Write your own actions in the past tense" in note
        assert "«I was lying down»" in note
        assert "«I spent»" in note
        assert "whatever tense the previous replies used" in note
        assert "first person" in note
        assert "Change the wording and rhythm" in note
        assert "спокойн" not in note
        assert "сдержан" not in note

    assert "Name that pose and place in the past tense" in new_short
    assert "«I was sitting»" in new_short
    assert "not the present" in new_short
    assert "(let go, went with them, sat nearby)" in new_short
    assert "sit nearby" not in new_short
    assert "only if their new message does not change the situation" in new_short
    assert "do not open the reply with a new setting" in new_short
    assert "Where you were: " + POSE_REPLY in new_short
    assert "Where you are now:" not in new_short
    assert memory_history.SOFT_GAP_LINE not in new_short
    assert "when I heard you" not in new_short

    assert new_exact.startswith(memory_history.SOFT_GAP_LINE_PAST)
    assert "Time has passed since the previous reply; the scene may have moved on naturally." in new_exact
    assert "«I was lying there when I heard you»" in new_exact
    assert "where you were lying or standing when you heard them" in new_exact
    assert "Start with the reaction or the action" in new_exact
    assert "what you felt and what you did" in new_exact
    assert "Where you were:" not in new_exact
    assert "Where you are now:" not in new_exact
    assert POSE_REPLY not in new_exact
    assert "Name that pose and place in the past tense" not in new_exact
    assert "sit nearby" not in new_exact

    # The tail is still the end of the reply, not the opening. The tail label is in the past tense.
    assert LONG_ENDING in new_fresh
    assert LONG_OPENING not in new_fresh
    assert "Where you were: " in new_fresh
    assert "Where you are now:" not in new_fresh
    assert new_fresh.rfind(LONG_ENDING) > new_fresh.rfind("Where you were:")

    # Repeated phrases and the ban on a question stay where they are; only the lines change.
    assert middle_after_vary(
        old_phrases, memory_history.SOFT_VARY_LINE, memory_history.SOFT_HERE_LABEL
    ) == middle_after_vary(
        new_phrases, memory_history.SOFT_VARY_LINE_PAST, memory_history.SOFT_HERE_LABEL_PAST
    )
    assert avoid_phrases(new_phrases) == avoid_phrases(old_phrases)
    assert ITALIC_PHRASE in avoid_phrases(new_phrases)
    assert "do not end with a question" not in new_phrases
    assert middle_after_vary(
        old_asked, memory_history.SOFT_VARY_LINE, memory_history.SOFT_HERE_LABEL
    ) == middle_after_vary(
        new_asked, memory_history.SOFT_VARY_LINE_PAST, memory_history.SOFT_HERE_LABEL_PAST
    )
    assert memory_history.SOFT_QUESTION_LINE in new_asked
    assert new_asked.endswith(memory_history.SOFT_QUESTION_LINE) or (
        "Where you were:" in new_asked and new_asked.rfind("Where you were:") > new_asked.rfind(
            memory_history.SOFT_QUESTION_LINE
        )
    )
    print("past tense on ok")


UNCONDITIONAL_KEEP = (
    "ровно с той позы",
    "Продолжай сцену ровно",
    "Позу меняй только внутри",
)


def test_glued_emoji_word_stays_split():
    """A heart between letters does not glue the word. That was already required by the first cleanup."""
    assert memory.strip_assistant_emoji("говорю💕и") == "говорю и"
    assert "говорюи" not in memory.strip_assistant_emoji("говорю💕и")
    print("glued emoji ok")


def test_soft_scene_branches():
    """Three branches: hold, let go because of an hour, follow his words.

    The check is the branch, not the note's exact text. keep and follow
    currently return the same sentence: it already states both rules, and
    separate bytes would change the request. There is no unconditional
    "always hold the pose".
    """
    rows = (
        (20, "я тут", memory_history.SCENE_KEEP),
        (59, "просто сижу рядом", memory_history.SCENE_KEEP),
        (20, "как ты", memory_history.SCENE_KEEP),
        (20, "поясница", memory_history.SCENE_KEEP),
        (60, "я тут", memory_history.SCENE_RELEASE),
        (120, "я тут", memory_history.SCENE_RELEASE),
        (180, "я занят и встаю", memory_history.SCENE_RELEASE),
        (20, "я занят", memory_history.SCENE_FOLLOW),
        (20, "Я занята", memory_history.SCENE_FOLLOW),
        (20, "встаю", memory_history.SCENE_FOLLOW),
        (20, "я ухожу", memory_history.SCENE_FOLLOW),
        (20, "работаю", memory_history.SCENE_FOLLOW),
        (20, "иду на кухню", memory_history.SCENE_FOLLOW),
        (20, "пошёл спать", memory_history.SCENE_FOLLOW),
        (20, "я иду домой", memory_history.SCENE_FOLLOW),
    )
    for past in (None, "1"):
        with hint_env("0", soft="1", past=past):
            answers = set()
            for minutes, text, branch in rows:
                history = pose_history(timedelta(minutes=minutes))
                history[-1] = stamped("user", text, NOW)
                got = memory_history.select_soft_scene_branch(history, now=NOW)
                assert got == branch, (past, minutes, text, got)
                answers.add(got)
                plan = memory_history._soft_scene_plan(history, now=NOW)
                assert plan[0] == branch
                note = memory.build_variety_note(history, history=history, now=NOW)
                assert note.startswith(plan[1] + " ")
                for bad in UNCONDITIONAL_KEEP:
                    assert bad not in note, (branch, bad)
                if branch == memory_history.SCENE_RELEASE:
                    assert plan[2] is False
                    assert plan[4] not in note
                else:
                    assert plan[2] is True
                    assert (plan[4] + " ") in note
            assert answers == {
                memory_history.SCENE_KEEP,
                memory_history.SCENE_RELEASE,
                memory_history.SCENE_FOLLOW,
            }
            keep_h = pose_history(timedelta(minutes=20))
            follow_h = pose_history(timedelta(minutes=20))
            follow_h[-1] = stamped("user", "я занят", NOW)
            release_h = pose_history(timedelta(hours=2))
            triple = [
                memory_history.select_soft_scene_branch(keep_h, now=NOW),
                memory_history.select_soft_scene_branch(release_h, now=NOW),
                memory_history.select_soft_scene_branch(follow_h, now=NOW),
            ]
            assert triple == [
                memory_history.SCENE_KEEP,
                memory_history.SCENE_RELEASE,
                memory_history.SCENE_FOLLOW,
            ]
            past_on = past == "1"
            keep_note = memory.build_variety_note(keep_h, history=keep_h, now=NOW)
            follow_note = memory.build_variety_note(follow_h, history=follow_h, now=NOW)
            release_note = memory.build_variety_note(
                release_h, history=release_h, now=NOW
            )
            assert keep_note == follow_note
            assert keep_note == composed_soft_note(False, past=past_on)
            assert release_note == composed_soft_note(True, past=past_on)
            assert release_note != keep_note
    print("scene branches ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    with hint_env(None):
        test_extraction_uses_last_three_replies_only()
        test_stock_phrase_must_recur_in_two_replies()
        test_note_needs_two_openings_and_ignores_non_replies()
        test_toggle()
        test_openings_quote_stripped_assistant_text()
        test_note_is_last_tail_and_prefix_stays_put()
        test_soft_off_keeps_old_note()
        test_soft_on_replaces_note_and_names_phrases()
        test_soft_question_rule()
        test_soft_scene_tail_skips_long_gap()
        test_soft_note_placement_and_stripped_tail()
        test_past_tense_flag_toggle()
        test_past_tense_notes_off_matches_old_strings()
        test_past_tense_notes_on_short_and_long_gap()
        test_glued_emoji_word_stays_split()
        test_soft_scene_branches()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
