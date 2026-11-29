import os
import json
import re
from datetime import timedelta
from zoneinfo import ZoneInfo
from . import memory_common as common



# History, time in the prompt, the variety note, and message assembly.



def load_text(path):
    """Reads a text file. If the file is missing, returns an empty string."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def load_history():
    """Loads dialogue history from data/history.json."""
    try:
        with open(common.HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def save_history(history):
    """Saves dialogue history to data/history.json."""
    os.makedirs(common.DATA_DIR, exist_ok=True)
    common._atomic_write_json(common.HISTORY_PATH, history)


def current_zone():
    """Time zone from BOT_TIMEZONE, or UTC if the variable is empty or invalid."""
    name = (os.getenv(common.BOT_TIMEZONE_ENV) or "").strip() or common.DEFAULT_TIMEZONE
    try:
        return ZoneInfo(name)
    except Exception:
        if name == common.DEFAULT_TIMEZONE:
            raise
        return ZoneInfo(common.DEFAULT_TIMEZONE)


def local_now(now=None):
    """Current moment in the local zone. A naive now is treated as already local."""
    zone = current_zone()
    if now is None:
        current = common.datetime.now(zone)
    else:
        current = now
    if current.tzinfo is None:
        return current.replace(tzinfo=zone)
    return current.astimezone(zone)


def parse_timestamp(value):
    """ISO timestamp from history. Missing or invalid is None. A naive value is read as local."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = common.datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=current_zone())
    return parsed


def stamp_message(message, now=None):
    """Sets timestamp on a new message if it has none. Older records are left alone."""
    if not message.get("timestamp"):
        message["timestamp"] = local_now(now).isoformat(timespec="seconds")
    return message


def format_event_stamp(value):
    """Local date and time of an event. An invalid or empty timestamp is None."""
    parsed = parse_timestamp(value)
    if parsed is None:
        return None
    return parsed.astimezone(current_zone()).strftime("%Y-%m-%d %H:%M")


def format_event_day(value):
    """Local event date, YYYY-MM-DD. An invalid timestamp is None."""
    stamp = format_event_stamp(value)
    if not stamp:
        return None
    return stamp[:10]


def format_gap(delta):
    """A phrase like '3 days have passed since the previous message', or None if the pause is shorter than an hour."""
    if not isinstance(delta, timedelta):
        return None
    seconds = int(delta.total_seconds())
    if seconds < int(common.MIN_NOTICEABLE_GAP.total_seconds()):
        return None
    for size, singular, plural in common._GAP_UNITS:
        if seconds >= size:
            amount = seconds // size
            unit = singular if amount == 1 else plural
            verb = "has" if amount == 1 else "have"
            return f"{amount} {unit} {verb} passed since the previous message"
    return None


def _previous_user_time(history):
    """Time of the previous user reply. The current one is the last message when history ends with it."""
    if not history or not isinstance(history[-1], dict) or history[-1].get("role") != "user":
        return None
    for message in reversed(history[:-1]):
        if isinstance(message, dict) and message.get("role") == "user":
            return parse_timestamp(message.get("timestamp"))
    return None


def format_local_datetime(moment):
    """'Monday, 2 November 2026, 07:15 (UTC)'."""
    label = moment.tzname() or getattr(moment.tzinfo, "key", None) or common.DEFAULT_TIMEZONE
    return (
        f"{common._WEEKDAYS[moment.weekday()]}, {moment.day} {common._MONTHS[moment.month - 1]} "
        f"{moment.year}, {moment.strftime('%H:%M')} ({label})"
    )


def build_time_note(history, now=None):
    """A short note: local date and time, and the pause when it is noticeable."""
    moment = local_now(now)
    note = f"It is {format_local_datetime(moment)}."
    previous = _previous_user_time(history)
    if previous is not None:
        gap = format_gap(moment - previous)
        if gap:
            note = note + " " + gap[:1].upper() + gap[1:] + "."
    return note + " " + common.REPLY_LANGUAGE_LINE


# Note against same-shaped replies. Only the tail of the prompt, not the system prompt.
# VARIETY_HINT=0 or false turns it off. Empty and any other value leave it on.
# VARIETY_HINT_SOFT=1 or true replaces the text: different words. Under an hour,
# pose and place stay the same only if his message does not change the situation.
# From an hour on, the pose is not held. Past and present are not switched.
# While the soft flag is off, the opening quotes and the tail below do not change.
# COMPANION_PAST_TENSE_NOTES=1 or true changes only the soft-note lines:
# actions are always past, and the pose in the note itself is past too. When
# the flag is off, those lines are left alone.
VARIETY_LOOKBACK = 3
VARIETY_OPENING_WORDS = 8
VARIETY_STOCK_LIMIT = 2
VARIETY_NOTE_PREFIX = "Your recent replies opened like this:"
VARIETY_NOTE_TAIL = (
    "Open differently and do not repeat the same sequence "
    "(action → address → voice → question → ending). "
    "Change the rhythm and length to fit the situation. "
    "Write about yourself in the first person. "
    "Reply in the language of the character card and the user's message."
)
# The soft note looks a little further and names phrases, not whole openings.
SOFT_LOOKBACK = 4
SOFT_PHRASE_LIMIT = 5
SOFT_SCENE_CHARS = 250
SOFT_QUESTION_LOOKBACK = 3
SOFT_SCENE_LINE = (
    "Keep the pose and place from the end of the previous reply only if their new "
    "message does not change the situation; then do not open the reply with a new setting. "
    "If they get up, leave, say they are busy or working, or head somewhere, "
    "the scene follows their words (let go, go with them, sit nearby). "
    "Do not open with «when you asked», «when you said», or «when you heard»."
)
# The same one-hour boundary as the "Where you are now" tail. The pose is not held after a pause.
SOFT_GAP_LINE = "Time has passed since the previous reply; the scene may have moved on naturally."
SOFT_VARY_LINE = (
    "Change the wording and rhythm. Do not start with the same first words "
    "as the recent replies. Do not switch past and present; "
    "write in the tense of the previous replies. "
    "Write about yourself in the first person. "
    "Reply in the language of the character card and the user's message."
)
SOFT_QUESTION_LINE = "This time, do not end with a question."
SOFT_AVOID_PREFIX = "This time do not repeat: "
SOFT_HERE_LABEL = "Where you are now:"
# The same slots in the note, only when COMPANION_PAST_TENSE_NOTES is on. Otherwise the lines above.
SOFT_SCENE_LINE_PAST = (
    "Keep the pose and place from the end of the previous reply only if their new "
    "message does not change the situation; then do not open the reply with a new setting. "
    "Name that pose and place in the past tense («I was lying down», «I was sitting»), not the present. "
    "If they get up, leave, say they are busy or working, or head somewhere, "
    "the scene follows their words, and write that in the past tense too "
    "(let go, went with them, sat nearby). "
    "Do not open with «when you asked», «when you said», or «when you heard»."
)
SOFT_GAP_LINE_PAST = (
    "Time has passed since the previous reply; the scene may have moved on naturally. "
    "Do not open with a line like «I was lying there when I heard you»: "
    "do not describe again where you were lying or standing when you heard them. "
    "Start with the reaction or the action: what you felt and what you did."
)
SOFT_VARY_LINE_PAST = (
    "Change the wording and rhythm. Do not start with the same first words "
    "as the recent replies. Write your own actions in the past tense "
    "(«I was lying down», «I spent»), whatever tense the previous replies used. "
    "Write about yourself in the first person. "
    "Reply in the language of the character card and the user's message."
)
SOFT_HERE_LABEL_PAST = "Where you were:"
PAST_TENSE_NOTES_ENV = common.PAST_TENSE_NOTES_ENV
# Soft-note branches. Scene text is taken only from the chosen branch.
SCENE_KEEP = "keep"
SCENE_RELEASE = "release"
SCENE_FOLLOW = "follow"
# "I'm busy", "I'm getting up", "I'm leaving", "I'm working", "I'm going". The meaning of the phrase, not a separate field.
_SITUATION_CHANGE_RE = re.compile(
    r"(?<![\w])(?:"
    r"встаю|встает|встать|встал|встала|встали|"
    r"ухожу|уходит|уходим|уйти|уйду|ушел|ушла|"
    r"занят|занята|занято|заняты|"
    r"работаю|работает|работаем|работать|"
    r"иду|идет|идем|идти|"
    r"пойду|пойдет|пошел|пошла|пойдем|"
    r"get up|getting up|stand up|standing up|stood up|"
    r"leave|leaving|left|"
    r"busy|"
    r"work|working|"
    r"go|going|went|heading"
    r")(?![\w])"
)
_SENTENCE_END_RE = re.compile(r"[.!?…\n]")
_ITALIC_RE = re.compile(
    r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)|(?<!_)_(?!_)(.+?)(?<!_)_(?!_)",
    re.DOTALL,
)
# After "?" quotes and brackets are stripped, then periods and exclamation marks.
_QUESTION_CLOSERS = frozenset(" \t\n\r\"'«»“”„()[]{}*_~…")
# Conjunctions and prepositions at the edges of an n-gram. The middle of the phrase is left alone.
_EDGE_STOPWORDS = frozenset({
    "и", "а", "но", "или", "к", "ко", "у", "в", "во", "на", "с", "со",
    "по", "за", "от", "до", "из", "о", "об", "для",
    "and", "or", "but", "to", "of", "in", "on", "at", "for", "from", "with",
    "a", "an", "the",
})
_WORD_PUNCT = ".,!?;:…\"'«»„“”()[]{}*_~`—–-#<>/\\|+="


def variety_hint_enabled():
    """The hint stays on until VARIETY_HINT is 0 or false."""
    return common.env_flag_enabled(common.VARIETY_HINT_ENV)


def variety_hint_soft_enabled():
    """VARIETY_HINT_SOFT=1 or true. Off by default.

    An enabled note replaces the previous one entirely, even if VARIETY_HINT=0.
    A missing variable, empty, 0, false, and a typo keep the old text
    and raise nothing.
    """
    return common.env_flag_enabled(common.VARIETY_HINT_SOFT_ENV)


def past_tense_notes_enabled():
    """COMPANION_PAST_TENSE_NOTES=1 or true. Off by default.

    Changes only the soft-note text. A missing variable, empty, 0, false,
    and a typo keep the previous lines and raise nothing.
    """
    return common.env_flag_enabled(PAST_TENSE_NOTES_ENV)


def _soft_wording():
    """Soft-note lines. When the flag is off, the previous constants, with no substitution."""
    if past_tense_notes_enabled():
        return (
            SOFT_SCENE_LINE_PAST,
            SOFT_GAP_LINE_PAST,
            SOFT_VARY_LINE_PAST,
            SOFT_HERE_LABEL_PAST,
        )
    return (SOFT_SCENE_LINE, SOFT_GAP_LINE, SOFT_VARY_LINE, SOFT_HERE_LABEL)


def _words(text):
    """Words of a reply. Punctuation and emoji at the edges are not separate words."""
    words = []
    if not isinstance(text, str):
        return words
    for raw in text.split():
        word = raw.strip(_WORD_PUNCT)
        while word and not word[0].isalnum():
            word = word[1:]
        while word and not word[-1].isalnum():
            word = word[:-1]
        if word:
            words.append(word)
    return words


def _assistant_texts(messages, limit):
    """Substantive assistant replies. limit is how many of the latest to keep."""
    texts = []
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        stripped = content.strip()
        if stripped:
            texts.append(stripped)
    if limit and len(texts) > limit:
        return texts[-limit:]
    return texts


def _recent_assistant_texts(messages):
    """Latest substantive replies from the history that goes into the prompt."""
    texts = _assistant_texts(messages, VARIETY_LOOKBACK)
    if len(texts) < 2:
        return []
    return texts


def reply_openings(messages):
    """First words of the latest replies. Empty if there are fewer than two such replies."""
    openings = []
    for text in _recent_assistant_texts(messages):
        words = _words(text)[:VARIETY_OPENING_WORDS]
        if words:
            openings.append(" ".join(words))
    if len(openings) < 2:
        return []
    return openings


def _trim_edges(gram):
    start = 0
    end = len(gram)
    while start < end and gram[start] in _EDGE_STOPWORDS:
        start += 1
    while end > start and gram[end - 1] in _EDGE_STOPWORDS:
        end -= 1
    return gram[start:end], start


def _overlaps(left, right):
    """Two shared words in a row: the same span, not a second candidate."""
    width = 2
    if len(left) < width or len(right) < width:
        return False
    parts = {left[i:i + width] for i in range(len(left) - width + 1)}
    return any(right[i:i + width] in parts for i in range(len(right) - width + 1))


def repeated_phrases(messages):
    """Phrases of 2–4 words that appear in at least two of the latest replies.

    Only what starts after the opening is counted: the opening is already quoted.
    No model, exact word match.
    """
    recent = _recent_assistant_texts(messages)
    if len(recent) < 2:
        return []
    stats = {}
    for reply_index, text in enumerate(recent):
        norms = [word.casefold() for word in _words(text)]
        seen = set()
        for size in range(2, 5):
            if len(norms) < size:
                continue
            for index in range(len(norms) - size + 1):
                trimmed, offset = _trim_edges(tuple(norms[index:index + size]))
                if len(trimmed) < 2 or max(len(part) for part in trimmed) < 4:
                    continue
                start = index + offset
                # The opening is already in the quote. A repeat inside one reply counts once.
                if start < VARIETY_OPENING_WORDS or trimmed in seen:
                    continue
                seen.add(trimmed)
                item = stats.get(trimmed)
                if item is None:
                    stats[trimmed] = [1, (reply_index, start)]
                else:
                    item[0] += 1
                    if (reply_index, start) < item[1]:
                        item[1] = (reply_index, start)
    candidates = [gram for gram, item in stats.items() if item[0] >= 2]
    candidates.sort(key=lambda gram: (-len(gram), -stats[gram][0], stats[gram][1], gram))
    selected = []
    for gram in candidates:
        if any(_overlaps(gram, kept) for kept in selected):
            continue
        selected.append(gram)
        if len(selected) == VARIETY_STOCK_LIMIT:
            break
    return [" ".join(gram) for gram in selected]


def build_variety_note(messages, history=None, now=None):
    """A short system note at the tail of the prompt. An empty string means do not add it.

    VARIETY_HINT_SOFT replaces the text entirely. history and now are needed
    only for that note: the pause is computed from timestamps of the original
    history, not from the cleaned tail. Without the flag those arguments are
    not read, and the note text stays the same.
    """
    if variety_hint_soft_enabled():
        source = messages if history is None else history
        return _build_soft_variety_note(messages, source, now=now)
    if not variety_hint_enabled():
        return ""
    openings = reply_openings(messages)
    if len(openings) < 2:
        return ""
    quoted = ", ".join(f"«{item}»" for item in openings)
    note = f"{VARIETY_NOTE_PREFIX} {quoted}. {VARIETY_NOTE_TAIL}"
    phrases = repeated_phrases(messages)
    if phrases:
        quoted_phrases = ", ".join(f"«{item}»" for item in phrases)
        note += f" Repeated: {quoted_phrases}."
    return note


def _iter_grams(text):
    """Pairs through quadruples of words after conjunctions are stripped from the edges."""
    norms = [word.casefold() for word in _words(text)]
    for size in range(2, 5):
        if len(norms) < size:
            continue
        for index in range(len(norms) - size + 1):
            trimmed, offset = _trim_edges(tuple(norms[index:index + size]))
            if len(trimmed) < 2 or max(len(part) for part in trimmed) < 4:
                continue
            yield trimmed, index + offset


def _first_sentence(text):
    match = _SENTENCE_END_RE.search(text)
    if match is None:
        return text
    return text[:match.start()]


def _italic_chunks(text):
    chunks = []
    for match in _ITALIC_RE.finditer(text):
        chunk = match.group(1) if match.group(1) is not None else match.group(2)
        if chunk:
            chunks.append(chunk)
    return chunks


def _focus_grams(text):
    """Phrases from the first sentence and from italics. Those are the ones we more often ask not to repeat."""
    found = set()
    for chunk in [_first_sentence(text)] + _italic_chunks(text):
        for gram, _start in _iter_grams(chunk):
            found.add(gram)
    return found


def _soft_repeated_phrases(messages):
    """Frequent phrases of 2–4 words across the last four replies, at most five.

    The whole sentence is counted, not only the tail after the opening:
    openings are not quoted separately here. At equal frequency, a phrase
    that landed in the first sentence or in italics ranks higher. Overlapping
    spans are not duplicated.
    """
    recent = _assistant_texts(messages, SOFT_LOOKBACK)
    if len(recent) < 2:
        return []
    stats = {}
    for reply_index, text in enumerate(recent):
        focus = _focus_grams(text)
        seen = set()
        for trimmed, start in _iter_grams(text):
            if trimmed in seen:
                continue
            seen.add(trimmed)
            focused = trimmed in focus
            item = stats.get(trimmed)
            if item is None:
                stats[trimmed] = [1, 1 if focused else 0, (reply_index, start)]
            else:
                item[0] += 1
                if focused:
                    item[1] += 1
                if (reply_index, start) < item[2]:
                    item[2] = (reply_index, start)
    candidates = [gram for gram, item in stats.items() if item[0] >= 2]
    candidates.sort(
        key=lambda gram: (
            -stats[gram][0],
            -stats[gram][1],
            -len(gram),
            stats[gram][2],
            gram,
        )
    )
    selected = []
    for gram in candidates:
        if any(_overlaps(gram, kept) for kept in selected):
            continue
        selected.append(gram)
        if len(selected) == SOFT_PHRASE_LIMIT:
            break
    return [" ".join(gram) for gram in selected]


def _ends_with_question(text):
    """The reply ends with a question, even if quotes or periods follow "?"."""
    if not isinstance(text, str):
        return False
    index = len(text) - 1
    while index >= 0 and text[index] in _QUESTION_CLOSERS:
        index -= 1
    while index >= 0 and text[index] in ".!":
        index -= 1
    return index >= 0 and text[index] == "?"


def _mostly_questions(messages):
    """A majority of the last three replies ended with a question.

    One reply is not enough: that does not count.
    """
    recent = _assistant_texts(messages, SOFT_QUESTION_LOOKBACK)
    if len(recent) < 2:
        return False
    questions = sum(1 for text in recent if _ends_with_question(text))
    return questions * 2 > len(recent)


def _last_message_time(history):
    """Timestamp of the last message before the current user reply.

    If history ends with a user reply, that reply is already "now" and is
    not part of the pause. If the nearest message has no timestamp, an
    earlier one is used.
    """
    if not history:
        return None
    end = len(history)
    last = history[-1]
    if isinstance(last, dict) and last.get("role") == "user":
        end -= 1
    for message in reversed(history[:end]):
        if not isinstance(message, dict):
            continue
        parsed = parse_timestamp(message.get("timestamp"))
        if parsed is not None:
            return parsed
    return None


def _scene_gap_is_long(history, now):
    """A pause of an hour or more: format_gap uses the same boundary.

    Under an hour the note holds pose and place only if his words do not
    change the situation, and it appends the end of the previous reply.
    From an hour on it does not hold the pose and does not write the
    "Where you are now" tail.
    """
    previous = _last_message_time(history)
    if previous is None:
        return False
    return format_gap(local_now(now) - previous) is not None


def _latest_user_text(history):
    """The latest user reply. An empty string if there is none."""
    for message in reversed(history or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        return ""
    return ""


def _user_changes_situation(text):
    """He is getting up, leaving, busy, working, or going somewhere."""
    if not isinstance(text, str) or not text.strip():
        return False
    folded = text.replace("ё", "е").replace("Ё", "е").casefold()
    return _SITUATION_CHANGE_RE.search(folded) is not None


def select_soft_scene_branch(history, now=None):
    """Which of the three scene branches is needed. There is no other answer.

    release — a pause of an hour or more; the pose is not held. follow —
    under an hour, but his words change the situation. keep — a short pause
    and the same situation. The hour outweighs the words: after a long pause
    this is release, even if he is busy.
    """
    if _scene_gap_is_long(history, now):
        return SCENE_RELEASE
    if _user_changes_situation(_latest_user_text(history)):
        return SCENE_FOLLOW
    return SCENE_KEEP


def _soft_scene_plan(history, now=None):
    """The scene line and the pose tail. The note takes them only from here.

    keep and follow currently share one sentence: it already says both
    "hold if the situation is the same" and "follow his words". A separate
    follow text would change the prompt. There is no unconditional sentence
    for all three branches here: release gets a different line and no pose tail.
    """
    branch = select_soft_scene_branch(history, now)
    scene_line, gap_line, vary_line, here_label = _soft_wording()
    if branch == SCENE_RELEASE:
        return branch, gap_line, False, vary_line, here_label
    if branch == SCENE_FOLLOW:
        return branch, scene_line, True, vary_line, here_label
    if branch == SCENE_KEEP:
        return branch, scene_line, True, vary_line, here_label
    raise RuntimeError(branch)


def _scene_tail(text):
    """End of the previous reply, up to 250 characters, on one line."""
    if not isinstance(text, str):
        return ""
    flat = " ".join(text.split())
    if len(flat) <= SOFT_SCENE_CHARS:
        return flat
    cut = flat[-SOFT_SCENE_CHARS:]
    space = cut.find(" ")
    if 0 < space <= 30:
        cut = cut[space + 1:]
    return cut


def _build_soft_variety_note(messages, history, now=None):
    """Different words. Under an hour the pose is held only if the situation is the same.

    Empty if there is no assistant reply yet. Phrase repeats and the
    question rule do not depend on the pause. Reply tense without the flag
    matches previous replies. COMPANION_PAST_TENSE_NOTES forces the past
    regardless of them.
    """
    texts = _assistant_texts(messages, None)
    if not texts:
        return ""
    _branch, line, include_tail, vary_line, here_label = _soft_scene_plan(history, now)
    parts = [line, vary_line]
    phrases = _soft_repeated_phrases(messages)
    if phrases:
        quoted = ", ".join(f"«{item}»" for item in phrases)
        parts.append(SOFT_AVOID_PREFIX + quoted + ".")
    if _mostly_questions(messages):
        parts.append(SOFT_QUESTION_LINE)
    if include_tail:
        tail = _scene_tail(texts[-1])
        if tail:
            parts.append(here_label + " " + tail)
    return " ".join(parts)


# Unicode 17.0 emoji-data: Emoji_Presentation and U+2764 (❤) even without U+FE0F.
# Hash, asterisk, and digits are not included: on their own they are Markdown and numbers.
_EMOJI_ALWAYS = (
    "231A-231B,23E9-23EC,23F0,23F3,25FD-25FE,2614-2615,2648-2653,267F,2693,26A1,"
    "26AA-26AB,26BD-26BE,26C4-26C5,26CE,26D4,26EA,26F2-26F3,26F5,26FA,26FD,2705,"
    "270A-270B,2728,274C,274E,2753-2755,2757,2764,2795-2797,27B0,27BF,2B1B-2B1C,"
    "2B50,2B55,1F004,1F0CF,1F18E,1F191-1F19A,1F1E6-1F1FF,1F201,1F21A,1F22F,"
    "1F232-1F236,1F238-1F23A,1F250-1F251,1F300-1F320,1F32D-1F335,1F337-1F37C,"
    "1F37E-1F393,1F3A0-1F3CA,1F3CF-1F3D3,1F3E0-1F3F0,1F3F4,1F3F8-1F43E,1F440,"
    "1F442-1F4FC,1F4FF-1F53D,1F54B-1F54E,1F550-1F567,1F57A,1F595-1F596,1F5A4,"
    "1F5FB-1F64F,1F680-1F6C5,1F6CC,1F6D0-1F6D2,1F6D5-1F6D8,1F6DC-1F6DF,"
    "1F6EB-1F6EC,1F6F4-1F6FC,1F7E0-1F7EB,1F7F0,1F90C-1F93A,1F93C-1F945,"
    "1F947-1F9FF,1FA70-1FA7C,1FA80-1FA8A,1FA8E-1FAC6,1FAC8,1FACD-1FADC,"
    "1FADF-1FAEA,1FAEF-1FAF8"
)
# Emoji without Emoji_Presentation, except #, *, digits, and U+2764.
# On their own these are text. With U+FE0F or a skin tone the sequence is already emoji.
_EMOJI_TEXT_DEFAULT = (
    "A9,AE,203C,2049,2122,2139,2194-2199,21A9-21AA,2328,23CF,23ED-23EF,23F1-23F2,"
    "23F8-23FA,24C2,25AA-25AB,25B6,25C0,25FB-25FC,2600-2604,260E,2611,2618,261D,"
    "2620,2622-2623,2626,262A,262E-262F,2638-263A,2640,2642,265F-2660,2663,"
    "2665-2666,2668,267B,267E,2692,2694-2697,2699,269B-269C,26A0,26A7,26B0-26B1,"
    "26C8,26CF,26D1,26D3,26E9,26F0-26F1,26F4,26F7-26F9,2702,2708-2709,270C-270D,"
    "270F,2712,2714,2716,271D,2721,2733-2734,2744,2747,2763,27A1,2934-2935,"
    "2B05-2B07,3030,303D,3297,3299,1F170-1F171,1F17E-1F17F,1F202,1F237,1F321,"
    "1F324-1F32C,1F336,1F37D,1F396-1F397,1F399-1F39B,1F39E-1F39F,1F3CB-1F3CE,"
    "1F3D4-1F3DF,1F3F3,1F3F5,1F3F7,1F43F,1F441,1F4FD,1F549-1F54A,1F56F-1F570,"
    "1F573-1F579,1F587,1F58A-1F58D,1F590,1F5A5,1F5A8,1F5B1-1F5B2,1F5BC,"
    "1F5C2-1F5C4,1F5D1-1F5D3,1F5DC-1F5DE,1F5E1,1F5E3,1F5E8,1F5EF,1F5F3,1F5FA,"
    "1F6CB,1F6CD-1F6CF,1F6E0-1F6E5,1F6E9,1F6F0,1F6F3"
)
_HSPACE = " \t\u00a0\u202f"


def _emoji_class(spec):
    """Builds a character class from ranges like '2764,1F495-1F497'."""
    parts = []
    for piece in spec.split(","):
        if not piece:
            continue
        if "-" in piece:
            left, right = piece.split("-")
            start, end = int(left, 16), int(right, 16)
            parts.append(chr(start) + "-" + chr(end))
        else:
            parts.append(chr(int(piece, 16)))
    return "[" + "".join(parts) + "]"


def _compile_history_emoji():
    """Emoji, skin tones, ZWJ, and selectors. #, *, and digits only inside a keycap."""
    always = _emoji_class(_EMOJI_ALWAYS)
    text = _emoji_class(_EMOJI_TEXT_DEFAULT)
    vs_any = r"[\uFE0E\uFE0F]"
    vs_emoji = r"\uFE0F"
    skin = r"[\U0001F3FB-\U0001F3FF]"
    # For presentation characters and U+2764 any selector applies: it must not be left behind.
    # For text characters, emoji includes only U+FE0F or a skin tone, not U+FE0E.
    always_tail = (
        "(?:"
        + vs_any + "(?:" + skin + vs_any + "?)?"
        + "|"
        + skin + vs_any + "?"
        + ")?"
    )
    text_tail = (
        "(?:"
        + vs_emoji + "(?:" + skin + vs_any + "?)?"
        + "|"
        + skin + vs_any + "?"
        + ")"
    )
    element = "(?:" + always + always_tail + "|" + text + text_tail + ")"
    tag = r"\U0001F3F4[\U000E0020-\U000E007E]+\U000E007F"
    keycap = r"[0-9#*]\uFE0F?\u20E3"
    sequence = element + "(?:\\u200D" + element + ")*"
    return re.compile(tag + "|" + keycap + "|" + sequence)


_EMOJI_RE = _compile_history_emoji()


def _is_hspace(char):
    return char in _HSPACE


def _is_word_char(char):
    """A letter or digit. Punctuation and _ for italics are not included."""
    return char.isalnum()


def _is_blank_line(line):
    return not line or all(_is_hspace(char) for char in line)


def _strip_emoji_line(line):
    """Removes emoji on one line and spaces that stuck only to them.

    If letters or digits remain on both sides, one space is placed between
    them: abc💕def is not glued together. Punctuation does not get a space.
    """
    spans = [match.span() for match in _EMOJI_RE.finditer(line)]
    if not spans:
        return line
    expanded = []
    for start, end in spans:
        while start > 0 and _is_hspace(line[start - 1]):
            start -= 1
        while end < len(line) and _is_hspace(line[end]):
            end += 1
        if expanded and start <= expanded[-1][1]:
            if end > expanded[-1][1]:
                expanded[-1][1] = end
        else:
            expanded.append([start, end])
    pieces = []
    cursor = 0
    for start, end in expanded:
        pieces.append(line[cursor:start])
        left = start > 0
        right = end < len(line)
        had_space = any(_is_hspace(line[index]) for index in range(start, end))
        words_touch = (
            left
            and right
            and _is_word_char(line[start - 1])
            and _is_word_char(line[end])
        )
        if left and right and (had_space or words_touch):
            pieces.append(" ")
        cursor = end
    pieces.append(line[cursor:])
    return "".join(pieces)


def strip_assistant_emoji(text):
    """Strips emoji from the previous reply's text. A string with no emoji is returned as is.

    A trailing empty line and trailing spaces after removal collapse.
    A blank line between paragraphs stays one blank line.
    A space is placed between letters or digits that met after an emoji was removed.
    """
    if not isinstance(text, str) or not text:
        return text
    if _EMOJI_RE.search(text) is None:
        return text

    cleaned = []
    skip_blank = False
    drop_leading_blanks = False
    seen_text = False
    for line in text.split("\n"):
        if _EMOJI_RE.search(line) is None:
            if _is_blank_line(line) and drop_leading_blanks and not seen_text:
                continue
            if (
                _is_blank_line(line)
                and skip_blank
                and cleaned
                and _is_blank_line(cleaned[-1])
            ):
                skip_blank = False
                continue
            skip_blank = False
            drop_leading_blanks = False
            if not _is_blank_line(line):
                seen_text = True
            cleaned.append(line)
            continue
        new_line = _strip_emoji_line(line)
        if _is_blank_line(new_line):
            if not seen_text:
                drop_leading_blanks = True
            else:
                skip_blank = True
            continue
        if drop_leading_blanks and not seen_text:
            while cleaned and _is_blank_line(cleaned[-1]):
                cleaned.pop()
        drop_leading_blanks = False
        skip_blank = False
        seen_text = True
        cleaned.append(new_line)
    while cleaned and _is_blank_line(cleaned[-1]):
        cleaned.pop()
    return "\n".join(cleaned)


def _strip_history_emoji_enabled():
    """STRIP_HISTORY_EMOJI is on by default. "0" and "false" turn it off."""
    return common.env_flag_enabled(common.STRIP_HISTORY_EMOJI_ENV)


def _for_model(message):
    """Only role and text go into the prompt. timestamp must not change the history prefix.

    Emoji on previous replies are stripped here, not in history.json: the model
    copies them from the tail. User replies are unchanged.
    """
    role = message.get("role", "user")
    content = message.get("content", "")
    if (
        role == "assistant"
        and isinstance(content, str)
        and _strip_history_emoji_enabled()
    ):
        content = strip_assistant_emoji(content)
    return {
        "role": role,
        "content": content,
    }


def build_messages(history, user_message="", now=None):
    """
    Builds the full context for the model:
    system prompt + personality + summary + relevant facts
    + the whole history since the last summarization.

    When COMPANION_PINNED_FACTS is on, active facts with pinned go in a
    separate block before the retrieved ones and do not take their slots.
    When the flag is off, that block is absent.

    The current time is a separate system note immediately before the user's
    last reply, at the end of the prompt. Right after it is a short note
    about variety. By default that is a request not to repeat openings, and
    then at least two previous replies are required. VARIETY_HINT_SOFT=1
    puts different text in the same place: change the words. Under an hour,
    hold the pose only if his words do not change the situation. From an hour
    on, the scene may have changed. Past and present are not switched.
    COMPANION_PAST_TENSE_NOTES=1 changes only this text: actions are always
    in the past. When the flag is off, the note lines stay the same. The
    system prompt, personality, diary, and history already sent do not change
    between turns.

    Emoji are stripped only from previous replies in this prompt
    (STRIP_HISTORY_EMOJI). Message order and the other texts stay the same.
    The note reads the already cleaned tail and does not put emoji back.
    """
    from . import memory_facts as facts_mod
    from . import memory_archive as archive_mod
    from . import memory_usage as usage_mod
    system = load_text(common.SYSTEM_PROMPT_PATH)
    personality = load_text(common.PERSONALITY_PATH)
    summary = load_text(common.SUMMARY_PATH)
    relevant_facts = facts_mod.get_relevant_facts(user_message)
    pinned_block = ""
    if common.pinned_facts_enabled():
        pinned_block = facts_mod.pinned_facts_block()
    relevant_archive = archive_mod.get_relevant_archive(user_message)

    full_system = system
    if personality:
        full_system += "\n\n### Personality and facts:\n" + personality
    if summary:
        full_system += "\n\n### Memory (summary):\n" + summary
    if pinned_block:
        full_system += "\n\n### " + pinned_block
    if relevant_facts:
        full_system += "\n\n### " + relevant_facts
    if relevant_archive:
        full_system += "\n\n### " + relevant_archive

    messages = [{"role": "system", "content": full_system}]
    # The tail is not in the diary or the archive yet: the archive is written
    # only together with the diary. A fixed 30 hid the middle until the length reached 55.
    outgoing = [_for_model(message) for message in history]
    note = {"role": "system", "content": build_time_note(history, now=now)}
    # The note reads the already cleaned tail and sits right after the time.
    # The soft note's pause is taken from timestamps of the original history.
    variety = build_variety_note(outgoing, history=history, now=now)
    tail = [note]
    if variety:
        tail.append({"role": "system", "content": variety})
    if outgoing and outgoing[-1]["role"] == "user":
        messages.extend(outgoing[:-1])
        messages.extend(tail)
        messages.append(outgoing[-1])
    else:
        messages.extend(outgoing)
        messages.extend(tail)
    history_chars = 0
    for message in outgoing:
        content = message.get("content")
        if isinstance(content, str):
            history_chars += len(content)
    stats = usage_mod._diary_char_stats(summary)
    usage_mod._set_reply_context_metrics({
        "system_chars": len(system or ""),
        "personality_chars": len(personality or ""),
        "facts_chars": len(relevant_facts or "") + len(pinned_block or ""),
        "archive_chars": len(relevant_archive or ""),
        "history_chars": history_chars,
        "history_messages": len(outgoing),
        "time_note_chars": len(note["content"]),
        "variety_note_chars": len(variety or ""),
        "diary_chars": stats["diary_chars"],
        "diary_sections": stats["diary_sections"],
        "diary_over_12000": stats["diary_over_12000"],
    })
    return messages

