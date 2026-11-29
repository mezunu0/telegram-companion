import os
import json
import re
import uuid
import asyncio
import threading
from . import memory_common as common
from . import memory_facts as facts_mod
from . import memory_archive as archive_mod
from . import memory_usage as usage_mod
from . import memory_history as history_mod



# Diary: summary.txt, summarization, length cap, background work, and commit.


class _SummaryGate:
    """One background pass at a time. State lives only in process memory.

    A new process gets a new lock. systemctl restart does not leave a permanent
    "already running": there is no lock file.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._active = False

    def try_begin(self):
        with self._lock:
            if self._active:
                return False
            self._active = True
            return True

    def end(self):
        with self._lock:
            self._active = False

    def active(self):
        with self._lock:
            return self._active


_summary_gate = _SummaryGate()
_background_tasks = set()


def diary_max_chars():
    """Positive cap on a new diary's length, or None when the cap is off.

    COMPANION_DIARY_MAX_CHARS is read when summarization runs. Unset, empty,
    0, text, a comma (12,000), nan, a fraction, a plus sign, and a negative
    value mean there is no cap. A typo does not cut the diary and does not stop the bot.
    """
    raw = os.environ.get(common.DIARY_MAX_CHARS_ENV)
    if raw is None:
        return None
    text = raw.strip()
    if common._DIARY_CAP_DIGITS.fullmatch(text) is None:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    if value <= 0:
        return None
    return value

def save_summary(text):
    """Saves the summary to data/summary.txt."""
    os.makedirs(common.DATA_DIR, exist_ok=True)
    common._atomic_write_text(common.SUMMARY_PATH, text.strip())




COMMIT_VERSION = 1


def _commit_path():
    return os.path.join(common.DATA_DIR, "memory_commit.json")


def _snapshot_dir():
    return os.path.join(common.DATA_DIR, "summary_snapshots")


def _commit_exists():
    return os.path.exists(_commit_path())


def _read_commit():
    path = _commit_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except Exception as exc:
        common.logger.warning("Memory commit file is unreadable: %s", type(exc).__name__)
        raise common.MemoryCommitError("unreadable commit")
    if not isinstance(data, dict) or data.get("version") != COMMIT_VERSION:
        common.logger.warning("Memory commit file has an unknown version")
        raise common.MemoryCommitError("unknown commit")
    return data


def _write_commit(state):
    common._atomic_write_json(_commit_path(), state)


def _delete_commit():
    try:
        os.remove(_commit_path())
    except FileNotFoundError:
        return
    except OSError as exc:
        common.logger.warning("Could not remove the memory commit file: %s", type(exc).__name__)
        raise




def snapshot_previous_diary():
    """Writes a copy of the current diary into data/summary_snapshots.

    The snapshot is not read into the request. An empty or missing diary is not copied.
    A file already stored under the same name is not overwritten. A write error
    is raised so the diary is not replaced without a copy.
    """
    if not os.path.isfile(common.SUMMARY_PATH):
        return None
    with open(common.SUMMARY_PATH, "rb") as handle:
        raw = handle.read()
    if not raw.strip():
        return None
    directory = _snapshot_dir()
    stamp = common.datetime.now().strftime("%Y%m%dT%H%M%S%f")
    index = 0
    while True:
        suffix = "" if index == 0 else f"-{index}"
        path = os.path.join(directory, f"{stamp}{suffix}.txt")
        if common._atomic_write_bytes(path, raw, exclusive=True):
            return os.path.basename(path)
        index += 1


def _plain_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def _message_key(message):
    if not isinstance(message, dict):
        return None
    return (
        message.get("role"),
        message.get("content"),
        message.get("timestamp") or "",
    )


def _same_messages(left, right):
    if len(left) != len(right):
        return False
    return all(_message_key(item) == _message_key(other) for item, other in zip(left, right))


def _starts_with_messages(haystack, prefix):
    if len(haystack) < len(prefix):
        return False
    return _same_messages(haystack[:len(prefix)], prefix)


def _history_contains_kept(disk, kept):
    """The tail is already in history: as-is, with the model reply, or with newer turns."""
    if not isinstance(disk, list) or not isinstance(kept, list):
        return False
    if _same_messages(disk, kept):
        return True
    # An empty tail is not a prefix of every history.
    if not kept:
        return False
    if (
        len(disk) == len(kept) + 1
        and _same_messages(disk[:-1], kept)
        and isinstance(disk[-1], dict)
        and disk[-1].get("role") == "assistant"
    ):
        return True
    if len(disk) > len(kept) and _same_messages(disk[:len(kept)], kept):
        return True
    return False


def _archive_month_file(month):
    return os.path.join(common.ARCHIVE_DIR, f"{month}.json")


def _read_month_messages(path):
    """The month's message list, or None when the file exists but cannot be read.

    None is not replaced with an empty list: a broken archive must not be silently overwritten.
    """
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return None
    if not isinstance(data, list):
        return None
    return data


def _batch_archived(batch_id, month):
    """The batch is already in its month file when that file has its archive_batch_id.

    A match on role and text does not count: the same text on another day is another batch.
    A broken file is not "already written": its bytes stay in quarantine.
    """
    if not batch_id or not month:
        return False
    existing = _read_month_messages(_archive_month_file(month))
    if not existing:
        return False
    return any(
        isinstance(message, dict) and message.get("archive_batch_id") == batch_id
        for message in existing
    )


def _archive_tagged(batch, month, batch_id):
    if _batch_archived(batch_id, month):
        return
    tagged = []
    for message in batch:
        item = dict(message)
        item["archive_batch_id"] = batch_id
        tagged.append(item)
    archive_mod.save_to_archive(tagged, month=month)


def _append_facts_once(fresh, ops=None):
    stored = facts_mod._coerce_stored_fact_ops(ops)
    if stored:
        facts_mod._apply_stored_fact_ops(stored, fresh)
        return
    if not fresh:
        return
    current = facts_mod.load_facts()
    if not isinstance(current, list):
        raise common.MemoryCommitError("facts not a list")
    added = facts_mod._unique_new_facts(current, fresh)
    if not added:
        return
    # A list of strings is written as before. Records on disk are not collapsed into strings:
    # with the flag off, text is appended and retired facts stay in the file.
    raw = facts_mod._read_facts_raw()
    if facts_mod._file_has_records(raw):
        facts_mod._append_strings_preserving_records(fresh)
        return
    facts_mod.save_facts(current + added)


_COMMIT_PHASES = (
    "planned",
    "snapshotted",
    "summary_saved",
    "facts_saved",
    "archive_saved",
    "history_saved",
)
_BATCH_ID_RE = re.compile(r"[0-9a-f]{32}")


def _messages_are_dicts(items):
    return isinstance(items, list) and all(isinstance(item, dict) for item in items)


def _suffix_after_snapshot(disk, batch, kept):
    """Messages appended after the snapshot, or None if this is not that snapshot.

    An empty list means history is still exactly the departing batch plus the tail.
    Comparison uses role, text, and timestamp, as _message_key does.
    """
    if not isinstance(disk, list) or not batch or not isinstance(kept, list):
        return None
    prefix = len(batch) + len(kept)
    if len(disk) < prefix:
        return None
    if not _starts_with_messages(disk, batch):
        return None
    if not _same_messages(disk[len(batch):prefix], kept):
        return None
    return list(disk[prefix:])


def _commit_history_acceptable(memory_history, batch, kept):
    """History is still this batch, already the shortened tail, the tail without the last turn,
    or the same snapshot plus turns that arrived after it.
    """
    if not isinstance(memory_history, list):
        return False
    if _history_contains_kept(memory_history, kept):
        return True
    if not batch:
        return False
    if _suffix_after_snapshot(memory_history, batch, kept) is not None:
        return True
    return (
        bool(kept)
        and len(memory_history) == len(batch) + len(kept) - 1
        and _starts_with_messages(memory_history, batch)
        and _same_messages(memory_history[len(batch):], kept[:-1])
    )


def _validate_commit(state, memory_history):
    """Check before any write. A foreign or broken plan does not touch the diary, facts, or archive."""
    if not isinstance(state, dict) or state.get("version") != COMMIT_VERSION:
        raise common.MemoryCommitError("unknown commit")
    phase = state.get("phase")
    if phase not in _COMMIT_PHASES:
        raise common.MemoryCommitError("commit phase")
    batch = state.get("archive_batch")
    kept = state.get("kept")
    if not _messages_are_dicts(batch) or not _messages_are_dicts(kept):
        raise common.MemoryCommitError("commit shape")
    summary = state.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise common.MemoryCommitError("commit summary")
    if "facts" not in state or state.get("facts") is None:
        facts = []
    else:
        facts = state.get("facts")
    if not isinstance(facts, list) or any(not isinstance(item, str) for item in facts):
        raise common.MemoryCommitError("commit facts")
    month = state.get("archive_month")
    batch_id = state.get("archive_batch_id")
    if (
        not isinstance(month, str)
        or archive_mod._ARCHIVE_MONTH_RE.fullmatch(month) is None
        or not isinstance(batch_id, str)
        or _BATCH_ID_RE.fullmatch(batch_id) is None
    ):
        raise common.MemoryCommitError("commit archive")
    if not _commit_history_acceptable(memory_history, batch, kept):
        raise common.MemoryCommitError("history diverged")
    return phase, batch, kept, summary, facts, month, batch_id


def _safe_install_kept(memory_history, batch, kept):
    """Installs the tail only when history is still this same batch.

    It matches in full, or the user's last turn is not on disk yet.
    Turns appended after the snapshot stay after the tail: the file is not replaced
    with a bare 25 messages. A different history is not overwritten.
    Returns the list that was written, or None if the file did not change.
    """
    if _history_contains_kept(memory_history, kept):
        return None
    if not batch:
        raise common.MemoryCommitError("history diverged")
    suffix = _suffix_after_snapshot(memory_history, batch, kept)
    if suffix is not None:
        if suffix:
            merged = list(kept) + suffix
            history_mod.save_history(merged)
            return merged
        history_mod.save_history(kept)
        return list(kept)
    without_last = (
        bool(kept)
        and len(memory_history) == len(batch) + len(kept) - 1
        and _starts_with_messages(memory_history, batch)
        and _same_messages(memory_history[len(batch):], kept[:-1])
    )
    if without_last:
        history_mod.save_history(kept)
        return list(kept)
    raise common.MemoryCommitError("history diverged")


def _apply_commit(memory_history):
    """Runs the commit phases. This is not an atomic write of several files.

    Repeating a phase does not call the model. The plan and history are checked before the first write.
    The archive month and archive_batch_id come from the plan, not from the clock at retry time.
    """
    state = _read_commit()
    if state is None:
        return memory_history, False
    phase, batch, kept, summary, facts, month, batch_id = _validate_commit(
        state,
        memory_history,
    )
    written = None

    if phase == "planned":
        state["snapshot"] = snapshot_previous_diary()
        state["phase"] = "snapshotted"
        _write_commit(state)
        phase = "snapshotted"

    if phase == "snapshotted":
        save_summary(summary)
        state["phase"] = "summary_saved"
        _write_commit(state)
        phase = "summary_saved"

    if phase == "summary_saved":
        _append_facts_once(facts, state.get("facts_ops"))
        state["phase"] = "facts_saved"
        _write_commit(state)
        phase = "facts_saved"

    if phase == "facts_saved":
        _archive_tagged(batch, month, batch_id)
        state["phase"] = "archive_saved"
        _write_commit(state)
        phase = "archive_saved"

    if phase == "archive_saved":
        written = _safe_install_kept(memory_history, batch, kept)
        state["phase"] = "history_saved"
        _write_commit(state)
        phase = "history_saved"

    if phase == "history_saved":
        try:
            _delete_commit()
        except OSError as exc:
            raise common.MemoryCommitError("commit cleanup") from exc
        if written is not None:
            return written, True
        if _history_contains_kept(memory_history, kept) and not _same_messages(memory_history, kept):
            return memory_history, False
        return list(kept), True

    raise common.MemoryCommitError("commit phase")


def finish_pending_commit():
    """Finishes an open commit without a new turn and without the model.

    Called when the bot starts. Several files are still written one after another;
    this is not one transaction. If the plan does not match history, no file is changed.
    """
    if not _commit_exists():
        return False
    history = history_mod.load_history()
    updated, busy = recover_memory_commit(history)
    if busy or updated is not history:
        history_mod.save_history(updated)
    return True


def recover_memory_commit(history):
    """Finishes an open commit without a new model request.

    With no commit file, returns the same list and busy=False. busy=True means
    the tail is installed and this batch does not need to be summarized again.
    """
    if not isinstance(history, list) or not _commit_exists():
        return history, False
    return _apply_commit(history)


def _safe_summary_metrics(diary_text, departed):
    """A failure while measuring sizes does not discard the model reply already received."""
    try:
        return _summary_char_metrics(diary_text, departed)
    except Exception as exc:
        common.logger.warning("Could not measure the summary: %s", type(exc).__name__)
        return None


def _summary_char_metrics(diary_text, departed):
    """Sizes for call_type=summary. Character counts, not tokens. No text."""
    stats = usage_mod._diary_char_stats(diary_text if isinstance(diary_text, str) else "")
    history_chars = 0
    history_messages = 0
    if isinstance(departed, list):
        history_messages = len(departed)
        for message in departed:
            content = message.get("content") if isinstance(message, dict) else ""
            if isinstance(content, str):
                history_chars += len(content)
    stats.update({
        "system_chars": None,
        "personality_chars": None,
        "facts_chars": None,
        "archive_chars": None,
        "history_chars": history_chars,
        "history_messages": history_messages,
        "time_note_chars": None,
        "variety_note_chars": None,
    })
    return stats


def _closed_summary_text(raw):
    """The full diary between ===SUMMARY=== and the closing marker, otherwise empty.

    No end marker means the reply was cut off. That text does not replace a full
    diary already received, and it is not trimmed to the cap.
    """
    if not isinstance(raw, str) or "===SUMMARY===" not in raw:
        return ""
    body = raw.split("===SUMMARY===", 1)[1]
    cut = None
    for marker in ("===FACTS===", "===END==="):
        idx = body.find(marker)
        if idx != -1 and (cut is None or idx < cut):
            cut = idx
    if cut is None:
        return ""
    return body[:cut].strip()


def _response_message_text(response):
    try:
        content = response.choices[0].message.content
    except Exception:
        return None
    if not isinstance(content, str):
        return None
    return content.strip()


def _shorter_diary_messages(diary, cap):
    """One request: the same diary again, in full, under cap characters."""
    system_prompt = f"""You compress a diary that is already written. You are not the companion and not the user.
You do not take part in the dialogue and you never answer the user.
Your only job is to return the same diary again, complete and shorter.

This is a full rewrite. Not an addition, not a delta, and not a list of what to drop.
Do not continue from a cut-off point, and do not send only the changed piece.

The diary is now {len(diary)} characters. It needs to fit in {cap} characters.
A character is one symbol, as in Python's len.
Do not break a sentence and do not cut the text in the middle.
If the whole diary does not fit, drop the oldest pieces from the end, as many as needed,
and return what remains as one connected diary.
Keep the ### YYYY-MM-DD line labels, the order of periods, and the meaning.
Write in the companion's first person, in the language and grammatical gender of the character card.
{common.REPLY_LANGUAGE_LINE}

Output. Only this, with no other text before or after:

===SUMMARY===
full diary text
===END==="""
    user_content = (
        f"Current diary ({len(diary)} characters). "
        f"Rewrite it in full so it fits in {cap} characters:\n"
        f"{diary}"
    )
    return system_prompt, user_content


def _request_shorter_diary(diary, cap):
    """Exactly one request, with no retries. A failure or an empty reply is an empty string."""
    system_prompt, user_content = _shorter_diary_messages(diary, cap)
    try:
        response = common.get_client().chat.completions.create(
            model=common.MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.8,
            extra_headers={"x-grok-conv-id": "companion-summary-cap"},
        )
    except Exception as exc:
        common.logger.warning(
            "Shorter diary rewrite failed, keeping the first text "
            "(%s characters, cap %s): %s: %s",
            len(diary),
            cap,
            type(exc).__name__,
            exc,
        )
        return ""

    raw = _response_message_text(response)
    rewritten = _closed_summary_text(raw) if raw else ""
    metrics = None
    if rewritten:
        try:
            metrics = usage_mod._diary_char_stats(rewritten)
        except Exception as exc:
            common.logger.warning(
                "Could not measure the shorter diary: %s",
                type(exc).__name__,
            )
    try:
        usage_mod.log_token_usage("summary_cap", response, context_chars=metrics)
    except Exception as exc:
        common.logger.warning(
            "Could not write usage for the shorter rewrite: %s",
            type(exc).__name__,
        )
    if not rewritten:
        common.logger.warning(
            "Shorter diary rewrite was empty or incomplete, keeping the first "
            "text (%s characters, cap %s)",
            len(diary),
            cap,
        )
        return ""
    return rewritten


def _enforce_diary_cap(summary_part):
    """The first full text, or a shorter full text when the cap is on.

    A second request is made only when a cap is set and the first text is longer.
    An empty, broken, or failed reply does not discard the first. A longer rewrite
    does not replace the first either. The string is not cut anywhere.
    """
    if not isinstance(summary_part, str) or not summary_part:
        return summary_part
    try:
        cap = diary_max_chars()
        if cap is None or len(summary_part) <= cap:
            return summary_part
        rewritten = _request_shorter_diary(summary_part, cap)
        if not rewritten:
            return summary_part
        chosen = rewritten if len(rewritten) < len(summary_part) else summary_part
        if len(chosen) > cap:
            common.logger.warning(
                "Diary is still longer than %s characters after the rewrite: "
                "kept %s (first %s, rewrite %s). The text was not cut.",
                cap,
                len(chosen),
                len(summary_part),
                len(rewritten),
            )
        else:
            common.logger.info(
                "Diary rewritten under the cap of %s characters: %s → %s",
                cap,
                len(summary_part),
                len(chosen),
            )
        return chosen
    except Exception as exc:
        common.logger.warning(
            "Shorter diary rewrite failed, keeping the first text "
            "(%s characters): %s: %s",
            len(summary_part),
            type(exc).__name__,
            exc,
        )
        return summary_part


_SUMMARY_SYSTEM_PROMPT = """You keep long-term memory about the user and their relationship with the companion.
You are not the companion and not the user. You do not take part in the dialogue and you never answer the user.
Your only job is to update two memory blocks and return them in the exact format below.
If the format is broken, the memory is treated as not written.

What you are given:
1) the current summary (an existing file; do not throw it away)
2) the current facts (so you do not duplicate them)
3) the dialogue tail, the live turns from now

How memory is organized:
- Active memory: the latest messages in the tail. Do not retell them in the summary; they are still live.
- The summary receives what leaves the tail.
- The summary holds about a week of conversation. Not a whole life. Not the core of the personality.
- Core, character, appearance, and who this character is are not your job. That already lives in the personality and in the facts.

Algorithm. Follow the steps strictly.

Step 1. Read the old summary in full. That is already memory. Do not erase it and write from scratch.

Step 2. From the tail, take only the piece that is leaving (what is not in the summary yet). Do not retell the latest messages.

Step 3. Write ONE new summary piece from the tail that is leaving.
It is a connected retelling of the period, not a list of turns.
Include: topics, decisions, promises, a shift in feeling, important moments.
Leave out: quotes for their own sake, a repeat of the personality core, a repeat of the facts.

Size of the new piece: 1400-1800 characters.

Step 4. Assemble the FULL summary text like this:
- the new piece on top
- under it, the old summary, unchanged in meaning (you may slightly tighten only the emptiest repeats)
Do not write the summary from scratch. Do not reorder the old pieces.

Step 5. Limit for the whole summary file: 11000-12000 characters.
If the text after step 4 is longer than 12000 characters, delete ONE oldest piece FROM THE END. Only one.
The new piece stays at the front, and the oldest leaves from the back. Do not clean the middle. Do not throw away the whole file.

Do not invent a date. The task includes a line "Today's date: YYYY-MM-DD".
A turn in the tail may have a prefix [YYYY-MM-DD HH:MM], the time of that event. Lean on it in the retelling. If there is no prefix, do not invent a date for that turn.
Put the ### line on the run date from "Today's date", not on the date of one turn.
Start each new piece with its own label line:
### YYYY-MM-DD
Then the text of the piece.

Do not record as done something that was only promised.
Do not move into the summary what is already in the personality or in the facts.
The new piece contains only what is new in this pass.

Step 6. Facts.
Write a new fact line only when all of these are true at once:
- it will still be true in a month
- it is not already in the current facts, even in other words
- it is one statement, one line
- it is about the two of them, a lasting wish, a decision, an important name, or a habit
Do not write a fact if it is a scene, a retelling of an evening, one occasion, a repeat of the summary, or you are not sure.
If there are no new facts, leave the facts block empty.

Output. Only this, with no other text before or after:

===SUMMARY===
full summary text after steps 4-5
===FACTS===
- new fact
===END===

Voice. Write the summary piece in the companion's first person: I, me, we. Follow the language and grammatical gender of the character card. Do not invent a gender the card does not use. Do not write from the user's point of view, and do not refer to the companion as someone else.
""" + common.REPLY_LANGUAGE_LINE


# Prompt tail in place of step 6, only when COMPANION_FACTS_LIFECYCLE is on.
# The diary voice at the end is the same as when the flag is off.
_LIFECYCLE_FACTS_BODY = """Each current fact has a short id. In the facts block, write operations, one per line, and nothing else.
Write each fact in the companion's first person ("I", "me", "we"), in the language of the character card. Do not assume a gender the card does not use. Do not write from the user's point of view.
Do not add a fact about a static appearance or body: height, hair, eyes, build.
That already lives in the character card. Do not delete a fact like that on your own.

ADD: new fact
Only when all of these are true at once:
- it will still be true in a month
- it is not already in the current facts, even in other words
- it is one statement
- it is about the two of them, a lasting wish, a decision, an important name, or a habit
Do not write one if it is a scene, a retelling of an evening, one occasion, a repeat of the summary, appearance, or you are not sure.

UPDATE id: new text
The same fact changed or became more precise. Take the id from the list. If it is not clear, do not touch it.

MERGE id id: one text
Only obvious repeats of the same fact. The first id stays, the others are retired.
Do not merge different facts. At least two ids are required.

RETIRE id
The tail directly contradicts the fact, or the fact is clearly out of date. If you are unsure, do not touch it.

If nothing should change, leave the facts block empty.

Output. Only this, with no other text before or after:

===SUMMARY===
full summary text after steps 4-5
===FACTS===
ADD: new fact
===END===

Voice. Write the summary piece in the companion's first person: I, me, we. Follow the language and grammatical gender of the character card. Do not write from the user's point of view.
""" + common.REPLY_LANGUAGE_LINE


def _summary_system_prompt():
    """Summarization prompt. With the flag off, this is the previous text in full."""
    if not common.facts_lifecycle_enabled():
        return _SUMMARY_SYSTEM_PROMPT
    head, marker, _tail = _SUMMARY_SYSTEM_PROMPT.partition("Step 6. Facts.\n")
    if not marker:
        return _SUMMARY_SYSTEM_PROMPT
    return head + marker + _LIFECYCLE_FACTS_BODY


def auto_summarize(history, *, reload_history=False):
    """
    When history has grown too long, updates the summary
    and adds new facts when needed.

    A commit already started is finished without a new request. The diary is still
    rewritten in full, not appended. The soft limit in the prompt does not cut the text.
    COMPANION_DIARY_MAX_CHARS, when it is a positive integer, may ask once after the
    ordinary rewrite for a shorter full text.
    Characters are not truncated.
    COMPANION_FACTS_LIFECYCLE is off by default: facts are only appended.
    When the flag is on, the same reply asks for ADD, UPDATE, MERGE, and RETIRE.

    reload_history=False is the previous path: the list that was passed in is what gets written.
    reload_history=True means the diary snapshot is already frozen in history, and the tail
    on disk is reread under the writer lock. Turns that arrived after the snapshot stay.
    """
    if _commit_exists():
        if reload_history:
            with common._memory_write_lock:
                history, busy = recover_memory_commit(history_mod.load_history())
        else:
            history, busy = recover_memory_commit(history)
        if busy:
            return history

    if len(history) < common.SUMMARIZE_THRESHOLD:
        return history

    to_summarize = history[:-common.KEEP_AFTER_SUMMARY]
    recent = history[-common.KEEP_AFTER_SUMMARY:]

    old_summary = history_mod.load_text(common.SUMMARY_PATH)
    current_facts = facts_mod.load_facts()
    today = common.datetime.now().strftime("%Y-%m-%d")

    if common.facts_lifecycle_enabled():
        system_prompt = _summary_system_prompt()
        facts_text = facts_mod._format_lifecycle_facts(facts_mod._read_facts_raw())
    else:
        system_prompt = _SUMMARY_SYSTEM_PROMPT
        facts_text = "\n".join(f"- {f}" for f in current_facts) if current_facts else "Nothing yet."

    dialogue_text = format_summary_dialogue(to_summarize)

    user_content = (
        f"Today's date: {today}\n\n"
        f"Current summary:\n{old_summary or 'Nothing yet.'}\n\n"
        f"Current facts:\n{facts_text}\n\n"
        f"Dialogue tail (what goes into the summary):\n{dialogue_text}"
    )

    try:
        response = common.call_with_retry(lambda: common.get_client().chat.completions.create(
            model=common.MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.8,
            extra_headers={"x-grok-conv-id": "companion-summary"}
        ))
        raw = response.choices[0].message.content.strip()

        summary_part = ""
        facts_part = ""

        if "===SUMMARY===" in raw and "===FACTS===" in raw:
            summary_part = raw.split("===SUMMARY===")[1].split("===FACTS===")[0].strip()
            facts_part = raw.split("===FACTS===")[1].split("===END===")[0].strip()

        if not summary_part:
            usage_mod.log_token_usage(
                "summary",
                response,
                context_chars=_safe_summary_metrics(old_summary, to_summarize),
            )
            common.logger.warning(
                "Summary was not parsed, history was not shortened, and nothing was archived"
            )
            return history

        fresh = []
        facts_ops = None
        lifecycle_counts = None
        if common.facts_lifecycle_enabled():
            fresh, facts_ops, lifecycle_counts = facts_mod._lifecycle_fact_decision(facts_part)

        metrics = _safe_summary_metrics(summary_part, to_summarize)
        if lifecycle_counts:
            if not isinstance(metrics, dict):
                metrics = {}
            metrics.update(lifecycle_counts)
        usage_mod.log_token_usage(
            "summary",
            response,
            context_chars=metrics,
        )

        if not common.facts_lifecycle_enabled():
            fresh = []
            if facts_part:
                new_facts = facts_mod._legacy_fact_lines(facts_part)
                base_facts = current_facts if isinstance(current_facts, list) else []
                fresh = facts_mod._unique_new_facts(base_facts, new_facts)

        # When the cap is on, it asks once for a shorter full text.
        # The plan stores the diary already chosen: a commit retry does not call the model.
        summary_part = _enforce_diary_cap(summary_part)

        # The plan goes to disk first, then the snapshot, diary, facts, archive, and tail.
        # A retry after a failure reads the plan and does not call the model again.
        def _commit_and_apply():
            plan = {
                "version": COMMIT_VERSION,
                "phase": "planned",
                "summary": summary_part,
                "facts": fresh,
                "archive_batch": _plain_copy(to_summarize),
                "kept": _plain_copy(recent),
                "archive_month": common.datetime.now().strftime("%Y-%m"),
                "archive_batch_id": uuid.uuid4().hex,
                "snapshot": None,
            }
            if facts_ops:
                plan["facts_ops"] = facts_ops
            _write_commit(plan)
            # The history snapshot is already in the plan. By this moment the disk
            # may hold turns that were not in the snapshot: those must not be erased.
            target = history_mod.load_history() if reload_history else history
            try:
                return _apply_commit(target)
            except common.MemoryCommitError:
                raise
            except Exception as exc:
                common.logger.warning("Could not commit memory: %s", type(exc).__name__)
                raise common.MemoryCommitError("commit failed") from exc

        if reload_history:
            with common._memory_write_lock:
                updated, busy = _commit_and_apply()
        else:
            updated, busy = _commit_and_apply()
        return updated if busy else recent

    except common.MemoryCommitError:
        raise
    except Exception as e:
        common.logger.warning("Error while updating memory: %s", e)
        return history


def prepare_turn_history(user_text):
    """Puts the user's turn into history without summarization.

    An unfinished commit is finished here the same way as before the model reply.
    When the flag is on, summarization starts after the message has been sent to Telegram.
    """
    stamped = history_mod.stamp_message({"role": "user", "content": user_text})
    with common._memory_write_lock:
        history = history_mod.load_history()
        try:
            history, _busy = recover_memory_commit(history)
        except common.MemoryCommitError:
            history.append(stamped)
            history_mod.save_history(history)
            raise
        history.append(stamped)
        history_mod.save_history(history)
        return history


def append_turn_message(message):
    """Appends a turn to the history that is on disk now.

    The list taken before background summarization must not be written back: it would
    restore messages already sent to the archive and erase turns that arrived afterward.
    """
    with common._memory_write_lock:
        history = history_mod.load_history()
        history.append(message)
        history_mod.save_history(history)
        return history


def run_background_summary():
    """One summarization pass outside the event loop.

    The message snapshot is frozen before the model request. Writing the tail
    rereads history and keeps what arrived after the snapshot.
    The pass does not schedule another run itself: if history is still
    longer than the threshold afterward, the next incoming message picks it up.
    """
    try:
        with common._memory_write_lock:
            if _commit_exists():
                common.logger.info("Background summarization started")
                recover_memory_commit(history_mod.load_history())
                common.logger.info("Background summarization finished")
                return
            current = history_mod.load_history()
            if not isinstance(current, list) or len(current) < common.SUMMARIZE_THRESHOLD:
                return
            snapshot = _plain_copy(current)
        common.logger.info(
            "Background summarization started, snapshot has %s messages",
            len(snapshot),
        )
        result = auto_summarize(snapshot, reload_history=True)
        if result is snapshot:
            common.logger.warning(
                "Background summarization failed: diary was not updated and history was not shortened"
            )
            return
        common.logger.info("Background summarization finished")
    except Exception as exc:
        common.logger.warning(
            "Background summarization failed: %s: %s",
            type(exc).__name__,
            exc,
        )


def schedule_background_summary():
    """Schedules summarization after the reply has already been sent. Does not wait for it.

    While a pass is running, a second one is not started: two writers would corrupt the files.
    After it ends, the pass does not schedule itself again. The lock is in process memory, not on disk.
    """
    if not common.background_summary_enabled():
        return None
    try:
        pending = _commit_exists()
        if pending:
            size = common.SUMMARIZE_THRESHOLD
        else:
            current = history_mod.load_history()
            size = len(current) if isinstance(current, list) else 0
    except Exception as exc:
        common.logger.warning(
            "Background summarization was not started: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None
    if not pending and size < common.SUMMARIZE_THRESHOLD:
        return None
    gate = _summary_gate
    if not gate.try_begin():
        common.logger.info("Background summarization skipped: already running")
        return None

    async def runner(bound_gate=gate):
        try:
            await asyncio.to_thread(run_background_summary)
        finally:
            bound_gate.end()

    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(runner())
    except Exception as exc:
        gate.end()
        common.logger.warning(
            "Background summarization was not started: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


async def drain_background_summary():
    """Waits for background passes that have already been scheduled."""
    tasks = [task for task in list(_background_tasks) if not task.done()]
    if tasks:
        await asyncio.gather(*tasks)


def format_summary_dialogue(messages):
    """Tail for the summary. A time label is included only when it parses."""
    lines = []
    for message in messages:
        role = message.get("role", "user") if isinstance(message, dict) else "user"
        content = message.get("content", "") if isinstance(message, dict) else ""
        stamp = history_mod.format_event_stamp(message.get("timestamp")) if isinstance(message, dict) else None
        if stamp:
            lines.append(f"[{stamp}] {role}: {content}")
        else:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)

