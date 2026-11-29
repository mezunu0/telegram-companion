import os
import json
import re
from . import memory_common as common
from . import memory_history as history_mod



# The usage_log.jsonl journal and the lengths of request parts.
def _usage_field(obj, name):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _format_token(value):
    return "null" if value is None else value


# Lengths in characters, not tokens. Only these keys go into usage.
_CHAR_METRIC_KEYS = (
    "system_chars",
    "personality_chars",
    "diary_chars",
    "facts_chars",
    "archive_chars",
    "history_chars",
    "history_messages",
    "time_note_chars",
    "variety_note_chars",
    "diary_sections",
    "diary_over_12000",
    # Image count for this reply. Not a length and not the contents.
    "image_count",
    # Length of the saved photo description, in characters. The text itself is not stored here.
    "image_memory_chars",
    # How many fact-lifecycle operations ran in this pass.
    # Only counts go into the log, not the fact text.
    "facts_added",
    "facts_updated",
    "facts_merged",
    "facts_retired",
)
# A soft mark for the log. A summary longer than this threshold is still written in full.
# The hard cap is only COMPANION_DIARY_MAX_CHARS, and only during summarization.
DIARY_CHAR_FLAG = 12000
_DIARY_SECTION_RE = re.compile(r"(?m)^###\s+\d{4}-\d{2}-\d{2}\s*$")
_reply_context_metrics = None


def _diary_char_stats(text):
    """Character count and section count of the diary. text is an already built string, not tokens."""
    body = text if isinstance(text, str) else ""
    return {
        "diary_chars": len(body),
        "diary_sections": len(_DIARY_SECTION_RE.findall(body)),
        "diary_over_12000": len(body) > DIARY_CHAR_FLAG,
    }


def _sanitize_char_metrics(metrics):
    """Keeps only numbers and the flag. Strings, paths, and hashes do not pass."""
    if not isinstance(metrics, dict):
        return None
    clean = {}
    for key in _CHAR_METRIC_KEYS:
        if key not in metrics:
            continue
        value = metrics[key]
        if key == "diary_over_12000":
            if isinstance(value, bool):
                clean[key] = value
            continue
        if value is None:
            clean[key] = None
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            clean[key] = value
    return clean


def _set_reply_context_metrics(metrics):
    global _reply_context_metrics
    _reply_context_metrics = _sanitize_char_metrics(metrics)


def _take_reply_context_metrics():
    global _reply_context_metrics
    metrics = _reply_context_metrics
    _reply_context_metrics = None
    return metrics


def discard_reply_context_metrics():
    """Clears the previous request sizes so a failure does not mix them into the next log."""
    global _reply_context_metrics
    _reply_context_metrics = None


def note_reply_image_count(count):
    """Adds the image count to the reply metrics already collected.

    Only the count reaches the log. Bytes, base64, and the caption are not passed in.
    Photos that are off, and ordinary text, do not call this function: the usage line stays the same.
    """
    metrics = _reply_context_metrics
    if not isinstance(metrics, dict):
        return
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return
    metrics["image_count"] = count


def note_image_memory_chars(count):
    """Length of the photo description already written. The description text is not passed in."""
    metrics = _reply_context_metrics
    if not isinstance(metrics, dict):
        return
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return
    metrics["image_memory_chars"] = count


def replace_user_message_text(timestamp, old_text, new_text):
    """Changes one already saved user turn, if it is still the same.

    Looks for role user, the same timestamp, and the same text. If there is no such record,
    it writes nothing and does not touch the other turns. The write is under the writer
    lock, with the same atomic history save.
    """
    if (
        not isinstance(timestamp, str)
        or not timestamp
        or not isinstance(old_text, str)
        or not isinstance(new_text, str)
        or old_text == new_text
    ):
        return False
    with common._memory_write_lock:
        history = history_mod.load_history()
        if not isinstance(history, list):
            return False
        target = None
        for message in history:
            if not isinstance(message, dict):
                continue
            if message.get("role") != "user":
                continue
            if message.get("timestamp") != timestamp:
                continue
            if message.get("content") != old_text:
                continue
            target = message
        if target is None:
            return False
        target["content"] = new_text
        history_mod.save_history(history)
        return True


def save_reply_history(history):
    """Atomically writes the already built reply history under the writer lock."""
    with common._memory_write_lock:
        history_mod.save_history(history)


def log_token_usage(call_type, response, context_chars=None):
    """One usage line in the log and in data/usage_log.jsonl. Message text is not written.

    prompt/cached/completion are the provider's numbers. The *_chars fields are lengths in characters,
    not a token estimate. A telemetry error must not fail the reply.
    """
    prompt_tokens = None
    cached_tokens = None
    completion_tokens = None
    try:
        usage = _usage_field(response, "usage")
        if usage is not None:
            prompt_tokens = _usage_field(usage, "prompt_tokens")
            completion_tokens = _usage_field(usage, "completion_tokens")
            details = _usage_field(usage, "prompt_tokens_details")
            if details is not None:
                cached_tokens = _usage_field(details, "cached_tokens")
    except Exception as exc:
        common.logger.warning("Could not read usage (%s): %s", call_type, exc)
        return

    common.logger.info(
        "usage call=%s prompt_tokens=%s cached_tokens=%s completion_tokens=%s",
        call_type,
        _format_token(prompt_tokens),
        _format_token(cached_tokens),
        _format_token(completion_tokens),
    )
    record = {
        "timestamp": common.datetime.now().isoformat(timespec="seconds"),
        "call_type": call_type,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
    }
    try:
        metrics = context_chars
        if metrics is None and call_type == "reply":
            metrics = _take_reply_context_metrics()
        clean = _sanitize_char_metrics(metrics)
        if clean:
            record.update(clean)
    except Exception as exc:
        common.logger.warning("Could not add context sizes (%s): %s", call_type, type(exc).__name__)
    try:
        with common._memory_write_lock:
            os.makedirs(os.path.dirname(common.USAGE_LOG_PATH) or ".", exist_ok=True)
            with open(common.USAGE_LOG_PATH, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        common.logger.warning("Could not write the usage log: %s", type(exc).__name__)
