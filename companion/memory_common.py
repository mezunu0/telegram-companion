import os
import json
import re
import stat
import tempfile
import asyncio
import logging
import math
import random
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)



# Paths, flags, the xAI client, embeddings, locks, and atomic writes.

logger = logging.getLogger("companion")

_SECRET_ENV_NAMES = ("TELEGRAM_TOKEN", "XAI_API_KEY", "OPENAI_API_KEY")
_TELEGRAM_TOKEN_RE = re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}")


def redact_secrets(text):
    """Hide tokens and API keys before a line is printed or logged."""
    if isinstance(text, BaseException):
        text = str(text)
    if not isinstance(text, str):
        return text
    for name in _SECRET_ENV_NAMES:
        value = os.getenv(name)
        if not isinstance(value, str):
            continue
        value = value.strip()
        if len(value) >= 16:
            text = text.replace(value, "[redacted]")
    text = _TELEGRAM_TOKEN_RE.sub("[redacted]", text)
    return _BEARER_RE.sub("Bearer [redacted]", text)


def path_is_inside(root, path):
    """True when path stays inside root after resolving symlinks."""
    root_real = os.path.realpath(root)
    file_real = os.path.realpath(path)
    try:
        return os.path.commonpath([root_real, file_real]) == root_real
    except ValueError:
        return False



def _repo_root():
    """Directory that holds prompts/, data/, and .env. This package lives inside it.

    COMPANION_ROOT points a test at a temporary copy of that layout.
    """
    override = os.environ.get("COMPANION_ROOT")
    if override is not None and override.strip():
        return os.path.abspath(override.strip())
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)


# ===== FILE PATHS =====
REPO_ROOT = _repo_root()
PROMPTS_DIR = os.path.join(REPO_ROOT, "prompts")
DATA_DIR = os.path.join(REPO_ROOT, "data")


SYSTEM_PROMPT_PATH = os.path.join(PROMPTS_DIR, "system_prompt.txt")
PERSONALITY_PATH = os.path.join(PROMPTS_DIR, "personality.txt")
SUMMARY_PATH = os.path.join(DATA_DIR, "summary.txt")
HISTORY_PATH = os.path.join(DATA_DIR, "history.json")
FACTS_PATH = os.path.join(DATA_DIR, "facts.json")
EMBEDDINGS_CACHE_PATH = os.path.join(DATA_DIR, "facts_embeddings.npy")
ARCHIVE_DIR = os.path.join(DATA_DIR, "archive")
ARCHIVE_EMBEDDINGS_PATH = os.path.join(DATA_DIR, "archive_embeddings.npy")
USAGE_LOG_PATH = os.path.join(DATA_DIR, "usage_log.jsonl")


# ===== SETTINGS =====
MODEL = "grok-4.20-0309-non-reasoning"
SUMMARIZE_THRESHOLD = 55          # message count that starts summarization
KEEP_AFTER_SUMMARY = 25          # how many recent messages to keep after a summary
# Optional BOT_TIMEZONE variable. A pause shorter than an hour is not written into the request.
DEFAULT_TIMEZONE = "UTC"
MIN_NOTICEABLE_GAP = timedelta(hours=1)
# Always part of the clock note and of the memory prompts. The character card chooses the language.
REPLY_LANGUAGE_LINE = (
    "Use the language of the character card and of the user's messages. "
    "A Russian card and Russian messages stay in Russian, including the diary and the facts."
)

_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_WEEKDAYS = (
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
)
# Larger units first. A month is 30 days, a year is 365: for the phrase, not for the calendar.
_GAP_UNITS = (
    (365 * 24 * 3600, "year", "years"),
    (30 * 24 * 3600, "month", "months"),
    (24 * 3600, "day", "days"),
    (3600, "hour", "hours"),
)


# The client and the model are created on first use, not at import.
# The bot can then start without downloading embeddings and without a key in the environment.
_client = None
_client_lock = threading.Lock()
_embedder = None
_embedder_lock = threading.Lock()
# One writer for history/summary/facts/archive/commit. Process memory only.
# RLock: the facts.json copy is taken inside a commit that already holds the lock.
_memory_write_lock = threading.RLock()
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
# intfloat/multilingual-e5-base card: quality drops without the prefixes.
# "query: " is the incoming message, "passage: " is facts and archive texts.
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
# cache_key field in the .npy. A different model or different prefixes means one recompute.
# An old cache without a key is also unusable: it was computed without prefixes.
EMBEDDING_CACHE_KEY = f"{EMBEDDING_MODEL}|{QUERY_PREFIX}|{PASSAGE_PREFIX}"


def _reject_event_loop(operation):
    """Synchronous LLM and encode calls must not run on the event loop thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"{operation} cannot run on the event loop; it would block the bot."
    )


def get_client():
    """Returns the synchronous xAI client. Call only outside the event loop."""
    _reject_event_loop("LLM request")
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            api_key = (os.getenv("XAI_API_KEY") or "").strip()
            if not api_key:
                raise RuntimeError(
                    "Environment variable XAI_API_KEY is not set."
                )
            _client = OpenAI(
                base_url="https://api.x.ai/v1",
                api_key=api_key,
            )
        return _client


# Extra attempts after the first. 2 means three calls in total.
DEFAULT_API_MAX_RETRIES = 2
DEFAULT_API_RETRY_BASE_SECONDS = 1.0
DEFAULT_API_RETRY_MAX_SECONDS = 10.0
API_MAX_RETRIES_ENV = "API_MAX_RETRIES"
API_RETRY_BASE_SECONDS_ENV = "API_RETRY_BASE_SECONDS"
API_RETRY_MAX_SECONDS_ENV = "API_RETRY_MAX_SECONDS"
BOT_TIMEZONE_ENV = "BOT_TIMEZONE"
ALLOWED_USER_IDS_ENV = "COMPANION_ALLOWED_USER_IDS"
VARIETY_HINT_ENV = "VARIETY_HINT"
VARIETY_HINT_SOFT_ENV = "VARIETY_HINT_SOFT"
STRIP_HISTORY_EMOJI_ENV = "STRIP_HISTORY_EMOJI"
# A weight of 1.0 repeats the previous recency bonus: 0.20 / 0.10 / 0.05.
# Only the bonus is multiplied, not the cosine. The 7 / 30 / 90 day thresholds stay the same.
DEFAULT_ARCHIVE_RECENCY_WEIGHT = 1.0
ARCHIVE_RECENCY_WEIGHT_ENV = "COMPANION_ARCHIVE_RECENCY_WEIGHT"
ARCHIVE_SKIP_GREETINGS_ENV = "COMPANION_ARCHIVE_SKIP_GREETINGS"
ARCHIVE_CHUNKS_ENV = "COMPANION_ARCHIVE_CHUNKS"
ARCHIVE_EVAL_CASES_ENV = "COMPANION_ARCHIVE_EVAL_CASES"
# A chunk of about 450 characters. Shorter than this, a message stays one chunk.
ARCHIVE_CHUNK_CHARS = 450
# Below this length a paragraph and a sentence end are not cut when a boundary still lies ahead.
ARCHIVE_CHUNK_MIN_CHARS = 200
_CHUNK_SENTENCE_END = frozenset(".!?…。")
# A single word in asterisks after such a boundary is a stage direction, not stress.
_STAGE_BEAT_END = frozenset(".!?…。\n")
# *action*, not **bold** and not an unclosed asterisk. A stage direction stays on one line.
_STAGE_SPAN = re.compile(r"(?<!\*)\*(?!\*)([^*\n]+)\*(?!\*)")
# Hard diary cap in characters. Empty, 0, and junk mean no cap.
DIARY_MAX_CHARS_ENV = "COMPANION_DIARY_MAX_CHARS"
# Summarization after the Telegram reply. Empty, 0, and junk mean as before, before the reply.
BACKGROUND_SUMMARY_ENV = "COMPANION_BACKGROUND_SUMMARY"
# Photos in Telegram. Empty, 0, and junk mean non-text messages are still ignored.
IMAGES_ENV = "COMPANION_IMAGES"
# A short photo description in history. By itself it does not turn photo intake on.
IMAGE_MEMORY_ENV = "COMPANION_IMAGE_MEMORY"
# Fact lifecycle in the same summarization reply. Empty, 0, and junk mean as before.
FACTS_LIFECYCLE_ENV = "COMPANION_FACTS_LIFECYCLE"
# Pinned facts are always in the request. Empty, 0, and junk mean as before.
PINNED_FACTS_ENV = "COMPANION_PINNED_FACTS"
PAST_TENSE_NOTES_ENV = "COMPANION_PAST_TENSE_NOTES"
_DIARY_CAP_DIGITS = re.compile(r"[0-9]+")

# Names for README and .env.example. kind "bool" is a boolean flag.
# "text" is the default phrase in the second column of the README table.
# New model behavior is off by default: it is entered in the table with False.
ENV_DOCS = (
    (BOT_TIMEZONE_ENV, "text", "UTC"),
    (ALLOWED_USER_IDS_ENV, "text", "not set"),
    (STRIP_HISTORY_EMOJI_ENV, "bool", True),
    (VARIETY_HINT_ENV, "bool", True),
    (VARIETY_HINT_SOFT_ENV, "bool", False),
    (PAST_TENSE_NOTES_ENV, "bool", False),
    (API_MAX_RETRIES_ENV, "text", "2"),
    (API_RETRY_BASE_SECONDS_ENV, "text", "1"),
    (API_RETRY_MAX_SECONDS_ENV, "text", "10"),
    (ARCHIVE_RECENCY_WEIGHT_ENV, "text", "1.0"),
    (ARCHIVE_SKIP_GREETINGS_ENV, "bool", False),
    (ARCHIVE_CHUNKS_ENV, "bool", False),
    (DIARY_MAX_CHARS_ENV, "text", "disabled"),
    (BACKGROUND_SUMMARY_ENV, "bool", False),
    (IMAGES_ENV, "bool", False),
    (IMAGE_MEMORY_ENV, "bool", False),
    (FACTS_LIFECYCLE_ENV, "bool", False),
    (PINNED_FACTS_ENV, "bool", False),
    (ARCHIVE_EVAL_CASES_ENV, "text", "not set"),
)


class _BoolFlag:
    __slots__ = ("name", "default_on")

    def __init__(self, name, default_on):
        self.name = name
        self.default_on = default_on


# Every boolean flag. default_on only for the old pair: no line means on.
BOOL_FLAGS = tuple(
    _BoolFlag(name, default)
    for name, kind, default in ENV_DOCS
    if kind == "bool"
)
_BOOL_BY_NAME = {flag.name: flag for flag in BOOL_FLAGS}
_FLAG_ON = frozenset({"1", "true"})
_FLAG_OFF = frozenset({"0", "false"})
LEGACY_DEFAULT_ON_FLAGS = frozenset(
    flag.name for flag in BOOL_FLAGS if flag.default_on
)


def env_flag_enabled(name):
    """The only read of a boolean flag from the environment.

    The name must be in BOOL_FLAGS. For VARIETY_HINT and STRIP_HISTORY_EMOJI
    a missing line means on; only 0 and false turn them off. For the rest a missing
    line means off; only 1 and true turn them on. yes and on are not enablers.
    Comparison uses casefold, and surrounding spaces are stripped.
    """
    flag = _BOOL_BY_NAME.get(name)
    if flag is None:
        raise KeyError(name)
    raw = os.getenv(name)
    if raw is None:
        return flag.default_on
    token = raw.strip().casefold()
    if not token:
        return flag.default_on
    if flag.default_on:
        return token not in _FLAG_OFF
    return token in _FLAG_ON


def _env_int(name, default):
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    if value < 0:
        return default
    return value


def _env_float(name, default):
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or value < 0:
        return default
    return value


def archive_recency_weight():
    """Multiplier for the recency bonus.

    Empty, non-numeric, nan, inf, and negative stay 1.0:
    a typo does not turn the bonus off and does not stop the bot.
    0 turns the bonus off. A fraction uses a dot: 0.1, not 0,1.
    """
    return _env_float(ARCHIVE_RECENCY_WEIGHT_ENV, DEFAULT_ARCHIVE_RECENCY_WEIGHT)


def _archive_bool_enabled(name):
    """The same reader as env_flag_enabled. This function does not parse the string itself.

    For table flags with no line in the environment, the answer is their default.
    A typo, yes, and on do not raise.
    """
    return env_flag_enabled(name)


def archive_skip_greetings_enabled():
    """COMPANION_ARCHIVE_SKIP_GREETINGS=1 or true. Off by default."""
    return _archive_bool_enabled(ARCHIVE_SKIP_GREETINGS_ENV)


def archive_chunks_enabled():
    """COMPANION_ARCHIVE_CHUNKS=1 or true. Off by default.

    With the flag off, search is unchanged: the first 500 characters go into the embedding,
    the first 350 into the request text, with no stage directions removed.
    """
    return _archive_bool_enabled(ARCHIVE_CHUNKS_ENV)


def background_summary_enabled():
    """COMPANION_BACKGROUND_SUMMARY=1 or true. Off by default.

    The same parse as COMPANION_ARCHIVE_CHUNKS: no variable, empty,
    0, false, and a typo keep synchronous summarization and raise nothing.
    """
    return _archive_bool_enabled(BACKGROUND_SUMMARY_ENV)


def images_enabled():
    """COMPANION_IMAGES=1 or true. Off by default.

    The same parse as COMPANION_ARCHIVE_* and COMPANION_BACKGROUND_SUMMARY:
    no variable, empty, 0, false, and a typo mean photos are ignored.
    """
    return _archive_bool_enabled(IMAGES_ENV)


def image_memory_enabled():
    """COMPANION_IMAGE_MEMORY=1 or true, and only together with COMPANION_IMAGES.

    The same parse. No variable, empty, 0, false, and a typo leave the
    old "[photo]" label in history, with no description. Photos that are off
    are not turned on by this flag.
    """
    return images_enabled() and _archive_bool_enabled(IMAGE_MEMORY_ENV)


def facts_lifecycle_enabled():
    """COMPANION_FACTS_LIFECYCLE=1 or true. Off by default.

    The same parse as COMPANION_ARCHIVE_CHUNKS and the other COMPANION_* flags:
    no variable, empty, 0, false, and a typo keep appending facts.
    An unrecognized value does not raise.
    """
    return _archive_bool_enabled(FACTS_LIFECYCLE_ENV)


def pinned_facts_enabled():
    """COMPANION_PINNED_FACTS=1 or true. Off by default.

    The same parse as the other COMPANION_* flags: no variable, empty,
    0, false, and a typo leave the request and the lifecycle as before.
    """
    return _archive_bool_enabled(PINNED_FACTS_ENV)



def _status_code(exc):
    status = getattr(exc, "status_code", None)
    if isinstance(status, bool) or not isinstance(status, int):
        return None
    return status


def _is_transient_api_error(exc):
    """A dropped connection, a timeout, 429, and 5xx responses. Client errors are not retried."""
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)):
        return True
    if not isinstance(exc, APIStatusError):
        return False
    status = _status_code(exc)
    return status is not None and (status == 429 or status >= 500)


def _header_value(headers, name):
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if getter is None:
        return None
    value = getter(name)
    if value is not None and str(value).strip():
        return value
    target = name.lower()
    try:
        pairs = list(headers.items())
    except Exception:
        return None
    for key, item in pairs:
        if str(key).lower() == target and item is not None and str(item).strip():
            return item
    return None


def _seconds_from_number(raw, divisor):
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value / divisor


def _seconds_from_http_date(raw):
    try:
        moment = parsedate_to_datetime(str(raw).strip())
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (moment - datetime.now(timezone.utc)).total_seconds()


def _retry_after_seconds(exc):
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        return None

    raw = _header_value(headers, "retry-after")
    if raw is not None:
        seconds = _seconds_from_number(raw, divisor=1)
        if seconds is not None:
            return seconds
        return _seconds_from_http_date(raw)

    raw_ms = _header_value(headers, "retry-after-ms")
    if raw_ms is None:
        return None
    return _seconds_from_number(raw_ms, divisor=1000)


def _backoff_seconds(attempt, base, cap):
    """A short pause: the base, then base*3, plus jitter, and no longer than the cap."""
    delay = base
    for _ in range(attempt):
        delay *= 3
        if delay >= cap:
            return cap
    if base > 0:
        delay += random.uniform(0.0, base * 0.25)
    if not math.isfinite(delay) or delay < 0:
        return 0.0
    if delay > cap:
        return cap
    return delay


def _retry_delay(exc, attempt, base, cap):
    hinted = _retry_after_seconds(exc)
    if hinted is None:
        return _backoff_seconds(attempt, base, cap)
    if hinted < 0:
        return 0.0
    if hinted > cap:
        return cap
    return hinted


def call_with_retry(func):
    """Retries func only on a transient xAI error. The sleep is not on the event loop.

    API_MAX_RETRIES is retries beyond the first attempt (default 2, 3 calls in total).
    The pause is read from Retry-After, otherwise base * 3^n plus jitter.
    The cap is API_RETRY_MAX_SECONDS (default 10).
    """
    retries = _env_int(API_MAX_RETRIES_ENV, DEFAULT_API_MAX_RETRIES)
    base = _env_float(API_RETRY_BASE_SECONDS_ENV, DEFAULT_API_RETRY_BASE_SECONDS)
    cap = _env_float(API_RETRY_MAX_SECONDS_ENV, DEFAULT_API_RETRY_MAX_SECONDS)
    for attempt in range(retries + 1):
        try:
            return func()
        except Exception as exc:
            if attempt >= retries or not _is_transient_api_error(exc):
                raise
            delay = _retry_delay(exc, attempt, base, cap)
            logger.warning(
                "Transient API error, retry %s of %s in %.2f s: %s: %s",
                attempt + 1,
                retries,
                delay,
                type(exc).__name__,
                exc,
            )
            _reject_event_loop("API retry")
            time.sleep(delay)


def get_embedder():
    """Lazily loads the embedding model. Call only outside the event loop."""
    _reject_event_loop("Embedding")
    global _embedder
    if _embedder is not None:
        return _embedder
    with _embedder_lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer
            print("Loading the embedding model...")
            _embedder = SentenceTransformer(EMBEDDING_MODEL)
            print("Embedding model loaded.")
        return _embedder


def _encode_query(text):
    """A query to e5. The "query: " prefix is required."""
    return get_embedder().encode([QUERY_PREFIX + text], normalize_embeddings=True)


def _encode_passages(texts):
    """Texts indexed by e5. The "passage: " prefix is required."""
    return get_embedder().encode(
        [PASSAGE_PREFIX + text for text in texts],
        normalize_embeddings=True,
    )


def _cache_is_current(data):
    """True when the .npy was computed with this model and these prefixes."""
    return isinstance(data, dict) and data.get("cache_key") == EMBEDDING_CACHE_KEY


# Fact embedding cache (so they are not recomputed every time)
_facts_cache = None
_facts_embeddings_cache = None

# Archive embedding cache. mode is "message" or "chunks": a foreign mode is not appended to.
_archive_cache = None
_archive_embeddings_cache = None
_archive_cache_mode = None
# Monthly files already read: path -> ((mtime_ns, size), messages)
_archive_files_cache = {}

# mkstemp creates a file with mode 0600. That mode clears the ACL mask,
# and ACL read for another user disappears. 0640 keeps group read.
_ATOMIC_FILE_MODE = 0o640


def _atomic_file_mode(path):
    """Mode after replacement: the previous one if it is wider than 0600, otherwise 0640.

    0644 and 0664 are not tightened. 0600 and a narrower mode become 0640.
    No file means 0640 as well.
    """
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        return _ATOMIC_FILE_MODE
    if mode & ~0o600:
        return mode
    return _ATOMIC_FILE_MODE


class _BinaryFd:
    """Writes bytes through os.write. A short write is not treated as success."""

    def __init__(self, fd):
        self._fd = fd

    def write(self, payload):
        _write_all(self._fd, payload)

    def flush(self):
        return None

    def fileno(self):
        return self._fd

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        os.close(self._fd)
        return False


def _atomic_write(path, write, *, binary=False, exclusive=False):
    """Writes to a temporary file in the same directory, fsyncs, and replaces the target.

    Until replacement the previous file is left untouched. If the write is cut off, the temporary
    file is removed. The mode is set before replacement through _atomic_file_mode:
    a new file gets 0640, and a more open old mode is kept.

    exclusive=True creates the file only when it does not exist yet: os.link does not
    overwrite what is already there. Then the function returns False, the temporary file
    is removed, and the target is unchanged. A normal write returns True.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".tmp-")
    placed = False
    try:
        if binary:
            handle_cm = _BinaryFd(fd)
        else:
            handle_cm = os.fdopen(fd, "w", encoding="utf-8")
        with handle_cm as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, _atomic_file_mode(path))
        if exclusive:
            try:
                os.link(tmp_path, path)
            except FileExistsError:
                return False
        else:
            os.replace(tmp_path, path)
        placed = True
        return True
    finally:
        if not placed or exclusive:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _atomic_write_bytes(path, payload, *, exclusive=False):
    """The same bytes that were read. exclusive means do not overwrite a file already there."""
    def write(handle):
        handle.write(payload)

    return _atomic_write(path, write, binary=True, exclusive=exclusive)


def _atomic_write_text(path, text):
    """Atomically writes text as utf-8."""
    _atomic_write(path, lambda handle: handle.write(text))


def _atomic_write_json(path, data):
    """Atomic json.dump: ensure_ascii=False, indent=2, the same as a direct dump."""
    def write(handle):
        json.dump(data, handle, ensure_ascii=False, indent=2)

    _atomic_write(path, write)


def _quarantine_corrupt_file(path):
    """Renames an unreadable file to <name>.corrupt-<timestamp>, without overwriting it."""
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    candidate = f"{path}.corrupt-{stamp}"
    index = 0
    while os.path.exists(candidate):
        index += 1
        candidate = f"{path}.corrupt-{stamp}-{index}"
    os.replace(path, candidate)
    return candidate


class MemoryCommitError(RuntimeError):
    """The memory commit did not finish. A long history is not written on top of it."""


def _write_all(fd, payload):
    """Writes the whole buffer. A short os.write is not treated as success."""
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        written = os.write(fd, view[offset:])
        if not isinstance(written, int) or written <= 0:
            raise OSError("incomplete snapshot write")
        offset += written
