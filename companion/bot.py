import os
import re
import sys
import asyncio
import base64
import logging
import time
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.enums import ChatAction, ParseMode

from . import memory
from .memory import load_dotenv
from .memory_common import REPO_ROOT

load_dotenv(os.path.join(REPO_ROOT, ".env"))

REQUIRED_ENV = ("TELEGRAM_TOKEN", "XAI_API_KEY", "ALLOWED_USER_ID")
# Telegram clears the "typing…" status after about 5 seconds.
TYPING_INTERVAL = 4
# Same phrase as a text-turn failure. History must not be left torn.
TURN_ERROR_REPLY = "Something went wrong. Try again in a little while."
# How many images from one turn go to the model. The rest of the album is not downloaded.
MAX_IMAGES_PER_TURN = 4
# xAI docs: at most 20 MiB, formats jpg/jpeg and png.
XAI_MAX_IMAGE_BYTES = 20 * 1024 * 1024
# Largest Telegram variant that is still not the full-screen original.
PHOTO_TARGET_LONG_SIDE = 1280
# Shorter than this is a preview. Skip it when a larger frame exists and fits the limit.
PHOTO_MIN_USEFUL_LONG_SIDE = 320
# An album arrives as a burst of separate updates. Wait for silence and reply once.
ALBUM_DEBOUNCE_SECONDS = 0.8
# How many characters of a photo description stay in history. Past that, cut at a sentence or word boundary.
IMAGE_MEMORY_MAX_CHARS = 320
# An empty reply, after the service line is stripped, is not sent to the chat.
IMAGE_EMPTY_REPLY = "I see."
# Only at the end of a photo request, and only when COMPANION_IMAGE_MEMORY is on. The request prefix stays the same.
IMAGE_MEMORY_NOTE = (
    "At the very end of the reply, add one service line and no other service text:\n"
    "[[mem]]what is visible in the photo[[/mem]]\n"
    "One or two sentences, only what is actually visible, with no guesses. "
    "Name what is visible in ordinary words. Several frames are one description; you may number them. "
    "Write that description in the language of the character card and the user. "
    "Do not mention the brackets themselves in the reply."
)
_MEM_PAIR = re.compile(r"\[\[mem\]\](.*?)\[\[/mem\]\]", re.IGNORECASE | re.DOTALL)
_MEM_DANGLING = re.compile(r"\[\[/?mem", re.IGNORECASE)
_JPEG_MIMES = frozenset({"image/jpeg", "image/jpg", "image/pjpeg"})
_PNG_MIMES = frozenset({"image/png"})
_DOCUMENT_IMAGE_MIMES = _JPEG_MIMES | _PNG_MIMES
# (user_id, media_group_id) -> album parts. Process memory only.
_album_buckets = {}

dp = Dispatcher()
bot = None
_user_locks = {}


_ID_SPLIT = re.compile(r"[\s,;]+")
# Values copied from .env.example. They are not a token, a key, or an owner id.
_SAMPLE_PLACEHOLDERS = {
    "TELEGRAM_TOKEN": "your_token_here",
    "XAI_API_KEY": "your_key_here",
    "ALLOWED_USER_ID": "123456789",
}


def _env_value(name):
    return (os.getenv(name) or "").strip()


def _is_sample(name, value):
    return value == _SAMPLE_PLACEHOLDERS.get(name)


def _parse_user_id(token, source):
    if not isinstance(token, str) or not token.isdigit():
        raise ValueError(f"{source} must be an integer Telegram user id.")
    value = int(token)
    if value <= 0:
        raise ValueError(f"{source} must be an integer Telegram user id.")
    return value


def allowed_user_ids():
    """Owner ids from ALLOWED_USER_ID and COMPANION_ALLOWED_USER_IDS.

    The allowlist cannot be turned off. A bad token is an error, not a skip.
    """
    found = []
    single = _env_value("ALLOWED_USER_ID")
    if single and not _is_sample("ALLOWED_USER_ID", single):
        found.append(_parse_user_id(single, "ALLOWED_USER_ID"))
    raw = _env_value("COMPANION_ALLOWED_USER_IDS")
    if raw:
        for part in _ID_SPLIT.split(raw):
            if part:
                found.append(_parse_user_id(part, "COMPANION_ALLOWED_USER_IDS"))
    return frozenset(found)


def require_env():
    """Stops startup when required settings or the owner allowlist are missing.

    Empty values and the three sample placeholders in .env.example are the same
    failure: the bot exits and names the lines that still need real values.
    """
    problems = []
    for name in ("TELEGRAM_TOKEN", "XAI_API_KEY"):
        value = _env_value(name)
        if not value or _is_sample(name, value):
            problems.append(name)
    single = _env_value("ALLOWED_USER_ID")
    extra = _env_value("COMPANION_ALLOWED_USER_IDS")
    if ((not single) or _is_sample("ALLOWED_USER_ID", single)) and not extra:
        problems.append("ALLOWED_USER_ID")
    if problems:
        print(
            "Error: fill the 3 required lines in .env: "
            "TELEGRAM_TOKEN, XAI_API_KEY, and ALLOWED_USER_ID.\n"
            "Still missing or still the sample placeholder: "
            + ", ".join(problems)
            + ".\nReplace your_token_here, your_key_here, and 123456789 "
            "with your own values, then restart the bot. "
            "COMPANION_ALLOWED_USER_IDS may list more owner ids. "
            "The bot never answers anyone else.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    try:
        ids = allowed_user_ids()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    if not ids:
        print(
            "Error: ALLOWED_USER_ID must be an integer (Telegram user id).",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _is_allowed(user_id):
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        return False
    try:
        allowed = allowed_user_ids()
    except ValueError:
        return False
    return user_id in allowed


def _sender_id(message):
    user = getattr(message, "from_user", None)
    if user is None:
        return None
    return getattr(user, "id", None)


def _private_chat(message):
    chat = getattr(message, "chat", None)
    chat_type = getattr(chat, "type", None)
    if chat_type is None:
        return True
    return chat_type == "private"


def _can_answer(message):
    """True only for a private chat from an id on the allowlist."""
    return _private_chat(message) and _is_allowed(_sender_id(message))


def _public_error(exc):
    return memory.redact_secrets(exc)


def _lock_for(user_id):
    """One lock per user: concurrent messages do not corrupt JSON."""
    lock = _user_locks.get(user_id)
    if lock is None:
        lock = asyncio.Lock()
        _user_locks[user_id] = lock
    return lock


async def safe_answer(message: types.Message, text: str):
    """Tries to send the message as Markdown. On failure, sends plain text."""
    try:
        await message.answer(text, parse_mode=ParseMode.MARKDOWN)
    except Exception:
        await message.answer(text)


async def _keep_typing(chat_id, stop: asyncio.Event):
    """Keeps the "typing…" status alive while the reply is generated."""
    while not stop.is_set():
        try:
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except Exception:
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=TYPING_INTERVAL)
        except asyncio.TimeoutError:
            continue


def prepare_context(user_text, retrieval_text=None):
    """History, summarization, and embeddings. Only outside the event loop.

    An unfinished commit is finished before the new turn. If the plan does not
    match the history, the new turn is still written to history and the diary
    is left untouched. A successful model reply shortens the tail. A commit
    failure is not disguised as a reply.

    COMPANION_BACKGROUND_SUMMARY is off by default: summarization stays
    here, before the model call and before the send to Telegram. When the flag
    is on, this step is skipped. The reply is built from the long history and
    the current diary, and summarization starts after the reply is sent.

    retrieval_text is only for fact and archive search. None searches by user_text,
    as before. An empty string skips search. History always stores user_text.
    """
    query = user_text if retrieval_text is None else retrieval_text
    memory.discard_reply_context_metrics()
    if memory.background_summary_enabled():
        history = memory.prepare_turn_history(user_text)
        messages = memory.build_messages(history, user_message=query)
        return history, messages

    history = memory.load_history()
    stamped = memory.stamp_message({"role": "user", "content": user_text})
    try:
        history, _busy = memory.recover_memory_commit(history)
    except memory.MemoryCommitError:
        history.append(stamped)
        memory.save_history(history)
        raise
    history.append(stamped)
    try:
        history = memory.auto_summarize(history)
    except memory.MemoryCommitError:
        raise
    memory.save_history(history)
    messages = memory.build_messages(history, user_message=query)
    return history, messages


def request_reply(history, messages, finish_reply=None):
    """Model request and writing the reply into history. Only outside the event loop.

    finish_reply, when given, receives the raw text before it is saved and before the usage line.
    It returns the text that goes to Telegram and into the assistant history.
    A normal text turn does not pass it: history is written the same way as before.
    """
    try:
        response = memory.call_with_retry(
            lambda: memory.get_client().chat.completions.create(
                model=memory.MODEL,
                messages=messages,
                temperature=0.85,
                extra_headers={"x-grok-conv-id": "companion-main"},
            )
        )
    except Exception:
        memory.discard_reply_context_metrics()
        raise
    reply = response.choices[0].message.content
    if finish_reply is None:
        memory.log_token_usage("reply", response)
        stamped = memory.stamp_message({"role": "assistant", "content": reply})
        if memory.background_summary_enabled():
            memory.append_turn_message(stamped)
        else:
            history.append(stamped)
            memory.save_history(history)
        return reply
    reply = finish_reply(reply)
    memory.log_token_usage("reply", response)
    stamped = memory.stamp_message({"role": "assistant", "content": reply})
    if memory.background_summary_enabled():
        memory.append_turn_message(stamped)
    else:
        history.append(stamped)
        memory.save_reply_history(history)
    return reply


@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    """Handler for the /start command."""
    if not _can_answer(message):
        return
    await safe_answer(message, "Hi. Write to me.")


def _positive_int(value):
    """An integer greater than zero. bool and junk become None."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _long_side(photo):
    width = _positive_int(getattr(photo, "width", None)) or 0
    height = _positive_int(getattr(photo, "height", None)) or 0
    return max(width, height)


def choose_photo_size(sizes):
    """A Telegram variant: large enough, but not the original and not over the xAI limit.

    The largest one whose long side is at most PHOTO_TARGET_LONG_SIDE.
    A preview shorter than PHOTO_MIN_USEFUL_LONG_SIDE is skipped when a larger
    frame exists within XAI_MAX_IMAGE_BYTES. If every variant is past the target, take the smallest.
    A known file_size over the limit is dropped before download.
    """
    usable = []
    for photo in sizes or []:
        file_id = getattr(photo, "file_id", None)
        if not isinstance(file_id, str) or not file_id.strip():
            continue
        file_size = _positive_int(getattr(photo, "file_size", None))
        if file_size is not None and file_size > XAI_MAX_IMAGE_BYTES:
            continue
        usable.append(photo)
    if not usable:
        return None

    def rank(photo):
        file_size = _positive_int(getattr(photo, "file_size", None)) or 0
        return (_long_side(photo), file_size)

    modest = [
        photo for photo in usable
        if 0 < _long_side(photo) <= PHOTO_TARGET_LONG_SIDE
    ]
    larger = [photo for photo in usable if _long_side(photo) > PHOTO_TARGET_LONG_SIDE]
    if modest:
        best = max(modest, key=rank)
        if _long_side(best) >= PHOTO_MIN_USEFUL_LONG_SIDE or not larger:
            return best
        return min(larger, key=rank)
    return min(usable, key=lambda photo: (_long_side(photo) or 10**12, rank(photo)[1]))


def _document_mime(message):
    document = getattr(message, "document", None)
    if document is None:
        return ""
    mime = getattr(document, "mime_type", None) or ""
    if not isinstance(mime, str):
        return ""
    return mime.split(";", 1)[0].strip().casefold()


def _photo_sizes(message):
    photo = getattr(message, "photo", None)
    if isinstance(photo, (list, tuple)) and photo:
        return list(photo)
    return []


def _image_candidate(message):
    """A photo or a jpeg/png file. webp, stickers, voice, and video are not included."""
    if _photo_sizes(message):
        return True
    return _document_mime(message) in _DOCUMENT_IMAGE_MIMES


def _sniff_image_mime(data):
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return None


def _declared_matches(declared, sniffed):
    if sniffed == "image/jpeg" and declared in _JPEG_MIMES:
        return True
    if sniffed == "image/png" and declared in _PNG_MIMES:
        return True
    return False


def _data_url(mime, data):
    subtype = "png" if mime == "image/png" else "jpeg"
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:image/{subtype};base64,{encoded}"


class _ImageRejected(Exception):
    """This frame will not go to the model. reason is a short word, with no bytes."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _message_order(message, index):
    value = getattr(message, "message_id", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return (1, index, index)
    return (0, value, index)


def _ordered_batch(messages):
    """Album order by message_id. Without an id, arrival order is kept."""
    decorated = [
        (_message_order(message, index), message)
        for index, message in enumerate(messages)
    ]
    decorated.sort(key=lambda item: item[0])
    return [message for _key, message in decorated]


def _caption_text(messages):
    parts = []
    for message in messages:
        caption = getattr(message, "caption", None)
        if isinstance(caption, str) and caption.strip():
            parts.append(caption)
    return "\n".join(parts)


def image_history_text(count, caption, description=None):
    """A history label, and a separate search string. Search does not use the label.

    description is already cleaned text of what is visible. Without it the label
    stays as before: "[photo]" or "[3 photos]". The caption is not mixed into search.
    """
    noun = "photo" if count == 1 else "photos"
    if description:
        label = f"[{noun}: {description}]" if count == 1 else f"[{count} {noun}: {description}]"
    else:
        label = f"[{noun}]" if count == 1 else f"[{count} {noun}]"
    if caption:
        return f"{label}\n{caption}", caption
    return label, ""


def limit_image_description(text, limit=IMAGE_MEMORY_MAX_CHARS):
    """Cuts the description at a sentence end or a space, not in the middle of a word.

    If it fits whole, it is kept as is. Otherwise the last sentence that still
    fits (at least a short phrase). No sentence end means the last
    space inside the limit. A single word longer than the limit is not cut: None is returned.
    """
    if not isinstance(text, str) or limit < 1:
        return None
    if len(text) <= limit:
        return text
    window = text[:limit]
    sentence_end = -1
    for index, char in enumerate(window):
        if char in ".!?…" and index >= 8:
            sentence_end = index
    if sentence_end != -1:
        cut = window[: sentence_end + 1].rstrip()
        if cut:
            return cut
    space = window.rfind(" ")
    if space >= 1:
        cut = window[:space].rstrip()
        if cut:
            return cut
    return None


def _clean_image_description(raw):
    if not isinstance(raw, str):
        return None
    text = re.sub(r"\[\[/?mem\]\]", " ", raw, flags=re.IGNORECASE)
    text = re.sub(r"\[\[/?mem", " ", text, flags=re.IGNORECASE)
    text = text.replace("[", " ").replace("]", " ")
    text = " ".join(text.split())
    if not text or not any(char.isalnum() for char in text):
        return None
    return limit_image_description(text)


def extract_image_memory(reply):
    """Separates the service description from the text a person will see.

    The first [[mem]]...[[/mem]] pair that yields a non-empty
    description is kept. Every such pair is stripped from the reply. An unclosed tail with
    [[mem or [[/mem is also stripped, so the marker does not reach the chat.
    An empty string here means there is no visible text: substituting "I see."
    is done by the photo turn, not by this parse.
    """
    if not isinstance(reply, str):
        return "", None
    chosen = None

    def pick(match):
        nonlocal chosen
        if chosen is None:
            cleaned = _clean_image_description(match.group(1))
            if cleaned:
                chosen = cleaned
        return ""

    visible = _MEM_PAIR.sub(pick, reply)
    dangling = _MEM_DANGLING.search(visible)
    if dangling:
        visible = visible[: dangling.start()]
    visible = re.sub(r"\[\[/?mem\]\]", "", visible, flags=re.IGNORECASE)
    visible = re.sub(r"\[\[/?mem", "", visible, flags=re.IGNORECASE)
    return visible.strip(), chosen


def _user_turn_stamp(history, content):
    """Timestamp of the last user turn with this text. None when there is none."""
    found = None
    if not isinstance(history, list):
        return None
    for message in history:
        if not isinstance(message, dict):
            continue
        if message.get("role") != "user":
            continue
        if message.get("content") != content:
            continue
        stamp = message.get("timestamp")
        if isinstance(stamp, str) and stamp:
            found = stamp
    return found


def _patch_user_turn(history, timestamp, old_text, new_text):
    """Changes the turn text in an already built list. Does not write to disk by itself."""
    if not isinstance(history, list) or old_text == new_text:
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
    return True


def _remember_image(history, stored, count, caption, description):
    """Appends the description onto the already saved label, if that label is still there.

    The background path rereads the file under the lock: the in-memory list may be stale.
    Without the background path, the list that is about to be written whole is edited.
    If this turn is missing, nothing is written.
    """
    updated, _query = image_history_text(count, caption, description)
    stamp = _user_turn_stamp(history, stored)
    if stamp is None:
        return False
    if memory.background_summary_enabled():
        return memory.replace_user_message_text(stamp, stored, updated)
    return _patch_user_turn(history, stamp, stored, updated)


def _apply_image_memory(history, stored, count, caption):
    """Strips the marker from the reply and, when one is found, appends the description to history."""

    def finish(reply):
        visible = ""
        try:
            visible, description = extract_image_memory(reply)
            if description and _MEM_DANGLING.search(description):
                description = None
            if description:
                saved = _remember_image(
                    history, stored, count, caption, description
                )
                if saved:
                    memory.note_image_memory_chars(len(description))
        except Exception:
            visible, _description = extract_image_memory(
                reply if isinstance(reply, str) else ""
            )
        if not isinstance(visible, str) or _MEM_DANGLING.search(visible):
            visible = ""
        if not visible:
            visible = IMAGE_EMPTY_REPLY
        return visible

    return finish


def _attach_images(messages, urls):
    """Images go only into the current request turn. History on disk is not changed."""
    target = None
    for item in reversed(messages):
        if isinstance(item, dict) and item.get("role") == "user":
            target = item
            break
    if target is None:
        raise RuntimeError("request has no user message")
    text = target.get("content")
    if not isinstance(text, str):
        text = ""
    parts = [{"type": "text", "text": text}]
    for url in urls:
        parts.append({
            "type": "image_url",
            "image_url": {"url": url},
        })
    target["content"] = parts


def _scrub_image_parts(messages):
    """Removes the data URL from the request object once the reply is in or the call has failed."""
    if not messages:
        return
    for item in messages:
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list):
            continue
        text = ""
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                value = part.get("text")
                if isinstance(value, str):
                    text = value
                break
        item["content"] = text


def _skip_image(reason):
    logger_reason = reason if isinstance(reason, str) and reason.strip() else "unsupported"
    memory.logger.warning("Image skipped: %s", logger_reason)


async def _download_telegram_bytes(file_id, declared_size):
    """Bytes stay in memory. The Telegram URL that carries the bot token is not handed out."""
    size = _positive_int(declared_size)
    if size is not None and size > XAI_MAX_IMAGE_BYTES:
        raise _ImageRejected("oversized")
    tg_file = await bot.get_file(file_id)
    remote_size = _positive_int(getattr(tg_file, "file_size", None))
    if remote_size is not None and remote_size > XAI_MAX_IMAGE_BYTES:
        raise _ImageRejected("oversized")
    path = getattr(tg_file, "file_path", None)
    if not isinstance(path, str) or not path:
        raise _ImageRejected("download")
    payload = await bot.download_file(path)
    try:
        if payload is None:
            raise _ImageRejected("download")
        data = payload.read()
    finally:
        close = getattr(payload, "close", None)
        if callable(close):
            close()
    if isinstance(data, bytearray):
        data = bytes(data)
    if not isinstance(data, bytes) or not data:
        raise _ImageRejected("unsupported")
    if len(data) > XAI_MAX_IMAGE_BYTES:
        raise _ImageRejected("oversized")
    return data


async def _load_one_image(message):
    """One frame: a data URL, or None if the frame cannot be shown to the model."""
    try:
        sizes = _photo_sizes(message)
        if sizes:
            chosen = choose_photo_size(sizes)
            if chosen is None:
                raise _ImageRejected("oversized")
            data = await _download_telegram_bytes(
                chosen.file_id,
                getattr(chosen, "file_size", None),
            )
            mime = _sniff_image_mime(data)
            if mime is None:
                raise _ImageRejected("unsupported")
        else:
            document = getattr(message, "document", None)
            declared = _document_mime(message)
            if document is None or declared not in _DOCUMENT_IMAGE_MIMES:
                raise _ImageRejected("unsupported")
            file_id = getattr(document, "file_id", None)
            if not isinstance(file_id, str) or not file_id:
                raise _ImageRejected("unsupported")
            data = await _download_telegram_bytes(
                file_id,
                getattr(document, "file_size", None),
            )
            mime = _sniff_image_mime(data)
            if not _declared_matches(declared, mime):
                raise _ImageRejected("unsupported")
        url = _data_url(mime, data)
        del data
        return url
    except asyncio.CancelledError:
        raise
    except _ImageRejected as exc:
        _skip_image(exc.reason)
        return None
    except Exception as exc:
        _skip_image(type(exc).__name__)
        return None


async def _collect_images(messages):
    """The first usable frames, up to the limit. The tail past the limit is not downloaded."""
    urls = []
    for message in messages:
        if len(urls) >= MAX_IMAGES_PER_TURN:
            break
        url = await _load_one_image(message)
        if url:
            urls.append(url)
    return urls


def _remember_album_part(message):
    key = (message.from_user.id, message.media_group_id)
    bucket = _album_buckets.get(key)
    if bucket is None:
        bucket = {"messages": [], "deadline": 0.0, "task": None}
        _album_buckets[key] = bucket
    bucket["messages"].append(message)
    bucket["deadline"] = time.monotonic() + ALBUM_DEBOUNCE_SECONDS
    task = bucket.get("task")
    if task is None or task.done():
        bucket["task"] = asyncio.create_task(_flush_album(key))


async def _flush_album(key):
    """After a short silence, takes the batch and replies once."""
    messages = None
    try:
        while True:
            bucket = _album_buckets.get(key)
            if bucket is None:
                return
            remaining = bucket["deadline"] - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
                continue
            # A part already queued must get a chance to push the deadline.
            await asyncio.sleep(0)
            bucket = _album_buckets.get(key)
            if bucket is None:
                return
            if bucket["deadline"] - time.monotonic() > 0:
                continue
            bucket = _album_buckets.pop(key, None)
            if bucket:
                messages = list(bucket["messages"])
            break
    except asyncio.CancelledError:
        _album_buckets.pop(key, None)
        raise
    if not messages:
        return
    try:
        await _run_image_turn(messages)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        print(f"Error: {type(exc).__name__}")


async def _image_turn_locked(messages):
    anchor = messages[-1]
    request = None
    urls = []
    try:
        urls = await _collect_images(messages)
        if not urls:
            await safe_answer(anchor, TURN_ERROR_REPLY)
            return
        caption = _caption_text(messages)
        stored, query = image_history_text(len(urls), caption)
        history, request = await asyncio.to_thread(prepare_context, stored, query)
        _attach_images(request, urls)
        memory.note_reply_image_count(len(urls))
        if memory.image_memory_enabled():
            request.append({"role": "system", "content": IMAGE_MEMORY_NOTE})
            editor = _apply_image_memory(history, stored, len(urls), caption)
            reply = await asyncio.to_thread(
                request_reply, history, request, editor
            )
        else:
            reply = await asyncio.to_thread(request_reply, history, request)
    except asyncio.CancelledError:
        raise
    except memory.MemoryCommitError as exc:
        await safe_answer(anchor, TURN_ERROR_REPLY)
        print(f"Error: {type(exc).__name__}", file=sys.stderr)
        return
    except Exception as exc:
        await safe_answer(anchor, TURN_ERROR_REPLY)
        print(f"Error: {type(exc).__name__}")
        return
    finally:
        _scrub_image_parts(request)
        urls.clear()
    await safe_answer(anchor, reply)
    # Same as text: the background job starts after the send, and inside the user lock.
    if memory.background_summary_enabled():
        memory.schedule_background_summary()


async def _run_image_turn(messages):
    ordered = _ordered_batch(messages)
    if not ordered:
        return
    anchor = ordered[-1]
    user = getattr(anchor, "from_user", None)
    if user is None or not _can_answer(anchor) or not memory.images_enabled():
        return
    stop_typing = asyncio.Event()
    typing_task = asyncio.create_task(_keep_typing(anchor.chat.id, stop_typing))
    try:
        async with _lock_for(user.id):
            await _image_turn_locked(ordered)
    finally:
        stop_typing.set()
        await typing_task


async def handle_images(message: types.Message):
    """A photo or jpeg/png file from the owner. An album is collected into one turn."""
    if not _can_answer(message):
        return
    if getattr(message, "media_group_id", None):
        _remember_album_part(message)
        return
    await _run_image_turn([message])


@dp.message()
async def handle_message(message: types.Message):
    """Main handler for every text message."""
    if not _can_answer(message):
        return
    if not message.text:
        # Flag off: the same immediate return as before.
        if memory.images_enabled() and _image_candidate(message):
            await handle_images(message)
        return

    stop_typing = asyncio.Event()
    typing_task = asyncio.create_task(_keep_typing(message.chat.id, stop_typing))
    try:
        async with _lock_for(_sender_id(message)):
            # LLM, encode, and archive reads block the thread, but not the event loop.
            # A prepare failure and a reply failure both get the neutral reply.
            try:
                history, messages = await asyncio.to_thread(prepare_context, message.text)
                reply = await asyncio.to_thread(request_reply, history, messages)
            except memory.MemoryCommitError as exc:
                await safe_answer(message, TURN_ERROR_REPLY)
                print(f"Error: {type(exc).__name__}", file=sys.stderr)
                return
            except Exception as exc:
                await safe_answer(message, TURN_ERROR_REPLY)
                print(f"Error: {_public_error(exc)}")
                return
            await safe_answer(message, reply)
            # The reply has already gone out. Summarization, when the flag is on, does not delay it
            # and does not hold the user lock: the next update can proceed in parallel.
            if memory.background_summary_enabled():
                memory.schedule_background_summary()
    finally:
        stop_typing.set()
        await typing_task


async def main():
    global bot
    require_env()
    try:
        memory.finish_pending_commit()
    except memory.MemoryCommitError as exc:
        print(f"Error: memory commit did not finish ({type(exc).__name__}).", file=sys.stderr)
        raise SystemExit(1)
    for name in ("aiogram", "aiogram.event", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    bot = Bot(token=os.environ["TELEGRAM_TOKEN"].strip())
    print("Bot started. Press Ctrl+C to stop.")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBot stopped.")
