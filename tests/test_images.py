"""Photos in Telegram only when COMPANION_IMAGES is 1 or true.

Run from the repository root: python tests/test_images.py
No network, Telegram, or live keys.
"""

import asyncio
import base64
import copy
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from types import SimpleNamespace

import numpy as np
import httpx2
from openai import BadRequestError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common
import companion.memory_diary as memory_diary
import companion.memory_usage as memory_usage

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
ENV_KEYS = (
    memory.IMAGES_ENV,
    memory.IMAGE_MEMORY_ENV,
    memory.BACKGROUND_SUMMARY_ENV,
    memory.ARCHIVE_SKIP_GREETINGS_ENV,
    memory.DIARY_MAX_CHARS_ENV,
    "ALLOWED_USER_ID",
    "XAI_API_KEY",
    "TELEGRAM_TOKEN",
)
ERROR = "Something went wrong. Try again in a little while."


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


def jpeg(marker):
    return b"\xff\xd8\xff" + marker.encode("ascii") + b"\xff\xd9"


def png(marker):
    return b"\x89PNG\r\n\x1a\n" + marker.encode("ascii")


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class FakePhoto:
    def __init__(self, file_id, width, height, file_size=None):
        self.file_id = file_id
        self.width = width
        self.height = height
        self.file_size = file_size


class FakeMessage:
    def __init__(
        self,
        text=None,
        user_id=7,
        chat_id=70,
        photo=None,
        document=None,
        caption=None,
        media_group_id=None,
        message_id=1,
        sticker=None,
        voice=None,
        video=None,
    ):
        self.text = text
        self.caption = caption
        self.from_user = SimpleNamespace(id=user_id)
        self.chat = SimpleNamespace(id=chat_id)
        self.photo = photo
        self.document = document
        self.media_group_id = media_group_id
        self.message_id = message_id
        self.sticker = sticker
        self.voice = voice
        self.video = video
        self.answers = []

    async def answer(self, text, parse_mode=None):
        self.answers.append((text, parse_mode))


class FakeBot:
    def __init__(self, files):
        self.files = files
        self.lookups = []
        self.downloads = []
        self.actions = []
        self.gate = None

    async def send_chat_action(self, chat_id, action):
        self.actions.append((chat_id, str(action)))

    async def get_file(self, file_id):
        self.lookups.append(file_id)
        spec = self.files.get(file_id)
        if spec is None:
            raise RuntimeError("no file")
        error = spec.get("lookup_error")
        if error is not None:
            raise error
        return SimpleNamespace(
            file_id=file_id,
            file_path=file_id,
            file_size=spec.get("remote_size", len(spec["data"])),
        )

    async def download_file(self, file_path, **kwargs):
        self.downloads.append(file_path)
        if self.gate is not None and not self.gate.get("used"):
            self.gate["used"] = True
            self.gate["entered"].set()
            await self.gate["release"].wait()
        spec = self.files[file_path]
        error = spec.get("download_error")
        if error is not None:
            raise error
        return io.BytesIO(spec["data"])


class FakeCompletions:
    def __init__(self, script):
        self.script = script
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        header = (kwargs.get("extra_headers") or {}).get("x-grok-conv-id")
        action = self.script.get(header, self.script.get("reply"))
        if callable(action):
            action = action(kwargs)
        if isinstance(action, BaseException):
            raise action
        message = SimpleNamespace(content=action)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(
                prompt_tokens=5,
                completion_tokens=3,
                prompt_tokens_details=SimpleNamespace(cached_tokens=1),
            ),
        )


class FakeClient:
    def __init__(self):
        self.script = {"companion-main": "вижу", "reply": "вижу"}
        self.completions_api = FakeCompletions(self.script)
        self.chat = SimpleNamespace(completions=self.completions_api)


class Recorder:
    def __init__(self, explode=False):
        self.texts = []
        self.explode = explode

    def encode(self, texts, normalize_embeddings=True):
        if self.explode:
            raise AssertionError("embeddings are not needed")
        self.texts.extend(list(texts))
        return np.ones((len(texts), 4), dtype=np.float32)


def file_entry(data, **extra):
    entry = {"data": data}
    entry.update(extra)
    return entry


def photo_sizes(file_id, data):
    return [
        FakePhoto(file_id + "-tiny", 90, 60, 80),
        FakePhoto(file_id, 800, 600, len(data)),
        FakePhoto(file_id + "-huge", 2560, 1920, 4_000_000),
    ]


def photo_message(file_id, data, caption=None, group=None, message_id=1, user_id=7, sizes=None):
    return FakeMessage(
        photo=sizes if sizes is not None else photo_sizes(file_id, data),
        caption=caption,
        media_group_id=group,
        message_id=message_id,
        user_id=user_id,
    )


def document_message(file_id, mime, caption=None, group=None, message_id=1, file_size=None):
    return FakeMessage(
        document=SimpleNamespace(file_id=file_id, mime_type=mime, file_size=file_size),
        caption=caption,
        media_group_id=group,
        message_id=message_id,
    )


def make_history(count):
    history = []
    for index in range(count):
        history.append({
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"реплика-{index}",
            "timestamp": f"2026-04-01T00:{index // 60:02d}:{index % 60:02d}+03:00",
        })
    return history


def write_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False)


def read_history():
    if not os.path.exists(memory_common.HISTORY_PATH):
        return None
    with open(memory_common.HISTORY_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def usage_rows():
    if not os.path.exists(memory_common.USAGE_LOG_PATH):
        return []
    rows = []
    with open(memory_common.USAGE_LOG_PATH, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def answer_texts(messages):
    texts = []
    for message in messages:
        for text, _mode in message.answers:
            texts.append(text)
    return texts


async def wait_until(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the condition was not met")


def image_calls(client):
    found = []
    for call in client.completions_api.calls:
        messages = call.get("messages") or []
        if messages and isinstance(messages[-1].get("content"), list):
            found.append(call)
    return found


def assert_image_request(call, text, count, prefixes):
    assert call["model"] == memory.MODEL
    assert call["temperature"] == 0.85
    assert call["extra_headers"]["x-grok-conv-id"] == "companion-main"
    messages = call["messages"]
    assert messages[0]["role"] == "system"
    assert isinstance(messages[0]["content"], str)
    last = messages[-1]
    assert last["role"] == "user"
    parts = last["content"]
    assert parts[0] == {"type": "text", "text": text}
    images = [part for part in parts if part.get("type") == "image_url"]
    assert len(images) == count
    assert len(prefixes) == count
    for part, prefix in zip(images, prefixes):
        url = part["image_url"]["url"]
        assert set(part["image_url"]) == {"url"}
        assert url.startswith(prefix)
    for item in messages[:-1]:
        assert isinstance(item.get("content"), str)


def assert_history_text(history):
    assert isinstance(history, list)
    for item in history:
        assert isinstance(item, dict)
        assert isinstance(item.get("content"), str)
        assert "base64" not in item["content"]
        assert "data:image" not in item["content"]
        assert item.get("timestamp")


def assert_no_payload(root, blobs):
    tokens = []
    for blob in blobs:
        tokens.append(blob)
        tokens.append(base64.b64encode(blob))
    for dirpath, _, names in os.walk(root):
        for name in names:
            assert ".tmp-" not in name, name
            path = os.path.join(dirpath, name)
            with open(path, "rb") as handle:
                data = handle.read()
            for token in tokens:
                assert token not in data, name
            assert b"base64" not in data, name
            assert b"data:image" not in data, name
            assert b"image_url" not in data, name


def assert_logs_clean(capture, blobs):
    text = "\n".join(capture.lines)
    assert "base64" not in text
    assert "data:image" not in text
    for blob in blobs:
        assert blob.decode("ascii", "ignore") not in text
        assert base64.b64encode(blob).decode("ascii") not in text


@contextmanager
def sandbox(files=None, images="1"):
    temp = tempfile.mkdtemp(prefix="images-")
    saved_paths = {name: memory_slots.read(name) for name in PATH_ATTRS}
    saved_env = {key: os.environ.get(key) for key in ENV_KEYS}
    saved_runtime = {
        "_client": memory_common._client,
        "_embedder": memory_common._embedder,
        "_facts_cache": memory_common._facts_cache,
        "_facts_embeddings_cache": memory_common._facts_embeddings_cache,
        "_archive_cache": memory_common._archive_cache,
        "_archive_embeddings_cache": memory_common._archive_embeddings_cache,
        "_archive_files_cache": dict(memory._archive_files_cache),
        "_reply_context_metrics": memory_usage._reply_context_metrics,
        "_summary_gate": memory_diary._summary_gate,
    }
    saved_tasks = set(memory._background_tasks)
    saved_bot = bot.bot
    saved_buckets = bot._album_buckets
    saved_debounce = bot.ALBUM_DEBOUNCE_SECONDS
    saved_embedder = memory.get_embedder
    saved_summarize = memory.auto_summarize
    memory_common.DATA_DIR = temp
    memory_common.SUMMARY_PATH = os.path.join(temp, "summary.txt")
    memory_common.HISTORY_PATH = os.path.join(temp, "history.json")
    memory_common.FACTS_PATH = os.path.join(temp, "facts.json")
    memory_common.EMBEDDINGS_CACHE_PATH = os.path.join(temp, "facts_embeddings.npy")
    memory_common.ARCHIVE_DIR = os.path.join(temp, "archive")
    memory_common.ARCHIVE_EMBEDDINGS_PATH = os.path.join(temp, "archive_embeddings.npy")
    memory_common.USAGE_LOG_PATH = os.path.join(temp, "usage_log.jsonl")
    memory_common._client = None
    memory_common._embedder = None
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None
    memory._archive_files_cache.clear()
    memory_usage._reply_context_metrics = None
    memory_diary._summary_gate = memory._SummaryGate()
    memory._background_tasks.clear()
    bot._user_locks.clear()
    bot._album_buckets = {}
    bot.bot = FakeBot(files or {})
    os.environ["ALLOWED_USER_ID"] = "7"
    os.environ["XAI_API_KEY"] = "xai-test"
    os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
    os.environ.pop(memory.BACKGROUND_SUMMARY_ENV, None)
    os.environ.pop(memory.IMAGE_MEMORY_ENV, None)
    os.environ.pop(memory.ARCHIVE_SKIP_GREETINGS_ENV, None)
    os.environ.pop(memory.DIARY_MAX_CHARS_ENV, None)
    if images is None:
        os.environ.pop(memory.IMAGES_ENV, None)
    else:
        os.environ[memory.IMAGES_ENV] = images
    client = FakeClient()
    memory_common._client = client
    capture = Capture()
    memory.logger.addHandler(capture)
    try:
        yield temp, capture, client
    finally:
        memory.logger.removeHandler(capture)
        for bucket in list(bot._album_buckets.values()):
            task = bucket.get("task")
            if task is not None and not task.done():
                task.cancel()
        for task in list(memory._background_tasks):
            if not task.done():
                task.cancel()
        memory._background_tasks.clear()
        memory._background_tasks.update(saved_tasks)
        for name, value in saved_paths.items():
            memory_slots.write(name, value)
        for name, value in saved_runtime.items():
            if name == "_archive_files_cache":
                memory._archive_files_cache.clear()
                memory._archive_files_cache.update(value)
            else:
                memory_slots.write(name, value)
        memory.get_embedder = saved_embedder
        memory_common.get_embedder = memory.get_embedder
        memory.auto_summarize = saved_summarize
        memory_diary.auto_summarize = memory.auto_summarize
        bot.bot = saved_bot
        bot._album_buckets = saved_buckets
        bot.ALBUM_DEBOUNCE_SECONDS = saved_debounce
        bot._user_locks.clear()
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(temp, ignore_errors=True)


def set_flag(name, value):
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def plant_memory():
    write_json(memory_common.FACTS_PATH, ["любит чай"])
    write_json(
        os.path.join(memory_common.ARCHIVE_DIR, "2026-01.json"),
        [{
            "role": "user",
            "content": "говорили про чай у окна",
            "timestamp": "2026-01-02T10:00:00+03:00",
        }],
    )


def test_flag_parser_matches_archive_bool():
    assert memory.IMAGES_ENV == "COMPANION_IMAGES"
    saved = os.environ.get(memory.IMAGES_ENV)
    try:
        for value in (None, "", "0", "false", "False", "no", "yes", "2", "1.0", " truee "):
            set_flag(memory.IMAGES_ENV, value)
            assert memory.images_enabled() is False, value
            assert memory.images_enabled() == memory._archive_bool_enabled(memory.IMAGES_ENV)
        for value in ("1", " 1 ", "true", "TRUE", " True\t"):
            set_flag(memory.IMAGES_ENV, value)
            assert memory.images_enabled() is True, value
    finally:
        set_flag(memory.IMAGES_ENV, saved)
    assert bot.MAX_IMAGES_PER_TURN == 4
    assert bot.ALBUM_DEBOUNCE_SECONDS == 0.8
    assert bot.XAI_MAX_IMAGE_BYTES == 20 * 1024 * 1024
    print("flag parser ok")


def test_choose_photo_size():
    def photo(file_id, width, height, file_size=1000):
        return SimpleNamespace(file_id=file_id, width=width, height=height, file_size=file_size)

    chosen = bot.choose_photo_size([
        photo("tiny", 90, 60),
        photo("mid", 800, 600),
        photo("orig", 2560, 1920),
    ])
    assert chosen.file_id == "mid"

    upgraded = bot.choose_photo_size([
        photo("tiny", 90, 60),
        photo("orig", 2560, 1920),
    ])
    assert upgraded.file_id == "orig"

    small = bot.choose_photo_size([
        photo("a", 100, 80),
        photo("b", 200, 150),
    ])
    assert small.file_id == "b"

    huge = bot.choose_photo_size([
        photo("smaller", 2000, 1500),
        photo("larger", 4000, 3000),
    ])
    assert huge.file_id == "smaller"

    exact = bot.choose_photo_size([
        photo("fit", 1280, 720),
        photo("over", 2000, 1000),
    ])
    assert exact.file_id == "fit"

    cap = bot.XAI_MAX_IMAGE_BYTES
    bounded = bot.choose_photo_size([
        photo("too-big", 800, 600, cap + 1),
        photo("ok", 2560, 1440, cap),
    ])
    assert bounded.file_id == "ok"
    assert bot.choose_photo_size([
        photo("too-big", 800, 600, cap + 1),
        photo("also", 1280, 720, cap + 5),
    ]) is None
    assert bot.choose_photo_size([
        SimpleNamespace(file_id="", width=800, height=600, file_size=10),
        photo("kept", 640, 480),
    ]).file_id == "kept"
    print("photo size ok")


def test_flag_off_ignores_photo_and_writes_nothing():
    blob = jpeg("FLAGOFF")
    files = {"pic": file_entry(blob)}
    off_values = (None, "", "0", "false", "yes", " truee ")
    for value in off_values:
        message = photo_message("pic", blob, caption="смотри закат")
        with sandbox(files, images=value) as (temp, capture, client):
            asyncio.run(bot.handle_message(message))
            assert message.answers == [], value
            assert client.completions_api.calls == []
            assert bot.bot.lookups == []
            assert bot.bot.downloads == []
            assert bot.bot.actions == []
            assert read_history() is None
            assert bot._album_buckets == {}
            assert_no_payload(temp, [blob])
            assert_logs_clean(capture, [blob])
    print("flag off ok")


def test_single_photo_without_caption_skips_retrieval():
    blob = jpeg("NOCAPTION")
    files = {"pic": file_entry(blob)}
    for background in (None, "1"):
        message = photo_message("pic", blob, caption="   ")
        with sandbox(files) as (temp, capture, client):
            set_flag(memory.BACKGROUND_SUMMARY_ENV, background)
            plant_memory()
            recorder = Recorder(explode=True)
            memory.get_embedder = lambda: recorder
            memory_common.get_embedder = memory.get_embedder
            memory.save_history([
                {"role": "user", "content": "[photo]", "timestamp": "2026-04-01T00:00:00+03:00"},
                {"role": "assistant", "content": "видела", "timestamp": "2026-04-01T00:00:01+03:00"},
            ])
            asyncio.run(bot.handle_message(message))
            assert message.answers == [("вижу", "Markdown")]
            assert len(client.completions_api.calls) == 1
            call = image_calls(client)[0]
            assert_image_request(call, "[photo]", 1, ["data:image/jpeg;base64,"])
            assert bot.bot.downloads == ["pic"]
            assert bot.bot.actions
            history = read_history()
            assert_history_text(history)
            assert history[-2]["content"] == "[photo]"
            assert history[-2]["role"] == "user"
            assert history[-1] == {
                "role": "assistant",
                "content": "вижу",
                "timestamp": history[-1]["timestamp"],
            }
            assert history[0]["content"] == "[photo]"
            earlier = [
                item for item in call["messages"]
                if item.get("role") == "user" and item.get("content") == "[photo]"
            ]
            assert earlier, "прошлая пометка должна остаться текстом"
            rows = [row for row in usage_rows() if row["call_type"] == "reply"]
            assert rows[-1]["image_count"] == 1
            assert "image_count" not in rows[-1] or isinstance(rows[-1]["image_count"], int)
            assert memory._background_tasks == set()
            assert_no_payload(temp, [blob])
            assert_logs_clean(capture, [blob])
    print("single photo ok")


def test_photo_with_caption_searches_caption_only():
    blob = jpeg("CAPTION")
    files = {"pic": file_entry(blob)}
    message = photo_message("pic", blob, caption="где мой чай")
    with sandbox(files) as (temp, capture, client):
        plant_memory()
        recorder = Recorder()
        memory.get_embedder = lambda: recorder
        memory_common.get_embedder = memory.get_embedder
        asyncio.run(bot.handle_message(message))
        assert message.answers == [("вижу", "Markdown")]
        assert_image_request(
            image_calls(client)[0],
            "[photo]\nгде мой чай",
            1,
            ["data:image/jpeg;base64,"],
        )
        history = read_history()
        assert history[-2]["content"] == "[photo]\nгде мой чай"
        joined = "\n".join(recorder.texts)
        assert "query: где мой чай" in joined
        assert "[photo]" not in joined
        assert "CAPTION" not in joined
        assert_no_payload(temp, [blob])
        assert_logs_clean(capture, [blob])
    print("caption ok")


def test_short_caption_skips_archive_like_a_greeting():
    blob = jpeg("HELLO")
    files = {"pic": file_entry(blob)}
    message = photo_message("pic", blob, caption="привет")
    with sandbox(files) as (_temp, _capture, _client):
        set_flag(memory.ARCHIVE_SKIP_GREETINGS_ENV, "1")
        plant_memory()
        recorder = Recorder()
        memory.get_embedder = lambda: recorder
        memory_common.get_embedder = memory.get_embedder
        asyncio.run(bot.handle_message(message))
        joined = "\n".join(recorder.texts)
        assert "query: привет" in joined
        assert "говорили про чай" not in joined
        assert "[photo]" not in joined
        assert read_history()[-2]["content"] == "[photo]\nпривет"
    print("greeting skip ok")


def test_album_one_reply_caption_not_on_first():
    blobs = [jpeg("ONE"), jpeg("TWO"), jpeg("THREE")]
    files = {
        "a": file_entry(blobs[0]),
        "b": file_entry(blobs[1]),
        "c": file_entry(blobs[2]),
    }
    # They arrive out of order. The caption is on the middle message_id, not the first update.
    first = photo_message("c", blobs[2], group="grp", message_id=30)
    second = photo_message("a", blobs[0], caption="смотри закат", group="grp", message_id=10)
    third = photo_message("b", blobs[1], group="grp", message_id=20)
    with sandbox(files) as (temp, capture, client):
        bot.ALBUM_DEBOUNCE_SECONDS = 0.2
        plant_memory()
        recorder = Recorder()
        memory.get_embedder = lambda: recorder
        memory_common.get_embedder = memory.get_embedder

        async def scenario():
            await bot.handle_message(first)
            await asyncio.sleep(0.05)
            assert answer_texts([first, second, third]) == []
            await bot.handle_message(second)
            await bot.handle_message(third)
            await wait_until(lambda: answer_texts([first, second, third]) == ["вижу"])

        asyncio.run(scenario())
        assert len(image_calls(client)) == 1
        assert len(client.completions_api.calls) == 1
        assert_image_request(
            image_calls(client)[0],
            "[3 photos]\nсмотри закат",
            3,
            ["data:image/jpeg;base64,"] * 3,
        )
        urls = [
            part["image_url"]["url"]
            for part in image_calls(client)[0]["messages"][-1]["content"]
            if part["type"] == "image_url"
        ]
        assert [url.startswith("data:image/jpeg;base64,") for url in urls] == [True, True, True]
        assert base64.b64encode(blobs[0]).decode("ascii") in urls[0]
        assert base64.b64encode(blobs[1]).decode("ascii") in urls[1]
        assert base64.b64encode(blobs[2]).decode("ascii") in urls[2]
        assert bot.bot.downloads == ["a", "b", "c"]
        # One reply, on the last album frame by message_id.
        assert first.answers == [("вижу", "Markdown")]
        assert second.answers == []
        assert third.answers == []
        history = read_history()
        assert_history_text(history)
        assert history[-2]["content"] == "[3 photos]\nсмотри закат"
        assert "query: смотри закат" in "\n".join(recorder.texts)
        assert "[3 photos]" not in "\n".join(recorder.texts)
        assert bot._album_buckets == {}
        assert_no_payload(temp, blobs)
        assert_logs_clean(capture, blobs)
    print("album ok")


def test_text_during_album_is_not_lost():
    blob_a = jpeg("ALBUM-A")
    blob_b = jpeg("ALBUM-B")
    files = {"a": file_entry(blob_a), "b": file_entry(blob_b)}
    for background in (None, "1"):
        left = photo_message("a", blob_a, group="grp", message_id=1)
        right = photo_message("b", blob_b, caption="два кадра", group="grp", message_id=2)
        text = FakeMessage("обычный текст между кадрами")
        with sandbox(files) as (temp, capture, client):
            set_flag(memory.BACKGROUND_SUMMARY_ENV, background)
            bot.ALBUM_DEBOUNCE_SECONDS = 0.4

            async def scenario():
                await bot.handle_message(left)
                await bot.handle_message(text)
                assert text.answers == [("вижу", "Markdown")]
                assert answer_texts([left, right]) == []
                await bot.handle_message(right)
                await wait_until(lambda: answer_texts([left, right]) == ["вижу"])

            asyncio.run(scenario())
            assert len(image_calls(client)) == 1
            assert len(client.completions_api.calls) == 2
            text_call = client.completions_api.calls[0]
            assert isinstance(text_call["messages"][-1]["content"], str)
            assert text_call["messages"][-1]["content"] == "обычный текст между кадрами"
            assert_image_request(
                image_calls(client)[0],
                "[2 photos]\nдва кадра",
                2,
                ["data:image/jpeg;base64,"] * 2,
            )
            history = read_history()
            assert_history_text(history)
            assert [item["content"] for item in history] == [
                "обычный текст между кадрами",
                "вижу",
                "[2 photos]\nдва кадра",
                "вижу",
            ]
            assert memory._background_tasks == set()
            assert_no_payload(temp, [blob_a, blob_b])
            assert_logs_clean(capture, [blob_a, blob_b])
    print("text during album ok")


def test_text_waits_for_image_lock():
    blob = jpeg("LOCK")
    files = {"pic": file_entry(blob)}
    for background in (None, "1"):
        photo = photo_message("pic", blob)
        text = FakeMessage("текст пока фото качается")
        with sandbox(files) as (_temp, _capture, client):
            set_flag(memory.BACKGROUND_SUMMARY_ENV, background)

            async def scenario():
                entered = asyncio.Event()
                release = asyncio.Event()
                bot.bot.gate = {"entered": entered, "release": release, "used": False}
                photo_task = asyncio.create_task(bot.handle_message(photo))
                await asyncio.wait_for(entered.wait(), 2)
                text_task = asyncio.create_task(bot.handle_message(text))
                await asyncio.sleep(0.05)
                assert photo.answers == []
                assert text.answers == []
                release.set()
                await photo_task
                await text_task

            asyncio.run(scenario())
            assert photo.answers == [("вижу", "Markdown")]
            assert text.answers == [("вижу", "Markdown")]
            history = read_history()
            assert [item["content"] for item in history] == [
                "[photo]",
                "вижу",
                "текст пока фото качается",
                "вижу",
            ]
            assert len(image_calls(client)) == 1
            assert isinstance(client.completions_api.calls[1]["messages"][-1]["content"], str)
    print("user lock ok")


def test_image_cap_keeps_caption_from_dropped_photo():
    blobs = [jpeg(f"CAP{index}") for index in range(5)]
    files = {f"p{index}": file_entry(blobs[index]) for index in range(5)}
    # Arrival from the end. The caption is on the frame that will not fit the limit.
    messages = []
    for message_id in (5, 4, 3, 2, 1):
        index = message_id - 1
        messages.append(photo_message(
            f"p{index}",
            blobs[index],
            caption="подпись на последнем" if message_id == 5 else None,
            group="grp",
            message_id=message_id,
        ))
    with sandbox(files) as (temp, capture, client):
        bot.ALBUM_DEBOUNCE_SECONDS = 0.15

        async def scenario():
            for message in messages:
                await bot.handle_message(message)
            await wait_until(lambda: answer_texts(messages) == ["вижу"])

        asyncio.run(scenario())
        assert bot.bot.downloads == ["p0", "p1", "p2", "p3"]
        assert "p4" not in bot.bot.downloads
        assert len(image_calls(client)) == 1
        assert_image_request(
            image_calls(client)[0],
            "[4 photos]\nподпись на последнем",
            4,
            ["data:image/jpeg;base64,"] * 4,
        )
        history = read_history()
        assert history[-2]["content"] == "[4 photos]\nподпись на последнем"
        assert answer_texts(messages) == ["вижу"]
        assert_no_payload(temp, blobs)
        assert_logs_clean(capture, blobs)
    print("cap ok")


def test_document_jpeg_and_png_and_ignored_types():
    jpeg_blob = jpeg("DOCJPEG")
    png_blob = png("DOCPNG")
    files = {
        "doc-jpg": file_entry(jpeg_blob),
        "doc-png": file_entry(png_blob),
        "webp": file_entry(b"RIFF....WEBP"),
    }
    jpeg_message = document_message("doc-jpg", "Image/JPEG; charset=binary", caption="файл")
    png_message = document_message("doc-png", "image/png")
    webp_message = document_message("webp", "image/webp", caption="это webp")
    gif_message = document_message("gif", "image/gif", caption="гифка")
    sticker = FakeMessage(sticker=SimpleNamespace(file_id="st"), caption="стикер")
    voice = FakeMessage(voice=SimpleNamespace(file_id="vc"), caption="голос")
    video = FakeMessage(video=SimpleNamespace(file_id="vd"), caption="ролик")
    stranger = photo_message("doc-jpg", jpeg_blob, user_id=8, caption="чужое")
    with sandbox(files) as (temp, capture, client):
        async def scenario():
            await bot.handle_message(jpeg_message)
            await bot.handle_message(png_message)
            await bot.handle_message(webp_message)
            await bot.handle_message(gif_message)
            await bot.handle_message(sticker)
            await bot.handle_message(voice)
            await bot.handle_message(video)
            await bot.handle_message(stranger)

        asyncio.run(scenario())
        assert jpeg_message.answers == [("вижу", "Markdown")]
        assert png_message.answers == [("вижу", "Markdown")]
        assert webp_message.answers == []
        assert gif_message.answers == []
        assert sticker.answers == []
        assert voice.answers == []
        assert video.answers == []
        assert stranger.answers == []
        assert bot.bot.downloads == ["doc-jpg", "doc-png"]
        assert len(image_calls(client)) == 2
        assert image_calls(client)[0]["messages"][-1]["content"][0]["text"] == "[photo]\nфайл"
        assert image_calls(client)[0]["messages"][-1]["content"][1]["image_url"]["url"].startswith(
            "data:image/jpeg;base64,"
        )
        assert image_calls(client)[1]["messages"][-1]["content"][1]["image_url"]["url"].startswith(
            "data:image/png;base64,"
        )
        history = read_history()
        assert [item["content"] for item in history if item["role"] == "user"] == [
            "[photo]\nфайл",
            "[photo]",
        ]
        assert_no_payload(temp, [jpeg_blob, png_blob])
        assert_logs_clean(capture, [jpeg_blob, png_blob])
    print("documents ok")


def test_mixed_album_photo_and_png():
    jpeg_blob = jpeg("MIXJPG")
    png_blob = png("MIXPNG")
    files = {"pic": file_entry(jpeg_blob), "doc": file_entry(png_blob)}
    photo = photo_message("pic", jpeg_blob, group="mix", message_id=2)
    document = document_message("doc", "image/png", caption="и файл", group="mix", message_id=1)
    with sandbox(files) as (_temp, _capture, client):
        bot.ALBUM_DEBOUNCE_SECONDS = 0.15

        async def scenario():
            await bot.handle_message(photo)
            await bot.handle_message(document)
            await wait_until(lambda: answer_texts([photo, document]) == ["вижу"])

        asyncio.run(scenario())
        assert bot.bot.downloads == ["doc", "pic"]
        assert len(image_calls(client)) == 1
        parts = image_calls(client)[0]["messages"][-1]["content"]
        assert parts[0]["text"] == "[2 photos]\nи файл"
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    print("mixed album ok")


def test_download_and_size_failures_do_not_touch_history():
    good = jpeg("GOODPART")
    bad = b"not-an-image"
    huge = jpeg("HUGEBYTES")
    files = {
        "good": file_entry(good),
        "missing": {"data": good, "lookup_error": RuntimeError("data:image/jpeg;base64,SECRETTOKEN")},
        "bad": file_entry(bad),
        "huge": file_entry(huge, remote_size=bot.XAI_MAX_IMAGE_BYTES + 1),
    }
    secret = "SECRETTOKEN"
    with sandbox(files) as (temp, capture, client):
        memory.save_history([
            {"role": "user", "content": "раньше", "timestamp": "2026-04-01T00:00:00+03:00"},
            {"role": "assistant", "content": "помнила", "timestamp": "2026-04-01T00:00:01+03:00"},
        ])
        before = read_history()
        stdout = io.StringIO()
        stderr = io.StringIO()

        async def scenario():
            broken = photo_message("missing", good, caption="не скачалось")
            unsupported = document_message("bad", "image/jpeg", caption="мусор")
            oversized = photo_message(
                "huge",
                huge,
                sizes=[FakePhoto("huge", 800, 600, file_size=None)],
            )
            only_declared = photo_message(
                "never",
                good,
                sizes=[FakePhoto("never", 1280, 720, file_size=bot.XAI_MAX_IMAGE_BYTES + 1)],
            )
            partial_bad = photo_message("missing", good, group="mix", message_id=1)
            partial_good = photo_message("good", good, caption="второй жив", group="mix", message_id=2)
            await bot.handle_message(broken)
            await bot.handle_message(unsupported)
            await bot.handle_message(oversized)
            await bot.handle_message(only_declared)
            await bot.handle_message(partial_bad)
            await bot.handle_message(partial_good)
            await wait_until(lambda: partial_good.answers == [( "вижу", "Markdown")])
            return broken, unsupported, oversized, only_declared, partial_good

        with redirect_stdout(stdout), redirect_stderr(stderr):
            broken, unsupported, oversized, only_declared, partial_good = asyncio.run(scenario())
        assert broken.answers == [(ERROR, "Markdown")]
        assert unsupported.answers == [(ERROR, "Markdown")]
        assert oversized.answers == [(ERROR, "Markdown")]
        assert only_declared.answers == [(ERROR, "Markdown")]
        assert partial_good.answers == [("вижу", "Markdown")]
        assert "never" not in bot.bot.lookups
        history = read_history()
        assert history[:2] == before
        assert history[-2]["content"] == "[photo]\nвторой жив"
        assert history[-1]["content"] == "вижу"
        assert len(image_calls(client)) == 1
        logged = stdout.getvalue() + stderr.getvalue() + "\n".join(capture.lines)
        assert secret not in logged
        assert_no_payload(temp, [good, huge])
        assert_logs_clean(capture, [good, huge])
    print("download failures ok")


def test_api_rejection_keeps_valid_history_without_payload():
    blob = jpeg("APIREJECT")
    files = {"pic": file_entry(blob)}
    secret = "data:image/jpeg;base64,SECRETTOKEN"
    request = httpx2.Request("POST", "https://api.x.ai/v1/chat/completions")
    response = httpx2.Response(400, request=request)
    error = BadRequestError(secret, response=response, body=None)
    photo = photo_message("pic", blob, caption="не приняли")
    follow = FakeMessage("я всё ещё тут")
    with sandbox(files) as (temp, capture, client):
        memory.save_history([
            {"role": "user", "content": "раньше", "timestamp": "2026-04-01T00:00:00+03:00"},
        ])
        state = {"n": 0}

        def reply(_kwargs):
            state["n"] += 1
            if state["n"] == 1:
                raise error
            return "я здесь"

        client.script["companion-main"] = reply
        stdout = io.StringIO()
        stderr = io.StringIO()

        async def scenario():
            await bot.handle_message(photo)
            await bot.handle_message(follow)

        with redirect_stdout(stdout), redirect_stderr(stderr):
            asyncio.run(scenario())
        assert photo.answers == [(ERROR, "Markdown")]
        assert follow.answers == [("я здесь", "Markdown")]
        assert state["n"] == 2
        history = read_history()
        assert_history_text(history)
        assert [item["content"] for item in history] == [
            "раньше",
            "[photo]\nне приняли",
            "я всё ещё тут",
            "я здесь",
        ]
        assert_no_payload(temp, [blob])
        logged = stdout.getvalue() + stderr.getvalue() + "\n".join(capture.lines)
        assert secret not in logged
        assert "SECRETTOKEN" not in logged
        assert_logs_clean(capture, [blob])
    print("api failure ok")


def test_bytes_over_limit_after_download_are_rejected():
    blob = jpeg("TOOLONGX")
    files = {"pic": file_entry(blob, remote_size=None)}
    message = photo_message("pic", blob, sizes=[FakePhoto("pic", 800, 600, file_size=None)])
    saved = bot.XAI_MAX_IMAGE_BYTES
    bot.XAI_MAX_IMAGE_BYTES = len(blob) - 1
    try:
        with sandbox(files) as (temp, capture, client):
            asyncio.run(bot.handle_message(message))
            assert message.answers == [(ERROR, "Markdown")]
            assert client.completions_api.calls == []
            assert read_history() is None
            assert bot.bot.downloads == ["pic"]
            assert_no_payload(temp, [blob])
            assert_logs_clean(capture, [blob])
    finally:
        bot.XAI_MAX_IMAGE_BYTES = saved
    print("byte cap ok")


def test_background_summary_stays_around_the_reply():
    blob = jpeg("SUMMARY")
    files = {"pic": file_entry(blob)}

    def run(flag, history_len, expect_reload):
        release = threading.Event()
        started = threading.Event()
        seen = {}

        def fake_summarize(history, reload_history=False):
            seen["reload"] = reload_history
            started.set()
            assert release.wait(3)
            return list(history)

        message = photo_message("pic", blob, caption="к порогу")
        with sandbox(files) as (_temp, _capture, client):
            set_flag(memory.BACKGROUND_SUMMARY_ENV, flag)
            memory.save_history(make_history(history_len))
            memory.auto_summarize = fake_summarize
            memory_diary.auto_summarize = memory.auto_summarize
            try:
                async def scenario():
                    task = asyncio.create_task(bot.handle_message(message))
                    assert await asyncio.to_thread(started.wait, 3)
                    if expect_reload:
                        assert message.answers == [("вижу", "Markdown")]
                        assert len(image_calls(client)) == 1
                    else:
                        assert message.answers == []
                        assert client.completions_api.calls == []
                    release.set()
                    await task
                    await memory.drain_background_summary()

                asyncio.run(scenario())
            finally:
                release.set()
            assert seen["reload"] is expect_reload
            assert message.answers == [("вижу", "Markdown")]
            assert len(image_calls(client)) == 1
            assert_image_request(
                image_calls(client)[0],
                "[photo]\nк порогу",
                1,
                ["data:image/jpeg;base64,"],
            )
            if expect_reload:
                assert memory_diary._summary_gate.active() is False
            else:
                assert memory._background_tasks == set()

    run(None, memory_common.SUMMARIZE_THRESHOLD - 1, False)
    run("1", memory_common.SUMMARIZE_THRESHOLD, True)
    print("background summary ok")


def test_text_turn_unchanged_when_images_enabled():
    blob = jpeg("NOTUSED")
    files = {"pic": file_entry(blob)}
    with sandbox(files) as (_temp, _capture, client):
        plant_memory()
        recorder = Recorder()
        memory.get_embedder = lambda: recorder
        memory_common.get_embedder = memory.get_embedder
        message = FakeMessage("где мой чай")
        photo = photo_message("pic", blob)
        asyncio.run(bot.handle_message(message))
        # A photo is not mixed into text that was already sent.
        assert message.answers == [("вижу", "Markdown")]
        assert len(client.completions_api.calls) == 1
        assert client.completions_api.calls[0]["messages"][-1]["content"] == "где мой чай"
        assert "query: где мой чай" in "\n".join(recorder.texts)
        rows = usage_rows()
        assert rows and "image_count" not in rows[-1]
        assert read_history()[-2]["content"] == "где мой чай"
        assert bot.bot.downloads == []
        # And the flag does not get in the way of the next photo.
        asyncio.run(bot.handle_message(photo))
        assert photo.answers == [("вижу", "Markdown")]
        assert usage_rows()[-1]["image_count"] == 1
    print("text path ok")


def test_note_image_count_rejects_payload():
    saved = memory_usage._reply_context_metrics
    memory_usage._reply_context_metrics = {"history_chars": 3}
    try:
        memory.note_reply_image_count("data:image/jpeg;base64,SECRET")
        assert "image_count" not in memory_usage._reply_context_metrics
        memory.note_reply_image_count(True)
        assert "image_count" not in memory_usage._reply_context_metrics
        memory.note_reply_image_count(2)
        assert memory_usage._reply_context_metrics["image_count"] == 2
        assert memory_usage._reply_context_metrics["history_chars"] == 3
    finally:
        memory_usage._reply_context_metrics = saved
    print("metric guard ok")


def main():
    data_dir = os.path.join(ROOT, "data")
    prompts_dir = os.path.join(ROOT, "prompts")
    env_path = os.path.join(ROOT, ".env")
    before = tree_state(data_dir)
    prompts_before = tree_state(prompts_dir)
    env_before = open(env_path, "rb").read() if os.path.exists(env_path) else None
    try:
        test_flag_parser_matches_archive_bool()
        test_choose_photo_size()
        test_flag_off_ignores_photo_and_writes_nothing()
        test_single_photo_without_caption_skips_retrieval()
        test_photo_with_caption_searches_caption_only()
        test_short_caption_skips_archive_like_a_greeting()
        test_album_one_reply_caption_not_on_first()
        test_text_during_album_is_not_lost()
        test_text_waits_for_image_lock()
        test_image_cap_keeps_caption_from_dropped_photo()
        test_document_jpeg_and_png_and_ignored_types()
        test_mixed_album_photo_and_png()
        test_download_and_size_failures_do_not_touch_history()
        test_api_rejection_keeps_valid_history_without_payload()
        test_bytes_over_limit_after_download_are_rejected()
        test_background_summary_stays_around_the_reply()
        test_text_turn_unchanged_when_images_enabled()
        test_note_image_count_rejects_payload()
    finally:
        pass
    after = tree_state(data_dir)
    prompts_after = tree_state(prompts_dir)
    env_after = open(env_path, "rb").read() if os.path.exists(env_path) else None
    assert before == after, sorted(set(before) ^ set(after))
    assert prompts_before == prompts_after
    assert env_before == env_after
    print("all checks passed")


if __name__ == "__main__":
    main()
