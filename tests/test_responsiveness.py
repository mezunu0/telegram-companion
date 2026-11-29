"""Checks that the bot's reply does not block the event loop.

Run from the repository root: python tests/test_responsiveness.py
No tokens or sentence-transformers.
"""

import asyncio
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from contextlib import redirect_stderr
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot_module
import companion.memory as memory
import memory_slots
import companion.memory_common as memory_common

ENV_KEYS = (
    "TELEGRAM_TOKEN",
    "XAI_API_KEY",
    "ALLOWED_USER_ID",
    "COMPANION_ALLOWED_USER_IDS",
    "OPENAI_API_KEY",
)
MAIN_THREAD = threading.main_thread().name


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


def clean_env():
    env = os.environ.copy()
    for key in ENV_KEYS:
        env.pop(key, None)
    return env


class FakeFrom:
    def __init__(self, user_id):
        self.id = user_id


class FakeChat:
    def __init__(self, chat_id):
        self.id = chat_id


class FakeMessage:
    def __init__(self, text, user_id=7, chat_id=70):
        self.text = text
        self.from_user = FakeFrom(user_id)
        self.chat = FakeChat(chat_id)
        self.answers = []

    async def answer(self, text, parse_mode=None):
        self.answers.append((text, parse_mode))


class FakeTelegram:
    def __init__(self):
        self.actions = []

    async def send_chat_action(self, chat_id, action):
        self.actions.append((time.monotonic(), chat_id, str(action)))
        await asyncio.sleep(0)


def test_import_and_startup_without_tokens():
    started = time.monotonic()
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import companion.memory as memory\n"
                "import companion.bot as bot\n"
                "assert memory._embedder is None\n"
                "assert memory._client is None\n"
                "assert 'sentence_transformers' not in sys.modules\n"
                "print('import-ok')\n"
            ),
        ],
        cwd=ROOT,
        env=clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - started
    assert imported.returncode == 0, imported.stderr
    assert "import-ok" in imported.stdout
    assert elapsed < 15, elapsed

    failed = subprocess.run(
        [sys.executable, "-m", "companion.bot"],
        cwd=ROOT,
        env=clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode == 1, (failed.returncode, failed.stdout, failed.stderr)
    for name in ("TELEGRAM_TOKEN", "XAI_API_KEY", "ALLOWED_USER_ID"):
        assert name in failed.stderr, failed.stderr
    assert "fill the 3 required lines in .env" in failed.stderr
    assert "api.telegram.org" not in failed.stderr
    assert "sentence_transformers" not in failed.stderr

    invalid = clean_env()
    invalid["TELEGRAM_TOKEN"] = "123456:TEST"
    invalid["XAI_API_KEY"] = "xai-test"
    invalid["ALLOWED_USER_ID"] = "не-число"
    invalid_run = subprocess.run(
        [sys.executable, "-m", "companion.bot"],
        cwd=ROOT,
        env=invalid,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid_run.returncode == 1, invalid_run.stderr
    assert "ALLOWED_USER_ID" in invalid_run.stderr
    print(f"import and fail-fast ok ({elapsed:.2f}s)")


def test_require_env_messages():
    saved = {key: os.environ.pop(key, None) for key in ENV_KEYS}
    try:
        buffer = io.StringIO()
        with redirect_stderr(buffer):
            try:
                bot_module.require_env()
                raise AssertionError("require_env should exit the process")
            except SystemExit as exc:
                assert exc.code == 1
        text = buffer.getvalue()
        for name in ("TELEGRAM_TOKEN", "XAI_API_KEY", "ALLOWED_USER_ID"):
            assert name in text
        assert "fill the 3 required lines in .env" in text

        os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
        os.environ["XAI_API_KEY"] = "xai-test"
        os.environ["ALLOWED_USER_ID"] = "7"
        bot_module.require_env()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    print("require_env ok")


def test_missing_key_and_loop_guard():
    saved_client = memory_common._client
    saved_embedder = memory_common._embedder
    saved_key = os.environ.pop("XAI_API_KEY", None)
    memory_common._client = None
    try:
        try:
            memory.get_client()
            raise AssertionError("get_client should fail without a key")
        except RuntimeError as exc:
            assert "XAI_API_KEY" in str(exc)

        async def call_on_loop():
            memory.get_client()

        try:
            asyncio.run(call_on_loop())
            raise AssertionError("an LLM call on the event loop should be refused")
        except RuntimeError as exc:
            assert "event loop" in str(exc)

        async def embed_on_loop():
            memory.get_embedder()

        try:
            asyncio.run(embed_on_loop())
            raise AssertionError("encode on the event loop should be refused")
        except RuntimeError as exc:
            assert "event loop" in str(exc)
    finally:
        memory_common._client = saved_client
        memory_common._embedder = saved_embedder
        if saved_key is None:
            os.environ.pop("XAI_API_KEY", None)
        else:
            os.environ["XAI_API_KEY"] = saved_key
    print("loop guard ok")


def _install_fakes(worker_threads, side):
    class FakeCompletions:
        def create(self, **kwargs):
            worker_threads.append(("llm", threading.current_thread().name))
            if side.get("fail"):
                raise RuntimeError("network unavailable")
            time.sleep(0.03)
            header = (kwargs.get("extra_headers") or {}).get("x-grok-conv-id")
            if header == "companion-summary":
                content = (
                    "===SUMMARY===\nтекст саммари\n===FACTS===\n- новый факт\n===END==="
                )
            else:
                content = "ответ компаньона"
            message = SimpleNamespace(content=content)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class FakeOpenAI:
        def __init__(self, **kwargs):
            worker_threads.append(("client", threading.current_thread().name))
            assert kwargs.get("api_key") == "xai-test"
            assert kwargs.get("base_url") == "https://api.x.ai/v1"
            self.chat = SimpleNamespace(completions=FakeCompletions())

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            worker_threads.append(("model", threading.current_thread().name))
            assert model_name == memory.EMBEDDING_MODEL
            side["model"] = model_name

        def encode(self, texts, normalize_embeddings=True):
            worker_threads.append(("encode", threading.current_thread().name))
            assert normalize_embeddings is True
            time.sleep(0.02)
            return np.ones((len(texts), 8), dtype=np.float32)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    previous = sys.modules.get("sentence_transformers")
    sys.modules["sentence_transformers"] = module
    previous_openai = memory_common.OpenAI
    memory_common.OpenAI = FakeOpenAI
    memory_common._client = None
    memory_common._embedder = None
    memory_common._facts_cache = None
    memory_common._facts_embeddings_cache = None
    memory_common._archive_cache = None
    memory_common._archive_embeddings_cache = None

    def restore():
        memory_common.OpenAI = previous_openai
        if previous is None:
            sys.modules.pop("sentence_transformers", None)
        else:
            sys.modules["sentence_transformers"] = previous

    return restore


def test_handler_stays_responsive_and_serializes_user():
    os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
    os.environ["XAI_API_KEY"] = "xai-test"
    os.environ["ALLOWED_USER_ID"] = "7"

    worker_threads = []
    side = {"archive": [], "summary": [], "facts": []}
    restore_fakes = _install_fakes(worker_threads, side)

    base = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"старое {i}",
        }
        for i in range(54)
    ]
    store = {"history": base}
    first_entered = threading.Event()
    allow_finish = threading.Event()
    second_entered = threading.Event()
    loads = {"n": 0}

    def load_history():
        loads["n"] += 1
        snapshot = [dict(item) for item in store["history"]]
        if loads["n"] == 1:
            first_entered.set()
            if not allow_finish.wait(timeout=3):
                raise TimeoutError("the first request was not released")
        else:
            second_entered.set()
        return snapshot

    def save_history(history):
        store["history"] = [dict(item) for item in history]

    def save_to_archive(messages, month=None):
        side["archive"].append(list(messages))

    def save_summary(text):
        side["summary"].append(text)

    def save_facts(facts):
        side["facts"].append(list(facts))

    summary_path = memory_common.SUMMARY_PATH
    memory_common.SUMMARY_PATH = os.path.join(tempfile.mkdtemp(prefix="responsive-summary-"), "missing-summary.txt")
    patches = {
        "load_history": load_history,
        "save_history": save_history,
        "save_to_archive": save_to_archive,
        "save_summary": save_summary,
        "save_facts": save_facts,
        "save_embeddings_cache": lambda facts, embeddings: None,
        "save_archive_embeddings_cache": lambda texts, embeddings: None,
        "load_facts": lambda: ["любит чай", "живёт у моря"],
        "load_archive": lambda: [
            {"role": "user", "content": "говорили про чай", "timestamp": "2026-10-01T10:00:00"},
            {"role": "assistant", "content": "запомнила про чай", "timestamp": "2026-10-01T10:01:00"},
        ],
        "load_text": lambda path: "",
    }
    previous = {name: memory_slots.read(name) for name in patches}
    for name, value in patches.items():
        memory_slots.write(name, value)

    telegram = FakeTelegram()
    previous_bot = bot_module.bot
    previous_interval = bot_module.TYPING_INTERVAL
    bot_module.bot = telegram
    bot_module.TYPING_INTERVAL = 0.05
    bot_module._user_locks.clear()

    ticks = []
    stop_ticks = asyncio.Event()

    async def heartbeat():
        while not stop_ticks.is_set():
            ticks.append(time.monotonic())
            await asyncio.sleep(0.02)

    async def scenario():
        msg1 = FakeMessage("первое сообщение", user_id=7)
        msg2 = FakeMessage("второе сообщение", user_id=7)
        stranger = FakeMessage("чужой", user_id=8)
        empty = FakeMessage("", user_id=7)
        start = FakeMessage("/start", user_id=7)

        await bot_module.cmd_start(start)
        await bot_module.handle_message(stranger)
        await bot_module.handle_message(empty)
        assert start.answers
        assert stranger.answers == []
        assert empty.answers == []
        assert telegram.actions == []

        pulse = asyncio.create_task(heartbeat())
        first = asyncio.create_task(bot_module.handle_message(msg1))
        assert await asyncio.to_thread(first_entered.wait, 3)
        before_ticks = len(ticks)
        before_actions = len(telegram.actions)
        await asyncio.sleep(0.2)
        assert len(ticks) - before_ticks >= 4, ticks
        assert len(telegram.actions) - before_actions >= 2, telegram.actions
        assert not second_entered.is_set()

        second = asyncio.create_task(bot_module.handle_message(msg2))
        await asyncio.sleep(0.1)
        assert not second_entered.is_set()
        allow_finish.set()
        await first
        await second

        # A reply failure after summarization: the previous history stays,
        # the user's turn is kept, and the summary and archive are not repeated.
        saved_history = [dict(item) for item in store["history"]]
        saved_summary = list(side["summary"])
        saved_archive = list(side["archive"])
        side["fail"] = True
        failed = FakeMessage("это сообщение упадёт", user_id=7)
        await bot_module.handle_message(failed)

        stop_ticks.set()
        await pulse
        return msg1, msg2, failed, saved_history, saved_summary, saved_archive

    try:
        msg1, msg2, failed, saved_history, saved_summary, saved_archive = asyncio.run(scenario())
    finally:
        for name, value in previous.items():
            memory_slots.write(name, value)
        memory_common.SUMMARY_PATH = summary_path
        bot_module.bot = previous_bot
        bot_module.TYPING_INTERVAL = previous_interval
        memory_common._client = None
        memory_common._embedder = None
        memory_common._facts_cache = None
        memory_common._facts_embeddings_cache = None
        memory_common._archive_cache = None
        memory_common._archive_embeddings_cache = None
        restore_fakes()

    assert msg1.answers == [("ответ компаньона", "Markdown")]
    assert msg2.answers == [("ответ компаньона", "Markdown")]
    assert failed.answers == [
        ("Something went wrong. Try again in a little while.", "Markdown")
    ]
    assert side["summary"] == saved_summary
    assert side["archive"] == saved_archive
    assert store["history"][:-1] == saved_history
    assert store["history"][-1]["role"] == "user"
    assert store["history"][-1]["content"] == "это сообщение упадёт"
    assert "timestamp" in store["history"][-1]
    assert any(item["content"] == "первое сообщение" for item in store["history"])
    assert any(item["content"] == "второе сообщение" for item in store["history"])
    assert side["summary"] == ["текст саммари"]
    assert side["facts"] == [["любит чай", "живёт у моря", "новый факт"]]
    assert side["archive"] and side["archive"][0]
    assert side["model"] == "intfloat/multilingual-e5-base"
    assert worker_threads, "LLM и encode не вызывались"
    assert all(name != MAIN_THREAD for _, name in worker_threads), worker_threads
    kinds = [kind for kind, _ in worker_threads]
    assert "llm" in kinds and "encode" in kinds and "model" in kinds
    print(
        "handler ok:",
        f"{len(ticks)} loop ticks,",
        f"{len(telegram.actions)} typing actions,",
        f"threads={sorted(set(kinds))}",
    )


async def test_main_reaches_polling():
    os.environ["TELEGRAM_TOKEN"] = "123456:TEST_TOKEN"
    os.environ["XAI_API_KEY"] = "xai-test"
    os.environ["ALLOWED_USER_ID"] = "7"
    seen = {}
    original = bot_module.dp.start_polling

    async def fake_polling(*args, **kwargs):
        seen["args"] = args

    bot_module.dp.start_polling = fake_polling
    try:
        await bot_module.main()
        assert seen["args"][0] is bot_module.bot
        assert bot_module.bot.token == "123456:TEST_TOKEN"
    finally:
        bot_module.dp.start_polling = original
        if bot_module.bot is not None:
            await bot_module.bot.session.close()
            bot_module.bot = None
    print("startup ok")


def main():
    data_dir = os.path.join(ROOT, "data")
    usage_log = os.path.join(data_dir, "usage_log.jsonl")
    before = tree_state(data_dir)
    try:
        test_import_and_startup_without_tokens()
        test_require_env_messages()
        test_missing_key_and_loop_guard()
        test_handler_stays_responsive_and_serializes_user()
        asyncio.run(test_main_reaches_polling())
    finally:
        # The reply and the summary write token use to data/usage_log.jsonl.
        if usage_log in before:
            with open(usage_log, "wb") as handle:
                handle.write(before[usage_log])
        elif os.path.exists(usage_log):
            os.remove(usage_log)
    after = tree_state(data_dir)
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
