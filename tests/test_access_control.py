"""The bot answers only allowlisted owners, in a private chat, and does not log secrets.

Run from the repository root: python tests/test_access_control.py
"""

import io
import os
import sys
from contextlib import redirect_stderr
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import companion.memory_common as memory_common

ENV = (
    "TELEGRAM_TOKEN",
    "XAI_API_KEY",
    "ALLOWED_USER_ID",
    "COMPANION_ALLOWED_USER_IDS",
    "OPENAI_API_KEY",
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


def saved_env():
    return {name: os.environ.get(name) for name in ENV}


def restore_env(saved):
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def clear_ids():
    os.environ.pop("ALLOWED_USER_ID", None)
    os.environ.pop("COMPANION_ALLOWED_USER_IDS", None)


class Message:
    def __init__(self, user_id, chat_type="private"):
        self.from_user = None if user_id is None else SimpleNamespace(id=user_id)
        self.chat = SimpleNamespace(id=1, type=chat_type)
        self.text = "hello"


def test_allowlist_is_on_without_a_switch():
    saved = saved_env()
    try:
        clear_ids()
        os.environ["ALLOWED_USER_ID"] = "7"
        assert bot.allowed_user_ids() == frozenset({7})
        assert bot._is_allowed(7) is True
        assert bot._is_allowed(8) is False
        assert bot._is_allowed(True) is False
        assert bot._is_allowed(None) is False
        assert bot._can_answer(Message(7, "group")) is False
        assert bot._can_answer(Message(7, "private")) is True
        assert bot._can_answer(Message(None, "private")) is False

        os.environ["COMPANION_ALLOWED_USER_IDS"] = "8, 9"
        assert bot.allowed_user_ids() == frozenset({7, 8, 9})
        assert bot._can_answer(Message(9)) is True
        assert bot._can_answer(Message(4)) is False

        os.environ.pop("ALLOWED_USER_ID", None)
        assert bot._is_allowed(8) is True
        assert bot._is_allowed(7) is False
    finally:
        restore_env(saved)
    print("allowlist ok")


def _require_exit(expected_names):
    buffer = io.StringIO()
    with redirect_stderr(buffer):
        try:
            bot.require_env()
        except SystemExit as exc:
            assert exc.code == 1
        else:
            raise AssertionError("startup should stop")
    text = buffer.getvalue()
    assert "fill the 3 required lines in .env" in text
    for name in expected_names:
        assert name in text, text
    return text


def test_sample_placeholders_are_missing():
    saved = saved_env()
    try:
        clear_ids()
        os.environ["TELEGRAM_TOKEN"] = "your_token_here"
        os.environ["XAI_API_KEY"] = "your_key_here"
        os.environ["ALLOWED_USER_ID"] = "123456789"
        _require_exit(("TELEGRAM_TOKEN", "XAI_API_KEY", "ALLOWED_USER_ID"))

        os.environ["TELEGRAM_TOKEN"] = " your_token_here "
        os.environ["XAI_API_KEY"] = "xai-test"
        os.environ["ALLOWED_USER_ID"] = "7"
        _require_exit(("TELEGRAM_TOKEN",))

        os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
        os.environ["XAI_API_KEY"] = "your_key_here"
        _require_exit(("XAI_API_KEY",))

        os.environ["XAI_API_KEY"] = "xai-test"
        os.environ["ALLOWED_USER_ID"] = "123456789"
        _require_exit(("ALLOWED_USER_ID",))

        os.environ["TELEGRAM_TOKEN"] = "123456789:AAHexampleTokenValue123456"
        os.environ["ALLOWED_USER_ID"] = "7"
        bot.require_env()

        os.environ["ALLOWED_USER_ID"] = "123456789"
        os.environ["COMPANION_ALLOWED_USER_IDS"] = "8"
        os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
        bot.require_env()
        assert bot.allowed_user_ids() == frozenset({8})
        assert bot._is_allowed(123456789) is False
    finally:
        restore_env(saved)
    print("sample placeholders ok")


def test_bad_id_refuses_startup_and_requests():
    saved = saved_env()
    try:
        os.environ["TELEGRAM_TOKEN"] = "123456:TEST"
        os.environ["XAI_API_KEY"] = "xai-test"
        os.environ["ALLOWED_USER_ID"] = "7"
        os.environ["COMPANION_ALLOWED_USER_IDS"] = "nope"
        buffer = io.StringIO()
        with redirect_stderr(buffer):
            try:
                bot.require_env()
            except SystemExit as exc:
                assert exc.code == 1
            else:
                raise AssertionError("a bad id must stop startup")
        assert "COMPANION_ALLOWED_USER_IDS" in buffer.getvalue()
        assert bot._is_allowed(7) is False
    finally:
        restore_env(saved)
    print("bad id ok")


def test_secrets_are_redacted():
    saved = saved_env()
    try:
        token = "123456789:AAHexampleTokenValue123456"
        os.environ["TELEGRAM_TOKEN"] = token
        os.environ["XAI_API_KEY"] = "xai-live-secret-value-should-hide"
        text = memory.redact_secrets(
            f"failed {token} key={os.environ['XAI_API_KEY']} Bearer abcdefghijklmnop"
        )
        assert token not in text
        assert "xai-live-secret-value-should-hide" not in text
        assert "abcdefghijklmnop" not in text
        assert "[redacted]" in text
        assert memory.redact_secrets("ordinary note") == "ordinary note"
    finally:
        restore_env(saved)
    print("redaction ok")


def test_archive_names_stay_inside_the_directory():
    assert memory_common.path_is_inside("/tmp/data/archive", "/tmp/data/archive/2026-11.json")
    assert memory_common.path_is_inside("data/archive", "data/archive/2026-11.json")
    print("paths ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_allowlist_is_on_without_a_switch()
    test_sample_placeholders_are_missing()
    test_bad_id_refuses_startup_and_requests()
    test_secrets_are_redacted()
    test_archive_names_stay_inside_the_directory()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
