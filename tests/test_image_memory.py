"""A photo description in history only when COMPANION_IMAGE_MEMORY and COMPANION_IMAGES are on.

Run from the repository root: python tests/test_image_memory.py
No network, Telegram, or live keys.
"""

import asyncio
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.bot as bot
import companion.memory as memory
import companion.memory_common as memory_common
import companion.memory_diary as memory_diary
import companion.memory_usage as memory_usage
from test_images import (
    FakeMessage,
    Recorder,
    answer_texts,
    assert_logs_clean,
    assert_no_payload,
    file_entry,
    jpeg,
    make_history,
    photo_message,
    plant_memory,
    read_history,
    sandbox,
    set_flag,
    tree_state,
    usage_rows,
    wait_until,
)

DESC = "ты в серой худи у окна, вечер, снег за стеклом"
MARKER = "[[mem]]"
CLOSE = "[[/mem]]"


def wrapped(body):
    return f"{MARKER}{body}{CLOSE}"


def reply_with(body, visible="смотрю"):
    return f"{visible} {wrapped(body)}"


def enable(memory_flag="1", background=None):
    set_flag(memory.IMAGE_MEMORY_ENV, memory_flag)
    set_flag(memory.BACKGROUND_SUMMARY_ENV, background)


def photo_line(content):
    line, _sep, caption = content.partition("\n")
    return line, caption


def assert_clean_chat(text):
    folded = text.casefold()
    assert "[[mem" not in folded, text
    assert "[[/mem" not in folded, text


def assert_history_clean(history):
    assert isinstance(history, list)
    for item in history:
        assert isinstance(item.get("content"), str)
        assert_clean_chat(item["content"])
        assert "base64" not in item["content"]
        assert "data:image" not in item["content"]


def usage_text():
    path = memory_common.USAGE_LOG_PATH
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def assert_usage_hides(secret):
    assert secret not in usage_text()
    assert "[[mem" not in usage_text().casefold()


def last_reply_row():
    rows = [row for row in usage_rows() if row["call_type"] == "reply"]
    assert rows
    return rows[-1]


def test_flag_and_parser():
    assert memory.IMAGE_MEMORY_ENV == "COMPANION_IMAGE_MEMORY"
    saved_images = os.environ.get(memory.IMAGES_ENV)
    saved_memory = os.environ.get(memory.IMAGE_MEMORY_ENV)
    try:
        set_flag(memory.IMAGES_ENV, None)
        set_flag(memory.IMAGE_MEMORY_ENV, "1")
        assert memory.image_memory_enabled() is False
        set_flag(memory.IMAGES_ENV, "1")
        for value in (None, "", "0", "false", "False", "yes", "2", "1.0", " truee "):
            set_flag(memory.IMAGE_MEMORY_ENV, value)
            assert memory.image_memory_enabled() is False, value
        for value in ("1", " 1 ", "true", "TRUE", " True\t"):
            set_flag(memory.IMAGE_MEMORY_ENV, value)
            assert memory.image_memory_enabled() is True, value
        set_flag(memory.IMAGES_ENV, "yes")
        set_flag(memory.IMAGE_MEMORY_ENV, "true")
        assert memory.image_memory_enabled() is False
    finally:
        set_flag(memory.IMAGES_ENV, saved_images)
        set_flag(memory.IMAGE_MEMORY_ENV, saved_memory)

    visible, description = bot.extract_image_memory(None)
    assert (visible, description) == ("", None)
    visible, description = bot.extract_image_memory(reply_with(DESC))
    assert visible == "смотрю"
    assert description == DESC
    visible, description = bot.extract_image_memory(
        f"смотри {wrapped('')} и {wrapped(DESC)} ещё {wrapped('хвост')}"
    )
    assert description == DESC
    assert "хвост" not in visible
    assert " ".join(visible.split()) == "смотри и ещё"
    assert_clean_chat(visible)

    visible, description = bot.extract_image_memory("привет [[mem]]ты у окна")
    assert visible == "привет"
    assert description is None
    assert_clean_chat(visible)

    visible, description = bot.extract_image_memory(
        f"привет {wrapped('ты у окна')} хвост [[mem]]ещё"
    )
    assert description == "ты у окна"
    assert visible == "привет  хвост"
    assert "ещё" not in visible
    assert_clean_chat(visible)

    visible, description = bot.extract_image_memory("[[MEM]]ты у окна[[/MEM]]")
    assert description == "ты у окна"
    assert visible == ""

    visible, description = bot.extract_image_memory(
        f"a {wrapped('а' * 400)} b {wrapped('ты у окна')}"
    )
    assert description == "ты у окна"
    assert "b" in visible
    assert "а" * 20 not in visible
    assert_clean_chat(visible)

    visible, description = bot.extract_image_memory(
        "вижу [[mem]]ты у окна\nвечер, снег[[/mem]]"
    )
    assert visible == "вижу"
    assert description == "ты у окна вечер, снег"

    sentence = "Ты в серой худи у окна, вечер, снег за стеклом."
    cut = bot.limit_image_description(sentence + " " + ("б" * 400))
    assert cut == sentence
    words = "серая худи у окна " + ("б" * 400)
    assert bot.limit_image_description(words) == "серая худи у окна"
    assert bot.limit_image_description("а" * 400) is None
    long_words = " ".join(["слово"] * 90)
    cut = bot.limit_image_description(long_words)
    assert cut is not None
    assert len(cut) <= bot.IMAGE_MEMORY_MAX_CHARS
    assert long_words.startswith(cut)
    assert long_words[len(cut)] == " "
    assert cut.split()[-1] == "слово"
    exact = "я" * bot.IMAGE_MEMORY_MAX_CHARS
    assert bot.limit_image_description(exact) == exact
    print("flag and parser ok")


def test_memory_off_keeps_placeholder_and_marker():
    blob = jpeg("OFF")
    files = {"pic": file_entry(blob)}
    raw = reply_with(DESC)
    for memory_flag in (None, "", "0", "false", "yes"):
        for background in (None, "1"):
            message = photo_message("pic", blob, caption="смотри закат")
            with sandbox(files) as (temp, capture, client):
                enable(memory_flag, background)
                client.script["companion-main"] = raw
                asyncio.run(bot.handle_message(message))
                assert message.answers == [(raw, "Markdown")]
                call = client.completions_api.calls[-1]
                assert call["messages"][-1]["role"] == "user"
                assert isinstance(call["messages"][-1]["content"], list)
                assert bot.IMAGE_MEMORY_NOTE not in str(call["messages"][:-1])
                history = read_history()
                assert history[-2]["content"] == "[photo]\nсмотри закат"
                assert history[-1]["content"] == raw
                row = last_reply_row()
                assert row["image_count"] == 1
                assert "image_memory_chars" not in row
                assert_usage_hides(DESC)
                assert_no_payload(temp, [blob])
                assert_logs_clean(capture, [blob])
    print("memory off ok")


def test_images_off_ignores_memory_flag():
    blob = jpeg("NOIMG")
    files = {"pic": file_entry(blob)}
    message = photo_message("pic", blob, caption="смотри")
    with sandbox(files, images=None) as (_temp, _capture, client):
        enable("1")
        asyncio.run(bot.handle_message(message))
        assert message.answers == []
        assert client.completions_api.calls == []
        assert read_history() is None
    print("images off ok")


def test_description_is_stored_and_stripped():
    blob = jpeg("KEEP")
    files = {"pic": file_entry(blob)}
    raw = reply_with(DESC)
    for memory_flag in ("1", "true"):
        for background in (None, "1"):
            message = photo_message("pic", blob, caption="где мой чай")
            with sandbox(files) as (temp, capture, client):
                enable(memory_flag, background)
                plant_memory()
                recorder = Recorder()
                memory.get_embedder = lambda: recorder
                memory_common.get_embedder = memory.get_embedder
                memory.save_history([
                    {
                        "role": "user",
                        "content": "[photo]",
                        "timestamp": "2026-04-01T00:00:00+03:00",
                    },
                    {
                        "role": "assistant",
                        "content": "видела",
                        "timestamp": "2026-04-01T00:00:01+03:00",
                    },
                ])
                client.script["companion-main"] = raw
                asyncio.run(bot.handle_message(message))
                assert message.answers == [("смотрю", "Markdown")]
                assert_clean_chat(message.answers[0][0])
                assert DESC not in message.answers[0][0]
                assert len(client.completions_api.calls) == 1
                call = client.completions_api.calls[0]
                assert call["model"] == memory.MODEL
                messages = call["messages"]
                assert messages[-1] == {
                    "role": "system",
                    "content": bot.IMAGE_MEMORY_NOTE,
                }
                user = messages[-2]
                assert user["role"] == "user"
                assert user["content"][0]["text"] == "[photo]\nгде мой чай"
                assert user["content"][1]["type"] == "image_url"
                for item in messages[:-1]:
                    content = item["content"]
                    if isinstance(content, str):
                        assert "[[mem" not in content.casefold()
                joined = "\n".join(recorder.texts)
                assert "query: где мой чай" in joined
                assert DESC not in joined
                assert "[photo:" not in joined
                history = read_history()
                assert_history_clean(history)
                assert history[0]["content"] == "[photo]"
                line, caption = photo_line(history[-2]["content"])
                assert line == f"[photo: {DESC}]"
                assert caption == "где мой чай"
                assert history[-1]["content"] == "смотрю"
                assert "служебную строку" not in history[-2]["content"]
                row = last_reply_row()
                assert row["image_count"] == 1
                assert row["image_memory_chars"] == len(DESC)
                assert isinstance(row["image_memory_chars"], int)
                assert_usage_hides(DESC)
                assert DESC not in "\n".join(capture.lines)
                assert_no_payload(temp, [blob])
                assert_logs_clean(capture, [blob])

                def follow(kwargs):
                    return "дальше расскажу"

                client.script["companion-main"] = follow
                text = FakeMessage("а что дальше")
                asyncio.run(bot.handle_message(text))
                later = client.completions_api.calls[-1]["messages"]
                seen = [
                    item["content"]
                    for item in later
                    if isinstance(item.get("content"), str)
                ]
                assert f"[photo: {DESC}]\nгде мой чай" in seen
                assert "смотрю" in seen
                assert all(
                    not isinstance(item.get("content"), list) for item in later
                )
    print("stored and stripped ok")


def test_empty_malformed_and_multiple_markers():
    blob = jpeg("MARK")
    files = {"pic": file_entry(blob)}
    cases = (
        (wrapped(DESC), f"[photo: {DESC}]", True),
        ("   \n", "[photo]", False),
        (None, "[photo]", False),
        ("привет [[mem]]ты у окна", "[photo]", False),
        (
            f"привет {wrapped('ты у окна')} хвост [[MEM]]ещё",
            "[photo: ты у окна]",
            True,
        ),
        (
            f"смотри {wrapped('')} {wrapped(DESC)} ещё {wrapped('хвост')}",
            f"[photo: {DESC}]",
            True,
        ),
    )
    for raw, label, stored in cases:
        for background in (None, "1"):
            message = photo_message("pic", blob, caption="кадр")
            with sandbox(files) as (_temp, capture, client):
                enable("1", background)
                client.script["companion-main"] = raw
                asyncio.run(bot.handle_message(message))
                parsed, _description = bot.extract_image_memory(raw)
                visible = parsed or bot.IMAGE_EMPTY_REPLY
                assert message.answers == [(visible, "Markdown")], (raw, background)
                assert_clean_chat(message.answers[0][0])
                history = read_history()
                assert_history_clean(history)
                line, caption = photo_line(history[-2]["content"])
                assert line == label, (raw, background, line)
                assert caption == "кадр"
                assert history[-1]["content"] == visible
                row = last_reply_row()
                if stored:
                    assert row["image_memory_chars"] == len(line[len("[photo: "):-1])
                else:
                    assert "image_memory_chars" not in row
                assert_usage_hides(DESC)
                if isinstance(raw, str) and wrapped("хвост") in raw:
                    assert "хвост" not in message.answers[0][0]
                    assert "хвост" not in history[-1]["content"]
                assert_logs_clean(capture, [blob])
    print("markers ok")


def test_length_limit_on_the_turn():
    blob = jpeg("LONG")
    files = {"pic": file_entry(blob)}
    sentence = "Ты в серой худи у окна, вечер, снег за стеклом."
    long_sentence = sentence + " " + ("б" * 400)
    words = " ".join(["серая"] * 80)
    assert len(words) > bot.IMAGE_MEMORY_MAX_CHARS
    cases = (
        (long_sentence, sentence),
        (words, bot.limit_image_description(words)),
        ("а" * 400, None),
    )
    for body, expected in cases:
        message = photo_message("pic", blob, caption="кадр")
        with sandbox(files) as (_temp, _capture, client):
            enable("1")
            client.script["companion-main"] = reply_with(body, "вижу")
            asyncio.run(bot.handle_message(message))
            assert message.answers == [("вижу", "Markdown")]
            assert_clean_chat(message.answers[0][0])
            history = read_history()
            line, caption = photo_line(history[-2]["content"])
            assert caption == "кадр"
            if expected is None:
                assert line == "[photo]"
                assert "image_memory_chars" not in last_reply_row()
            else:
                assert line == f"[photo: {expected}]"
                assert len(expected) <= bot.IMAGE_MEMORY_MAX_CHARS
                assert body.startswith(expected)
                if len(body) > len(expected):
                    assert body[len(expected)] == " "
                assert last_reply_row()["image_memory_chars"] == len(expected)
                assert expected not in usage_text() or expected == "вижу"
                assert_usage_hides(expected)
    print("length limit ok")


def test_album_one_description():
    blobs = [jpeg("ALB-A"), jpeg("ALB-B")]
    files = {"a": file_entry(blobs[0]), "b": file_entry(blobs[1])}
    body = "1) ты у окна. 2) снег за стеклом"
    raw = reply_with(body, "как красиво")
    for background in (None, "1"):
        first = photo_message("a", blobs[0], group="grp", message_id=1)
        second = photo_message(
            "b", blobs[1], caption="смотри", group="grp", message_id=2
        )
        with sandbox(files) as (temp, capture, client):
            enable("1", background)
            bot.ALBUM_DEBOUNCE_SECONDS = 0.15
            client.script["companion-main"] = raw

            async def scenario():
                await bot.handle_message(first)
                await bot.handle_message(second)
                await wait_until(
                    lambda: answer_texts([first, second]) == ["как красиво"]
                )

            asyncio.run(scenario())
            assert len(client.completions_api.calls) == 1
            call = client.completions_api.calls[0]
            assert call["messages"][-1]["content"] == bot.IMAGE_MEMORY_NOTE
            parts = call["messages"][-2]["content"]
            images = [part for part in parts if part["type"] == "image_url"]
            assert len(images) == 2
            assert parts[0]["text"] == "[2 photos]\nсмотри"
            assert first.answers == []
            assert second.answers == [("как красиво", "Markdown")]
            history = read_history()
            assert_history_clean(history)
            assert history[-2]["content"] == f"[2 photos: {body}]\nсмотри"
            assert history[-1]["content"] == "как красиво"
            assert last_reply_row()["image_count"] == 2
            assert last_reply_row()["image_memory_chars"] == len(body)
            assert_usage_hides(body)
            assert_no_payload(temp, blobs)
            assert_logs_clean(capture, blobs)
    print("album ok")


def test_summary_sees_description_only_after_it_is_stored():
    blob = jpeg("DIARY")
    files = {"pic": file_entry(blob)}
    raw = reply_with(DESC)

    def run(background, history_len, expect_description):
        release = threading.Event()
        started = threading.Event()
        seen = {}

        def fake_summarize(history, reload_history=False):
            seen["reload"] = reload_history
            seen["contents"] = [
                item.get("content")
                for item in history
                if isinstance(item, dict)
            ]
            started.set()
            assert release.wait(3)
            return list(history)

        message = photo_message("pic", blob, caption="к порогу")
        with sandbox(files) as (_temp, _capture, client):
            enable("1", background)
            memory.save_history(make_history(history_len))
            memory.auto_summarize = fake_summarize
            memory_diary.auto_summarize = memory.auto_summarize
            client.script["companion-main"] = raw
            try:
                async def scenario():
                    task = asyncio.create_task(bot.handle_message(message))
                    assert await asyncio.to_thread(started.wait, 3)
                    release.set()
                    await task
                    await memory.drain_background_summary()

                asyncio.run(scenario())
            finally:
                release.set()
            history = read_history()
            assert history[-2]["content"] == f"[photo: {DESC}]\nк порогу"
            assert history[-1]["content"] == "смотрю"
            assert_history_clean(history)
            blob_text = "\n".join(
                item for item in seen["contents"] if isinstance(item, str)
            )
            if expect_description:
                assert seen["reload"] is True
                assert f"[photo: {DESC}]" in blob_text
            else:
                assert seen["reload"] is False
                assert "[photo]\nк порогу" in blob_text
                assert f"[photo: {DESC}]" not in blob_text

    run(None, memory_common.SUMMARIZE_THRESHOLD - 1, False)
    run("1", memory_common.SUMMARIZE_THRESHOLD, True)
    print("summary timing ok")


def test_skips_when_the_photo_line_is_gone():
    blob = jpeg("GONE")
    files = {"pic": file_entry(blob)}
    raw = reply_with(DESC, "смотрю")

    def drop_on_disk(_kwargs):
        history = memory.load_history()
        kept = [
            item for item in history
            if not (
                item.get("role") == "user"
                and isinstance(item.get("content"), str)
                and item["content"].startswith("[photo]")
            )
        ]
        memory.save_history(kept)
        return raw

    message = photo_message("pic", blob, caption="кадр")
    with sandbox(files) as (_temp, _capture, client):
        enable("1", "1")
        memory.save_history(make_history(2))
        before = [item["content"] for item in make_history(2)]
        client.script["companion-main"] = drop_on_disk
        asyncio.run(bot.handle_message(message))
        assert message.answers == [("смотрю", "Markdown")]
        history = read_history()
        assert [item["content"] for item in history] == before + ["смотрю"]
        assert_history_clean(history)
        assert "image_memory_chars" not in last_reply_row()
        assert last_reply_row()["image_count"] == 1

    def drop_in_summary(history, reload_history=False):
        assert reload_history is False
        return [
            item for item in history
            if not (
                isinstance(item, dict)
                and isinstance(item.get("content"), str)
                and item["content"].startswith("[photo]")
            )
        ]

    message = photo_message("pic", blob, caption="кадр")
    with sandbox(files) as (_temp, _capture, client):
        enable("1", None)
        seeded = make_history(memory_common.SUMMARIZE_THRESHOLD - 1)
        memory.save_history(seeded)
        memory.auto_summarize = drop_in_summary
        memory_diary.auto_summarize = memory.auto_summarize
        client.script["companion-main"] = raw
        asyncio.run(bot.handle_message(message))
        assert message.answers == [("смотрю", "Markdown")]
        history = read_history()
        assert [item["content"] for item in history[:-1]] == [
            item["content"] for item in seeded
        ]
        assert history[-1]["content"] == "смотрю"
        assert_history_clean(history)
        assert "image_memory_chars" not in last_reply_row()
    print("missing line ok")


def test_replace_locks_and_leaves_other_lines():
    with sandbox() as (_temp, capture, _client):
        original = [
            {
                "role": "user",
                "content": "раньше",
                "timestamp": "2026-04-01T00:00:00+03:00",
            },
            {
                "role": "assistant",
                "content": "да",
                "timestamp": "2026-04-01T00:00:01+03:00",
            },
        ]
        memory.save_history(original)
        raw = open(memory_common.HISTORY_PATH, "rb").read()
        assert memory.replace_user_message_text("нет", "[photo]", "[photo: x]") is False
        assert memory.replace_user_message_text(
            "2026-04-01T00:00:00+03:00", "[photo]", "[photo: x]"
        ) is False
        assert open(memory_common.HISTORY_PATH, "rb").read() == raw

        held = threading.Event()
        release = threading.Event()

        def hold():
            with memory._memory_write_lock:
                held.set()
                assert release.wait(3)

        locker = threading.Thread(target=hold)
        locker.start()
        assert held.wait(3)
        done = threading.Event()
        outcome = {}

        def run():
            outcome["ok"] = memory.replace_user_message_text(
                "2026-04-01T00:00:00+03:00", "раньше", "потом"
            )
            done.set()

        worker = threading.Thread(target=run)
        worker.start()
        assert done.wait(0.2) is False
        release.set()
        assert done.wait(3)
        locker.join(3)
        worker.join(3)
        assert outcome["ok"] is True
        history = read_history()
        assert history[0]["content"] == "потом"
        assert history[0]["timestamp"] == original[0]["timestamp"]
        assert history[1] == original[1]
        assert "потом" not in "\n".join(capture.lines)
    print("replace ok")


def test_metric_rejects_text():
    saved = memory_usage._reply_context_metrics
    memory_usage._reply_context_metrics = {"history_chars": 3}
    try:
        memory.note_image_memory_chars(DESC)
        assert "image_memory_chars" not in memory_usage._reply_context_metrics
        memory.note_image_memory_chars(True)
        assert "image_memory_chars" not in memory_usage._reply_context_metrics
        memory.note_image_memory_chars(-1)
        assert "image_memory_chars" not in memory_usage._reply_context_metrics
        memory.note_image_memory_chars(len(DESC))
        assert memory_usage._reply_context_metrics["image_memory_chars"] == len(DESC)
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
        test_flag_and_parser()
        test_memory_off_keeps_placeholder_and_marker()
        test_images_off_ignores_memory_flag()
        test_description_is_stored_and_stripped()
        test_empty_malformed_and_multiple_markers()
        test_length_limit_on_the_turn()
        test_album_one_description()
        test_summary_sees_description_only_after_it_is_stored()
        test_skips_when_the_photo_line_is_gone()
        test_replace_locks_and_leaves_other_lines()
        test_metric_rejects_text()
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
