"""The public names on memory stay in place after the module was split.

Run from the repository root: python tests/test_memory_api.py
No network.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory as memory
import companion.memory_facts as memory_facts
import companion.memory_archive as memory_archive
import companion.memory_history as memory_history
from companion.memory import load_dotenv

PUBLIC = (
    'APIConnectionError',
    'APIStatusError',
    'APITimeoutError',
    'ARCHIVE_CHUNKS_ENV',
    'ARCHIVE_CHUNK_CHARS',
    'ARCHIVE_CHUNK_MIN_CHARS',
    'ARCHIVE_DIR',
    'ARCHIVE_EMBEDDINGS_PATH',
    'ARCHIVE_EVAL_CASES_ENV',
    'ARCHIVE_RECENCY_WEIGHT_ENV',
    'ARCHIVE_SKIP_GREETINGS_ENV',
    'BACKGROUND_SUMMARY_ENV',
    'COMMIT_VERSION',
    'DATA_DIR',
    'DEFAULT_API_MAX_RETRIES',
    'DEFAULT_API_RETRY_BASE_SECONDS',
    'DEFAULT_API_RETRY_MAX_SECONDS',
    'DEFAULT_ARCHIVE_RECENCY_WEIGHT',
    'DEFAULT_TIMEZONE',
    'DIARY_CHAR_FLAG',
    'DIARY_MAX_CHARS_ENV',
    'EMBEDDINGS_CACHE_PATH',
    'EMBEDDING_CACHE_KEY',
    'EMBEDDING_MODEL',
    'FACTS_LIFECYCLE_ENV',
    'FACTS_PATH',
    'PINNED_FACTS_ENV',
    'HISTORY_PATH',
    'IMAGES_ENV',
    'IMAGE_MEMORY_ENV',
    'InternalServerError',
    'KEEP_AFTER_SUMMARY',
    'MIN_NOTICEABLE_GAP',
    'MODEL',
    'MemoryCommitError',
    'OpenAI',
    'PASSAGE_PREFIX',
    'PERSONALITY_PATH',
    'PROMPTS_DIR',
    'QUERY_PREFIX',
    'RateLimitError',
    'SUMMARIZE_THRESHOLD',
    'SUMMARY_PATH',
    'SYSTEM_PROMPT_PATH',
    'USAGE_LOG_PATH',
    'VARIETY_LOOKBACK',
    'VARIETY_NOTE_PREFIX',
    'VARIETY_NOTE_TAIL',
    'VARIETY_OPENING_WORDS',
    'VARIETY_STOCK_LIMIT',
    'ZoneInfo',
    'append_turn_message',
    'archive_chunks_enabled',
    'archive_content_words',
    'archive_embedding_cache_key',
    'archive_fragment_text',
    'archive_recency_weight',
    'archive_skip_greetings_enabled',
    'asyncio',
    'auto_summarize',
    'background_summary_enabled',
    'build_messages',
    'build_time_note',
    'build_variety_note',
    'call_with_retry',
    'current_zone',
    'datetime',
    'diary_max_chars',
    'discard_reply_context_metrics',
    'drain_background_summary',
    'evaluate_archive_cases',
    'facts_lifecycle_enabled',
    'finish_pending_commit',
    'pinned_facts_enabled',
    'format_event_day',
    'format_event_stamp',
    'format_gap',
    'format_local_datetime',
    'format_summary_dialogue',
    'get_client',
    'get_embedder',
    'get_relevant_archive',
    'get_relevant_facts',
    'image_memory_enabled',
    'images_enabled',
    'json',
    'load_archive',
    'load_archive_embeddings_cache',
    'load_dotenv',
    'load_embeddings_cache',
    'load_facts',
    'load_history',
    'load_text',
    'local_now',
    'log_token_usage',
    'logger',
    'logging',
    'main',
    'math',
    'note_image_memory_chars',
    'note_reply_image_count',
    'np',
    'os',
    'parse_timestamp',
    'parsedate_to_datetime',
    'prepare_turn_history',
    'random',
    're',
    'recency_bonus',
    'recover_memory_commit',
    'repeated_phrases',
    'replace_user_message_text',
    'reply_openings',
    'run_background_summary',
    'save_archive_embeddings_cache',
    'save_embeddings_cache',
    'save_facts',
    'save_history',
    'save_reply_history',
    'save_summary',
    'save_to_archive',
    'schedule_background_summary',
    'snapshot_previous_diary',
    'split_archive_message',
    'stamp_message',
    'strip_assistant_emoji',
    'strip_stage_directions',
    'sys',
    'tempfile',
    'threading',
    'time',
    'timedelta',
    'timezone',
    'unicodedata',
    'uuid',
    'variety_hint_enabled',
    'variety_hint_soft_enabled',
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


def test_public_names_import_from_memory():
    missing = [name for name in PUBLIC if not hasattr(memory, name)]
    assert missing == [], missing
    namespace = {}
    exec("from companion.memory import " + ", ".join(PUBLIC), namespace)
    for name in PUBLIC:
        assert namespace[name] is getattr(memory, name), name
    assert load_dotenv is memory.load_dotenv
    print("public import ok")


def test_functions_read_names_from_memory():
    previous = {
        "load_text": memory.load_text,
        "get_relevant_facts": memory.get_relevant_facts,
        "get_relevant_archive": memory.get_relevant_archive,
    }
    memory.load_text = lambda path: ""
    memory_history.load_text = memory.load_text
    memory.get_relevant_facts = lambda user_message, top_k=4: "PATCHED-FACTS"
    memory_facts.get_relevant_facts = memory.get_relevant_facts
    memory.get_relevant_archive = lambda user_message, top_k=3: ""
    memory_archive.get_relevant_archive = memory.get_relevant_archive
    try:
        messages = memory.build_messages([], user_message="привет")
    finally:
        memory.load_text = previous["load_text"]
        memory_history.load_text = memory.load_text
        memory.get_relevant_facts = previous["get_relevant_facts"]
        memory_facts.get_relevant_facts = memory.get_relevant_facts
        memory.get_relevant_archive = previous["get_relevant_archive"]
        memory_archive.get_relevant_archive = memory.get_relevant_archive
    assert "PATCHED-FACTS" in messages[0]["content"]
    print("patch lands ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_public_names_import_from_memory()
    test_functions_read_names_from_memory()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
