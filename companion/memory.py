import asyncio
import json
import logging
import math
import os
import random
import re
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
from datetime import timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo
import numpy as np
from dotenv import load_dotenv

from . import memory_common

load_dotenv(os.path.join(memory_common.REPO_ROOT, ".env"))
REPO_ROOT = memory_common.REPO_ROOT

redact_secrets = memory_common.redact_secrets
logger = memory_common.logger
logger.setLevel(logging.INFO)
if not logger.handlers:
    _log_handler = logging.StreamHandler()
    _log_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(_log_handler)
logger.propagate = False


def _redact_log_part(value):
    if isinstance(value, str) or isinstance(value, BaseException):
        return memory_common.redact_secrets(value)
    return value


class _RedactSecrets(logging.Filter):
    """Drop tokens from every companion log line, including exception text."""

    def filter(self, record):
        record.msg = _redact_log_part(record.msg)
        if isinstance(record.args, dict):
            record.args = {
                key: _redact_log_part(item) for key, item in record.args.items()
            }
        elif record.args:
            record.args = tuple(_redact_log_part(item) for item in record.args)
        return True


logger.addFilter(_RedactSecrets())

from .memory_common import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    ARCHIVE_CHUNKS_ENV,
    ARCHIVE_CHUNK_CHARS,
    ARCHIVE_CHUNK_MIN_CHARS,
    ARCHIVE_DIR,
    ARCHIVE_EMBEDDINGS_PATH,
    ARCHIVE_EVAL_CASES_ENV,
    ARCHIVE_RECENCY_WEIGHT_ENV,
    ARCHIVE_SKIP_GREETINGS_ENV,
    BACKGROUND_SUMMARY_ENV,
    DATA_DIR,
    DEFAULT_API_MAX_RETRIES,
    DEFAULT_API_RETRY_BASE_SECONDS,
    DEFAULT_API_RETRY_MAX_SECONDS,
    DEFAULT_ARCHIVE_RECENCY_WEIGHT,
    DEFAULT_TIMEZONE,
    DIARY_MAX_CHARS_ENV,
    EMBEDDINGS_CACHE_PATH,
    EMBEDDING_CACHE_KEY,
    EMBEDDING_MODEL,
    FACTS_LIFECYCLE_ENV,
    FACTS_PATH,
    PINNED_FACTS_ENV,
    HISTORY_PATH,
    IMAGES_ENV,
    IMAGE_MEMORY_ENV,
    InternalServerError,
    KEEP_AFTER_SUMMARY,
    MIN_NOTICEABLE_GAP,
    MODEL,
    MemoryCommitError,
    OpenAI,
    PASSAGE_PREFIX,
    PERSONALITY_PATH,
    PROMPTS_DIR,
    QUERY_PREFIX,
    RateLimitError,
    SUMMARIZE_THRESHOLD,
    SUMMARY_PATH,
    SYSTEM_PROMPT_PATH,
    USAGE_LOG_PATH,
    _archive_bool_enabled,
    _archive_cache,
    _archive_cache_mode,
    _archive_embeddings_cache,
    _archive_files_cache,
    _client,
    _embedder,
    _facts_cache,
    _facts_embeddings_cache,
    _memory_write_lock,
    archive_chunks_enabled,
    archive_recency_weight,
    archive_skip_greetings_enabled,
    background_summary_enabled,
    call_with_retry,
    datetime,
    facts_lifecycle_enabled,
    get_client,
    get_embedder,
    pinned_facts_enabled,
    image_memory_enabled,
    images_enabled,
)

from .memory_diary import (
    COMMIT_VERSION,
    _SUMMARY_SYSTEM_PROMPT,
    _SummaryGate,
    _append_facts_once,
    _background_tasks,
    _closed_summary_text,
    _commit_path,
    _enforce_diary_cap,
    _summary_char_metrics,
    _summary_gate,
    _write_commit,
    append_turn_message,
    auto_summarize,
    diary_max_chars,
    drain_background_summary,
    finish_pending_commit,
    format_summary_dialogue,
    prepare_turn_history,
    recover_memory_commit,
    run_background_summary,
    save_summary,
    schedule_background_summary,
    snapshot_previous_diary,
)

from .memory_facts import (
    _normalize_fact,
    _parse_fact_ops,
    _plan_fact_ops,
    _unique_new_facts,
    get_relevant_facts,
    load_embeddings_cache,
    load_facts,
    save_embeddings_cache,
    save_facts,
)

from .memory_archive import (
    _format_ranked_archive,
    _print_archive_eval,
    archive_content_words,
    archive_embedding_cache_key,
    archive_fragment_text,
    evaluate_archive_cases,
    get_relevant_archive,
    load_archive,
    load_archive_embeddings_cache,
    recency_bonus,
    save_archive_embeddings_cache,
    save_to_archive,
    split_archive_message,
    strip_stage_directions,
)

from .memory_usage import (
    DIARY_CHAR_FLAG,
    _reply_context_metrics,
    discard_reply_context_metrics,
    log_token_usage,
    note_image_memory_chars,
    note_reply_image_count,
    replace_user_message_text,
    save_reply_history,
)

from .memory_history import (
    VARIETY_LOOKBACK,
    VARIETY_NOTE_PREFIX,
    VARIETY_NOTE_TAIL,
    VARIETY_OPENING_WORDS,
    VARIETY_STOCK_LIMIT,
    _strip_history_emoji_enabled,
    build_messages,
    build_time_note,
    build_variety_note,
    current_zone,
    format_event_day,
    format_event_stamp,
    format_gap,
    format_local_datetime,
    load_history,
    load_text,
    local_now,
    parse_timestamp,
    repeated_phrases,
    reply_openings,
    save_history,
    stamp_message,
    strip_assistant_emoji,
    variety_hint_enabled,
    variety_hint_soft_enabled,
)

load_embeddings_cache()
load_archive_embeddings_cache()
_facts_cache = memory_common._facts_cache
_facts_embeddings_cache = memory_common._facts_embeddings_cache
_archive_cache = memory_common._archive_cache
_archive_embeddings_cache = memory_common._archive_embeddings_cache
_archive_cache_mode = memory_common._archive_cache_mode


def main(argv=None):
    """python -m companion.memory eval-archive PATH

    PATH or COMPANION_ARCHIVE_EVAL_CASES is JSON/JSONL outside the repository.
    Code 0 when every case is a hit. Code 1 when there is a miss or an error. Code 2 is a bad invocation.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] != ["eval-archive"]:
        print("Usage: python -m companion.memory eval-archive PATH")
        return 2
    if len(args) > 2:
        print("Usage: python -m companion.memory eval-archive PATH")
        return 2
    path = args[1] if len(args) > 1 else (os.getenv(ARCHIVE_EVAL_CASES_ENV) or "").strip()
    if not path:
        print("Pass a path to the cases file, or set COMPANION_ARCHIVE_EVAL_CASES.")
        return 2
    try:
        report = evaluate_archive_cases(path)
    except OSError:
        print("Could not read the cases file.")
        return 2
    except ValueError as exc:
        print(f"Invalid cases file: {exc}")
        return 2
    _print_archive_eval(report)
    if report["hits"] == report["total"]:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

__all__ = [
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
    '_SUMMARY_SYSTEM_PROMPT',
    '_SummaryGate',
    '_append_facts_once',
    '_archive_bool_enabled',
    '_archive_cache',
    '_archive_cache_mode',
    '_archive_embeddings_cache',
    '_archive_files_cache',
    '_background_tasks',
    '_client',
    '_closed_summary_text',
    '_commit_path',
    '_embedder',
    '_enforce_diary_cap',
    '_facts_cache',
    '_facts_embeddings_cache',
    '_format_ranked_archive',
    '_memory_write_lock',
    '_normalize_fact',
    '_parse_fact_ops',
    '_plan_fact_ops',
    '_print_archive_eval',
    '_reply_context_metrics',
    '_strip_history_emoji_enabled',
    '_summary_char_metrics',
    '_summary_gate',
    '_unique_new_facts',
    '_write_commit',
]
