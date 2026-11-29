"""Where a test puts a stand-in: the module the code reads the name from."""

import companion.memory as memory
import companion.memory_archive as memory_archive
import companion.memory_common as memory_common
import companion.memory_diary as memory_diary
import companion.memory_facts as memory_facts
import companion.memory_history as memory_history
import companion.memory_usage as memory_usage

STATE = {
    "ARCHIVE_DIR": memory_common,
    "ARCHIVE_EMBEDDINGS_PATH": memory_common,
    "DATA_DIR": memory_common,
    "EMBEDDINGS_CACHE_PATH": memory_common,
    "FACTS_PATH": memory_common,
    "HISTORY_PATH": memory_common,
    "KEEP_AFTER_SUMMARY": memory_common,
    "OpenAI": memory_common,
    "PERSONALITY_PATH": memory_common,
    "SUMMARIZE_THRESHOLD": memory_common,
    "SUMMARY_PATH": memory_common,
    "SYSTEM_PROMPT_PATH": memory_common,
    "USAGE_LOG_PATH": memory_common,
    "_archive_cache": memory_common,
    "_archive_cache_mode": memory_common,
    "_archive_embeddings_cache": memory_common,
    "_client": memory_common,
    "_embedder": memory_common,
    "_facts_cache": memory_common,
    "_facts_embeddings_cache": memory_common,
    "_reply_context_metrics": memory_usage,
    "_summary_gate": memory_diary,
    "datetime": memory_common,
}

FUNCS = {
    "_enforce_diary_cap": memory_diary,
    "_summary_char_metrics": memory_diary,
    "snapshot_previous_diary": memory_diary,
    "_write_commit": memory_diary,
    "auto_summarize": memory_diary,
    "get_embedder": memory_common,
    "get_relevant_archive": memory_archive,
    "get_relevant_facts": memory_facts,
    "load_archive": memory_archive,
    "load_facts": memory_facts,
    "load_history": memory_history,
    "load_text": memory_history,
    "log_token_usage": memory_usage,
    "save_archive_embeddings_cache": memory_archive,
    "save_embeddings_cache": memory_facts,
    "save_facts": memory_facts,
    "save_history": memory_history,
    "save_summary": memory_diary,
    "save_to_archive": memory_archive,
    "split_archive_message": memory_archive,
    "strip_stage_directions": memory_archive,
}


def read(name):
    module = STATE.get(name)
    if module is None:
        module = FUNCS.get(name, memory)
    return getattr(module, name)


def write(name, value):
    if name in FUNCS:
        setattr(FUNCS[name], name, value)
        setattr(memory, name, value)
        return
    setattr(STATE.get(name, memory), name, value)
