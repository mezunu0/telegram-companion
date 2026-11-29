import os
import json
import re
import math
import numpy as np
from . import memory_common as common
from . import memory_history as history_mod



# Archive: monthly files, embeddings, chunks, recency, and greetings.


def _archive_index_mode():
    return "chunks" if common.archive_chunks_enabled() else "message"


def archive_embedding_cache_key():
    """Archive cache key. Without chunks it equals the previous EMBEDDING_CACHE_KEY.

    The old file of the first 500 characters stays valid while the flag is off.
    Enabled chunks append |chunks: that cache is not mixed with the old one,
    and turning the flag off again requires embeddings of the first 500 characters.
    """
    if common.archive_chunks_enabled():
        return common.EMBEDDING_CACHE_KEY + "|chunks"
    return common.EMBEDDING_CACHE_KEY

_ARCHIVE_MONTH_RE = re.compile(r"\d{4}-\d{2}")


def save_to_archive(messages, month=None):
    """Saves outgoing messages into the monthly archive with timestamps.

    month pins the file. Without it, the current month is used. A corrupt file
    is moved aside to .corrupt-*; its bytes are not overwritten.
    """
    if not messages:
        return
    if month is None:
        month = common.datetime.now().strftime("%Y-%m")
    elif not isinstance(month, str) or _ARCHIVE_MONTH_RE.fullmatch(month) is None:
        raise common.MemoryCommitError("archive month")

    os.makedirs(common.ARCHIVE_DIR, exist_ok=True)
    path = os.path.join(common.ARCHIVE_DIR, f"{month}.json")
    if not common.path_is_inside(common.ARCHIVE_DIR, path):
        raise common.MemoryCommitError("archive month")

    existing = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception as exc:
            # A corrupt file is not overwritten with new records: move it aside.
            corrupt_path = common._quarantine_corrupt_file(path)
            common.logger.warning(
                "Archive %s is corrupt and was saved as %s: %s",
                path,
                corrupt_path,
                exc,
            )
            existing = []

    # Do not overwrite a stamp_message timestamp. No timestamp means archive time.
    now_iso = common.datetime.now().isoformat(timespec="seconds")
    for msg in messages:
        msg_with_time = msg.copy()
        if not msg_with_time.get("timestamp"):
            msg_with_time["timestamp"] = now_iso
        existing.append(msg_with_time)

    common._atomic_write_json(path, existing)


def load_archive():
    """Loads every message from the monthly archive files.

    File contents stay in memory and are reread only when mtime or size
    changes. The JSON files themselves are not rewritten.
    """
    if not os.path.exists(common.ARCHIVE_DIR):
        common._archive_files_cache.clear()
        return []

    all_messages = []
    seen = set()
    for filename in sorted(os.listdir(common.ARCHIVE_DIR)):
        if _ARCHIVE_MONTH_RE.fullmatch(filename[:-5] if filename.endswith(".json") else "") is None:
            continue
        path = os.path.join(common.ARCHIVE_DIR, filename)
        if not common.path_is_inside(common.ARCHIVE_DIR, path):
            continue
        seen.add(path)
        try:
            stat = os.stat(path)
        except OSError:
            continue
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = common._archive_files_cache.get(path)
        if cached is not None and cached[0] == signature:
            all_messages.extend(cached[1])
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                messages = json.load(f)
            all_messages.extend(messages)
        except Exception:
            continue
        common._archive_files_cache[path] = (signature, messages)

    for path in list(common._archive_files_cache):
        if path not in seen:
            del common._archive_files_cache[path]
    return all_messages


def load_archive_embeddings_cache():
    """Loads the archive embedding cache from disk.

    A file without the current cache_key is unused and will be overwritten
    on the next search. The chunk key (|chunks) is not read in normal mode,
    and the old first-500-characters key is not read while chunks are on.
    The archive JSON is not changed.
    """
    if os.path.exists(common.ARCHIVE_EMBEDDINGS_PATH):
        try:
            data = np.load(common.ARCHIVE_EMBEDDINGS_PATH, allow_pickle=True).item()
            if (
                not isinstance(data, dict)
                or data.get("cache_key") != archive_embedding_cache_key()
            ):
                common._archive_cache = None
                common._archive_embeddings_cache = None
                common._archive_cache_mode = None
                return
            texts = data.get("texts")
            # An old .npy stores list[str]; list() keeps that compatible.
            common._archive_cache = list(texts) if texts is not None else None
            common._archive_embeddings_cache = data.get("embeddings")
            common._archive_cache_mode = (
                _archive_index_mode() if common._archive_cache is not None else None
            )
        except Exception:
            common._archive_cache = None
            common._archive_embeddings_cache = None
            common._archive_cache_mode = None


def save_archive_embeddings_cache(texts, embeddings):
    """Saves the archive embedding cache to disk."""
    os.makedirs(common.DATA_DIR, exist_ok=True)

    def write(handle):
        # An open file, so np.save does not append another .npy to the temp path.
        np.save(handle, {
            "texts": texts,
            "embeddings": embeddings,
            "cache_key": archive_embedding_cache_key(),
        })

    common._atomic_write(common.ARCHIVE_EMBEDDINGS_PATH, write, binary=True)



def _ensure_archive_embeddings(texts):
    """Archive embeddings: an already computed prefix is not encoded again.

    Cache format: {"texts", "embeddings", "cache_key"}. Texts are stored
    without the e5 prefix; it is added only in encode. A cache without the
    current key never reaches here and is computed once from scratch. If the
    key matches and messages were appended to the archive, only the tail is
    encoded. If the texts diverged, a full recompute follows, then appends
    again. A cache from the other mode (chunks / first 500 characters) is not
    used as a prefix: the indexed text is different, so vectors are computed
    again with the same model.
    """

    mode = _archive_index_mode()
    cached_texts = common._archive_cache if common._archive_cache_mode == mode else None
    cached_embeddings = (
        common._archive_embeddings_cache if common._archive_cache_mode == mode else None
    )
    reusable = None
    if isinstance(cached_texts, list) and cached_embeddings is not None:
        embeddings = np.asarray(cached_embeddings)
        prefix_len = len(cached_texts)
        if (
            embeddings.ndim == 2
            and embeddings.shape[0] == prefix_len
            and prefix_len <= len(texts)
            and cached_texts == texts[:prefix_len]
        ):
            reusable = embeddings

    if reusable is not None and len(cached_texts) == len(texts):
        return reusable

    if reusable is None and mode == "chunks":
        common.logger.info(
            "Archive embeddings are being recomputed for chunks. "
            "The first search after turning this on can be slower."
        )

    if reusable is not None:
        fresh = common._encode_passages(texts[len(cached_texts):])
        merged = np.concatenate([reusable, np.asarray(fresh)], axis=0)
    else:
        merged = common._encode_passages(texts)

    common._archive_cache = list(texts)
    common._archive_embeddings_cache = merged
    common._archive_cache_mode = mode
    save_archive_embeddings_cache(common._archive_cache, common._archive_embeddings_cache)
    return merged


def _ends_sentence(text, index):
    nxt = index + 1
    if nxt >= len(text):
        return True
    return text[nxt].isspace()


def _last_whitespace(text, start, limit):
    for index in range(limit - 1, start - 1, -1):
        if text[index].isspace():
            return index
    return -1


def _archive_chunk_end(text, start):
    """Chunk end is no farther than ~450 characters, at a paragraph, sentence, or space."""
    limit = min(len(text), start + common.ARCHIVE_CHUNK_CHARS)
    if limit >= len(text):
        return len(text)
    min_pos = min(limit, start + common.ARCHIVE_CHUNK_MIN_CHARS)

    paragraph = text.rfind("\n\n", min_pos, limit)
    if paragraph != -1:
        return paragraph
    newline = text.rfind("\n", min_pos, limit)
    if newline != -1:
        return newline

    for index in range(limit - 1, min_pos - 1, -1):
        if text[index] in common._CHUNK_SENTENCE_END and _ends_sentence(text, index):
            return index + 1

    space = _last_whitespace(text, min_pos, limit)
    if space != -1:
        return space
    # Closer to the start than the minimum: a short chunk is better than cutting a word.
    space = _last_whitespace(text, start + 1, limit)
    if space != -1:
        return space

    index = limit
    while index < len(text) and not text[index].isspace():
        index += 1
    return index


def split_archive_message(text):
    """Chunks of about 450 characters across the whole message. A short one stays as is.

    The boundary prefers a paragraph or sentence end, otherwise a space.
    A word is not cut: a very long word may run past 450. There is no overlap.
    An empty string yields an empty list and writes nothing to disk.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    if len(text) <= common.ARCHIVE_CHUNK_CHARS:
        return [text]
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        while start < length and text[start].isspace():
            start += 1
        if start >= length:
            break
        if length - start <= common.ARCHIVE_CHUNK_CHARS:
            tail = text[start:].strip()
            if tail:
                chunks.append(tail)
            break
        end = _archive_chunk_end(text, start)
        if end <= start:
            end = min(length, start + common.ARCHIVE_CHUNK_CHARS)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end <= start:
            break
        start = end
    return chunks


def _span_is_stage_direction(inner, start, text):
    """A phrase in asterisks is a stage direction. A single word inside is stress."""
    body = inner.strip()
    if not body or not any(ch.isalpha() for ch in body):
        return False
    if any(ch.isspace() for ch in body):
        return True
    before = text[:start].rstrip()
    if not before:
        return True
    return before[-1] in common._STAGE_BEAT_END


def strip_stage_directions(text):
    """Text for the embedding: role-play *actions* removed. The source is unchanged.

    Companion lines start with an *action* in asterisks, so the first few
    hundred characters look alike. Several words in one pair of asterisks
    are removed anywhere. A single word is removed only at the start of the
    text or after a sentence end (*smiles*). *this* inside a phrase and
    **bold** stay: that is stress, not a stage direction.
    If there are no asterisks, the same string is returned: the first-500
    cache still matches while the flag is off and the text is not cut.
    """
    if not isinstance(text, str) or "*" not in text:
        return text
    current = text
    for _ in range(20):
        changed = False
        pieces = []
        pos = 0
        for match in common._STAGE_SPAN.finditer(current):
            if not _span_is_stage_direction(match.group(1), match.start(), current):
                continue
            pieces.append(current[pos:match.start()])
            pieces.append(" ")
            pos = match.end()
            changed = True
        if not changed:
            break
        pieces.append(current[pos:])
        current = "".join(pieces)
    if current == text:
        return text
    current = re.sub(r"[^\S\n]+", " ", current)
    current = re.sub(r" *\n *", "\n", current)
    return current.strip()


def _archive_chunk_units(archive):
    """Chunks tagged with the parent message. An empty slice is not indexed.

    The embedding uses text without stage directions. The display uses the
    chunk itself, asterisks included. A message shorter than a chunk yields
    one item. The archive file is not opened here.
    """
    units = []
    for msg in archive:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        for chunk in split_archive_message(content):
            embed = strip_stage_directions(chunk)
            if not isinstance(embed, str) or not embed.strip():
                continue
            unit = {"role": msg.get("role"), "content": chunk, "embed": embed}
            if "timestamp" in msg:
                unit["timestamp"] = msg.get("timestamp")
            units.append(unit)
    return units


def _relevant_archive_chunks(user_message, archive, top_k):
    """Chunk search. A split error does not write the archive or clear its files."""
    try:
        units = _archive_chunk_units(archive)
    except Exception as exc:
        common.logger.warning(
            "Chunked archive search failed (%s), archive files were not changed.",
            type(exc).__name__,
        )
        return ""
    if not units:
        return ""
    texts = [unit["embed"] for unit in units]
    archive_embeddings = _ensure_archive_embeddings(texts)
    query_text = strip_stage_directions(user_message)
    if not isinstance(query_text, str) or not query_text.strip():
        query_text = user_message
    query_embedding = common._encode_query(query_text)
    semantic_scores = np.dot(archive_embeddings, query_embedding.T).flatten()
    views = []
    for unit in units:
        view = {"role": unit["role"], "content": unit["content"]}
        if "timestamp" in unit:
            view["timestamp"] = unit["timestamp"]
        views.append(view)
    return _format_ranked_archive(
        views, semantic_scores, top_k=top_k, show_limit=None
    )


def get_relevant_archive(user_message, top_k=3):
    """
    Finds relevant archive fragments with salience scoring.

    COMPANION_ARCHIVE_SKIP_GREETINGS is off by default: short replies search
    the archive too. When the flag is on, messages shorter than two content
    words are skipped before embeddings. The flag does not touch facts.

    COMPANION_ARCHIVE_CHUNKS is off by default: the embedding is the first 500
    characters, and the prompt gets the first 350. When the flag is on, the
    whole message is cut into chunks of about 450, compared without role-play
    *actions*, and the matching chunk is shown. top_k counts chunks. The 0.45
    threshold and the recency bonus stay the same.
    """
    if not user_message:
        return ""
    if _archive_greeting_skipped(user_message):
        return ""

    archive = load_archive()
    if not archive:
        return ""

    # Embeddings are computed only for non-empty text — the indexes must line up.
    archive = [m for m in archive if m.get("content")]
    if common.archive_chunks_enabled():
        return _relevant_archive_chunks(user_message, archive, top_k)

    texts = [m.get("content", "")[:500] for m in archive if m.get("content")]
    if not texts:
        return ""

    archive_embeddings = _ensure_archive_embeddings(texts)

    query_embedding = common._encode_query(user_message)
    semantic_scores = np.dot(archive_embeddings, query_embedding.T).flatten()
    return _format_ranked_archive(archive, semantic_scores, top_k=top_k)


def _format_ranked_archive(archive, semantic_scores, now=None, top_k=3, show_limit=350):
    """Semantic score plus a weighted recency bonus. The 0.45 threshold and top_k stay the same.

    show_limit=350 is the previous display of the start of a message. None shows the whole chunk.
    """
    moment = history_mod.local_now(now)
    weight = common.archive_recency_weight()
    final_scores = []

    for i, msg in enumerate(archive):
        semantic = float(semantic_scores[i])
        # Recency bonus (at weight 1: up to +0.2). A naive timestamp is in the local zone.
        final_scores.append(
            semantic + recency_bonus(msg.get("timestamp"), now=moment, weight=weight)
        )

    final_scores = np.array(final_scores)
    top_indices = np.argsort(final_scores)[-top_k:][::-1]

    fragments = []
    for idx in top_indices:
        if final_scores[idx] > 0.45:
            line = archive_fragment_text(archive[idx], limit=show_limit)
            if line:
                fragments.append(line)

    if not fragments:
        return ""

    return "Similar moments from the archive:\n" + "\n".join(f"- {f}" for f in fragments)



def recency_bonus(timestamp, now=None, weight=None):
    """Archive recency bonus.

    A naive timestamp is read in the local zone, like parse_timestamp.
    An aware timestamp is compared by absolute time.
    A negative age (the future) falls into the "<= 7" band and yields 0.2 * weight.
    A corrupt or empty timestamp yields 0 and does not fail the search. No
    timestamp also yields 0, even if the message sits in an October file.
    The weight multiplies only this bonus, not the similarity. Day thresholds
    stay the same. weight=None reads COMPANION_ARCHIVE_RECENCY_WEIGHT. At 1.0
    the bonus is unchanged.
    """
    msg_time = history_mod.parse_timestamp(timestamp)
    if msg_time is None:
        return 0.0
    days_ago = (history_mod.local_now(now) - msg_time).days
    if days_ago <= 7:
        base = 0.20
    elif days_ago <= 30:
        base = 0.10
    elif days_ago <= 90:
        base = 0.05
    else:
        base = 0.0
    if weight is None:
        weight = common.archive_recency_weight()
    return base * weight


def archive_fragment_text(message, limit=350):
    """Fragment line for the prompt. A date is included only for a parsed timestamp.

    limit=350 keeps the previous display. None returns the whole given text:
    a chunk is shown in full, not cut to 350.
    """
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if not isinstance(content, str):
        return None
    text = content.strip()
    if not text:
        return None
    role = "User" if message.get("role") == "user" else "Companion"
    shown = text[:limit]
    day = history_mod.format_event_day(message.get("timestamp"))
    if day:
        return f"{role} ({day}): {shown}"
    return f"{role}: {shown}"


# English keyboard layout in place of Russian: ghbdtn maps to the Russian greeting. Letters only, no digits.
_EN_KEYBOARD_TO_RU = str.maketrans(
    "qwertyuiopasdfghjklzxcvbnm",
    "йцукенгшщзфывапролдячсмить",
)
# Very short particles, conjunctions, and prepositions. Not the content of a reply.
# Short content words such as "you", "not", and "yes" stay: a two-word phrase is not one greeting.
_ARCHIVE_SHORT_PARTICLES = frozenset({
    "а", "и", "ну", "же", "ли", "бы", "то", "вот", "уж", "ка",
    "о", "у", "к", "с", "в", "ко", "во", "со", "об",
    "на", "по", "за", "от", "до", "из",
    "эм", "хм", "мм", "ээ", "ах", "ох", "эх",
    "um", "uh", "hm", "hmm", "oh", "ah", "er", "eh",
})


def _from_en_keyboard(word):
    """A purely Latin word is read as a Russian keyboard layout. A Russian word is unchanged."""
    folded = word.casefold()
    if folded.isascii() and folded.isalpha():
        return folded.translate(_EN_KEYBOARD_TO_RU)
    return folded


def archive_content_words(text):
    """Message words without punctuation and very short particles.

    Before counting, a Latin word typed on the English layout is translated:
    ghbdtn counts as the Russian greeting, that is, as one word.
    """
    words = []
    for word in history_mod._words(text):
        folded = _from_en_keyboard(word)
        if not folded or folded in _ARCHIVE_SHORT_PARTICLES:
            continue
        words.append(folded)
    return words


def _archive_greeting_skipped(user_message):
    """Shorter than two content words, and only when the flag is on."""
    if not common.archive_skip_greetings_enabled():
        return False
    return len(archive_content_words(user_message)) < 2


def _load_eval_cases(path):
    """A JSON array, an object with a cases field, or JSONL. The live archive is not placed here."""
    with open(path, encoding="utf-8") as handle:
        raw = handle.read()
    stripped = raw.strip()
    if not stripped:
        raise ValueError("cases file is empty")
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        data = None
    if data is not None:
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("cases"), list):
            return data["cases"]
        if isinstance(data, dict) and "query" in data:
            return [data]
        raise ValueError("expected a list of cases or an object with a cases field")
    cases = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {lineno} is not JSON") from exc
        if not isinstance(item, dict):
            raise ValueError(f"line {lineno} is not an object")
        cases.append(item)
    if not cases:
        raise ValueError("cases file is empty")
    return cases


def _archive_text_from_scores(user_message, archive, semantic_scores, now=None, top_k=3):
    """The same selection as search without chunks: cosine is already computed per message.

    COMPANION_ARCHIVE_CHUNKS does not turn this path on. A case has one score
    per message, so there is nothing to split. Ranking by the given scores
    stays the same and does not touch the archive file.
    """
    if not user_message:
        return ""
    if _archive_greeting_skipped(user_message):
        return ""
    if not archive:
        return ""
    return _format_ranked_archive(
        archive, semantic_scores, now=now, top_k=top_k
    )


def _eval_case_error(case_id, query):
    return {"status": "error", "id": case_id, "query": query if isinstance(query, str) else ""}


def _evaluate_archive_case(case):
    """One case. score is a cosine, not an embedding. expect or expect_empty is required."""
    if not isinstance(case, dict):
        return _eval_case_error(None, "")
    query = case.get("query")
    messages = case.get("messages")
    case_id = case.get("id")
    if not isinstance(query, str) or not isinstance(messages, list):
        return _eval_case_error(case_id, query)
    archive = []
    scores = []
    for msg in messages:
        if not isinstance(msg, dict):
            return _eval_case_error(case_id, query)
        content = msg.get("content")
        score = msg.get("score")
        if not isinstance(content, str) or not content.strip():
            return _eval_case_error(case_id, query)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            return _eval_case_error(case_id, query)
        if not math.isfinite(float(score)):
            return _eval_case_error(case_id, query)
        archive.append(msg)
        scores.append(float(score))
    now = case.get("now")
    if isinstance(now, str):
        parsed = history_mod.parse_timestamp(now)
        if parsed is None:
            return _eval_case_error(case_id, query)
        now = parsed
    elif now is not None:
        return _eval_case_error(case_id, query)
    top_k = case.get("top_k", 3)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        return _eval_case_error(case_id, query)
    text = _archive_text_from_scores(query, archive, scores, now=now, top_k=top_k)
    expect_empty = case.get("expect_empty")
    expect = case.get("expect")
    if expect_empty is True:
        hit = text == ""
    elif isinstance(expect, str) and expect:
        hit = expect in text
    else:
        return _eval_case_error(case_id, query)
    return {
        "status": "hit" if hit else "miss",
        "id": case_id,
        "query": query,
        "empty": text == "",
    }


def evaluate_archive_cases(path):
    """Hit/miss for a cases file under the current COMPANION_ARCHIVE_* flags.

    Embeddings are not recomputed: each message already carries a score.
    The result does not include archive text, only hit, miss, or error.
    """
    cases = _load_eval_cases(path)
    results = [_evaluate_archive_case(case) for case in cases]
    hits = sum(1 for item in results if item["status"] == "hit")
    errors = sum(1 for item in results if item["status"] == "error")
    return {
        "cases": results,
        "hits": hits,
        "errors": errors,
        "total": len(results),
    }


def _print_archive_eval(report):
    for item in report["cases"]:
        label = item.get("id")
        if not isinstance(label, str) or not label.strip():
            label = item.get("query") or ""
            if len(label) > 40:
                label = label[:40] + "…"
        print(f"{item['status']}\t{label}")
    misses = report["total"] - report["hits"] - report["errors"]
    print(
        f"{report['total']} cases: {report['hits']} hit, "
        f"{misses} miss, {report['errors']} error"
    )


