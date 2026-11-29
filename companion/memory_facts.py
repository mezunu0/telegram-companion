import os
import json
import re
import unicodedata
import numpy as np
from . import memory_common as common



# Facts: facts.json, embedding cache, search, and lifecycle.


def _read_facts_raw():
    """Raw facts JSON. No file means an empty list, as before."""
    try:
        with open(common.FACTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def _file_has_records(data):
    return isinstance(data, list) and any(isinstance(item, dict) for item in data)


def _facts_are_plain(data):
    return isinstance(data, list) and all(isinstance(item, str) for item in data)


def _fact_status(item):
    """No status, and any value other than retired, means the fact is still in search."""
    status = item.get("status") if isinstance(item, dict) else None
    if isinstance(status, str) and status.strip().casefold() == "retired":
        return "retired"
    return "active"


def _active_fact_texts(data):
    """Strings for search: plain strings and active records, in file order."""
    texts = []
    for item in data:
        if isinstance(item, str):
            texts.append(item)
            continue
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            if _fact_status(item) == "retired":
                continue
            texts.append(item["text"])
    return texts


def _all_fact_texts(data):
    """Texts of both active and retired facts, so a retired one is not written again."""
    texts = []
    for item in data:
        if isinstance(item, str):
            texts.append(item)
            continue
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            texts.append(item["text"])
    return texts


def load_facts():
    """Loads facts from data/facts.json.

    A list of strings is returned as-is. If the file already has records,
    only active texts go out: search and the flag-off path
    do not break on the new format and do not revive retired facts.
    """
    data = _read_facts_raw()
    if _file_has_records(data):
        return _active_fact_texts(data)
    return data


def _record_is_pinned(item):
    """Only boolean true. A string, a number, and false do not count as pinned."""
    return isinstance(item, dict) and item.get("pinned") is True


def _active_pinned_texts(data=None):
    """Active pinned texts in file order. Retired records and plain strings are not included."""
    if data is None:
        data = _read_facts_raw()
    if not isinstance(data, list):
        return []
    texts = []
    for item in data:
        if not _record_is_pinned(item):
            continue
        if _fact_status(item) != "active":
            continue
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text)
    return texts


def _without_pinned_texts(facts):
    """Removes from search the texts that already go out in the pinned block."""
    if not isinstance(facts, list):
        return facts
    pinned = _active_pinned_texts()
    if not pinned:
        return facts
    skip = {_normalize_fact(text) for text in pinned}
    skip.discard("")
    if not skip:
        return facts
    return [fact for fact in facts if _normalize_fact(fact) not in skip]


def pinned_facts_block():
    """Pinned-facts block without a "### " prefix.

    When the flag is off, or there are no such facts, this is an empty string and the request is unchanged.
    """
    if not common.pinned_facts_enabled():
        return ""
    texts = _active_pinned_texts()
    if not texts:
        return ""
    return "Always remember:\n" + "\n".join(f"- {text}" for text in texts)


def save_facts(facts):
    """Saves the fact list and clears the embedding cache."""
    os.makedirs(common.DATA_DIR, exist_ok=True)
    common._atomic_write_json(common.FACTS_PATH, facts)
    common._facts_cache = None
    common._facts_embeddings_cache = None



def load_embeddings_cache():
    """Tries to load embeddings from disk.

    A file without a current cache_key is not used and will be overwritten
    on the next search. facts.json is not changed.
    """
    if os.path.exists(common.EMBEDDINGS_CACHE_PATH):
        try:
            data = np.load(common.EMBEDDINGS_CACHE_PATH, allow_pickle=True).item()
            if not common._cache_is_current(data):
                common._facts_cache = None
                common._facts_embeddings_cache = None
                return
            common._facts_cache = data.get("facts")
            common._facts_embeddings_cache = data.get("embeddings")
        except Exception:
            common._facts_cache = None
            common._facts_embeddings_cache = None


def save_embeddings_cache(facts, embeddings):
    """Saves embeddings to disk."""
    os.makedirs(common.DATA_DIR, exist_ok=True)
    np.save(common.EMBEDDINGS_CACHE_PATH, {
        "facts": facts,
        "embeddings": embeddings,
        "cache_key": common.EMBEDDING_CACHE_KEY,
    })



def get_relevant_facts(user_message, top_k=4):
    """
    Finds the most relevant facts by embeddings.
    Uses the in-memory cache and the disk cache.

    With COMPANION_PINNED_FACTS, pinned facts are not included here:
    they do not take a top_k slot and are not duplicated in this block.
    With the flag off, the search list is the same as before.
    """

    facts = load_facts()
    if common.pinned_facts_enabled():
        facts = _without_pinned_texts(facts)
    if not facts or not user_message:
        return ""

    # If the facts changed or there is no cache, recompute.
    if common._facts_cache != facts or common._facts_embeddings_cache is None:
        common._facts_cache = facts.copy()
        common._facts_embeddings_cache = common._encode_passages(facts)
        save_embeddings_cache(common._facts_cache, common._facts_embeddings_cache)

    # Score similarity.
    query_embedding = common._encode_query(user_message)
    scores = np.dot(common._facts_embeddings_cache, query_embedding.T).flatten()
    top_indices = np.argsort(scores)[-top_k:][::-1]

    relevant = [facts[i] for i in top_indices if scores[i] > 0.35]
    if not relevant:
        return ""

    return "Relevant facts:\n" + "\n".join(f"- {fact}" for fact in relevant)

def _normalize_fact(text):
    """Comparison form: strip, collapse whitespace, casefold, drop trailing punctuation."""
    collapsed = " ".join(text.strip().split())
    folded = collapsed.casefold()
    end = len(folded)
    while end > 0 and unicodedata.category(folded[end - 1]).startswith("P"):
        end -= 1
    return folded[:end].strip()


def _unique_new_facts(existing, extracted):
    """New facts that are not stored yet. Lines already written are not changed."""
    seen = {_normalize_fact(fact) for fact in existing}
    fresh = []
    for fact in extracted:
        key = _normalize_fact(fact)
        if not key or key in seen:
            continue
        seen.add(key)
        fresh.append(fact)
    return fresh


def _legacy_fact_lines(facts_part):
    """Lines of "- fact", as summarization used to parse them."""
    if not isinstance(facts_part, str):
        return []
    return [
        line.strip().lstrip("- ").strip()
        for line in facts_part.splitlines()
        if line.strip().startswith("-")
    ]


def _empty_fact_counts():
    return {
        "facts_added": 0,
        "facts_updated": 0,
        "facts_merged": 0,
        "facts_retired": 0,
    }


_FACT_OP_WORDS = frozenset({"add", "update", "merge", "retire"})
_FACT_OP_ADD = re.compile(r"^ADD:\s*(.*?)\s*$", re.IGNORECASE)
_FACT_OP_UPDATE = re.compile(r"^UPDATE\s+([0-9]+):\s*(.*?)\s*$", re.IGNORECASE)
_FACT_OP_MERGE = re.compile(r"^MERGE\s+([0-9]+(?:\s+[0-9]+)+):\s*(.*?)\s*$", re.IGNORECASE)
_FACT_OP_RETIRE = re.compile(r"^RETIRE\s+([0-9]+)\s*$", re.IGNORECASE)


def _facts_block_looks_like_ops(text):
    if not isinstance(text, str):
        return False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        word = stripped.split(None, 1)[0].rstrip(":").casefold()
        if word in _FACT_OP_WORDS:
            return True
    return False


def _parse_fact_ops(text):
    """A list of operations, or None if the block cannot be accepted as a whole.

    An empty block is an empty list. Any non-empty line that does not match the format
    cancels the whole block: the caller appends facts the old way.
    """
    if not isinstance(text, str):
        return None
    ops = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _FACT_OP_ADD.match(stripped)
        if match:
            body = match.group(1).strip()
            if not body:
                return None
            ops.append({"op": "add", "text": body})
            continue
        match = _FACT_OP_UPDATE.match(stripped)
        if match:
            body = match.group(2).strip()
            if not body:
                return None
            ops.append({"op": "update", "id": match.group(1), "text": body})
            continue
        match = _FACT_OP_MERGE.match(stripped)
        if match:
            body = match.group(2).strip()
            ids = match.group(1).split()
            if not body or len(set(ids)) < 2:
                return None
            ops.append({"op": "merge", "ids": ids, "text": body})
            continue
        match = _FACT_OP_RETIRE.match(stripped)
        if match:
            ops.append({"op": "retire", "id": match.group(1)})
            continue
        return None
    return ops


def _coerce_stored_fact_ops(ops):
    """Operations from the commit file. A broken list is None, and that list does not touch the facts file."""
    if not isinstance(ops, list) or not ops:
        return None
    clean = []
    for item in ops:
        if not isinstance(item, dict):
            return None
        kind = item.get("op")
        if kind == "add":
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                return None
            clean.append({"op": "add", "text": text.strip()})
            continue
        if kind == "update":
            fid = item.get("id")
            text = item.get("text")
            if not isinstance(fid, str) or not fid.isdigit():
                return None
            if not isinstance(text, str) or not text.strip():
                return None
            clean.append({"op": "update", "id": fid, "text": text.strip()})
            continue
        if kind == "retire":
            fid = item.get("id")
            if not isinstance(fid, str) or not fid.isdigit():
                return None
            clean.append({"op": "retire", "id": fid})
            continue
        if kind == "merge":
            ids = item.get("ids")
            text = item.get("text")
            if (
                not isinstance(ids, list)
                or len(ids) < 2
                or not all(isinstance(fid, str) and fid.isdigit() for fid in ids)
                or len(set(ids)) < 2
                or not isinstance(text, str)
                or not text.strip()
            ):
                return None
            clean.append({"op": "merge", "ids": list(ids), "text": text.strip()})
            continue
        return None
    return clean


def _fact_slots(raw, moment):
    """Slots in file order. A string without a number gets the next free one.

    Retired records are here too: their number must not be issued again.
    An unrecognized element is kept as-is so a rewrite does not erase it.
    """
    used = []
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].isdigit():
            used.append(int(item["id"]))
    next_num = max(used) + 1 if used else 1
    slots = []
    by_id = {}
    for item in raw:
        if isinstance(item, str):
            fid = str(next_num)
            next_num += 1
            slot = {
                "id": fid,
                "text": item,
                "created": moment,
                "updated": moment,
                "status": "active",
                "_origin": None,
            }
            slots.append(slot)
            if fid not in by_id:
                by_id[fid] = slot
            continue
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            fid = item.get("id")
            if not isinstance(fid, str) or not fid.isdigit():
                fid = str(next_num)
                next_num += 1
            created = item.get("created")
            updated = item.get("updated")
            if not isinstance(created, str) or not created:
                created = moment
            if not isinstance(updated, str) or not updated:
                updated = created
            slot = {
                "id": fid,
                "text": item["text"],
                "created": created,
                "updated": updated,
                "status": _fact_status(item),
                "_origin": item,
            }
            slots.append(slot)
            if fid not in by_id:
                by_id[fid] = slot
            continue
        slots.append({"_keep": item})
    return slots, by_id


def _next_fact_id(slots):
    used = []
    for slot in slots:
        fid = slot.get("id")
        if isinstance(fid, str) and fid.isdigit():
            used.append(int(fid))
    return str(max(used) + 1 if used else 1)


def _slots_to_records(slots):
    records = []
    for slot in slots:
        if "_keep" in slot:
            records.append(slot["_keep"])
            continue
        origin = slot.get("_origin")
        extras = {}
        if isinstance(origin, dict):
            extras = {
                key: value
                for key, value in origin.items()
                if key not in ("id", "text", "created", "updated", "status")
            }
        record = {
            "id": slot["id"],
            "text": slot["text"],
            "created": slot["created"],
            "updated": slot["updated"],
            "status": slot["status"],
        }
        record.update(extras)
        records.append(record)
    return records


def _pinned_slot_ids(slots):
    found = []
    for slot in slots:
        origin = slot.get("_origin")
        if not _record_is_pinned(origin):
            continue
        fid = slot.get("id")
        if isinstance(fid, str):
            found.append(fid)
    return set(found)


def _op_pinned_ids(op, pinned_ids):
    if op.get("op") in ("update", "retire"):
        fid = op.get("id")
        if fid in pinned_ids:
            return [fid]
    elif op.get("op") == "merge":
        return [fid for fid in op.get("ids", []) if fid in pinned_ids]
    return []


def _skip_pinned_ops(slots, ops):
    """Drops update, merge, and retire operations that touch a pinned id.

    The whole operation is skipped and written to the log. ADD is left alone.
    """
    pinned_ids = _pinned_slot_ids(slots)
    if not pinned_ids:
        return ops
    kept = []
    for op in ops:
        hit = _op_pinned_ids(op, pinned_ids)
        if not hit:
            kept.append(op)
            continue
        common.logger.warning(
            "Pinned fact left unchanged, operation skipped: %s %s",
            op.get("op"),
            " ".join(hit),
        )
    return kept


def _plan_fact_ops(raw, ops, now=None):
    """How the facts will change. None means the operations cannot be applied and nothing is erased.

    An unknown number cancels the whole set, not one line.
    An already retired number on RETIRE is a commit retry; the file is not touched.
    Text that is already stored is not added again. A match with no new
    wording does not rewrite the file.

    With COMPANION_PINNED_FACTS, update, merge, and retire of a pinned id
    are skipped and do not cancel the other operations. A new fact is not pinned.
    With the flag off, that skip does not run.
    """
    if not isinstance(raw, list) or not ops:
        return None
    moment = now or common.datetime.now().isoformat(timespec="seconds")
    slots, by_id = _fact_slots(raw, moment)
    if common.pinned_facts_enabled():
        ops = _skip_pinned_ops(slots, ops)
        if not ops:
            return {
                "records": _slots_to_records(slots),
                "counts": _empty_fact_counts(),
                "changed": False,
                "added_texts": [],
            }
    for op in ops:
        if op["op"] == "add":
            continue
        if op["op"] == "retire":
            slot = by_id.get(op["id"])
            # An already retired number is a retry of the same commit, not an error.
            if slot is None or "_keep" in slot:
                return None
            continue
        if op["op"] == "update":
            slot = by_id.get(op["id"])
            if slot is None or "_keep" in slot:
                return None
            if slot.get("status") != "active":
                if _normalize_fact(op["text"]) != _normalize_fact(slot.get("text") or ""):
                    return None
            continue
        if op["op"] == "merge":
            ids = op["ids"]
            survivor = by_id.get(ids[0])
            if (
                survivor is None
                or "_keep" in survivor
                or survivor.get("status") != "active"
            ):
                return None
            for fid in ids[1:]:
                other = by_id.get(fid)
                if other is None or "_keep" in other:
                    return None
                if other.get("status") not in ("active", "retired"):
                    return None
            continue
    counts = _empty_fact_counts()
    added_texts = []
    seen = set()
    for slot in slots:
        if isinstance(slot.get("text"), str):
            seen.add(_normalize_fact(slot["text"]))
    changed = False
    for op in ops:
        if op["op"] == "add":
            text = op["text"].strip()
            key = _normalize_fact(text)
            if not key or key in seen:
                continue
            seen.add(key)
            fid = _next_fact_id(slots)
            slot = {
                "id": fid,
                "text": text,
                "created": moment,
                "updated": moment,
                "status": "active",
                "_origin": None,
            }
            slots.append(slot)
            by_id[fid] = slot
            added_texts.append(text)
            counts["facts_added"] += 1
            changed = True
            continue
        if op["op"] == "update":
            slot = by_id.get(op["id"])
            text = op["text"].strip()
            if (
                slot is None
                or slot.get("status") != "active"
                or not _normalize_fact(text)
                or _normalize_fact(text) == _normalize_fact(slot["text"])
            ):
                continue
            slot["text"] = text
            slot["updated"] = moment
            counts["facts_updated"] += 1
            changed = True
            continue
        if op["op"] == "retire":
            slot = by_id.get(op["id"])
            if slot is None or slot.get("status") != "active":
                continue
            slot["status"] = "retired"
            slot["updated"] = moment
            counts["facts_retired"] += 1
            changed = True
            continue
        if op["op"] == "merge":
            ids = op["ids"]
            survivor = by_id.get(ids[0])
            text = op["text"].strip()
            if survivor is None or survivor.get("status") != "active" or not _normalize_fact(text):
                continue
            did = False
            if _normalize_fact(text) != _normalize_fact(survivor["text"]):
                survivor["text"] = text
                survivor["updated"] = moment
                did = True
            for fid in ids[1:]:
                if fid == ids[0]:
                    continue
                other = by_id.get(fid)
                if other is None or other is survivor or other.get("status") != "active":
                    continue
                other["status"] = "retired"
                other["updated"] = moment
                did = True
            if did:
                counts["facts_merged"] += 1
                changed = True
    records = _slots_to_records(slots)
    if len(records) < len(raw):
        return None
    return {
        "records": records,
        "counts": counts,
        "changed": changed,
        "added_texts": added_texts,
    }


def _format_lifecycle_facts(raw):
    """Active facts with short numbers. Retired facts are not included in the request."""
    if not isinstance(raw, list):
        return "Nothing yet."
    moment = common.datetime.now().isoformat(timespec="seconds")
    slots, _by_id = _fact_slots(raw, moment)
    lines = []
    for slot in slots:
        if slot.get("status") != "active" or not isinstance(slot.get("text"), str):
            continue
        text = " ".join(slot["text"].replace("\n", " ").split())
        if not text:
            continue
        lines.append(f"{slot['id']}: {text}")
    if not lines:
        return "Nothing yet."
    return "\n".join(lines)


def _dedup_base_for_raw(raw):
    if _file_has_records(raw):
        return _all_fact_texts(raw)
    if _facts_are_plain(raw):
        return raw
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    return []


def _lifecycle_fact_decision(facts_part):
    """What to put in the commit while the flag is on.

    A successful parse is operations. Any error is only new lines,
    as before, without update, merge, or retire. Counts, with no fact text.
    """
    counts = _empty_fact_counts()
    if not isinstance(facts_part, str) or not facts_part.strip():
        return [], None, counts
    raw = _read_facts_raw()
    if not isinstance(raw, list):
        raw = []
    parsed = _parse_fact_ops(facts_part)
    if parsed is None:
        if _facts_block_looks_like_ops(facts_part):
            common.logger.warning(
                "Fact operations were not parsed, new lines are appended as before"
            )
        fresh = _unique_new_facts(_dedup_base_for_raw(raw), _legacy_fact_lines(facts_part))
        counts["facts_added"] = len(fresh)
        return fresh, None, counts
    if not parsed:
        return [], None, counts
    planned = _plan_fact_ops(raw, parsed)
    if planned is None:
        common.logger.warning(
            "Fact operations were not applied, new lines are appended as before"
        )
        adds = [op["text"] for op in parsed if op["op"] == "add"]
        fresh = _unique_new_facts(_dedup_base_for_raw(raw), adds)
        counts["facts_added"] = len(fresh)
        return fresh, None, counts
    if not planned["changed"]:
        return [], None, counts
    return list(planned["added_texts"]), parsed, dict(planned["counts"])


def _facts_backup_path():
    return common.FACTS_PATH + ".bak"


def _backup_facts_file():
    """Copies the current facts.json to facts.json.bak once. Does not overwrite the copy."""
    backup = _facts_backup_path()
    if os.path.exists(backup) or not os.path.isfile(common.FACTS_PATH):
        return
    with open(common.FACTS_PATH, "rb") as handle:
        payload = handle.read()
    common._atomic_write_bytes(backup, payload, exclusive=True)


def _append_known_list(raw, fresh):
    """Appends strings to the list already read. Does not drop records."""
    if not fresh:
        return
    if not isinstance(raw, list):
        raise common.MemoryCommitError("facts not a list")
    added = _unique_new_facts(_dedup_base_for_raw(raw), fresh)
    if not added:
        return
    save_facts(list(raw) + added)


def _append_strings_preserving_records(fresh):
    with common._memory_write_lock:
        raw = _read_facts_raw()
        _append_known_list(raw, fresh)


def _apply_stored_fact_ops(ops, fresh):
    """Applies operations that were already accepted. A failure leaves string append.

    A retry of the same commit changes nothing: the text and status are already those.
    """
    with common._memory_write_lock:
        raw = _read_facts_raw()
        if not isinstance(raw, list):
            raise common.MemoryCommitError("facts not a list")
        planned = _plan_fact_ops(raw, ops)
        if planned is None or not planned["changed"]:
            if planned is None:
                common.logger.warning(
                    "Fact operations were not applied, falling back to append"
                )
                _append_known_list(raw, fresh)
            return
        if _facts_are_plain(raw) and os.path.isfile(common.FACTS_PATH):
            _backup_facts_file()
        save_facts(planned["records"])


