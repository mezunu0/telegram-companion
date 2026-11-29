"""Pin a fact without editing JSON by hand.

    python -m companion.scripts.pin_fact "His name is Alex"
    python -m companion.scripts.pin_fact --id 3

New text is appended as an active record with pinned. An already active
fact with the same text is only marked, with no second copy. A list of strings
is not broken: the matching string becomes a record, and the other strings stay.
"""

import json
import sys

from .. import memory_common
from .. import memory_facts


def _usage():
    return (
        'Usage: python -m companion.scripts.pin_fact "text" '
        "| python -m companion.scripts.pin_fact --id NUMBER"
    )


def _load_raw():
    try:
        raw = memory_facts._read_facts_raw()
    except json.JSONDecodeError:
        print("facts.json is not valid JSON.", file=sys.stderr)
        return None
    if not isinstance(raw, list):
        print("facts.json must contain a list.", file=sys.stderr)
        return None
    return raw


def _next_num(raw):
    used = []
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].isdigit():
            used.append(int(item["id"]))
    return max(used) + 1 if used else 1


def _new_record(text, moment, number):
    return {
        "id": str(number),
        "text": text,
        "created": moment,
        "updated": moment,
        "status": "active",
        "pinned": True,
    }


def _pin_record(item, number):
    """A copy of the record with pinned. A number is set only when it does not have one yet."""
    updated = dict(item)
    if not isinstance(updated.get("id"), str) or not updated["id"].isdigit():
        updated["id"] = str(number)
        number += 1
    updated["pinned"] = True
    return updated, number


def pin_text(text):
    raw = _load_raw()
    if raw is None:
        return 1
    body = text.strip()
    key = memory_facts._normalize_fact(body)
    if not key:
        print(_usage(), file=sys.stderr)
        return 2
    moment = memory_common.datetime.now().isoformat(timespec="seconds")
    number = _next_num(raw)
    found = False
    changed = False
    updated = []
    pinned_ids = []
    for item in raw:
        if isinstance(item, str) and memory_facts._normalize_fact(item) == key:
            found = True
            changed = True
            record = _new_record(item, moment, number)
            number += 1
            pinned_ids.append(record["id"])
            updated.append(record)
            continue
        if (
            isinstance(item, dict)
            and isinstance(item.get("text"), str)
            and memory_facts._fact_status(item) == "active"
            and memory_facts._normalize_fact(item["text"]) == key
        ):
            found = True
            if item.get("pinned") is True and isinstance(item.get("id"), str):
                pinned_ids.append(item["id"])
                updated.append(item)
                continue
            changed = True
            record, number = _pin_record(item, number)
            pinned_ids.append(record["id"])
            updated.append(record)
            continue
        updated.append(item)
    if not found:
        record = _new_record(body, moment, number)
        updated.append(record)
        pinned_ids.append(record["id"])
        changed = True
    if changed:
        memory_facts.save_facts(updated)
    for fid in pinned_ids:
        print(f"Pinned fact {fid}")
    return 0


def pin_id(fid):
    if not fid.isdigit():
        print(_usage(), file=sys.stderr)
        return 2
    raw = _load_raw()
    if raw is None:
        return 1
    found = False
    changed = False
    updated = []
    for item in raw:
        if isinstance(item, dict) and item.get("id") == fid:
            found = True
            if item.get("pinned") is True:
                updated.append(item)
                continue
            changed = True
            record, _number = _pin_record(item, 0)
            record["id"] = fid
            updated.append(record)
            continue
        updated.append(item)
    if not found:
        print(f"No fact {fid}.", file=sys.stderr)
        return 1
    if changed:
        memory_facts.save_facts(updated)
    print(f"Pinned fact {fid}")
    return 0


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 2 and args[0] == "--id":
        return pin_id(args[1].strip())
    if len(args) == 1 and args[0].strip() and not args[0].startswith("-"):
        return pin_text(args[0])
    print(_usage(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
