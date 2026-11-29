"""One reader of boolean flags, and a check that the names match README and .env.example.

Run from the repository root: python tests/test_env_flags.py
"""

import inspect
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import companion.memory_common as memory_common

README = os.path.join(ROOT, "README.md")
README_RU = os.path.join(ROOT, "README.ru.md")
EXAMPLE = os.path.join(ROOT, ".env.example")
TEXT_ALIASES = {
    "disabled": ("выключено",),
    "not set": ("не задан",),
    "выключено": ("disabled",),
    "не задан": ("not set",),
}
REQUIRED = {"TELEGRAM_TOKEN", "XAI_API_KEY", "ALLOWED_USER_ID"}
LEGACY = frozenset({"VARIETY_HINT", "STRIP_HISTORY_EMOJI"})
SKIP_DIRS = {".git", ".venv", "__pycache__", "tests", "data"}
GETENV_LITERAL = re.compile(
    r"""os\.(?:getenv|environ\.get|environ)(?:\(\s*|\[\s*)['"]([A-Z][A-Z0-9_]*)['"]"""
)
EXAMPLE_ASSIGN = re.compile(r"^\s*#?\s*([A-Z][A-Z0-9_]*)=\S*\s*$")
README_ROW = re.compile(r"^\|\s*`([A-Z][A-Z0-9_]*)`\s*\|\s*([^|]*?)\s*\|")
OPT_IN = re.compile(r"Включа(?:ет|ют) только 1 или true")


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


def project_sources():
    found = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [
            name for name in dirnames
            if name not in SKIP_DIRS and not name.startswith(".")
        ]
        for name in filenames:
            if name.endswith(".py"):
                found.append(os.path.join(dirpath, name))
    return found


def test_legacy_pair_is_the_only_default_on():
    flags = memory_common.BOOL_FLAGS
    names = [flag.name for flag in flags]
    assert len(names) == len(set(names))
    default_on = frozenset(flag.name for flag in flags if flag.default_on)
    assert default_on == LEGACY
    assert memory_common.LEGACY_DEFAULT_ON_FLAGS == LEGACY
    documented = {
        name: default
        for name, kind, default in memory_common.ENV_DOCS
        if kind == "bool"
    }
    assert documented.keys() == set(names)
    for flag in flags:
        assert documented[flag.name] is flag.default_on
    print("legacy pair ok")


def test_reader_matches_old_rules():
    saved = {flag.name: os.environ.get(flag.name) for flag in memory_common.BOOL_FLAGS}
    try:
        for flag in memory_common.BOOL_FLAGS:
            os.environ.pop(flag.name, None)
            assert memory_common.env_flag_enabled(flag.name) is flag.default_on
            assert memory_common._archive_bool_enabled(flag.name) is flag.default_on
            for raw in ("", "   ", "\t"):
                os.environ[flag.name] = raw
                assert memory_common.env_flag_enabled(flag.name) is flag.default_on, (
                    flag.name, raw,
                )
            if flag.default_on:
                for raw in ("0", "false", "False", "FALSE", "  false  "):
                    os.environ[flag.name] = raw
                    assert memory_common.env_flag_enabled(flag.name) is False, (flag.name, raw)
                for raw in ("1", "true", "yes", "on", "YES", "  ON  ", "правда"):
                    os.environ[flag.name] = raw
                    assert memory_common.env_flag_enabled(flag.name) is True, (flag.name, raw)
            else:
                for raw in ("0", "false", "False", "yes", "on", "YES", "2", "1.0", " truee "):
                    os.environ[flag.name] = raw
                    assert memory_common.env_flag_enabled(flag.name) is False, (flag.name, raw)
                for raw in ("1", " 1 ", "true", "TRUE", " True\t"):
                    os.environ[flag.name] = raw
                    assert memory_common.env_flag_enabled(flag.name) is True, (flag.name, raw)
        try:
            memory_common.env_flag_enabled("COMPANION_NOT_A_FLAG")
        except KeyError:
            pass
        else:
            raise AssertionError("an unknown name should be an error")
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    print("reader ok")


def test_bool_flags_have_one_reader():
    names = {flag.name for flag in memory_common.BOOL_FLAGS}
    reader = inspect.getsource(memory_common.env_flag_enabled)
    assert reader.count("os.getenv") == 1
    for path in project_sources():
        text = open(path, encoding="utf-8").read()
        for match in GETENV_LITERAL.finditer(text):
            assert match.group(1) not in names, (path, match.group(0))
    history = open(os.path.join(ROOT, "companion", "memory_history.py"), encoding="utf-8").read()
    assert history.count("os.getenv") == 1
    assert "BOT_TIMEZONE_ENV" in history
    for name in ("memory_facts.py", "memory_archive.py"):
        text = open(os.path.join(ROOT, "companion", name), encoding="utf-8").read()
        assert "os.getenv" not in text, name
    for fn in (
        memory_common._archive_bool_enabled,
        memory_common.archive_chunks_enabled,
        memory_common.archive_skip_greetings_enabled,
        memory_common.background_summary_enabled,
        memory_common.images_enabled,
        memory_common.image_memory_enabled,
        memory_common.facts_lifecycle_enabled,
        memory_common.pinned_facts_enabled,
    ):
        assert "os.getenv" not in inspect.getsource(fn), fn.__name__
    import companion.memory_history as memory_history
    for fn in (
        memory_history.variety_hint_enabled,
        memory_history.variety_hint_soft_enabled,
        memory_history.past_tense_notes_enabled,
        memory_history._strip_history_emoji_enabled,
    ):
        assert "os.getenv" not in inspect.getsource(fn), fn.__name__
    print("one reader ok")


def example_blocks():
    blocks = {}
    pending = []
    for line in open(EXAMPLE, encoding="utf-8"):
        match = EXAMPLE_ASSIGN.match(line)
        if match is None:
            pending.append(line)
            continue
        name = match.group(1)
        assert name not in blocks, name
        blocks[name] = "".join(pending + [line])
        pending = []
    return blocks


def readme_defaults(path=README, heading="## Переменные окружения"):
    """The second column of the flag table. heading is the section title."""
    lines = open(path, encoding="utf-8").read().splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith(heading):
            start = index
            break
    assert start is not None, f"{os.path.basename(path)}: missing section {heading}"
    rows = {}
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        match = README_ROW.match(line)
        if match is None:
            continue
        name, cell = match.group(1), match.group(2)
        assert name not in rows, name
        rows[name] = cell
    return rows


def example_bool_default(name, block):
    folded = block.casefold()
    if "off by default" in folded or "disabled by default" in folded:
        return False
    if "on by default" in folded or "enabled by default" in folded:
        return True
    if re.search(r"по умолчанию включен", folded):
        return True
    if re.search(r"по умолчанию выключен", folded):
        return False
    if OPT_IN.search(block) or re.search(r"only\s+`?1`?\s+or\s+`?true`?", folded):
        return False
    raise AssertionError(f".env.example: cannot read the default for {name}")


def readme_bool_default(name, cell):
    folded = cell.casefold()
    if "disabled" in folded or "выключен" in folded:
        return False
    if "enabled" in folded or "включен" in folded:
        return True
    raise AssertionError(f"README: cannot read the default for {name}: {cell}")


def text_default_shown(cell, default, aliases=()):
    if default in cell:
        return True
    folded = cell.casefold()
    return any(alias in folded for alias in aliases)


def test_flag_docs_match_code_table():
    code = {name: (kind, default) for name, kind, default in memory_common.ENV_DOCS}
    example = example_blocks()
    readme = readme_defaults(README, "## Environment variables")
    readme_ru = readme_defaults(README_RU, "## Переменные окружения")
    for name in REQUIRED:
        assert name in example, f".env.example: missing {name}"
    example_flags = set(example) - REQUIRED
    if example_flags != set(code):
        missing_example = sorted(set(code) - example_flags)
        extra_example = sorted(example_flags - set(code))
        raise AssertionError(
            ".env.example names and the code table differ. "
            f"Missing from .env.example: {missing_example or 'none'}. "
            f"Missing from code: {extra_example or 'none'}."
        )
    for label, rows in (("README.md", readme), ("README.ru.md", readme_ru)):
        if set(rows) != set(code):
            missing_readme = sorted(set(code) - set(rows))
            extra_readme = sorted(set(rows) - set(code))
            raise AssertionError(
                f"{label} names and the code table differ. "
                f"Missing from {label}: {missing_readme or 'none'}. "
                f"Missing from code: {extra_readme or 'none'}."
            )
    for name, (kind, default) in code.items():
        if kind == "bool":
            if readme_bool_default(name, readme[name]) is not default:
                raise AssertionError(
                    f"README.md: {name} has a different default than {default}"
                )
            if readme_bool_default(name, readme_ru[name]) is not default:
                raise AssertionError(
                    f"README.ru.md: {name} has a different default than {default}"
                )
            if example_bool_default(name, example[name]) is not default:
                raise AssertionError(
                    f".env.example: {name} has a different default than {default}"
                )
        else:
            aliases = TEXT_ALIASES.get(default, ())
            if not text_default_shown(readme[name], default, aliases):
                raise AssertionError(
                    f"README.md: {name} is missing the default {default!r}"
                )
            if not text_default_shown(readme_ru[name], default, aliases):
                raise AssertionError(
                    f"README.ru.md: {name} is missing the default {default!r}"
                )
            if not text_default_shown(example[name], default, aliases):
                raise AssertionError(
                    f".env.example: {name} is missing the default {default!r}"
                )
    print("flag docs ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_legacy_pair_is_the_only_default_on()
    test_reader_matches_old_rules()
    test_bool_flags_have_one_reader()
    test_flag_docs_match_code_table()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
