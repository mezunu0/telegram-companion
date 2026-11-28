"""The git index has no gitignored files and no personal paths.

Run from the repository root: python tests/test_repo_guards.py
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PRIVATE = (
    ".env",
    "prompts/personality.txt",
    "prompts/system_prompt.txt",
    "data/facts.json",
    "data/history.json",
    "data/summary.txt",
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


def git_lines(*args):
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def test_ignored_tracked_files_are_empty():
    # -c is required by current git: -i without -c or -o does not run.
    # This looks at the index only. Untracked files from gitignore are not included.
    ignored = git_lines("ls-files", "-c", "-i", "--exclude-standard")
    assert ignored == [], ignored
    print("ignored index ok")


def test_private_paths_are_not_tracked():
    tracked = set(git_lines("ls-files"))
    found = [path for path in PRIVATE if path in tracked]
    assert found == [], found
    print("private paths ok")


def _forbidden_needles():
    """Built from pieces so the test itself does not contain the forbidden strings."""
    parts = (
        ("s", "elena"),
        ("с", "елен"),
        ("ja", "ger"),
        ("я", "гер"),
        ("ди", "ма"),
        ("di", "ma"),
        ("al", "bedo"),
        ("аль", "бедо"),
        ("94.", "183"),
        ("hos", "tes"),
        ("grok", "reader"),
    )
    return tuple("".join(item).casefold() for item in parts)


def _mit_copyright_line():
    """The one public copyright line. Built from parts, like the needles."""
    holder = "".join(("al", "bedo", "-69"))
    return f"Copyright (c) 2026 {holder}"


def _public_repo_url():
    """Clone URL of this repository. Built from parts, like the needles."""
    owner = "".join(("al", "bedo", "-69"))
    return f"https://github.com/{owner}/telegram-companion"


def _citation_author():
    """Author alias in the citation files. Built from parts, like the needles."""
    return "".join(("al", "bedo", "-69"))


CITATION_FILES = {"CITATION.cff", ".zenodo.json"}


def test_tree_has_no_personal_names():
    needles = _forbidden_needles()
    skip_dirs = {".git", ".venv", "__pycache__"}
    copyright_line = _mit_copyright_line()
    public_url = _public_repo_url().casefold()
    author = _citation_author().casefold()
    hits = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [name for name in dirnames if name not in skip_dirs]
        for name in filenames:
            path = os.path.join(dirpath, name)
            try:
                text = open(path, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            rel = os.path.relpath(path, ROOT)
            if rel == "LICENSE":
                text = text.replace(copyright_line, "", 1)
            folded = text.casefold().replace(public_url, "")
            if rel in CITATION_FILES:
                folded = folded.replace(author, "")
            for needle in needles:
                if needle in folded:
                    hits.append((rel, needle))
    assert hits == [], hits
    print("personal names ok")


def main():
    before = tree_state(os.path.join(ROOT, "data"))
    test_ignored_tracked_files_are_empty()
    test_private_paths_are_not_tracked()
    test_tree_has_no_personal_names()
    after = tree_state(os.path.join(ROOT, "data"))
    assert before == after, sorted(set(before) ^ set(after))
    print("all checks passed")


if __name__ == "__main__":
    main()
