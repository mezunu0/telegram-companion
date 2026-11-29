# Personal companion template

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24638483.svg)](https://doi.org/10.5281/zenodo.24638483)

Russian: [README.ru.md](README.ru.md). A step-by-step walkthrough: [docs/GUIDE.ru.md](docs/GUIDE.ru.md).

A private Telegram bot in Python (aiogram) with long-term memory on disk. It answers only the people you list, and only in a private chat. Text comes from the xAI model `grok-4.20-0309-non-reasoning` through `https://api.x.ai/v1`. The `openai` library talks to that API. The key is yours, `XAI_API_KEY`.

Copy this repository, describe your character in the prompts, and run your own bot. A short checklist: [NEW_COMPANION.md](NEW_COMPANION.md). A beginner walkthrough: [docs/GUIDE.md](docs/GUIDE.md).

Kept up on a best-effort basis, when there is time. Issues and pull requests are welcome. There is no guaranteed response time, and no promise that a report will be fixed. Forks are welcome. Security reports go through GitHub private vulnerability reporting; that channel is best-effort too. See [SECURITY.md](SECURITY.md).

Run commands from the repository root. The bot reads `prompts/`, `data/`, and `.env` from that folder, next to `companion/`.

## Features

- Live dialogue is `data/history.json`. At 55 messages the model rewrites the diary and keeps the latest 25 turns.
- The diary is `data/summary.txt`. Each update is a full text. The current file is copied to `data/summary_snapshots/` before replacement. An empty diary is not copied.
- Short facts live in `data/facts.json`. Up to 4 closest facts are used. The similarity floor is 0.35.
- Pinned facts (`"pinned": true`) are always sent when `COMPANION_PINNED_FACTS` is on.
- With `COMPANION_FACTS_LIFECYCLE`, the same diary rewrite can add, update, merge, or retire a fact. A broken reply does not wipe facts.
- Old turns are archived in `data/archive/YYYY-MM.json`. Up to 3 fragments go into a request. The score floor is 0.45.
- Fact and archive search uses the local model `intfloat/multilingual-e5-base`.
- A note carries the local time. The zone is `BOT_TIMEZONE`, default `UTC`. Any IANA name works, for example `America/New_York`. Month and weekday names in that note are English.
- A variety hint asks the model not to reuse recent openings. Two older flags stay on until you turn them off: `STRIP_HISTORY_EMOJI` and `VARIETY_HINT`.
- Transient xAI errors are retried: connection loss, timeout, 429, and 5xx.
- Photos are accepted only when `COMPANION_IMAGES` is on. The file and base64 are not written to disk.
- Writes are atomic. A new file is mode `0640`. A looser mode already on an old file is kept.
- The bot answers only ids in `ALLOWED_USER_ID` and `COMPANION_ALLOWED_USER_IDS`, and only in a private chat. That check is always on.

A `COMPANION_*` flag or `VARIETY_HINT_SOFT` stays off until the value is `1` or `true`. `yes` and `on` do not turn it on.

## Quick start

1. Clone https://github.com/albedo-69/telegram-companion into an empty directory.
2. Run `./install.sh` on Linux or macOS, or `install.bat` on Windows. It creates a virtualenv, installs `requirements.txt`, and copies examples if the real files are missing. It does not use sudo and does not install a service.
3. Open `.env` and fill the three required lines: `TELEGRAM_TOKEN`, `XAI_API_KEY`, and `ALLOWED_USER_ID` (your numeric Telegram id). Leave the optional section commented.
4. Edit `prompts/personality.txt` and `prompts/system_prompt.txt`.
5. Start the bot with `./run.sh` or `run.bat`. Stop with Ctrl+C. Those three lines are enough to start.

The first fact or archive search downloads the embedding model. The console prints `Loading the embedding model...`.

## Minimum server requirements

One vCPU. No GPU. Replies come from xAI. The local embedding model runs on the CPU.

Python 3.12 or newer. `numpy==2.5.4` in `requirements.txt` requires it, and `install.sh` / `install.bat` exit if the interpreter is older.

On 64-bit Linux, `./install.sh` built a 5.8 GB virtualenv. Most of that is PyTorch, which arrives with `sentence-transformers`. The embedding-model cache was 1.1 GB. `data/` grows with the history and the archive. Keep at least 10 GB free, apart from the operating system.

While the bot was polling and answering, before any fact search, the process peaked at 196 MB. After it loaded `intfloat/multilingual-e5-base`, the peak was 1.6 GB. 2 GB of RAM holds that model with little left for the system. 4 GB leaves room.

A Linux VPS is the usual host. Ubuntu 22.04, Debian 12, or another current release is fine. A Windows or macOS computer uses the same steps: `install.bat` and `run.bat`, or `install.sh` and `run.sh`.

The server needs outbound HTTPS to `api.telegram.org` and `api.x.ai`. It does not need an open inbound port. `companion/bot.py` collects updates with long polling (`start_polling`).

## Architecture

A message crosses a few files in `companion/`. `companion/bot.py` is Telegram. The `companion/memory_*.py` files are the memory. The character lives in `prompts/`. What the bot writes lives in `data/`. Those folders, and `.env`, stay at the repository root.

### Files

- `companion/bot.py` — who may talk, the xAI call, and the reply sent back to Telegram.
- `companion/memory.py` — what `companion/bot.py` imports. Also `python -m companion.memory eval-archive` for your own search cases.
- `companion/memory_common.py` — paths, flags, the xAI client, locks, and atomic writes. It resolves `prompts/`, `data/`, and `.env` from the repository root.
- `companion/memory_history.py` — the live dialogue, the clock note, and the variety note.
- `companion/memory_diary.py` — the diary rewrite, and the commit that shortens history.
- `companion/memory_facts.py` — short facts, search, and pins.
- `companion/memory_archive.py` — old turns by month, and search over them.
- `companion/memory_usage.py` — lengths and token counts. The reply text is not stored.
- `companion/scripts/pin_fact.py` — mark a fact as pinned without editing JSON by hand.
- `prompts/` — `system_prompt.txt` (how to answer) and `personality.txt` (the character card). Git has only the `.example.txt` copies. If a real file is missing, that part of the request is empty.
- `data/` — this companion's memory. It is not committed.

### One message

```mermaid
flowchart TD
    A[Telegram message] --> B{"Private chat and allowed id?"}
    B -->|no| C[Stop without a model call]
    B -->|yes| D[Save the turn and assemble context]
    D --> E[Call xAI]
    E --> F[Store the reply in history]
    F --> G[Send the reply]
```

Telegram hands the update to `companion/bot.py`. If the chat is not private, or the sender is not `ALLOWED_USER_ID` and not in `COMPANION_ALLOWED_USER_IDS`, the bot stops. It does not call the model.

The user's text is appended to `data/history.json`. Context is then one system block plus that history. The block is, in order: the system prompt, the character card, the diary, pinned facts when that flag is on, up to four closest facts, and up to three archive fragments. The live turns follow. A note with the local time, and a variety note when it applies, sit immediately before the latest user line.

`companion/bot.py` sends that to xAI, model `grok-4.20-0309-non-reasoning`. A dropped connection, a timeout, 429, or a 5xx is retried. The reply is written into `data/history.json`, and a usage line (counts and lengths, not the text) is appended to `data/usage_log.jsonl`. Telegram then gets the reply as Markdown, or as plain text if Markdown is rejected.

Messages from the same person are taken one at a time, so two replies do not write the files together.

If the live history has already reached 55 messages, the diary rewrite runs in that save step, before the model call. The older turns move to the archive, the diary is replaced, and the latest 25 turns stay. With `COMPANION_BACKGROUND_SUMMARY` on, the reply goes out first and that rewrite starts afterward. A second rewrite does not start while one is running.

### Memory layers

- **History.** `data/history.json`. The turns since the last diary rewrite. This is what the model sees as the live dialogue.
- **Facts.** `data/facts.json`. Short lines about the person. Search is local (`intfloat/multilingual-e5-base`) and keeps up to four facts above a similarity of 0.35. The vectors sit in `data/facts_embeddings.npy`.
- **Diary.** `data/summary.txt`. A full text, replaced rather than appended. Before replacement the current file is copied to `data/summary_snapshots/`, unless it was empty. An unfinished rewrite is `data/memory_commit.json`. The next start finishes it before a new turn.
- **Archive.** `data/archive/YYYY-MM.json`. Turns that left the live history. Search returns up to three fragments above 0.45. The vectors sit in `data/archive_embeddings.npy`.

By default a diary rewrite only adds new facts. It does not edit or retire old ones, and a reply that does not parse leaves history and facts as they were.

### Optional switches

`COMPANION_*` flags and `VARIETY_HINT_SOFT` stay off until `.env` sets them to `1` or `true`. `yes` and `on` do not count. `STRIP_HISTORY_EMOJI` and `VARIETY_HINT` stay on until you set `0` or `false`. Photos, pins, fact edits, the diary cap, background summarization, and the archive search options are named in the table under [Environment variables](#environment-variables). A new flag does not turn itself on.

## Security

Read [SECURITY.md](SECURITY.md) before you put the bot on a server. Maintenance is best-effort, when there is time. Issues and pull requests are welcome, with no guaranteed response or fix. For a security issue, use GitHub private vulnerability reporting (also best-effort). Forks are welcome.

- Tokens and the API key come from the environment only. They are not written to the usage log. Log lines and error lines are redacted.
- Strangers cannot spend your API key. If the sender is not on the allowlist, or the chat is not private, the bot does not call the model.
- Do not commit `.env`, `data/`, or the real prompt files. They are gitignored.
- Do not run the bot as root. On a VPS, log in with an SSH key.
- `./install.sh` sets `.env` and the real prompt files to mode `0600` when the system allows it.

## Prompts

| File | What is inside |
| --- | --- |
| `prompts/system_prompt.txt` | How the bot talks. Not in git |
| `prompts/personality.txt` | The character card. Not in git |
| `prompts/*.example.txt` | Short neutral examples to copy |

If a real file is missing, the bot still starts and that piece of context is empty.

The model request is, in order: system prompt, character card, diary, pinned facts, matching facts, archive fragments, live history. Put the character's name in the card. The code does not know it.

The bot speaks the language the prompts are written in. A Russian character card and Russian messages get Russian replies, and the diary and facts are written in that same language. Fixed chat lines (`/start`, the generic error, and photo labels) are English.

## Memory and backup

These files are local. They are not committed.

| File | What it is |
| --- | --- |
| `data/history.json` | Live dialogue |
| `data/summary.txt` | Diary |
| `data/summary_snapshots/` | Diary copy before replacement |
| `data/facts.json` | Short facts. A record may have `"pinned": true` |
| `data/facts.json.bak` | One copy before the first lifecycle rewrite |
| `data/archive/YYYY-MM.json` | Archive by month |
| `data/memory_commit.json` | An unfinished diary write |
| `data/usage_log.jsonl` | Token counts and lengths. Reply text is not stored |

Stop the bot before you copy `data/`. A copy taken while it is running can catch a file mid-write.

```bash
tar -C /opt/companion -czf ~/companion-data-$(date +%F).tar.gz data
```

Pin a fact from the bot directory. The text you pass on the command line can remain in your shell history, so prefer `--id` when the fact is already stored.

```bash
.venv/bin/python -m companion.scripts.pin_fact --id NUMBER
```

On Windows the interpreter is `.venv\Scripts\python.exe`.

`COMPANION_PINNED_FACTS` must be on, or the pin is not added to the request.

Keep your own archive-search cases outside the repository.

```bash
.venv/bin/python -m companion.memory eval-archive path/to/cases.json
```

Exit code `0` means every case is `hit`. `1` means a `miss` or `error`. `2` means a bad call or an unreadable file.

## Environment variables

The sample is `.env.example`. The top of that file is the required section. Fill those three lines and the bot can start. Everything under the optional heading can stay commented.

`TELEGRAM_TOKEN`, `XAI_API_KEY`, and `ALLOWED_USER_ID` are required. `ALLOWED_USER_ID` is one owner id. `COMPANION_ALLOWED_USER_IDS` adds more. At least one id is required. An `.env` edit is picked up after restart.

How flags work:

- `STRIP_HISTORY_EMOJI` and `VARIETY_HINT` are on by default. `0` or `false` turns them off.
- `VARIETY_HINT_SOFT` and other `COMPANION_*` boolean flags are off by default. Only `1` or `true` turns them on.
- `yes` and `on` do not turn a `COMPANION_*` flag or `VARIETY_HINT_SOFT` on.
- The owner allowlist is not a flag. It cannot be switched off.

| Name | Default | What it does | Notes |
| --- | --- | --- | --- |
| `BOT_TIMEZONE` | `UTC` | Time zone of the local "now" in the model request | An empty or broken name stays UTC. Any IANA name, for example `America/New_York`. A gap shorter than an hour is not written |
| `COMPANION_ALLOWED_USER_IDS` | not set | Extra owner Telegram ids, separated by commas | The allowlist is always on. Unset means only `ALLOWED_USER_ID`. A non-integer stops startup |
| `STRIP_HISTORY_EMOJI` | enabled | Strips emoji from the companion's earlier replies in the request | Turn off with `0` or `false`. The history file is not changed |
| `VARIETY_HINT` | enabled | A note at the end of the request: do not repeat recent openings | Turn off with `0` or `false`. Needs at least two earlier replies. Does nothing while `VARIETY_HINT_SOFT` is on |
| `VARIETY_HINT_SOFT` | disabled | A note instead of `VARIETY_HINT`: change wording, and do not hold the pose for no reason | Only `1` or `true`. Under an hour it keeps pose and place only if the new message does not change the situation. From an hour on it does not hold the pose |
| `COMPANION_PAST_TENSE_NOTES` | disabled | Only the soft-note text: own actions in the past tense | Only `1` or `true`. Without `VARIETY_HINT_SOFT` it changes nothing. The examples in the note are gender-neutral |
| `API_MAX_RETRIES` | `2` | Extra retries after a transient xAI failure | 3 tries in total. Empty, text, and negative stay 2. `0` means no retry |
| `API_RETRY_BASE_SECONDS` | `1` | Base retry pause | About 1 s, then 3 s, plus a little jitter |
| `API_RETRY_MAX_SECONDS` | `10` | Wait ceiling, including Retry-After | Empty, text, and negative stay 10 |
| `COMPANION_ARCHIVE_RECENCY_WEIGHT` | `1.0` | Multiplier for the archive recency bonus | At 1.0 the bonus is 0.20 / 0.10 / 0.05. Use a dot: `0.1`. Empty and negative stay 1.0 |
| `COMPANION_ARCHIVE_SKIP_GREETINGS` | disabled | Skip archive search when the message has fewer than two content words | Facts are not affected |
| `COMPANION_ARCHIVE_CHUNKS` | disabled | Search the archive in chunks of about 450 characters | Off: the embedding uses the first 500 characters |
| `COMPANION_DIARY_MAX_CHARS` | disabled | Diary length ceiling in characters, only at summarization time | Example: `12000`. The text is not cut. Empty, `0`, and negative stay disabled |
| `COMPANION_BACKGROUND_SUMMARY` | disabled | Send the Telegram reply before summarization | A second pass does not start while one is running |
| `COMPANION_IMAGES` | disabled | Look at one photo, an album, or a jpeg/png file | History stores a short label, not the file. webp, stickers, voice, and video are skipped |
| `COMPANION_IMAGE_MEMORY` | disabled | Remember what is visible in the photo | Only together with `COMPANION_IMAGES`. The description is at most 320 characters |
| `COMPANION_FACTS_LIFECYCLE` | disabled | The summary reply can add, update, merge, or retire a fact | When unsure, the model is told not to touch a fact. Retired facts stay in the file |
| `COMPANION_PINNED_FACTS` | disabled | Pinned facts are always in the request, apart from search | New facts are not pinned by themselves |
| `COMPANION_ARCHIVE_EVAL_CASES` | not set | Path to your own search cases when the argument is omitted | Only `.venv/bin/python -m companion.memory eval-archive`. It does not affect replies |

## Layout

```text
companion/bot.py                 Telegram and model requests
companion/memory.py              import companion.memory, and python -m companion.memory eval-archive
companion/memory_common.py       Paths, flags, xAI client, locks, atomic writes
companion/memory_diary.py        Diary and commit
companion/memory_facts.py        Facts, lifecycle, pins
companion/memory_archive.py      Archive and search
companion/memory_history.py      History, time, variety notes
companion/memory_usage.py        Length and token log, without reply text
companion/scripts/pin_fact.py    Mark a fact as pinned
prompts/                         Examples in git, real prompts only on disk
data/                            This companion's memory
tests/                           Checks that need no network
```

## Tests

From the repository root, after `./install.sh`, with no network and no real keys:

```bash
for f in tests/test_*.py; do .venv/bin/python "$f" || exit 1; done
```

On Windows, from the same folder: `for %f in (tests\test_*.py) do @.venv\Scripts\python.exe %f || exit /b 1`

CI installs openai, python-dotenv, aiogram, numpy, and tzdata, then runs the same files with `python`. It does not download the embedding model. A bare `python` command is not what `./install.sh` puts on `PATH`. Use the virtualenv interpreter above.

## Updating

```bash
git pull
```

`git pull` does not touch `.env`, your real prompts, or `data/`, because they are gitignored. If there is nothing new, git prints `Already up to date`. Back up `data/` before you update. If `requirements.txt` changed, run `./install.sh` again (or `install.bat` on Windows). Restart the bot after a pull. A new flag does not turn itself on.

## If something is wrong

**The bot does not start.** stderr names the line: `Error: fill the 3 required lines in .env: ...`. An empty line and a sample value (`your_token_here`, `your_key_here`, `123456789`) are the same failure. If an id is not an integer: `Error: ALLOWED_USER_ID must be an integer Telegram user id.` If memory did not finish: `Error: memory commit did not finish (...)`.

**The bot is silent.** It answers only the allowlisted ids, and only in a private chat. While `COMPANION_IMAGES` is off, a photo is skipped.

**The chat says an English error sentence.** That is the fixed reply for a model failure: `Something went wrong. Try again in a little while.` The bot already retried a transient xAI error within `API_MAX_RETRIES`.

**The diary is longer than the cap.** That is expected when the second request did not fit. The text is not cut.

**A comma in a fraction.** `0,1` is not the recency weight. It stays `1.0`. Use `0.1`.

## License

This project is licensed under the MIT License. The text is in [LICENSE](LICENSE).

## Disclaimer

This is an independent personal project. It is not affiliated with, endorsed by, or sponsored by xAI, Telegram, or any other company. All trademarks belong to their owners. Use of third-party APIs is subject to their own terms; you are responsible for your own API keys and usage.
