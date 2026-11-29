# Security

The same note in Russian is in [README.ru.md](README.ru.md).

This bot can spend an xAI API budget and can store a private diary. Treat the checkout like a secret once `.env` is filled in.

The project is maintained on a best-effort basis, when there is time. Issues and pull requests are welcome. There is no guaranteed response time, and no promise that a report will be fixed. Forks are welcome.

## Reporting a vulnerability

For a security issue, use GitHub private vulnerability reporting. Open the Security tab of this repository and choose **Report a vulnerability**. That form is private. Say what you saw and which file is involved. You do not need to paste the secret itself.

That channel is best-effort too: a private report may sit unanswered, and a fix is not guaranteed.

Do not open a public issue that contains a token, an API key, a chat log, or a real prompt.

## What must stay private

- `.env` (bot token and xAI key)
- `data/` (history, diary, facts, archive, usage log)
- `prompts/personality.txt` and `prompts/system_prompt.txt`
- any archive-search cases you keep outside the repository

Those paths are listed in `.gitignore`. Do not force-add them.

## How access works

The bot reads `TELEGRAM_TOKEN` and `XAI_API_KEY` from the environment. It does not take them from chat, and it does not write them to `data/usage_log.jsonl`.

Error lines and the companion log pass through a redaction step. A leaked URL or header should show `[redacted]` instead of the token. Do not turn logging up to DEBUG on a machine you share.

The bot answers only in a private chat, and only if the sender's numeric id is `ALLOWED_USER_ID` or one of `COMPANION_ALLOWED_USER_IDS`. There is no setting that opens the bot to everyone. A missing or broken allowlist stops startup. A stranger's message does not call the model.

## Files and the server

- Run the bot as a normal user, not root.
- `install.sh` tries to set `.env` and the real prompt files to mode `0600`. New memory files are created as `0640`.
- On a VPS, log in with an SSH key. Do not leave password login on if you can turn it off.
- The optional systemd example in the guide is not installed for you. If you use it, point `EnvironmentFile` at `.env` and do not paste secrets into the unit file.
- Stop the bot before you copy `data/`.
- `.venv/bin/python -m companion.scripts.pin_fact "some text"` puts that text on the process command line, where a shell history can keep it. Prefer `.venv/bin/python -m companion.scripts.pin_fact --id NUMBER` when the fact is already in the file. On Windows the interpreter is `.venv\Scripts\python.exe`.
- `.venv/bin/python -m companion.memory eval-archive PATH` reads a local file you name. It does not pass the path to a shell. Keep that file outside git.

## Dependencies

`requirements.txt` pins every direct dependency. Before you rely on a checkout, you can run `pip-audit -r requirements.txt` from a virtualenv that can reach the network.
