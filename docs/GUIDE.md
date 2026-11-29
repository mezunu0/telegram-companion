# Guide: set up your companion

Russian: [GUIDE.ru.md](GUIDE.ru.md). The short overview is [README.md](../README.md).

This walkthrough assumes you have never run the bot. You need a computer with Python 3.12, a Telegram account, and an xAI API key.

The project is maintained on a best-effort basis, when there is time. Issues and pull requests are welcome. There is no guaranteed response time, and no promise that a report will be fixed. Forks are welcome.

## 1. Create the Telegram bot

1. Open [@BotFather](https://t.me/BotFather) in Telegram.
2. Send `/newbot`.
3. Pick a display name and a username that ends in `bot`.
4. BotFather replies with a token. It looks like a number, a colon, and a long secret.
5. Put that token only in `.env` as `TELEGRAM_TOKEN`. Do not send it to anyone and do not paste it into chat or git.

If the token leaks, open BotFather, send `/revoke`, and put the new token in `.env`.

## 2. Get an xAI API key

Create a key in the xAI console ([console.x.ai](https://console.x.ai)). Put it in `.env` as `XAI_API_KEY`. The bot sends it only to `https://api.x.ai/v1`. It does not print the key.

## 3. Find your Telegram id

The bot must know your numeric id. A username is not enough.

Send a message to a bot you trust that reports your id, such as [@userinfobot](https://t.me/userinfobot). Do not send your bot token to that bot. Copy the number into `ALLOWED_USER_ID`.

To let a second person talk to this same bot, add their id to `COMPANION_ALLOWED_USER_IDS`, separated by commas. There is no way to answer everyone. The bot also ignores groups: it replies only in a private chat.

## 4. Install

From the repository root.

Linux or macOS:

```bash
./install.sh
```

Windows: double-click `install.bat`, or run it from a command prompt in this folder.

Open `.env` and fill the three required lines: `TELEGRAM_TOKEN`, `XAI_API_KEY`, and `ALLOWED_USER_ID`. The optional section can stay commented. Those three lines are enough to start the bot.

The clock in the model request uses UTC. To use another zone, set `BOT_TIMEZONE` in `.env` to any IANA name, for example `BOT_TIMEZONE=America/New_York`, then restart the bot.

The script creates `.venv`, installs the pinned packages in `requirements.txt`, and copies:

- `.env.example` to `.env`, if `.env` is missing
- the example prompts to `prompts/personality.txt` and `prompts/system_prompt.txt`, if those are missing

It does not overwrite a file you already edited. It does not use sudo and does not install systemd. On Linux and macOS it then tries to make `.env` and the real prompt files readable only by you (`0600`).

You need Python 3.12 on `PATH` (`python3` or, on Windows, `py -3`).

## 5. Write the character

Open the two prompt files and replace the examples.

`prompts/personality.txt` is the character card: name, manner, how they speak, what they refuse.

`prompts/system_prompt.txt` is the rule sheet: stay in character, use the user's language, do not invent facts that are not in the dialogue or in memory.

Leave `data/` empty. Do not copy another companion's `data/` folder. Memory is not shared.

## 6. Run

```bash
./run.sh
```

On Windows, `run.bat`.

The console prints `Bot started. Press Ctrl+C to stop.` Send `/start` in a private chat from the allowlisted account. Stop the process with Ctrl+C.

The first time the bot searches facts or the archive, it downloads `intfloat/multilingual-e5-base`. That needs a network and some disk space.

## 7. Run on a VPS

Use a normal user, not root. Log in with an SSH key. Turn off password login when you can.

```bash
git clone https://github.com/albedo-69/telegram-companion /opt/companion
cd /opt/companion
./install.sh
```

Edit `.env` and the prompts on the server. Start with `./run.sh` while you check that the bot answers. For a process that survives logout, an optional systemd unit is below. The install script does not create it.

`/etc/systemd/system/companion.service`, with your user and path:

```ini
[Unit]
Description=Telegram companion bot
After=network-online.target

[Service]
Type=simple
User=companion
WorkingDirectory=/opt/companion
EnvironmentFile=/opt/companion/.env
ExecStart=/opt/companion/.venv/bin/python -m companion.bot
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Do not paste the token into this file. `EnvironmentFile` reads `.env`.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now companion.service
```

Logs: `journalctl -u companion.service -f`. After an `.env` change: `sudo systemctl restart companion.service`.

## 8. Update

```bash
cd /opt/companion
git pull
```

`git pull` does not touch `.env`, your real prompts, or `data/`, because they are gitignored. If there is nothing new, git prints `Already up to date`. Back up `data/` before you update. If `requirements.txt` changed, run `./install.sh` again. Restart the bot. A new flag stays off until you set it to `1` or `true` and restart.

## 9. Back up data/

Stop the bot first.

```bash
sudo systemctl stop companion.service
tar -C /opt/companion -czf ~/companion-data-$(date +%F).tar.gz data
sudo systemctl start companion.service
```

The archive contains history, the diary, facts, and caches. Do not commit it. To restore, stop the bot, unpack so `data/` sits at the repository root next to `prompts/` and `companion/`, and start again.

## 10. If something is wrong

**Missing settings.** `Error: fill the 3 required lines in .env: ...` means a required line is empty or still the sample (`your_token_here`, `your_key_here`, or `123456789`). Restart after you save it.

**Bad id.** `Error: ALLOWED_USER_ID must be an integer Telegram user id.` The value must be digits only, no `@username`.

**Memory did not finish.** `Error: memory commit did not finish (...)`. Leave `data/` in place and start again. The bot tries to finish the open commit without a new model call. If that still fails, restore a backup.

**Silence.** You are messaging from another account, from a group, or `ALLOWED_USER_ID` is someone else's number. Photos are ignored until `COMPANION_IMAGES=1`.

**An English error sentence in the chat.** The model call failed. The fixed reply is `Something went wrong. Try again in a little while.` Transient xAI errors are retried on their own. Check the key, the network, and the process log. The log should not contain the key. If you see `[redacted]`, that part was a secret and was hidden on purpose. Normal replies follow the language of your prompts.

**Started in the wrong directory.** `prompts/`, `data/`, and `.env` are read from the repository root, the folder that contains `companion/`. The service `WorkingDirectory` must be that folder so `python -m companion.bot` can import the package.

## Security habits

- Keep `.env` on the machine that runs the bot. Mode `0600` is enough for a single user.
- Do not run `./run.sh` as root.
- Prefer SSH keys over passwords.
- Maintenance is best-effort, when there is time. Issues and pull requests are welcome, with no guaranteed response or fix. Forks are welcome.
- For a security issue, use GitHub private vulnerability reporting. That channel is best-effort too. Details are in [SECURITY.md](../SECURITY.md). Do not put a token, a key, a chat log, or a real prompt in a public issue.
