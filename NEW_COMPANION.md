# Another companion in a few steps

One directory and one `data/` folder are one character. Companions do not share memory. The same xAI key and the same owner Telegram id can be reused. Each bot needs its own token.

Full setup, the flag table, and an optional systemd example are in [README.md](README.md). Russian: [README.ru.md](README.ru.md). A longer walkthrough is in [docs/GUIDE.md](docs/GUIDE.md) and [docs/GUIDE.ru.md](docs/GUIDE.ru.md).

1. **Copy.** Use **Use this template** on GitHub, or `git clone` into a new directory. Do not run two characters from one folder.
2. **Install.** From that directory run `./install.sh` (Linux or macOS) or `install.bat` (Windows).
3. **Token.** Create a new bot in [@BotFather](https://t.me/BotFather) and paste the token into `.env`.
4. **`.env`.** Fill the three required lines: `TELEGRAM_TOKEN`, `XAI_API_KEY`, and `ALLOWED_USER_ID`. Leave the optional section commented and run. New behavior turns on only with `1` or `true`.
5. **Prompts.** Edit `prompts/personality.txt` and `prompts/system_prompt.txt` for this character. The installer copies the examples if those files are missing.
6. **Memory.** Leave `data/` empty. Do not copy `data/` from another companion.
7. **Run.** `./run.sh` or `run.bat`. Stop with Ctrl+C.
