# Как запустить своего компаньона

English: [GUIDE.md](GUIDE.md). Короткий обзор: [README.ru.md](../README.ru.md).

Этот разбор для первого запуска. Нужны Python 3.12, аккаунт Telegram и ключ API xAI.

Проект поддерживается по мере сил и свободного времени. Issues и pull request'ы приветствуются. Срока ответа нет, и нет обещания, что сообщение будет исправлено. Форки приветствуются.

## 1. Создай бота в Telegram

1. Открой [@BotFather](https://t.me/BotFather).
2. Отправь `/newbot`.
3. Придумай имя и username, который кончается на `bot`.
4. BotFather пришлёт токен: число, двоеточие и длинный секрет.
5. Положи токен только в `.env`, в поле `TELEGRAM_TOKEN`. Не отправляй его людям и не вставляй в чат или в git.

Если токен утёк, в BotFather отправь `/revoke` и запиши новый токен в `.env`.

## 2. Возьми ключ xAI

Создай ключ в консоли xAI ([console.x.ai](https://console.x.ai)). Запиши его в `.env` как `XAI_API_KEY`. Бот отправляет ключ только на `https://api.x.ai/v1` и не печатает его.

## 3. Узнай свой числовой id

Боту нужен числовой id. Username не подходит.

Напиши боту, которому доверяешь и который показывает id, например [@userinfobot](https://t.me/userinfobot). Токен своего бота туда не отправляй. Число положи в `ALLOWED_USER_ID`.

Если боту должен писать ещё один человек, добавь его id в `COMPANION_ALLOWED_USER_IDS` через запятую. Отвечать всем нельзя. Группы бот тоже игнорирует: он отвечает только в личном чате.

## 4. Установка

Команды из корня репозитория.

Linux или macOS:

```bash
./install.sh
```

Windows: дважды щёлкни `install.bat` или запусти его из командной строки в этой папке.

Открой `.env` и заполни три обязательные строки: `TELEGRAM_TOKEN`, `XAI_API_KEY` и `ALLOWED_USER_ID`. Необязательный раздел можно оставить закомментированным. Для старта хватает этих трёх строк.

Часы в запросе к модели идут по UTC. Другой пояс — любое имя IANA в `.env`, например `BOT_TIMEZONE=America/New_York`. После правки перезапусти бота.

Скрипт создаёт `.venv`, ставит пакеты из `requirements.txt` и копирует:

- `.env.example` в `.env`, если `.env` ещё нет
- примеры промптов в `prompts/personality.txt` и `prompts/system_prompt.txt`, если их ещё нет

Уже отредактированный файл он не затирает. sudo не вызывает и systemd не ставит. На Linux и macOS затем пытается сделать `.env` и настоящие промпты читаемыми только тебе (`0600`).

На `PATH` нужен Python 3.12 (`python3`, а в Windows — `py -3`).

## 5. Опиши персонажа

Открой оба файла промптов и замени примеры.

`prompts/personality.txt` — карточка: имя, манера, как говорит, чего не делает.

`prompts/system_prompt.txt` — правила: держаться роли, говорить на языке пользователя, не выдумывать факты, которых нет в диалоге и в памяти.

Каталог `data/` оставь пустым. Не копируй `data/` чужого компаньона. Память не общая.

## 6. Запуск

```bash
./run.sh
```

В Windows — `run.bat`.

В консоли будет `Bot started. Press Ctrl+C to stop.` Напиши `/start` в личном чате с того аккаунта, чей id в списке. Остановка — Ctrl+C.

Когда бот впервые ищет факты или архив, он скачивает `intfloat/multilingual-e5-base`. Для этого нужны сеть и место на диске.

## 7. Запуск на VPS

Заходи обычным пользователем, не root. Вход — по SSH-ключу. Парольный вход выключи, если можешь.

```bash
git clone https://github.com/albedo-69/telegram-companion /opt/companion
cd /opt/companion
./install.sh
```

На сервере отредактируй `.env` и промпты. Сначала проверь бота через `./run.sh`. Чтобы процесс жил после выхода из SSH, ниже необязательный юнит systemd. Скрипт установки его не создаёт.

Файл `/etc/systemd/system/companion.service`. Подставь своего пользователя и путь:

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

Токен в этот файл не вставляй. `EnvironmentFile` читает `.env`.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now companion.service
```

Логи: `journalctl -u companion.service -f`. После правки `.env`: `sudo systemctl restart companion.service`.

## 8. Обновление

```bash
cd /opt/companion
git pull
```

`git pull` не трогает `.env`, настоящие промпты и `data/`: они в `.gitignore`. Если обновлений нет, git пишет `Already up to date`. Перед обновлением сделай копию `data/`. Если изменился `requirements.txt`, снова запусти `./install.sh`. Перезапусти бота. Новый флаг остаётся выключенным, пока ты не поставишь `1` или `true` и не перезапустишь.

## 9. Копия data/

Сначала останови бота.

```bash
sudo systemctl stop companion.service
tar -C /opt/companion -czf ~/companion-data-$(date +%F).tar.gz data
sudo systemctl start companion.service
```

В архиве история, дневник, факты и кэши. В git его не клади. Чтобы вернуть копию, останови бота, распакуй так, чтобы `data/` лежал в корне репозитория рядом с `prompts/` и `companion/`, и запусти снова.

## 10. Если что-то не так

**Не хватает настроек.** `Error: fill the 3 required lines in .env: ...` значит обязательная строка пустая или всё ещё пример (`your_token_here`, `your_key_here` или `123456789`). После сохранения перезапусти бота.

**Плохой id.** `Error: ALLOWED_USER_ID must be an integer Telegram user id.` Нужны только цифры, без `@username`.

**Память не дописалась.** `Error: memory commit did not finish (...)`. Оставь `data/` на месте и запусти снова. Бот попробует закончить открытую запись без нового вызова модели. Если не выйдет, верни копию.

**Молчит.** Пишешь с другого аккаунта, из группы, или в `ALLOWED_USER_ID` чужое число. Фото игнорируются, пока не стоит `COMPANION_IMAGES=1`.

**В чате английская фраза об ошибке.** Вызов модели не удался. Готовая фраза: `Something went wrong. Try again in a little while.` Временные сбои xAI бот повторяет сам. Проверь ключ, сеть и лог процесса. Ключа в логе быть не должно. Если видишь `[redacted]`, это был секрет, и его спрятали специально. Обычные ответы идут на языке твоих промптов.

**Запущен не из той папки.** `prompts/`, `data/` и `.env` читаются из корня репозитория, каталога с `companion/`. В службе `WorkingDirectory` должен быть этот каталог, чтобы `python -m companion.bot` нашёл пакет.

## Привычки безопасности

- Держи `.env` только на машине, где работает бот. Режима `0600` хватает для одного пользователя.
- Не запускай `./run.sh` от root.
- На сервер заходи по SSH-ключу, не по паролю.
- Поддержка идёт по мере сил и свободного времени. Issues и pull request'ы приветствуются, срока ответа и исправления никто не обещает. Форки приветствуются.
- О проблеме безопасности — закрытая форма GitHub (Security → Report a vulnerability). Этот канал тоже по мере сил и свободного времени. Подробности в [SECURITY.md](../SECURITY.md). Не клади в публичный issue токен, ключ, переписку или настоящий промпт.
