# OpenAI Compatible Chat

A minimal local chat window for OpenAI-compatible `/v1/chat/completions` APIs.

## Run

1. Copy `.env.example` to `.env`.
2. Fill in:
   - `OPENAI_API_KEY`
   - `OPENAI_BASE_URL`
   - `OPENAI_MODEL`
3. Start the app:

```powershell
npm start
```

Then open:

```text
http://localhost:3000
```

If PowerShell blocks `npm.ps1`, use either of these instead:

```powershell
node server.js
```

```powershell
.\start.cmd
```

## Notes

- The browser talks only to the local Node server at `/api/chat`.
- The Node server forwards messages to `${OPENAI_BASE_URL}/chat/completions`.
- Your API key stays on the server side and is not sent to the browser.
- The server stores local context in `data/`: `persona.txt`, `memory.json`, `summary.json`, and `conversation.json`.
- Upstream requests use persona + memory + summary + relevant snippets + recent messages, with duplicate-answer retry enabled by default.
