## AutoStream Agent Demo Script (2–3 minutes)

This script is designed to hit all required evaluation points:
1) Pricing question answered via local knowledge base (RAG)
2) High-intent detection
3) Detail collection (name, email, platform)
4) Successful lead capture tool call + local storage

### Pre-demo checklist (30 seconds)
- Ensure `.env` is set (recommended): `PROVIDER=openrouter` + `OPENROUTER_API_KEY=...`
- Optional: delete `leads.jsonl` so you can show a fresh capture:

```powershell
Remove-Item -ErrorAction SilentlyContinue .\leads.jsonl
```

### Start the agent

```powershell
python main.py
```

### Demo flow (copy/paste each line)

1) Pricing question (RAG)
- You:
  - `Hi, tell me about your pricing.`
- Expected:
  - Agent lists **Basic ($29/mo, 10 videos/mo, 720p)** and **Pro ($79/mo, unlimited, 4K, AI captions)**.

2) High-intent statement
- You:
  - `That sounds good, I want to try the Pro plan for my YouTube channel.`
- Expected:
  - Agent asks for **name, email, platform** (and does NOT call the tool yet).

3) Provide details (single line)
- You:
  - `Bond, bond@gmail.com, YouTube`
- Expected:
  - Terminal prints: `Lead captured successfully: ...`
  - Agent confirms capture

4) Show stored lead file
- In another terminal (or after exit):

```powershell
Get-Content .\leads.jsonl
```

You should see one JSON line with `captured_at`, `name`, `email`, `platform`.

