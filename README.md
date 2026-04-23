# AutoStream Conversational AI Agent (LangGraph + RAG)

## 1) How to run the project locally

### Prereqs
- Python **3.9+**

### Install

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Configure environment

Create `.env` (see `.env.example`). Recommended for reliable demos:
- `PROVIDER=openrouter`
- `OPENROUTER_API_KEY=...`
- optional `OPENROUTER_MODEL=anthropic/claude-3-haiku`

### Run

```bash
python main.py
```

Leads captured by the mock tool are appended to `leads.jsonl` (one JSON object per line).

## 2) Architecture Explanation (≈200 words)

This project uses **LangGraph** because the agent is naturally a **state machine**: it must classify intent, run RAG, and only trigger a lead-capture tool after collecting required fields. LangGraph makes this explicit and testable via nodes (ingest → intent → route → respond/tool) and prevents accidental tool calls by centralizing gating logic in the graph.

State is managed using a single LangGraph state dictionary (`GraphState`). It retains conversation memory across turns by storing `messages` (chat history) plus structured fields like `intent`, `selected_plan`, and `lead` (`name`, `email`, `platform`). A sticky flag (`lead_mode`) ensures that once the user shows high intent, the agent continues collecting missing lead details across multiple turns instead of “forgetting” and drifting back to generic pricing Q&A. Tool execution is guarded by an explicit missing-field check so `mock_lead_capture()` cannot run prematurely.

RAG is local: the knowledge base lives in `knowledge_base.md`. A retriever pulls the most relevant chunks and injects them as “Knowledge context” for grounded answers. If embeddings/LLM calls fail (quota/model issues), the system still produces a correct response based on the local KB.

## 3) WhatsApp Deployment (Webhooks integration)

To integrate with WhatsApp, I typically use the WhatsApp Business Cloud API from Meta or a provider like Twilio.

I start by setting up a webhook—an HTTPS endpoint (for example, /webhooks/whatsapp) where I can receive incoming message events. Then, I implement the verification step (a simple GET challenge) required to confirm that my webhook is valid.

When messages come in, I map the user’s phone number (from) to a persistent conversation state using something like Redis or Postgres. I load the existing state, append the new user message, run my application logic (app.invoke(state)), and then store the updated state back.

Once I have a response ready, I send it back to the user through the provider’s “send message” API, making the interaction feel seamless.

To keep things reliable, I also handle idempotency by deduplicating events using message IDs, since webhook events can sometimes be retried. On the security and operations side, I validate request signatures (if available), apply rate limiting, log tool calls, and ensure that any captured leads are stored directly in my CRM instead of using mock tools.

