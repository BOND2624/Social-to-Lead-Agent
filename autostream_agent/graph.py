from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, END

from .state import GraphState
from .intent import (
    classify_intent,
    extract_lead_fields,
    extract_selected_plan,
    is_info_question,
    is_decline,
)
from .rag import build_retriever
from .llm import build_llm, build_openrouter_llm
from .tools import mock_lead_capture


SYSTEM_STYLE = """You are AutoStream's helpful conversational sales assistant.
Rules:
- Be concise and accurate.
- If asked about pricing/features/policies, answer ONLY using the provided knowledge context.
- If the user is high-intent (ready to sign up / try Pro), capture a lead by collecting: name, email, creator platform.
- Do NOT call lead capture until you have all three values.
- Avoid repeating the same question; if the user already selected Basic/Pro, acknowledge and move to next steps.
- When collecting lead details, accept inputs given in one line like: "Name, email, platform".
- Output must be plain text only. Do not use Markdown formatting (no **bold**, bullets are ok as "-" lines).
"""


def _missing_fields(lead: Dict[str, Any]) -> List[str]:
    missing = []
    for k in ("name", "email", "platform"):
        v = (lead or {}).get(k)
        if not v:
            missing.append(k)
    return missing


def node_ingest(state: GraphState) -> GraphState:
    messages = state.get("messages") or []
    last_user = ""
    if messages and isinstance(messages[-1], HumanMessage):
        last_user = messages[-1].content
    return {"last_user_text": last_user}


def node_intent(state: GraphState) -> GraphState:
    intent = classify_intent(state.get("last_user_text", ""))

    lead = dict(state.get("lead") or {})
    lead.update(extract_lead_fields(state.get("last_user_text", "")))
    missing = _missing_fields(lead)

    selected_plan = state.get("selected_plan")
    picked = extract_selected_plan(state.get("last_user_text", ""))
    if picked:
        selected_plan = picked

    lead_mode = bool(state.get("lead_mode", False) or intent == "high_intent")
    # Once captured, we don't keep prompting.
    lead_captured = bool(state.get("lead_captured", False))
    return {
        "intent": intent,
        "lead": lead,
        "lead_missing": missing,
        "lead_mode": lead_mode,
        "lead_captured": lead_captured,
        "selected_plan": selected_plan,
    }


def node_greeting(state: GraphState) -> GraphState:
    msg = AIMessage(
        content="Hi! I’m AutoStream’s assistant. Want pricing, features, or help choosing between Basic vs Pro?"
    )
    return {"messages": (state.get("messages") or []) + [msg]}


def node_nurture_close(state: GraphState) -> GraphState:
    msg = AIMessage(
        content=(
            "No problem. If you’re just comparing options, here’s the quick rule of thumb:\n"
            "- Basic is best for occasional editing (10 videos/month).\n"
            "- Pro is best if you publish often and want 4K + AI captions.\n\n"
            "If you ever want to start, just say “I want to sign up”. Otherwise, tell me what you create and I’ll recommend a plan."
        )
    )
    return {"messages": (state.get("messages") or []) + [msg]}


def node_rag_answer(state: GraphState) -> GraphState:
    retriever = build_retriever(Path("knowledge_base.md"))
    query = state.get("last_user_text", "")
    # LangChain retrievers are Runnable; use invoke() for compatibility.
    docs = retriever.invoke(query)
    context = "\n\n".join(d.page_content for d in docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_STYLE),
            ("system", "Knowledge context:\n{context}"),
            ("human", "{question}"),
        ]
    )

    # If the user already chose a plan, don't keep asking "Basic or Pro?"—move forward.
    selected_plan = (state.get("selected_plan") or "").lower().strip()
    if selected_plan in {"basic", "pro"} and not state.get("lead_mode") and not state.get("lead_captured"):
        if selected_plan == "basic":
            answer = (
                "Great choice — Basic is $29/month for 10 videos/month at 720p.\n\n"
                "If you want to start, say “I want to sign up” and I’ll get your details, or ask me anything "
                "about features/policies first."
            )
        else:
            answer = (
                "Awesome — Pro is $79/month with unlimited videos, 4K, and AI captions.\n\n"
                "If you want to start, say “I want to sign up” and I’ll get your details."
            )
        return {"messages": (state.get("messages") or []) + [AIMessage(content=answer)]}

    def _offline_answer(q: str, ctx: str) -> str:
        ql = (q or "").lower()
        if any(w in ql for w in ["price", "pricing", "cost", "plan", "basic", "pro"]):
            return (
                "Here’s AutoStream pricing:\n"
                "- Basic: $29/month, 10 videos/month, 720p\n"
                "- Pro: $79/month, unlimited videos, 4K, AI captions\n\n"
                "Want Basic or Pro?"
            )
        if any(w in ql for w in ["refund", "refunds", "policy"]):
            return "Policy: No refunds after 7 days."
        if "support" in ql:
            return "Support: 24/7 support is available only on the Pro plan."
        # Default: return a concise recap grounded in the KB context we retrieved.
        return (
            "From AutoStream’s info:\n"
            "- Basic: $29/mo, 10 videos/mo, 720p\n"
            "- Pro: $79/mo, unlimited, 4K, AI captions\n"
            "- Policies: no refunds after 7 days; 24/7 support only on Pro\n"
        )

    # Deterministic answers for policy/support so demos don't drift.
    ql = (query or "").lower()
    if "refund" in ql:
        answer = "Policy: No refunds after 7 days."
        return {"messages": (state.get("messages") or []) + [AIMessage(content=answer)]}
    if "support" in ql:
        answer = "Support: 24/7 support is available only on the Pro plan."
        return {"messages": (state.get("messages") or []) + [AIMessage(content=answer)]}

    # LLM fallback order:
    # 1) Selected provider (usually Gemini)
    # 2) OpenRouter if configured
    # 3) Offline answer from local KB context
    try:
        llm = build_llm()
        resp = llm.invoke(prompt.format_messages(context=context, question=query))
        answer = resp.content
    except Exception:
        try:
            llm2 = build_openrouter_llm()
            resp2 = llm2.invoke(prompt.format_messages(context=context, question=query))
            answer = resp2.content
        except Exception:
            answer = _offline_answer(query, context)

    return {"messages": (state.get("messages") or []) + [AIMessage(content=answer)]}


def node_lead_questions(state: GraphState) -> GraphState:
    lead = state.get("lead") or {}
    missing = state.get("lead_missing") or _missing_fields(lead)

    if missing == ["name", "email", "platform"]:
        content = (
            "Great — I can help you get started. What’s your name, email, and creator platform "
            "(YouTube, Instagram, etc.)?"
        )
    else:
        parts = []
        if "name" in missing:
            parts.append("your name")
        if "email" in missing:
            parts.append("your email")
        if "platform" in missing:
            parts.append("your creator platform (YouTube/Instagram/etc.)")
        content = "Thanks. I just need " + ", ".join(parts) + "."

    return {"messages": (state.get("messages") or []) + [AIMessage(content=content)]}


def node_tool_capture(state: GraphState) -> GraphState:
    lead = state.get("lead") or {}
    missing = _missing_fields(lead)
    if missing:
        # Safety: never trigger prematurely.
        return {"lead_missing": missing}

    mock_lead_capture(lead["name"], lead["email"], lead["platform"])
    plan = (state.get("selected_plan") or "pro").strip().lower()
    plan_label = "Pro" if plan == "pro" else "Basic"
    msg = AIMessage(
        content=(
            f"Perfect — you’re all set. I captured your details for AutoStream {plan_label}: "
            f"{lead['name']}, {lead['email']}, {lead['platform']}. "
            "Want me to share a quick recap of Pro vs Basic?"
        )
    )
    return {
        "messages": (state.get("messages") or []) + [msg],
        "lead_captured": True,
    }


def router(state: GraphState) -> str:
    intent = state.get("intent") or "product_pricing"
    if not state.get("lead_mode") and is_decline(state.get("last_user_text", "")):
        return "nurture_close"
    # If the user expressed high intent earlier, keep collecting lead fields
    # until we capture successfully.
    if state.get("lead_mode") and not state.get("lead_captured"):
        # If the user asks a pricing/policy/support question mid-capture,
        # answer it first via RAG, then continue capture next turn.
        if is_info_question(state.get("last_user_text", "")):
            return "rag_answer"
        return "lead_capture" if not state.get("lead_missing") else "lead_questions"
    if intent == "greeting":
        return "greeting"
    if intent == "high_intent":
        if state.get("lead_missing"):
            return "lead_questions"
        return "lead_capture"
    return "rag_answer"


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("ingest", node_ingest)
    g.add_node("intent", node_intent)
    g.add_node("greeting", node_greeting)
    g.add_node("nurture_close", node_nurture_close)
    g.add_node("rag_answer", node_rag_answer)
    g.add_node("lead_questions", node_lead_questions)
    g.add_node("lead_capture", node_tool_capture)

    g.set_entry_point("ingest")
    g.add_edge("ingest", "intent")
    g.add_conditional_edges(
        "intent",
        router,
        {
            "greeting": "greeting",
            "nurture_close": "nurture_close",
            "rag_answer": "rag_answer",
            "lead_questions": "lead_questions",
            "lead_capture": "lead_capture",
        },
    )
    g.add_edge("greeting", END)
    g.add_edge("nurture_close", END)
    g.add_edge("rag_answer", END)
    g.add_edge("lead_questions", END)
    g.add_edge("lead_capture", END)
    return g.compile()

