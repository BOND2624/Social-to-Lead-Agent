from __future__ import annotations

import re
from typing import Literal

Intent = Literal["greeting", "product_pricing", "high_intent"]


_GREETING_RE = re.compile(r"\b(hi|hello|hey|good (morning|afternoon|evening))\b", re.I)
_HIGH_INTENT_RE = re.compile(
    r"\b(sign\s*up|subscribe|start\s*(a\s*)?(trial|pro)|buy|purchase|ready|let'?s do it|"
    r"i want (to )?(try|start|get)|i'?m in|take the pro plan|"
    r"(let'?s|lets)\s+(start|get started)|i'?d like to start|i want to sign up)\b",
    re.I,
)
_PRODUCT_RE = re.compile(r"\b(price|pricing|cost|plan|basic|pro|feature|refund|support)\b", re.I)
_INFO_Q_RE = re.compile(r"\b(refund|refunds|support|policy|pricing|price|cost|feature|features)\b|\?", re.I)
_BASIC_PICK_RE = re.compile(r"\b(basic)\b.*\b(good|works|fine|ok|okay|perfect|sounds good|i'?ll take)\b|\b(i'?ll take|choose|pick)\b.*\b(basic)\b", re.I)
_PRO_PICK_RE = re.compile(r"\b(pro)\b.*\b(good|works|fine|ok|okay|perfect|sounds good|i'?ll take)\b|\b(i'?ll take|choose|pick)\b.*\b(pro)\b", re.I)
_PLAN_MENTION_RE = re.compile(r"\b(basic|pro)\b\s*(plan)?\b", re.I)
_PLAN_COMMIT_RE = re.compile(
    r"\b(i\s*(?:want|wanna|would like|was thinking of|am thinking of)|taking|choose|pick|go with|"
    r"i'?ll take)\b[\s\S]{0,30}\b(basic|pro)\b[\s\S]{0,10}\bplan\b",
    re.I,
)
_DECLINE_RE = re.compile(
    r"\b(not (?:thinking|planning) (?:of )?(?:buying|getting|taking)|not interested|no thanks|"
    r"maybe later|just looking|only browsing|not now|don't want (?:a )?plan)\b",
    re.I,
)


def classify_intent(text: str) -> Intent:
    t = (text or "").strip()
    if not t:
        return "greeting"
    # High intent: explicit "sign up / start / buy" OR committing to a plan.
    if _HIGH_INTENT_RE.search(t) or _PLAN_COMMIT_RE.search(t):
        return "high_intent"
    if _PRODUCT_RE.search(t):
        return "product_pricing"
    if _GREETING_RE.search(t):
        return "greeting"
    return "product_pricing"


def extract_lead_fields(text: str):
    """
    Lightweight extraction so we can avoid prematurely calling the tool.
    We only treat fields as present if they look explicit.
    """
    out = {}
    m = re.search(r"\bname\s*[:\-]\s*([A-Za-z][A-Za-z .'-]{1,60})\b", text, re.I)
    if m:
        out["name"] = m.group(1).strip()
    m = re.search(r"\b([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})\b", text, re.I)
    if m:
        out["email"] = m.group(1).strip()
    m = re.search(r"\b(platform|channel)\s*[:\-]\s*(youtube|instagram|tiktok|twitch|linkedin)\b", text, re.I)
    if m:
        out["platform"] = m.group(2).strip()
    else:
        m2 = re.search(r"\b(youtube|instagram|tiktok|twitch|linkedin)\b", text, re.I)
        if m2:
            out["platform"] = m2.group(1).strip()

    # Handle common "name, email, platform" comma-separated input.
    # Example: "bond, bnd@gmail.com, youtube"
    parts = [p.strip() for p in (text or "").split(",") if p.strip()]
    if len(parts) >= 2:
        email_part = None
        platform_part = None
        other_parts = []
        for p in parts:
            if re.search(r"\b([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})\b", p, re.I):
                email_part = p
            elif re.fullmatch(r"(youtube|instagram|tiktok|twitch|linkedin)", p, re.I):
                platform_part = p
            else:
                other_parts.append(p)

        if email_part and "email" not in out:
            out["email"] = email_part
        if platform_part and "platform" not in out:
            out["platform"] = platform_part
        # Only treat comma-separated chunks as lead details if at least one chunk
        # looks like an email or a bare platform token. This avoids mis-parsing
        # normal sentences containing commas as "name, email, platform".
        if (email_part or platform_part) and other_parts and "name" not in out:
            # Prefer the first non-email/non-platform chunk as name.
            candidate = other_parts[0]
            if re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,60}", candidate):
                out["name"] = candidate
    return out


def extract_selected_plan(text: str) -> str | None:
    t = (text or "").strip()
    if not t:
        return None
    if _BASIC_PICK_RE.search(t):
        return "basic"
    if _PRO_PICK_RE.search(t):
        return "pro"
    # Handle terse selections like "basic plan" / "pro plan" / "pro for youtube".
    m = _PLAN_MENTION_RE.search(t)
    if m:
        val = (m.group(1) or "").lower()
        if val in {"basic", "pro"}:
            return val
    return None


def is_info_question(text: str) -> bool:
    """
    True if the user is asking about pricing/features/policies (e.g., refunds/support).
    Used to let the agent answer questions even during lead capture.
    """
    return bool(_INFO_Q_RE.search((text or "").strip()))


def is_decline(text: str) -> bool:
    """User indicates they don't want to buy/choose a plan right now."""
    return bool(_DECLINE_RE.search((text or "").strip()))

