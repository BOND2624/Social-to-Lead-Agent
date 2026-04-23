from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TypedDict, List, Dict, Any

from langchain_core.messages import BaseMessage


@dataclass
class LeadInfo:
    name: Optional[str] = None
    email: Optional[str] = None
    platform: Optional[str] = None


class GraphState(TypedDict, total=False):
    messages: List[BaseMessage]
    intent: str
    lead: Dict[str, Any]
    lead_missing: List[str]
    last_user_text: str
    lead_mode: bool
    lead_captured: bool
    selected_plan: Optional[str]

