from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def mock_lead_capture(name, email, platform):
    """
    Mock "API" tool: prints and persists leads locally.
    Appends one JSON object per line to `leads.jsonl` in the project root.
    """
    print(f"Lead captured successfully: {name}, {email}, {platform}")

    record = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "email": email,
        "platform": platform,
    }

    # Resolve project root as: repo_root/autostream_agent/tools.py -> repo_root
    out_path = Path(__file__).resolve().parents[1] / "leads.jsonl"
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

