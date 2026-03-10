"""
Policy loader and runtime updater.
Reads policy.json on startup, provides accessors, and supports
hot-reloading via the POST /policy endpoint (no redeploy needed).
"""

import json
import os
import threading
from copy import deepcopy
from typing import Any

_POLICY_PATH = os.path.join(os.path.dirname(__file__), "..", "policy.json")
_lock = threading.Lock()
_policy: dict[str, Any] = {}


def _load_from_disk() -> dict[str, Any]:
    with open(_POLICY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def init_policy() -> None:
    """Load policy from disk into memory. Call once at startup."""
    global _policy
    with _lock:
        _policy = _load_from_disk()


def get_policy() -> dict[str, Any]:
    """Return a deep copy of the current in-memory policy."""
    with _lock:
        return deepcopy(_policy)


def update_policy(patch: dict[str, Any]) -> dict[str, Any]:
    """
    Merge *patch* into the current policy, persist to disk,
    and return the updated policy.

    Supports partial updates — only keys present in *patch* are changed.
    For nested dicts (like checks_enabled) a shallow merge is performed.
    """
    global _policy
    with _lock:
        for key, value in patch.items():
            if key in _policy and isinstance(_policy[key], dict) and isinstance(value, dict):
                _policy[key].update(value)
            else:
                _policy[key] = value
        # persist
        with open(_POLICY_PATH, "w", encoding="utf-8") as f:
            json.dump(_policy, f, indent=2)
        return deepcopy(_policy)


# ---------- convenience accessors ----------

def allowed_topics() -> list[str]:
    return get_policy().get("allowed_topics", [])


def blocked_keywords() -> list[str]:
    return get_policy().get("blocked_keywords", [])


def pii_entities() -> list[str]:
    return get_policy().get("pii_entities", [])


def jailbreak_threshold() -> float:
    return float(get_policy().get("jailbreak_threshold", 0.85))


def toxicity_threshold() -> float:
    return float(get_policy().get("toxicity_threshold", 0.75))


def is_check_enabled(check_name: str) -> bool:
    """Return whether a named check is enabled in the policy."""
    return bool(get_policy().get("checks_enabled", {}).get(check_name, False))
