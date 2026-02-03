"""
Shared information store for targets and obstacles.

This module provides a small, file-backed cache so both the ReAct agent and the
Planning agent can read/write the same situational knowledge. The file is kept
in the project root as information.json.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_INFORMATION_PATH = Path(__file__).resolve().parent / "information.json"


def _default_payload() -> Dict[str, Any]:
    return {
        "targets": [],
        "obstacles": [],
        "last_updated": None,
    }


def _entity_key(entity: Any) -> Optional[tuple]:
    """
    Build a stable key for an entity so we can de-duplicate entries.

    Priority:
    1) Explicit id/name fields
    2) Position-like fields (x/y/z or position dict)
    """
    if not isinstance(entity, dict):
        return None
    for key in ("id", "name"):
        value = entity.get(key)
        if value is not None:
            return (key, str(value))

    position = entity.get("position")
    if isinstance(position, dict):
        x, y, z = position.get("x"), position.get("y"), position.get("z")
        if x is not None and y is not None and z is not None:
            return ("position", round(float(x), 3), round(float(y), 3), round(float(z), 3))

    x, y, z = entity.get("x"), entity.get("y"), entity.get("z")
    if x is not None and y is not None and z is not None:
        return ("xyz", round(float(x), 3), round(float(y), 3), round(float(z), 3))

    return None


def _merge_entities(existing: Iterable[Any], incoming: Iterable[Any]) -> List[Any]:
    """Merge two entity lists while avoiding obvious duplicates."""
    merged: List[Any] = []
    seen = set()

    def add(item: Any) -> None:
        key = _entity_key(item)
        if key is None:
            merged.append(item)
            return
        if key in seen:
            return
        seen.add(key)
        merged.append(item)

    for item in existing:
        add(item)
    for item in incoming:
        add(item)

    return merged


def load_information(path: Path = DEFAULT_INFORMATION_PATH) -> Dict[str, Any]:
    """Load the shared information file; create a default structure if missing."""
    if not path.exists():
        payload = _default_payload()
        save_information(payload, path)
        return payload

    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError:
        payload = _default_payload()
    except OSError:
        payload = _default_payload()

    payload.setdefault("targets", [])
    payload.setdefault("obstacles", [])
    payload.setdefault("last_updated", None)
    return payload


def save_information(payload: Dict[str, Any], path: Path = DEFAULT_INFORMATION_PATH) -> None:
    """Persist the shared information file to disk."""
    try:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
    except OSError:
        # Avoid crashing the agent if the file is temporarily locked.
        return


def update_information_from_nearby(nearby: Dict[str, Any], path: Path = DEFAULT_INFORMATION_PATH) -> Dict[str, Any]:
    """
    Update the shared cache using the result from get_nearby_entities.

    Expected keys in `nearby`: "targets", "obstacles" (lists).
    """
    payload = load_information(path)
    targets = nearby.get("targets", []) if isinstance(nearby, dict) else []
    obstacles = nearby.get("obstacles", []) if isinstance(nearby, dict) else []

    payload["targets"] = _merge_entities(payload.get("targets", []), targets)
    payload["obstacles"] = _merge_entities(payload.get("obstacles", []), obstacles)
    payload["last_updated"] = datetime.now(timezone.utc).isoformat()

    save_information(payload, path)
    return payload
