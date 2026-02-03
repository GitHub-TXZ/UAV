"""
Planning Agent

This module defines a PlanningAgent that can take over UAV control when a direct
path to a target is blocked.

Constraints / design:
- No check_path_collision is available.
- Therefore we use move_to as the only feasibility test: try candidates and
  observe success/failure from the returned payload / exceptions.
- LLM is used to propose candidates first, but we ALWAYS have a deterministic
  detour fallback that escalates detour scale aggressively after repeated failures.
- Optionally hover after successful moves to improve "visited" recording.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_openai import ChatOpenAI

from information_store import load_information
from uav_api_client import UAVAPIClient

PLANNING_CONFIG_PATH = Path(__file__).resolve().parent / "planning_llm_settings.json"


class PlanningAgent:
    """
    Path planning agent that computes next steps and executes them.

    Notes:
    - Uses an LLM to propose the next move when direct flight is blocked.
    - Uses move_to success/failure as feasibility test (no collision-check API).
    - Uses deterministic "detour ladder" fallback with aggressive scaling.
    """

    def __init__(
        self,
        client: UAVAPIClient,
        config_path: Path = PLANNING_CONFIG_PATH,
        verbose: bool = False,
    ) -> None:
        self.client = client
        self.config_path = Path(config_path)
        self.verbose = verbose

        self._llm: Optional[ChatOpenAI] = None
        self._llm_ready = False
        self._load_llm()

    # -------------------------
    # LLM init
    # -------------------------
    def _load_llm(self) -> None:
        """Initialize LLM from planning_llm_settings.json."""
        if not self.config_path.exists():
            self._llm_ready = False
            return

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            self._llm_ready = False
            return

        api_key = (cfg.get("api_key") or "").strip()
        model = (cfg.get("model") or "").strip()
        base_url = (cfg.get("base_url") or "https://api.openai.com/v1").strip()
        temperature = float(cfg.get("temperature", 0.2))

        if not api_key or not model:
            self._llm_ready = False
            return

        self._llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
        )
        self._llm_ready = True

    # -------------------------
    # Public API
    # -------------------------
    def plan_and_execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Plan a path and command the drone to execute it.

        Required params:
        - drone_id: str
        - x, y, z (or target dict with x/y/z)

        Optional params:
        - max_steps: int (default 30)
        - max_waypoints: int (default 10)  # how many LLM-proposed waypoints we accept
        - hover_seconds: float (default 1.0)  # hover after each successful move_to
        - target_tolerance: float (default 3.0)  # consider reached if within this distance
        """
        drone_id = params.get("drone_id")
        if not drone_id:
            return {"success": False, "completed": False, "error": "drone_id is required"}

        if not self._llm_ready or self._llm is None:
            return {"success": False, "completed": False, "error": "Planning LLM is not configured"}

        target = self._extract_target(params)
        if target is None:
            return {"success": False, "completed": False, "error": "Target coordinates (x, y, z) are required"}

        max_steps = int(params.get("max_steps", 30))
        max_waypoints = int(params.get("max_waypoints", 10))
        hover_seconds = float(params.get("hover_seconds", 1.0))
        target_tolerance = float(params.get("target_tolerance", 3.0))

        start = self._get_drone_position(drone_id)
        if start is None:
            return {"success": False, "completed": False, "error": "Unable to read drone position"}

        current = start
        executed: List[Dict[str, float]] = []
        failed: List[Dict[str, float]] = []

        # Track consecutive failures to escalate detours aggressively
        consecutive_failures = 0

        # Helper to mark success moves and hover for "visited" logging
        def post_success_action() -> None:
            if hover_seconds > 0:
                try:
                    self.client.hover(drone_id, hover_seconds)
                except Exception:
                    # Hover failure should not break planning
                    pass

        # Main planning loop
        for step in range(1, max_steps + 1):
            # Refresh current position
            current = self._get_drone_position(drone_id) or current

            # If already near target, we're done
            if self._is_close(current, target, tolerance=target_tolerance):
                return {
                    "success": True,
                    "completed": True,
                    "reason": "already_at_target",
                    "start": start,
                    "target": target,
                    "executed_waypoints": executed,
                    "failed_waypoints": failed[-20:],
                }

            # 1) Always attempt direct-to-target (greedy)
            direct = self._try_move_to(drone_id, target)
            if direct.get("success"):
                executed.append(target)
                post_success_action()
                current = self._get_drone_position(drone_id) or target
                if self._is_close(current, target, tolerance=target_tolerance):
                    return {
                        "success": True,
                        "completed": True,
                        "reason": "direct_to_target",
                        "start": start,
                        "target": target,
                        "executed_waypoints": executed,
                        "failed_waypoints": failed[-20:],
                    }
                # Even if not within tolerance (rare), continue
                consecutive_failures = 0
                continue
            else:
                consecutive_failures += 1
                # record failure signature (optional)
                # don't append target to failed repeatedly if you don't want; but it helps LLM avoid repeating.
                failed.append(target)

            # 2) Ask LLM for 1–4 next waypoints (medium waypoint loop)
            llm_candidates = self._plan_next_waypoints(
                current=current,
                target=target,
                max_waypoints=max_waypoints,
                failed_waypoints=failed,
                step_index=step,
                consecutive_failures=consecutive_failures,
            ) or []

            moved = False

            # Try LLM-proposed candidates first
            for wp in llm_candidates[: max(1, min(4, len(llm_candidates)))]:
                # Skip near-duplicates
                if self._waypoint_seen(wp, executed, failed):
                    failed.append(wp)
                    continue

                r = self._try_move_to(drone_id, wp)
                if r.get("success"):
                    executed.append(wp)
                    post_success_action()
                    current = self._get_drone_position(drone_id) or wp
                    moved = True
                    consecutive_failures = 0
                    break
                else:
                    failed.append(wp)

            if moved:
                # after medium waypoint, loop and reconsider direct target again
                continue

            # 3) Deterministic detour ladder fallback (aggressive scaling)
            detours = self._detour_scales(consecutive_failures)
            detour_candidates = self._generate_detour_candidates(current, target, detours, z=target["z"])

            for cand in detour_candidates:
                if self._waypoint_seen(cand, executed, failed):
                    continue

                r = self._try_move_to(drone_id, cand)
                if r.get("success"):
                    executed.append(cand)
                    post_success_action()
                    current = self._get_drone_position(drone_id) or cand
                    moved = True
                    consecutive_failures = 0
                    break
                else:
                    failed.append(cand)

            if not moved:
                # Nothing worked at this step; abort
                return {
                    "success": False,
                    "completed": False,
                    "error": "Failed to reach target within planning steps (no feasible detour found)",
                    "start": start,
                    "target": target,
                    "last_position": current,
                    "executed_waypoints": executed,
                    "failed_waypoints": failed[-30:],
                    "consecutive_failures": consecutive_failures,
                }

        return {
            "success": False,
            "completed": False,
            "error": "Failed to reach target within planning steps (max_steps exceeded)",
            "start": start,
            "target": target,
            "last_position": current,
            "executed_waypoints": executed,
            "failed_waypoints": failed[-30:],
        }

    # -------------------------
    # Target / position helpers
    # -------------------------
    def _extract_target(self, params: Dict[str, Any]) -> Optional[Dict[str, float]]:
        target = params.get("target") if isinstance(params, dict) else None
        if isinstance(target, dict):
            x, y, z = target.get("x"), target.get("y"), target.get("z")
        else:
            x, y, z = params.get("x"), params.get("y"), params.get("z")

        if x is None or y is None or z is None:
            return None
        return {"x": float(x), "y": float(y), "z": float(z)}

    def _get_drone_position(self, drone_id: str) -> Optional[Dict[str, float]]:
        try:
            status = self.client.get_drone_status(drone_id)
        except Exception:
            return None

        if not isinstance(status, dict):
            return None

        position = status.get("position") or status.get("location")
        if isinstance(position, dict):
            x, y, z = position.get("x"), position.get("y"), position.get("z")
        else:
            x, y, z = status.get("x"), status.get("y"), status.get("z")

        if x is None or y is None or z is None:
            return None
        return {"x": float(x), "y": float(y), "z": float(z)}

    def _is_close(self, a: Dict[str, float], b: Dict[str, float], tolerance: float) -> bool:
        dx = a["x"] - b["x"]
        dy = a["y"] - b["y"]
        dz = a["z"] - b["z"]
        return (dx * dx + dy * dy + dz * dz) ** 0.5 <= tolerance

    # -------------------------
    # move_to execution (robust)
    # -------------------------
    def _try_move_to(self, drone_id: str, waypoint: Dict[str, float]) -> Dict[str, Any]:
        """
        Attempt to move the drone to a waypoint using move_to.

        IMPORTANT: Many servers return HTTP 200 even when the command fails,
        and encode failure in the returned payload or logs. We treat payload fields
        as authoritative if present.
        """
        try:
            result = self.client.move_to(drone_id, waypoint["x"], waypoint["y"], waypoint["z"])
        except Exception as exc:
            return {"success": False, "error": str(exc), "waypoint": waypoint}

        # If result is a dict, interpret its status-like fields
        if isinstance(result, dict):
            status = (result.get("status") or "").lower()
            completed = result.get("completed")
            ok_flag = result.get("success")

            # Heuristics: success if status indicates success or explicit success/completed is True
            ok = False
            if status:
                ok = status in ("success", "ok", "completed")
            if completed is True or ok_flag is True:
                ok = True

            if not ok:
                msg = result.get("message") or result.get("error") or "move_to failed"
                return {"success": False, "error": msg, "result": result, "waypoint": waypoint}

        return {"success": True, "result": result, "waypoint": waypoint}

    # -------------------------
    # LLM planning
    # -------------------------
    def _plan_next_waypoints(
        self,
        current: Dict[str, float],
        target: Dict[str, float],
        max_waypoints: int,
        failed_waypoints: List[Dict[str, float]],
        step_index: int,
        consecutive_failures: int,
    ) -> Optional[List[Dict[str, float]]]:
        """Ask the LLM to propose the next waypoint(s) using shared obstacle cache."""
        if not self._llm_ready or self._llm is None:
            return None

        info = load_information()
        obstacles = info.get("obstacles", [])
        # obstacles = obstacles[:20] if isinstance(obstacles, list) else []

        # Strongly encode your "medium waypoint -> reconsider -> repeat" strategy,
        # plus an escalation ladder: after repeated failures, propose BIG lateral detours.
        prompt = (
            "You are a drone path planner in 3D space.\n"
            "Goal: move the drone from the current position to the target safely.\n"
            "Note: drone battery is very valuable. Please execute the mission as efficiently as possible to minimize battery consumption.\n"
            "\n"
            "CORE STRATEGY (medium waypoint loop):\n"
            "- If direct-to-target is blocked, propose a medium waypoint first.\n"
            "- After reaching that waypoint, we will attempt direct-to-target again.\n"
            "- Repeat until direct-to-target becomes feasible.\n"
            "\n"
            "ESCALATION STRATEGY (IMPORTANT):\n"
            "- If several recent attempts failed, STOP making small local adjustments.\n"
            "- Increase detour scale aggressively. Use step sizes like 40m, 80m, 120m, 200m, 300m, 450m.\n"
            "- Prefer waypoints that create a CLEAR lateral offset from the straight line Current→Target.\n"
            "- If one side detour fails, try the opposite side.\n"
            "- When unsure, choose a BIG detour rather than a small tweak.\n"
            "\n"
            "For OBSTACLES:\n"
            "- In most scenes, obstacles are infinitely tall, so changing the drone's altitude will not allow it to pass.\n"
            "- In some scenes, obstacles have a finite height (e.g., the 'city street' scene), and the drone can avoid them by flying higher.\n"
            "\n"
            "OUTPUT:\n"
            "- Return ONLY JSON (no commentary).\n"
            "- Return either ONE waypoint or a short ORDERED list (2-4) of waypoints to try next.\n"
            "Accepted formats:\n"
            '1) {"x": 10, "y": 20, "z": 5}\n'
            '2) {"waypoint": {"x": 10, "y": 20, "z": 5}}\n'
            '3) {"waypoints": [{"x": 10, "y": 20, "z": 5}, ...]}\n'
            '4) [{"x": 10, "y": 20, "z": 5}, ...]\n'
            f"Max waypoints if you return a list: {max_waypoints}\n"
            f"Planning step index: {step_index}\n"
            f"Consecutive failures: {consecutive_failures}\n"
            f"Current: {json.dumps(current)}\n"
            f"Target: {json.dumps(target)}\n"
            f"Obstacles: {json.dumps(obstacles)}\n"
            f"Failed waypoints (avoid repeating or staying very close): {json.dumps(failed_waypoints[-10:])}\n"
        )

        try:
            response = self._llm.invoke(prompt)
        except Exception:
            return None

        content = getattr(response, "content", response)
        if not isinstance(content, str):
            return None

        return self._parse_waypoints_from_text(content, default_z=target["z"])

    def _parse_waypoints_from_text(self, text: str, default_z: float) -> Optional[List[Dict[str, float]]]:
        """Extract waypoint(s) from arbitrary LLM output."""
        text = text.strip()

        # Try raw JSON parse first
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None

        if parsed is not None:
            return self._coerce_waypoints(parsed, default_z)

        # Fallback: extract JSON object/array from mixed text
        start_idx = text.find("[")
        end_idx = text.rfind("]")
        obj_start = text.find("{")
        obj_end = text.rfind("}")

        snippet = None
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            snippet = text[start_idx:end_idx + 1]
        elif obj_start != -1 and obj_end != -1 and obj_end > obj_start:
            snippet = text[obj_start:obj_end + 1]

        if snippet is None:
            return None

        try:
            data = json.loads(snippet)
        except json.JSONDecodeError:
            return None

        return self._coerce_waypoints(data, default_z)

    def _coerce_waypoints(self, data: Any, default_z: float) -> Optional[List[Dict[str, float]]]:
        """Normalize various JSON shapes into a list of waypoints."""
        if isinstance(data, dict):
            if "waypoints" in data and isinstance(data["waypoints"], list):
                data = data["waypoints"]
            elif "waypoint" in data and isinstance(data["waypoint"], dict):
                data = [data["waypoint"]]
            elif "x" in data and "y" in data:
                data = [data]
            else:
                return None

        if not isinstance(data, list):
            return None

        waypoints: List[Dict[str, float]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            x, y = item.get("x"), item.get("y")
            z = item.get("z", default_z)
            if x is None or y is None:
                continue
            waypoints.append({"x": float(x), "y": float(y), "z": float(z)})

        return waypoints or None

    # -------------------------
    # Deterministic detour fallback
    # -------------------------
    def _detour_scales(self, consecutive_failures: int) -> List[float]:
        """
        Choose detour scales based on consecutive failures.
        Escalates aggressively to satisfy "big detour when repeated failures".
        """
        if consecutive_failures >= 6:
            return [300.0, 450.0, 650.0]
        if consecutive_failures >= 4:
            return [200.0, 300.0, 450.0]
        if consecutive_failures >= 2:
            return [80.0, 120.0, 200.0]
        return [40.0, 80.0]

    def _generate_detour_candidates(
        self,
        current: Dict[str, float],
        target: Dict[str, float],
        detours: List[float],
        z: float,
    ) -> List[Dict[str, float]]:
        """
        Generate L-shaped and side-approach detours.

        Idea:
        - Step out of the "blocked corridor" near current by shifting x/y by ±d.
        - Then approach near target from the side.
        """
        cx, cy = current["x"], current["y"]
        tx, ty = target["x"], target["y"]

        candidates: List[Dict[str, float]] = []
        for d in detours:
            # Step out near current (4 directions)
            candidates.extend([
                {"x": cx, "y": cy + d, "z": z},
                {"x": cx, "y": cy - d, "z": z},
                {"x": cx + d, "y": cy, "z": z},
                {"x": cx - d, "y": cy, "z": z},
            ])
            # Side-approach near target (4 directions)
            candidates.extend([
                {"x": tx, "y": cy + d, "z": z},
                {"x": tx, "y": cy - d, "z": z},
                {"x": cx + d, "y": ty, "z": z},
                {"x": cx - d, "y": ty, "z": z},
            ])

            # "Two-hop" corner options (helps escape circular blockers)
            candidates.extend([
                {"x": cx + d, "y": cy + d, "z": z},
                {"x": cx + d, "y": cy - d, "z": z},
                {"x": cx - d, "y": cy + d, "z": z},
                {"x": cx - d, "y": cy - d, "z": z},
            ])

        # Light de-dup by rounding (avoid huge lists)
        return self._dedup_candidates(candidates)

    def _dedup_candidates(self, candidates: List[Dict[str, float]]) -> List[Dict[str, float]]:
        seen = set()
        out: List[Dict[str, float]] = []
        for c in candidates:
            key = (round(c["x"], 2), round(c["y"], 2), round(c["z"], 2))
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
        return out

    def _waypoint_seen(
        self,
        wp: Dict[str, float],
        executed: List[Dict[str, float]],
        failed: List[Dict[str, float]],
        eps: float = 1.0,
    ) -> bool:
        """Skip exact/near-duplicate waypoints to avoid loops."""
        for lst in (executed, failed[-200:]):
            for p in lst:
                if abs(p["x"] - wp["x"]) <= eps and abs(p["y"] - wp["y"]) <= eps and abs(p["z"] - wp["z"]) <= eps:
                    return True
        return False
