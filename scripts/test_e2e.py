#!/usr/bin/env python3
"""
DrillPulse End-to-End Automated Validation Suite (Windows / Linux / macOS).
Uses only Python standard library so it runs anywhere without extra pip installs.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

BACKEND_BASE = "http://localhost:8000"
FRONTEND_BASE = "http://localhost:3000"


def http_json(method: str, url: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)


def http_status(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def wait_for_service(name: str, url: str, timeout_sec: int = 60) -> None:
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        try:
            code, _ = http_status(url)
            if 200 <= code < 300:
                print(f"[OK] {name} ready ({url} -> HTTP {code})")
                return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.5)
    raise RuntimeError(f"Service {name} ({url}) did not become ready in {timeout_sec}s: {last_err}")


def run_e2e() -> int:
    print("=" * 72)
    print("DrillPulse MVP — Validation End-to-End Automatisée")
    print("=" * 72)

    # 1. Wait for Backend & Frontend readiness
    wait_for_service("Backend FastAPI", f"{BACKEND_BASE}/api/health", timeout_sec=75)
    wait_for_service("Frontend Next.js", f"{FRONTEND_BASE}/", timeout_sec=75)

    # 2. Validate /api/health (PostgreSQL + Redis)
    code, health = http_json("GET", f"{BACKEND_BASE}/api/health")
    assert code == 200, f"Expected 200 from /api/health, got {code}"
    assert health["status"] == "ok", f"Health degraded: {health}"
    assert health["database"] == "connected", f"DB not connected: {health}"
    assert health["redis"] == "connected", f"Redis not connected: {health}"
    print(f"[PASS] 1/6 Santé Backend + PostgreSQL 16 + Redis 7 : {health['status']} (DB={health['database']}, Redis={health['redis']})")

    # 3. Submit a Demo Match via POST /api/matches
    submit_payload = {
        "title": "E2E Validation — RC Valbonne vs US Seynoise (Caméra Veo 180°)",
        "opponent": "US Seynoise Rugby",
        "competition": "Fédérale 2 — Poule 4",
        "video_url": "https://app.veo.co/matches/demo-e2e-validation-1080p.mp4",
        "is_demo": True,
    }
    code, created = http_json("POST", f"{BACKEND_BASE}/api/matches", submit_payload)
    assert code == 201, f"Expected 201 Created, got {code}"
    match_id = created["id"]
    assert created["celery_task_id"], "Missing celery_task_id on created match!"
    print(f"[PASS] 2/6 Soumission POST /api/matches : match_id={match_id}, celery_task_id={created['celery_task_id']}")

    # 4. Poll GET /api/matches/{id} until Celery worker completes CV + AI prescription
    deadline = time.time() + 45
    detail: dict[str, Any] = {}
    while time.time() < deadline:
        code, detail = http_json("GET", f"{BACKEND_BASE}/api/matches/{match_id}")
        assert code == 200
        status = detail["status"]
        print(f"       -> Statut Celery CV : {status} ({detail['progress_pct']}%) — {detail['current_stage']}")
        if status == "COMPLETED":
            break
        if status == "FAILED":
            raise RuntimeError(f"Celery CV pipeline failed: {detail.get('error_message')}")
        time.sleep(0.8)
    else:
        raise TimeoutError(f"Match {match_id} did not reach COMPLETED within 45 seconds.")

    # 5. Assert TacticalDiagnostic & 2D Homography Snapshots & 3 TrainingDrills
    diag = detail.get("diagnostic")
    assert diag is not None, "TacticalDiagnostic missing on COMPLETED match!"
    assert diag["critical_gaps_count"] > 0, "Expected critical defensive breaches (>5m) to be detected"
    assert diag["avg_spacing_meters"] > 2.0, "Invalid avg_spacing_meters"
    assert diag["avg_realignment_sec"] > 2.0, "Invalid avg_realignment_sec"
    assert len(diag["tactical_summary"]) > 40, "Tactical summary too short"

    snapshots = diag["metrics_json"].get("timeline_snapshots", [])
    assert len(snapshots) >= 3, f"Expected >= 3 interactive 2D pitch snapshots, got {len(snapshots)}"
    first_snap_players = snapshots[0].get("players", [])
    assert len(first_snap_players) >= 20, f"Expected >= 20 projected 2D players, got {len(first_snap_players)}"

    drills = detail.get("drills", [])
    assert len(drills) == 3, f"Expected exactly 3 prescribed training drills, got {len(drills)}"
    priorities = [d["priority_order"] for d in drills]
    assert priorities == [1, 2, 3], f"Expected drill priority orders [1, 2, 3], got {priorities}"
    for d in drills:
        assert len(d["title"]) > 5
        assert d["duration_min"] >= 10
        assert len(d["key_coaching_points"]) >= 2

    print(
        f"[PASS] 3/6 Diagnostic Tactique & Homographie 2D validés : "
        f"espacement={diag['avg_spacing_meters']}m, "
        f"brèches>5m={diag['critical_gaps_count']}, "
        f"replacement={diag['avg_realignment_sec']}s, "
        f"snapshots_2D={len(snapshots)}"
    )
    print(
        f"[PASS] 4/6 Prescription 3 Fiches Ateliers validée ({diag['prescription_source']}) : "
        + " | ".join(f"#{d['priority_order']} {d['title']} ({d['duration_min']}m)" for d in drills)
    )

    # 6. Verify GET /api/matches list endpoint includes KPI preview
    code, match_list = http_json("GET", f"{BACKEND_BASE}/api/matches")
    assert code == 200 and isinstance(match_list, list)
    matching_row = next((m for m in match_list if m["id"] == match_id), None)
    assert matching_row is not None and matching_row["kpis"]["drills_count"] == 3
    print(f"[PASS] 5/6 Liste GET /api/matches synchronisée ({len(match_list)} match(s) en base PostgreSQL)")

    # 7. Verify Frontend Next.js pages & internal /api proxy return 200 OK
    fe_home_code, fe_home_html = http_status(f"{FRONTEND_BASE}/")
    assert fe_home_code == 200 and "Drill" in fe_home_html, "Frontend dashboard did not render expected HTML"

    fe_detail_code, _ = http_status(f"{FRONTEND_BASE}/matches/{match_id}")
    assert fe_detail_code == 200, f"Frontend match page returned {fe_detail_code}"

    fe_proxy_code, fe_proxy_match = http_json("GET", f"{FRONTEND_BASE}/api/matches/{match_id}")
    assert fe_proxy_code == 200 and fe_proxy_match["id"] == match_id
    print(f"[PASS] 6/6 Frontend Coach Next.js : HTTP 200 OK sur '/', '/matches/{match_id}' et proxy '/api/*'")

    print("=" * 72)
    print("SUCCÈS TOTAL : Le pipeline DrillPulse MVP fonctionne de bout en bout !")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_e2e())
    except Exception as err:
        print(f"\n[ECHEC E2E] {err}", file=sys.stderr)
        sys.exit(1)
