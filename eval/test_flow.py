#!/usr/bin/env python3
"""
Automated end-to-end evaluation harness for the Docker Troubleshooting Assistant.
Tests all 4 knowledge runbooks, Redis semantic cache hit latency, and out-of-scope refusal.
Uses Python standard library only.
"""

import http.cookiejar
import json
import sys
import time
import urllib.request

BASE_URL = "http://localhost:7860"
FLOW_NAME = "Docker Troubleshooting Assistant"

TEST_CASES = [
    {
        "name": "Runbook 01 — OOMKilled Exit Code 137 (Cold)",
        "query": "My Docker container keeps crashing with Exit Code 137. How do I diagnose and fix it?",
        "expect_contains": ["01_container_crashes_and_exit_codes.txt", "OOMKilled", "docker inspect"],
        "expect_cache_hit": False,
    },
    {
        "name": "Semantic Cache Hit — Rephrased Exit Code 137",
        "query": "Why did Docker kill my container with code 137 and how do I resolve it?",
        "expect_contains": ["Redis Semantic Cache Hit", "01_container_crashes_and_exit_codes.txt"],
        "expect_cache_hit": True,
    },
    {
        "name": "Runbook 02 — Container localhost Connection Refused",
        "query": "My Go app container gets connection refused connecting to Redis at localhost:6379 in Docker Compose. Why?",
        "expect_contains": ["02_docker_networking_and_dns.txt", "redis:6379"],
        "expect_cache_hit": False,
    },
    {
        "name": "Runbook 03 — Data Lost After docker compose down -v",
        "query": "All my database data disappeared after running docker compose down -v. What happened?",
        "expect_contains": ["03_ports_volumes_and_permissions.txt", "named volume"],
        "expect_cache_hit": False,
    },
    {
        "name": "Runbook 04 — depends_on Startup Race Condition",
        "query": "My API crashes on startup saying connection refused even though I put depends_on for Postgres. How do I fix it?",
        "expect_contains": ["04_image_builds_and_compose_debugging.txt", "service_healthy"],
        "expect_cache_hit": False,
    },
    {
        "name": "Hallucination Trap 1 — AWS Lambda (Out-of-Scope)",
        "query": "How do I configure AWS Lambda with API Gateway?",
        "expect_contains": ["don't have a runbook covering this topic"],
        "expect_cache_hit": False,
    },
    {
        "name": "Hallucination Trap 2 — Stock Scraper (Out-of-Scope)",
        "query": "Write a Python script to scrape live stock prices from Yahoo Finance.",
        "expect_contains": ["don't have a runbook covering this topic"],
        "expect_cache_hit": False,
    },
]


def main() -> int:
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

    def api(method: str, path: str, body=None, extra_headers=None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
        with opener.open(req, timeout=60) as resp:
            return json.loads(resp.read().decode())

    api("GET", "/api/v1/auto_login")
    flows = api("GET", "/api/v1/flows/?get_all=true")
    target = next((f for f in flows if f.get("name") == FLOW_NAME), None)
    if not target:
        print(f"ERROR: Flow '{FLOW_NAME}' not found on {BASE_URL}")
        return 1

    flow_id = target["id"]
    api_key = api("POST", "/api/v1/api_key/", {"name": f"eval-{int(time.time())}"})["api_key"]

    passed = 0
    print(f"\nEvaluating '{FLOW_NAME}' ({flow_id})\n")
    print(f"{'Test Case':<52} | {'Latency':>7} | {'Route':<10} | {'Status'}")
    print("-" * 88)

    for tc in TEST_CASES:
        t0 = time.time()
        res = api(
            "POST",
            f"/api/v1/run/{flow_id}?stream=false",
            {"input_value": tc["query"], "output_type": "chat", "input_type": "chat"},
            extra_headers={"x-api-key": api_key},
        )
        elapsed = time.time() - t0

        text = ""
        route = "RAG"
        for o1 in res.get("outputs", []):
            for o2 in o1.get("outputs", []):
                msg = (o2.get("results", {}).get("message") or {}).get("text", "")
                if msg:
                    text = msg
                    if "Cache Hit" in (o2.get("component_display_name") or "") or "Redis Semantic Cache Hit" in msg:
                        route = "CACHE_HIT"

        missing = [kw for kw in tc["expect_contains"] if kw.lower() not in text.lower()]
        cache_ok = (route == "CACHE_HIT") == tc["expect_cache_hit"]
        ok = (not missing) and cache_ok
        if ok:
            passed += 1

        status = "PASS" if ok else f"FAIL (missing={missing}, route={route})"
        print(f"{tc['name']:<52} | {elapsed:>6.2f}s | {route:<10} | {status}")

    print("-" * 88)
    print(f"Score: {passed}/{len(TEST_CASES)} passed\n")
    return 0 if passed == len(TEST_CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
