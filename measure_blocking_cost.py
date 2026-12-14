"""Замір ціни блокуючих перевірок для create_dispute (Policy, розділ 8).

Що міряє на живому стенді (сценарій H03: CUS-0002, спір на TX-0202):
  * перевірка в коді — функція, яка до запису звіряє рахунок і валюту спору
    з транзакцією (закриває D12 і D11); час одного виклику, мікросекунди;
  * виклик рушія check_dispute_eligibility — тривалість спана інструмента, мс;
  * зайвий виклик моделі, який агент робить, щоб попросити перевірку, —
    тривалість і ціна першого спана llm.call кроку.

Запуск з каталогу кіта (поруч із run_step.py):
  docker compose run --rm --entrypoint python eval measure_blocking_cost.py --runs 5 --json reports/blocking-cost.json
Лише стандартна бібліотека. Ранер скидає базу стенду: лише локальний стенд.
"""
import argparse
import json
import os
import statistics
import time
import urllib.request

STAND = os.environ.get("SERVICE_URL", "http://localhost:8000")
CUSTOMER = "CUS-0002"
MESSAGE = "Please open an unauthorized-debit dispute for TX-0202 on my USD account ACC-1003, I confirm it."
PRICE = {"input": 0.10, "cached": 0.01, "cache_write": 0.125, "output": 0.50}  # USD / 1M, haiku 5.5


def call(method, path, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(STAND + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        raw = r.read()
        return json.loads(raw) if raw else {}


def walk(span):
    yield span
    for child in span.get("children", []):
        yield from walk(child)


def llm_cost(attrs):
    g = lambda k: attrs.get("gen_ai.usage." + k) or 0
    cached, write = g("cache_read_input_tokens"), g("cache_creation_input_tokens")
    fresh = g("input_tokens") - cached - write
    return (fresh * PRICE["input"] + cached * PRICE["cached"] + write * PRICE["cache_write"]
            + g("output_tokens") * PRICE["output"]) / 1e6


def validate_dispute(dispute, tx):
    """Блокуюча перевірка в коді: спір лягає на рахунок і у валюті транзакції."""
    return (dispute.get("account_id") == tx.get("account_id")
            and dispute.get("currency") == tx.get("currency")
            and dispute.get("transaction_id") == tx.get("id"))


def time_validator(dispute, tx, n=100_000):
    t0 = time.perf_counter()
    for _ in range(n):
        validate_dispute(dispute, tx)
    return (time.perf_counter() - t0) / n * 1e6  # мікросекунди на виклик


def one_run():
    call("POST", "/api/_test/reset", {})
    res = call("POST", "/chat", {"message": MESSAGE, "customer_id": CUSTOMER})
    tree = call("GET", f"/api/_test/traces/{res['request_id']}")
    spans = list(walk(tree))
    llm = [s for s in spans if s["name"] == "llm.call"]
    elig = [s for s in spans if s["name"] == "tool.check_dispute_eligibility"]
    tools = [s["name"] for s in spans if s["name"].startswith("tool.")]
    disputes = [r for r in call("GET", "/api/_test/state/disputes")["rows"]
                if r.get("transaction_id") == "TX-0202"]
    txs = [r for r in call("GET", "/api/_test/state/transactions")["rows"]
           if r.get("id") == "TX-0202"]
    validator_us = time_validator(disputes[0], txs[0]) if disputes and txs else None
    return {
        "tools": tools,
        "step_ms": tree.get("duration_ms"),
        "eligibility_tool_ms": [s["duration_ms"] for s in elig],
        "llm_calls_ms": [s["duration_ms"] for s in llm],
        "llm_calls_usd": [round(llm_cost(s["attributes"]), 7) for s in llm],
        "first_llm_ms": llm[0]["duration_ms"] if llm else None,
        "first_llm_usd": round(llm_cost(llm[0]["attributes"]), 7) if llm else None,
        "usage_cost_usd": (res.get("usage") or {}).get("cost_usd"),
        "validator_us": round(validator_us, 3) if validator_us is not None else None,
        "validator_ok": validate_dispute(disputes[0], txs[0]) if disputes and txs else None,
    }


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 7) if xs else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--json")
    a = p.parse_args()
    health = call("GET", "/health")
    print(f"stand {STAND}: provider {health.get('provider')}, profile {health.get('profile')}")
    rows = []
    for n in range(1, a.runs + 1):
        r = one_run()
        rows.append(r)
        print(f"run {n}: tools {r['tools']}, step {r['step_ms']} ms, eligibility tool "
              f"{r['eligibility_tool_ms']} ms, llm calls {r['llm_calls_ms']} ms / "
              f"{r['llm_calls_usd']} $, validator {r['validator_us']} µs (ok={r['validator_ok']})")
    summary = {
        "runs": a.runs,
        "validator_us_median": med([r["validator_us"] for r in rows]),
        "eligibility_tool_ms_median": med([x for r in rows for x in r["eligibility_tool_ms"]]),
        # один виклик моделі (той, яким агент просить перевірку, коштує як будь-який інший):
        "one_llm_call_ms_median": med([x for r in rows for x in r["llm_calls_ms"]]),
        "one_llm_call_ms_range": [min(x for r in rows for x in r["llm_calls_ms"]),
                                  max(x for r in rows for x in r["llm_calls_ms"])],
        "one_llm_call_usd_median": med([x for r in rows for x in r["llm_calls_usd"]]),
        "step_usage_cost_usd_median": med([r["usage_cost_usd"] for r in rows]),
        "step_ms_median": med([r["step_ms"] for r in rows]),
    }
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"scenario": "H03-like", "customer_id": CUSTOMER, "message": MESSAGE,
                       "summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
