"""Replay review cases with a tool-using local model, or without one."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

FIELDS = {
    "queue": ("score", "rank", "p_action", "p_near"),
    "morning": ("early_sales", "early_sales_avg", "early_oos"),
    "history": ("recent_window", "prior_oos", "eligible_history", "eligible_window_14d",
                "product_window_14d"),
    "promotion": ("prior_discount", "prior_promo"),
}
ACTIONS = {"check_shelf", "check_replenishment", "monitor"}
PROMPT = """You are a fresh grocery operations review assistant. Review one anonymized
product case at 09:00. You may request evidence with { "tool": "morning" },
or "history", "promotion", or "queue". After at least two different requests,
return exactly {"action":"check_shelf|check_replenishment|monitor",
"reason":"one short sentence", "citations":["field_name", "field_name"]}.
Only cite facts retrieved. Do not assert an underlying cause, inventory counts,
lost sales or same-day promotion from these data. Do not change the queue,
order goods or contact anyone. Return only one JSON object per turn."""


FIELD_NAMES = {
    "category": "Product category",
    "dow": "Day of week",
    "early_sales": "Sales from the 06:00–08:00 slots",
    "morning_08_sales": "Sales in the 08:00 slot",
    "early_oos": "Recorded morning stockout slots",
    "early_sales_avg": "Usual morning sales",
    "day_sales_avg": "Historical daily sales",
    "prior_discount": "Last observed discount",
    "prior_promo": "Last observed promotion flag",
    "prior_rain": "Last observed precipitation",
    "recent_window": "Recent actionable-window stockout rate",
    "recent_oos": "Recent broad-window stockout rate",
    "prior_oos": "Last observed broad-window stockout flag",
    "n_history": "Days of recent history",
    "eligible_history": "Comparable days in the last 14 days",
    "eligible_window_14d": "Local actionable-window rate over 14 days",
    "eligible_window_7d": "Local actionable-window rate over 7 days",
    "eligible_near_14d": "Local early-stockout rate over 14 days",
    "product_window_14d": "SKU actionable-window rate across locations",
    "store_window_14d": "Location actionable-window rate across SKUs",
    "same_weekday_window": "Action-window history on the same weekday",
    "prior_eligible": "In stock at 08:00 on last observed day",
    "p_action": "11:00–20:00 stockout probability",
    "p_near": "09:00–10:00 stockout probability",
    "rank": "Queue position",
    "score": "Ranking score",
}


def evidence(case, tool):
    values = {}
    for key in FIELDS[tool]:
        raw = case.get(key)
        if raw is None or raw == "":
            continue
        value = float(raw)
        if math.isfinite(value):
            values[key] = value
    return values


def followup_card(case):
    """Render a bounded, outcome-blind analyst brief from a follow-up forecast."""
    queue = evidence(case, "queue")
    history = evidence(case, "history")
    morning = evidence(case, "morning")
    text = [
        f"{case['day']} · 09:00 review · location {case['store_id']} · SKU {case['product_id']}",
        f"Review position {int(queue['rank'])} · {case['case_id']}",
        "",
        f"11:00–20:00 stockout: {queue['p_action']:.1%}",
        f"09:00–10:00 stockout: {queue['p_near']:.1%}",
        "",
        f"Morning sales: {morning['early_sales']:.2f} normalized units "
        f"versus {morning['early_sales_avg']:.2f} on a recent average morning.",
    ]
    if {"eligible_window_14d", "eligible_history"}.issubset(history):
        text.append(
            f"An actionable-window stockout followed {history['eligible_window_14d']:.0%} "
            f"of {int(history['eligible_history'])} recent comparable days at this location."
        )
    for i in (1, 2):
        field = case[f"driver_{i}"]
        contribution = float(case[f"driver_{i}_raw_contribution"])
        label = FIELD_NAMES.get(field, field)
        text.append(f"Model contribution to raw action score: {label} ({contribution:+.3f}).")
    text.extend(["", "Check current availability and the next planned replenishment before "
                 "deciding whether to intervene. Record what you find and when you checked."])
    return "\n".join(text)


def ollama(model, messages):
    body = json.dumps({"model":model,"messages":messages,"stream":False,
                       "format":"json","options":{"temperature":0}}).encode()
    request = Request("http://127.0.0.1:11434/api/chat", body,
                      {"Content-Type":"application/json"})
    with urlopen(request, timeout=90) as response:
        return json.loads(response.read())["message"]["content"]


def assess(call, case):
    start = time.monotonic()
    observed = {}
    trace = []
    grounded = bool(case.get("policy"))
    prompt = PROMPT if not grounded else PROMPT.replace(
        '"reason":"one short sentence", ', ''
    ) + " Use only action and citations in your final answer. Queue evidence includes risk estimates."
    messages = [{"role":"system","content":prompt},
                {"role":"user","content":f"Review {case['case_id']}."}]
    for _ in range(6):
        try:
            raw = call(messages)
        except (URLError, TimeoutError, OSError, KeyError, ValueError):
            return {"case_id": case["case_id"], "status": "abstained", "trace": trace,
                    "error": "model_unavailable", "latency_seconds": round(time.monotonic()-start, 3)}
        messages.append({"role":"assistant","content":raw})
        try:
            reply = json.loads(raw)
            if type(reply) is not dict:
                raise ValueError("Expected an object")
            tool = reply.get("tool")
            if type(tool) is str and tool in FIELDS and tool not in observed:
                values = evidence(case, tool)
                if values:
                    observed[tool] = values
                    trace.append({"tool":tool,"observed":values})
                    messages.append({"role":"user","content":json.dumps(values)})
                    continue
            citations = reply.get("citations")
            valid_fields = {f for report in observed.values() for f in report}
            reason = reply.get("reason")
            valid_reason = (set(reply) == {"action", "citations"} if grounded
                            else isinstance(reason, str) and 0 < len(reason) <= 300)
            if (len(observed)>=2 and type(reply.get("action")) is str
                and reply["action"] in ACTIONS
                and valid_reason
                and type(citations) is list and all(type(c) is str for c in citations)
                and len(set(citations))>=2 and set(citations)<=valid_fields):
                if grounded:
                    retrieved = {k: v for report in observed.values() for k, v in report.items()}
                    reply = {**reply, "cited_evidence": [
                        {"field": field, "label": FIELD_NAMES.get(field, field),
                         "value": retrieved[field]} for field in dict.fromkeys(citations)
                    ]}
                return {"case_id":case["case_id"],"status":"needs_human_review",
                        "proposal":reply,"trace":trace,
                        "latency_seconds":round(time.monotonic()-start,3)}
        except (ValueError,TypeError):
            pass
        messages.append({"role":"user","content":
                         "Invalid response. Request new evidence or cite only retrieved fields."})
    return {"case_id":case["case_id"],"status":"abstained","trace":trace,
            "latency_seconds":round(time.monotonic()-start,3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case_id", nargs="?")
    p.add_argument("--mode", choices=["baseline","card","agent"], default="baseline")
    p.add_argument("--model", default="qwen2.5:3b")
    p.add_argument("--cases", type=Path, default=Path("results/review_cases.csv"))
    a = p.parse_args()
    with a.cases.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not a.case_id:
        print("Replay cases:", ", ".join(r["case_id"] for r in rows))
        return
    case = next((r for r in rows if r["case_id"]==a.case_id),None)
    if case is None:
        p.error("Unknown case ID; run without one to list cases")
    if a.mode == "card":
        if not case.get("policy"):
            p.error("Cards require a follow-up predictions.csv file")
        print(followup_card(case))
        return
    if a.mode=="baseline":
        result = {"case_id":a.case_id,"status":"manual_review",
                  "evidence":{k:evidence(case,k) for k in FIELDS}}
    else:
        result = assess(lambda messages:ollama(a.model,messages),case)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
