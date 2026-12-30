"""Replay review cases with a tool-using local model, or without one."""
import argparse
import csv
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

FIELDS = {
    "queue": ("score",),
    "morning": ("early_sales", "early_sales_avg"),
    "history": ("recent_window", "prior_oos"),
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


class AgentUnavailable(Exception):
    """The local model server returned an unusable response envelope."""


def evidence(case, tool):
    return {key: float(case[key]) for key in FIELDS[tool]}


def ollama(model, messages):
    body = json.dumps({"model":model,"messages":messages,"stream":False,
                       "format":"json","options":{"temperature":0}}).encode()
    request = Request("http://127.0.0.1:11434/api/chat", body,
                      {"Content-Type":"application/json"})
    with urlopen(request, timeout=90) as response:
        try:
            content = json.loads(response.read())["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("Expected message content")
        except (ValueError, KeyError, TypeError) as exc:
            raise AgentUnavailable("Invalid local model response") from exc
        return content


def assess(call, case):
    start = time.monotonic()
    observed = {}
    trace = []
    messages = [{"role":"system","content":PROMPT},
                {"role":"user","content":f"Review {case['case_id']}."}]
    for _ in range(6):
        try:
            raw = call(messages)
        except (OSError, AgentUnavailable):
            return {"case_id":case["case_id"],"status":"agent_unavailable",
                    "message":"Local model unavailable. Continue with manual review.",
                    "evidence":{tool:evidence(case,tool) for tool in FIELDS},
                    "trace":trace}
        messages.append({"role":"assistant","content":raw})
        try:
            reply = json.loads(raw)
            if type(reply) is not dict:
                raise ValueError("Expected an object")
            tool = reply.get("tool")
            if set(reply)=={"tool"} and type(tool) is str and tool in FIELDS and tool not in observed:
                observed[tool] = evidence(case, tool)
                trace.append({"tool":tool,"observed":observed[tool]})
                messages.append({"role":"user","content":json.dumps(observed[tool])})
                continue
            citations = reply.get("citations")
            valid_fields = {f for report in observed.values() for f in report}
            if (set(reply)=={"action","reason","citations"} and len(observed)>=2 and type(reply.get("action")) is str
                and reply["action"] in ACTIONS
                and type(reply.get("reason")) is str and 0<len(reply["reason"])<=300
                and type(citations) is list and all(type(c) is str for c in citations)
                and len(citations)>=2 and len(set(citations))==len(citations) and set(citations)<=valid_fields):
                return {"case_id":case["case_id"],"status":"needs_human_review",
                        "proposal":reply,"trace":trace,
                        "note":"Model-written reason has not been verified for semantic relevance. Human review required.",
                        "latency_seconds":round(time.monotonic()-start,3)}
        except (ValueError,TypeError):
            pass
        messages.append({"role":"user","content":
                         "Invalid response. Request new evidence or cite only retrieved fields."})
    return {"case_id":case["case_id"],"status":"abstained","trace":trace,
            "message":"No verified proposal. Continue with manual review.",
            "evidence":{tool:evidence(case,tool) for tool in FIELDS}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case_id", nargs="?")
    p.add_argument("--mode", choices=["baseline","agent"], default="baseline")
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
    if a.mode=="baseline":
        result = {"case_id":a.case_id,"status":"manual_review",
                  "evidence":{k:evidence(case,k) for k in FIELDS}}
    else:
        result = assess(lambda messages:ollama(a.model,messages),case)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
