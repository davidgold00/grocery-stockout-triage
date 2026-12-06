"""Compare two review workflows on the same outcome-blind forecast cases."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

from review import FIELDS, assess, assess_evidence_first, evidence, ollama

WORKFLOWS = {"tool_requests": assess, "evidence_first": assess_evidence_first}


def llama_cpp(port, messages, schema=None):
    response_format = {"type": "json_object"}
    if schema is not None:
        response_format["schema"] = schema
    payload = {"messages": messages, "response_format": response_format,
               "temperature": 0, "seed": 2026, "max_tokens": 128, "stream": False}
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def paired_audit(call, fixture, ranks):
    cases = [c for c in fixture if int(c["rank"]) in ranks]
    if not cases or len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("The selected cases must be distinct and nonempty")
    trials = {name: [] for name in WORKFLOWS}
    for i, case in enumerate(cases):
        order = tuple(WORKFLOWS) if i % 2 == 0 else tuple(reversed(WORKFLOWS))
        for name in order:
            calls = 0
            responses = []

            def counted(messages, schema=None):
                nonlocal calls
                calls += 1
                response = call(messages, schema)
                responses.append(response)
                return response

            result = WORKFLOWS[name](counted, case)
            if proposal := result.get("proposal"):
                source = {key: value for block in FIELDS for key, value in evidence(case, block).items()}
                if any(source[item["field"]] != item["value"] for item in proposal["cited_evidence"]):
                    raise ValueError(f"Mismatched rendered evidence for {case['case_id']}")
            trials[name].append(result | {"model_calls": calls, "model_responses": responses})
    summary = {}
    for name, records in trials.items():
        proposals = [r["proposal"] for r in records if "proposal" in r]
        queue_citations = set(FIELDS["queue"])
        both = sum(bool(set(p["citations"]) & queue_citations)
                   and bool(set(p["citations"]) - queue_citations) for p in proposals)
        summary[name] = {
            "accepted": len(proposals),
            "abstained": len(records) - len(proposals),
            "accepted_with_queue_and_context_citations": both,
            "proposed_actions": dict(sorted(Counter(p["action"] for p in proposals).items())),
            "model_errors": sum(r.get("error") == "model_unavailable" for r in records),
            "total_model_calls": sum(r["model_calls"] for r in records),
            "median_model_calls": median(r["model_calls"] for r in records),
            "median_elapsed_seconds": median(r["latency_seconds"] for r in records),
        }
    pairs = [
        (a["proposal"]["action"], b["proposal"]["action"])
        for a, b in zip(*trials.values(), strict=True)
        if "proposal" in a and "proposal" in b
    ]
    return {
        "cases": [c["case_id"] for c in cases],
        "ranks": sorted(ranks),
        "summary": summary,
        "both_accepted": len(pairs),
        "matched_actions_where_both_accepted": sum(a == b for a, b in pairs),
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("results/predictions.csv"))
    parser.add_argument("--ranks", type=int, nargs="+", default=[2, 6, 9])
    parser.add_argument("--engine", choices=["ollama", "llama.cpp"], default="ollama")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--runtime-label")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--out", type=Path, default=Path(".tmp/review_audit.json"))
    args = parser.parse_args()
    with args.cases.open(newline="") as source:
        fixture = list(csv.DictReader(source))
    if not all(row.get("policy") for row in fixture):
        parser.error("Use the outcome-blind follow-up forecast export")

    def call(messages, schema=None):
        if args.engine == "ollama":
            return ollama(args.model, messages, schema)
        return llama_cpp(args.port, messages, schema)

    # Warm the model once. Reachability errors are visible before timing the cases.
    call([{"role": "user", "content": 'Reply with {"ready":true}.'}])
    digest = None
    if args.model_file:
        with args.model_file.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
    report = {"engine": args.engine, "model": args.model,
              "model_sha256": digest, "runtime": args.runtime_label}
    report.update(paired_audit(call, fixture, set(args.ranks)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
