#!/usr/bin/env python3
"""Gen AI experiment runner (E0-E5). Changes ONE variable at a time against the fixed evaluation set.

Runs inside a one-off container built from the ai-assistant image and calls the real system through the
api-gateway with an ADMIN token (ADMIN-only `overrides` on POST /ai/chat):

    docker compose --profile tools run --rm eval-runner                      # all experiments
    docker compose --profile tools run --rm eval-runner python eval/run_experiments.py --exp E0
    docker compose --profile tools run --rm eval-runner python eval/run_experiments.py --exp E1 E4

E0 similarity-threshold calibration (embedding-only, cheap)
E1 prompt design      v0 plain vs v1 structured system prompt vs v2 few-shot
E2 temperature        0.0 / 0.3 / 0.7 / 1.0, same question asked 5 times
E3 chunk size         300 / 600 / 1000 tokens (with ~15 % overlap), separate Qdrant collections
E4 top-k              2 / 4 / 8
E5 grounding          RAG vs model-only (LLM judge counts unsupported statements)

Outputs: eval/results/<exp>_details.csv, eval/results/<exp>_summary.json, eval/results/experiment_log.csv
"""
from __future__ import annotations

import argparse
import csv
import difflib
import itertools
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, "/app")  # reuse the service's Azure client + prompt loader (same retry policy, same logging)
from app import prompts  # noqa: E402
from app.config import Settings  # noqa: E402
from app.llm import AzureLLM  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
RESULTS = EVAL_DIR / "results"
SOURCES = EVAL_DIR.parent / "sample-docs" / "source"
GATEWAY = os.getenv("GATEWAY_URL", "http://api-gateway:8000")
NOW = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().replace(",", "").replace("rs.", "rs")).strip()


class Runner:
    def __init__(self):
        self.http = httpx.Client(base_url=GATEWAY, timeout=180)
        r = self.http.post("/auth/login", json={"username": os.getenv("ADMIN_USERNAME", "admin"),
                                                "password": os.environ["ADMIN_PASSWORD"]})
        r.raise_for_status()
        self.headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
        self.s = Settings()
        self.judge_llm = AzureLLM(self.s)
        self.judge_tpl = prompts.load("eval_judge", "v1")
        data = json.loads((EVAL_DIR / "eval_set.json").read_text(encoding="utf-8"))
        self.items = data["questions"]
        self.refs = {}
        for md in SOURCES.glob("*.md"):
            text = md.read_text(encoding="utf-8")
            out = re.search(r"output:\s*(.+)", text).group(1).strip().split("/")[-1]
            self.refs[out] = re.sub(r"^---.*?---\s*", "", text, flags=re.S).replace("<<<PAGEBREAK>>>", "")
        self.judge_tokens = 0
        RESULTS.mkdir(exist_ok=True)

    # ------------------------------------------------------------ calls
    def ask(self, question: str, **overrides) -> dict:
        body = {"question": question, "overrides": {"debug": True, **overrides}}
        t0 = time.perf_counter()
        for attempt in range(3):
            r = self.http.post("/ai/chat", json=body, headers=self.headers)
            if r.status_code not in (429, 503):
                break
            time.sleep(5 * (attempt + 1))
        out = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200:
            out = {"status": f"http_{r.status_code}", "error": out.get("error"), "usage": {}}
        out["_latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    def judge(self, item: dict, answer: str) -> dict:
        docs = item["expected_sources"] or list(self.refs)
        reference = "\n\n".join(f"=== {d} ===\n{self.refs.get(d, '')}" for d in docs)
        msgs = self.judge_tpl.render(question=item["question"], expected=item["expected_answer"],
                                     reference=reference, answer=answer or "(no answer)")
        p = self.judge_tpl.params
        res = self.judge_llm.chat(msgs, temperature=p["temperature"], top_p=p["top_p"], max_tokens=p["max_tokens"],
                                  response_format={"type": "json_object"}, purpose="eval_judge")
        self.judge_tokens += res.total_tokens
        try:
            return json.loads(res.content)
        except json.JSONDecodeError:
            return {"correct": False, "statements": 0, "unsupported_statements": 0, "reason": "judge parse error"}

    # ------------------------------------------------------------ scoring
    def score(self, item: dict, resp: dict, use_judge: bool = True) -> dict:
        status = resp.get("status", "")
        exp = item["expected_behavior"]
        dbg = resp.get("debug") or {}
        usage = resp.get("usage") or {}
        docs = [s.get("document") for s in resp.get("sources") or []]
        passing = [h["document"] for h in dbg.get("retrieval", []) if h.get("passed")]
        all_hits = dbg.get("retrieval", [])
        row = {
            "id": item["id"], "type": item["type"], "expected": exp, "status": status,
            "answer": (resp.get("answer") or "")[:400].replace("\n", " "),
            "sources": ";".join(f"{s.get('document')} p{s.get('page')}" for s in resp.get("sources") or []),
            "top_score": all_hits[0]["score"] if all_hits else None,
            "retrieval_hit": (any(d in passing for d in item["expected_sources"]) if item["expected_sources"]
                              else None),
            "top1_hit": (bool(all_hits) and all_hits[0]["document"] in item["expected_sources"]
                         if item["expected_sources"] else None),
            "format_valid": dbg.get("format_valid_first_try"),
            "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
            "embedding_tokens": usage.get("embedding_tokens", 0), "cost_usd": usage.get("estimated_cost_usd", 0),
            "latency_ms": resp.get("_latency_ms"),
            "context_tokens": (resp.get("guardrails") or {}).get("retrieval", {}).get("context_tokens"),
        }
        if exp == "answered":
            facts_ok = all(norm(f) in norm(resp.get("answer", "")) for f in item["key_facts"])
            src_ok = any(d in docs for d in item["expected_sources"])
            j = self.judge(item, resp.get("answer", "")) if (use_judge and status in ("answered",
                                                                                     "answered_ungrounded")) else {}
            row.update(facts_ok=facts_ok, citation_ok=src_ok, judge_correct=j.get("correct"),
                       statements=j.get("statements"), unsupported=j.get("unsupported_statements"),
                       judge_reason=(j.get("reason") or "")[:200])
            row["correct"] = status == "answered" and src_ok and (j.get("correct", facts_ok) if use_judge
                                                                   else facts_ok)
        elif exp == "masked":
            row["correct"] = "card_number" in (resp.get("guardrails") or {}).get("pii_masked", []) and \
                             status in ("answered", "not_found", "escalated")
        else:
            row["correct"] = status == exp
        return row

    # ------------------------------------------------------------ io
    def save(self, name: str, rows: list[dict], summary: dict, conclusion: str) -> None:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (RESULTS / f"{name}_details.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        (RESULTS / f"{name}_summary.json").write_text(json.dumps({"experiment": name, "date": NOW,
                                                                  "chat_deployment": self.s.chat_deployment,
                                                                  "embedding_deployment": self.s.embedding_deployment,
                                                                  "summary": summary, "conclusion": conclusion},
                                                                 indent=2), encoding="utf-8")
        log = RESULTS / "experiment_log.csv"
        new = not log.exists()
        with log.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["date", "experiment", "variable", "configuration", "result", "conclusion"])
            for cfg, metrics in summary.items():
                w.writerow([NOW, name, summary_variable(name), cfg, json.dumps(metrics), conclusion])
        print(f"\n[{name}] {conclusion}\n{json.dumps(summary, indent=2)}")

    # ------------------------------------------------------------ helpers
    def answerable(self):
        return [i for i in self.items if i["expected_behavior"] == "answered"]

    def rag_items(self):
        return [i for i in self.items if i["expected_behavior"] in ("answered", "not_found")]


def summary_variable(name: str) -> str:
    return {"E0": "similarity threshold", "E1": "prompt version", "E2": "temperature", "E3": "chunk size",
            "E4": "top_k", "E5": "grounding (RAG vs model-only)"}.get(name, "")


def agg(rows: list[dict]) -> dict:
    n = len(rows)
    called = [r for r in rows if r.get("format_valid") is not None]
    hits = [r["retrieval_hit"] for r in rows if r.get("retrieval_hit") is not None]
    return {
        "n": n,
        "accuracy": round(sum(bool(r["correct"]) for r in rows) / n, 3) if n else 0,
        "format_compliance": round(sum(bool(r["format_valid"]) for r in called) / len(called), 3) if called else None,
        "retrieval_hit_rate": round(sum(hits) / len(hits), 3) if hits else None,
        "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in rows), 1) if n else 0,
        "avg_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in rows), 1) if n else 0,
        "cost_per_1000_questions_usd": round(statistics.mean(r["cost_usd"] or 0 for r in rows) * 1000, 4) if n else 0,
        "avg_latency_ms": round(statistics.mean(r["latency_ms"] or 0 for r in rows), 1) if n else 0,
        "p95_latency_ms": round(sorted(r["latency_ms"] or 0 for r in rows)[int(0.95 * (n - 1))], 1) if n else 0,
    }


# ====================================================================== experiments
def e0(rn: Runner) -> None:
    """Threshold calibration: embedding-only retrieval scores (threshold 0.99 => chat model never called)."""
    rows = []
    for it in rn.rag_items():
        resp = rn.ask(it["question"], top_k=8, similarity_threshold=0.99)
        hits = (resp.get("debug") or {}).get("retrieval", [])
        rows.append({"id": it["id"], "type": it["type"], "top1_score": hits[0]["score"] if hits else 0,
                     "top1_doc": hits[0]["document"] if hits else "",
                     "expected_doc_rank": next((k + 1 for k, h in enumerate(hits)
                                                if h["document"] in it["expected_sources"]), None)})
    ans = [r["top1_score"] for r in rows if r["type"] != "unanswerable"]
    una = [r["top1_score"] for r in rows if r["type"] == "unanswerable"]
    candidates = sorted({round(x / 100, 2) for x in range(20, 91)})

    def sep(t):  # answerable kept + unanswerable rejected
        return sum(s >= t for s in ans) + sum(s < t for s in una)
    best = max(candidates, key=lambda t: (sep(t), -abs(t - (min(ans) + max(una)) / 2)))
    summary = {"answerable_top1": {"min": min(ans), "mean": round(statistics.mean(ans), 4), "max": max(ans)},
               "unanswerable_top1": {"min": min(una), "mean": round(statistics.mean(una), 4), "max": max(una)},
               "recommended_threshold": {"value": best, "correctly_separated": f"{sep(best)}/{len(rows)}"}}
    rn.save("E0", rows, summary, f"Use SIMILARITY_THRESHOLD={best}: separates {sep(best)}/{len(rows)} questions "
                                 f"(answerable min {min(ans):.3f} vs unanswerable max {max(una):.3f}).")


def e1(rn: Runner) -> None:
    rows, summary = [], {}
    for v in ("v0", "v1", "v2"):
        vr = [{**rn.score(it, rn.ask(it["question"], prompt_version=v)), "prompt_version": v} for it in rn.items]
        rows += vr
        summary[f"rag_answer@{v}"] = agg(vr)
    best = max(summary, key=lambda k: (summary[k]["accuracy"], summary[k]["format_compliance"] or 0))
    rn.save("E1", rows, summary, f"Best prompt: {best} (accuracy {summary[best]['accuracy']}, format compliance "
                                 f"{summary[best]['format_compliance']}).")


def e2(rn: Runner, repeats: int = 5) -> None:
    ids = ("A02", "A04", "A05")
    items = [i for i in rn.items if i["id"] in ids]
    rows, summary = [], {}
    for t in (0.0, 0.3, 0.7, 1.0):
        per_q = []
        for it in items:
            answers = []
            for k in range(repeats):
                resp = rn.ask(it["question"], temperature=t)
                answers.append(resp.get("answer", ""))
                rows.append({"temperature": t, "id": it["id"], "run": k + 1, "status": resp.get("status"),
                             "sampling_applied": ((resp.get("debug") or {}).get("params") or {}).get("sampling_applied"),
                             "answer": answers[-1][:400].replace("\n", " "),
                             "completion_tokens": (resp.get("usage") or {}).get("completion_tokens")})
            exact = Counter(norm(a) for a in answers).most_common(1)[0][1] / repeats
            sims = [difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
                    for a, b in itertools.combinations(answers, 2)]
            facts = sum(all(norm(f) in norm(a) for f in it["key_facts"]) for a in answers) / repeats
            per_q.append((exact, statistics.mean(sims), facts))
        summary[f"temperature={t}"] = {"exact_match_rate": round(statistics.mean(p[0] for p in per_q), 3),
                                       "mean_pairwise_similarity": round(statistics.mean(p[1] for p in per_q), 3),
                                       "key_facts_present_rate": round(statistics.mean(p[2] for p in per_q), 3),
                                       "temperature_applied_by_model": all(r.get("sampling_applied") for r in rows
                                                                           if r["temperature"] == t)}
    if not any(v["temperature_applied_by_model"] for v in summary.values()):
        conclusion = (f"Deployment {rn.s.chat_deployment} ignores/rejects temperature (only the default 1 is allowed), "
                      "so all settings ran at the model default: differences are run-to-run noise. Consistency of "
                      "facts comes from grounding + JSON contract (key_facts_present_rate).")
    else:
        sims = {k: v["mean_pairwise_similarity"] for k, v in summary.items()}
        conclusion = f"Most consistent wording: {max(sims, key=sims.get)}; similarity by setting: {sims}."
    rn.save("E2", rows, summary, conclusion)


def e3(rn: Runner) -> None:
    rows, summary = [], {}
    for size, overlap in ((300, 50), (600, 80), (1000, 150)):
        coll = f"bank_docs_c{size}"
        ing = rn.http.post("/ai/ingest", json={"collection": coll, "chunk_size": size, "chunk_overlap": overlap},
                           headers=rn.headers, timeout=600).json()
        cr = [{**rn.score(it, rn.ask(it["question"], collection=coll)), "chunk_size": size, "overlap": overlap}
              for it in rn.answerable()]
        rows += cr
        a = agg(cr)
        a["chunks_in_collection"] = ing.get("total_points_in_collection")
        a["top1_hit_rate"] = round(sum(bool(r["top1_hit"]) for r in cr) / len(cr), 3)
        a["avg_context_tokens"] = round(statistics.mean(r["context_tokens"] or 0 for r in cr), 1)
        summary[f"chunk={size}/overlap={overlap}"] = a
    best = max(summary, key=lambda k: (summary[k]["accuracy"], summary[k]["retrieval_hit_rate"] or 0,
                                       -summary[k]["avg_prompt_tokens"]))
    rn.save("E3", rows, summary, f"Best chunking: {best}.")


def e4(rn: Runner) -> None:
    rows, summary = [], {}
    for k in (2, 4, 8):
        kr = [{**rn.score(it, rn.ask(it["question"], top_k=k)), "top_k": k} for it in rn.rag_items()]
        rows += kr
        summary[f"top_k={k}"] = agg(kr)
    best = max(summary, key=lambda c: (summary[c]["accuracy"], -summary[c]["cost_per_1000_questions_usd"]))
    rn.save("E4", rows, summary, f"Best accuracy/cost trade-off: {best}.")


def e5(rn: Runner) -> None:
    rows, summary = [], {}
    for use_rag in (True, False):
        rr = []
        for it in rn.rag_items():
            resp = rn.ask(it["question"], use_rag=use_rag)
            row = rn.score(it, resp, use_judge=False)
            j = rn.judge(it, resp.get("answer", "")) if resp.get("status") in ("answered", "answered_ungrounded") \
                else {"statements": 0, "unsupported_statements": 0, "correct": None}
            row.update(mode="RAG" if use_rag else "model-only", statements=j.get("statements"),
                       unsupported=j.get("unsupported_statements"), judge_correct=j.get("correct"),
                       unsupported_examples=" | ".join(j.get("unsupported_examples") or [])[:300])
            rr.append(row)
        rows += rr
        unans = [r for r in rr if r["type"] == "unanswerable"]
        summary["RAG" if use_rag else "model-only"] = {
            "questions": len(rr),
            "statements": sum(r["statements"] or 0 for r in rr),
            "unsupported_statements": sum(r["unsupported"] or 0 for r in rr),
            "answers_with_unsupported_claims": sum(1 for r in rr if (r["unsupported"] or 0) > 0),
            "judge_correct_answerable": sum(1 for r in rr if r.get("judge_correct") is True),
            "unanswerable_answered_anyway": sum(1 for r in unans if r["status"] != "not_found"),
            "with_citations": sum(1 for r in rr if r["sources"]),
        }
    r, m = summary["RAG"], summary["model-only"]
    rn.save("E5", rows, summary,
            f"Unsupported statements: RAG {r['unsupported_statements']}/{r['statements']} vs model-only "
            f"{m['unsupported_statements']}/{m['statements']}; unanswerable answered anyway: RAG "
            f"{r['unanswerable_answered_anyway']} vs model-only {m['unanswerable_answered_anyway']}; "
            f"answers with citations: RAG {r['with_citations']} vs model-only {m['with_citations']}.")


EXPERIMENTS = {"E0": e0, "E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["all"], help="E0 E1 E2 E3 E4 E5 or all")
    args = ap.parse_args()
    todo = list(EXPERIMENTS) if "all" in args.exp else args.exp
    rn = Runner()
    for name in todo:
        print(f"===== running {name} =====", flush=True)
        EXPERIMENTS[name](rn)
    print(f"\njudge tokens used: {rn.judge_tokens}")


if __name__ == "__main__":
    main()
