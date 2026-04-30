"""
Evaluation runner — scores Narrative Agents against the 20-case test set.
Run with: python -m evaluation.run_eval
"""
import json
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.test_cases import TEST_CASES
from orchestrator_graph import run_pipeline_streaming
from analysis.consensus import parse_agent_output
def run_case(case: dict) -> dict:
    """Run one test case and return scored results."""
    print(f"\n[{case['id']}] {case['notes']}")
    max_attempts = 3

    for attempt in range(max_attempts):
        final_state = None
        try:
            for event in run_pipeline_streaming(case["corpus"], case["idea"]):
                if event["type"] == "complete":
                    final_state = event["data"]
                elif event["type"] == "error":
                    print(f"  ERROR: {event['message']}")
                    return None

            if not final_state:
                return None

            round1    = final_state.get("round1", {})
            consensus = final_state.get("consensus", {})

            agent_verdicts = {}
            for name, output in round1.get("characters", {}).items():
                parsed = parse_agent_output(output)
                agent_verdicts["character"] = parsed.get("verdict") in ("VIOLATION","WARNING")

            agent_verdicts["reader"]    = parse_agent_output(round1.get("reader",    "")).get("verdict") in ("VIOLATION","WARNING")
            agent_verdicts["world"]     = parse_agent_output(round1.get("world",     "")).get("verdict") in ("VIOLATION","WARNING")
            agent_verdicts["narrative"] = parse_agent_output(round1.get("narrative", "")).get("verdict") in ("VIOLATION","WARNING")

            expected = case["expected"]
            scores   = {}
            for domain in ["world", "character", "narrative", "reader"]:
                exp = expected.get(domain, False)
                got = agent_verdicts.get(domain, False)
                if   exp and got:     scores[domain] = "TP"
                elif exp and not got: scores[domain] = "FN"
                elif not exp and got: scores[domain] = "FP"
                else:                 scores[domain] = "TN"

            print(f"  Expected: {expected}")
            print(f"  Got:      {agent_verdicts}")
            print(f"  Scores:   {scores}")

            return {
                "id":       case["id"],
                "category": case["category"],
                "scores":   scores,
                "tokens":   final_state.get("token_stats", {}),
                "reeval":   consensus.get("should_reevaluate", False),
            }

        except Exception as e:
            err = str(e).lower()
            if ("rate_limit" in err or "quota" in err) and attempt < max_attempts - 1:
                print(f"  Rate limit hit, waiting 30s... (attempt {attempt+1})")
                time.sleep(30)
                continue
            print(f"  Failed: {e}")
            return None

    return None
    

def compute_metrics(results: list) -> dict:
    """Compute precision, recall, F1 per domain and overall."""
    domains = ["world", "character", "narrative", "reader"]
    metrics = {}

    for domain in domains:
        tp = sum(1 for r in results if r and r["scores"].get(domain) == "TP")
        fp = sum(1 for r in results if r and r["scores"].get(domain) == "FP")
        fn = sum(1 for r in results if r and r["scores"].get(domain) == "FN")
        tn = sum(1 for r in results if r and r["scores"].get(domain) == "TN")

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[domain] = {
            "precision": round(precision, 3),
            "recall":    round(recall,    3),
            "f1":        round(f1,        3),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn
        }

    # Overall (macro average)
    avg_f1        = sum(m["f1"]        for m in metrics.values()) / len(domains)
    avg_precision = sum(m["precision"] for m in metrics.values()) / len(domains)
    avg_recall    = sum(m["recall"]    for m in metrics.values()) / len(domains)

    # False positive rate on clean cases
    clean_results = [r for r in results if r and r["category"] == "clean"]
    fp_on_clean   = sum(
        1 for r in clean_results
        for domain in domains
        if r["scores"].get(domain) == "FP"
    )
    total_clean_checks = len(clean_results) * len(domains)
    fpr = fp_on_clean / total_clean_checks if total_clean_checks > 0 else 0.0

    # Token stats
    total_tokens = sum(
        r["tokens"].get("total_input", 0) + r["tokens"].get("total_output", 0)
        for r in results if r and r.get("tokens")
    )

    metrics["overall"] = {
        "macro_f1":        round(avg_f1,        3),
        "macro_precision": round(avg_precision, 3),
        "macro_recall":    round(avg_recall,    3),
        "false_positive_rate_on_clean": round(fpr, 3),
        "total_tokens_used": total_tokens,
        "avg_tokens_per_run": round(total_tokens / max(len(results), 1)),
        "reevaluation_triggered": sum(1 for r in results if r and r.get("reeval")),
    }

    return metrics

COMPLETED = ["W1", "W2", "W3", "W4", "C1", "C2"]  # already have results for these

if __name__ == "__main__":
    remaining = [c for c in TEST_CASES if c["id"] not in COMPLETED]
    print(f"Running {len(remaining)} remaining cases...")

    results = []
    for i, case in enumerate(remaining):
        result = run_case(case)
        results.append(result)
        if i < len(remaining) - 1:
            print(f"  Waiting 20s...")
            time.sleep(20)

    print("\n\n=== RESULTS ===")
    metrics = compute_metrics(results)

    for domain, m in metrics.items():
        if domain == "overall":
            continue
        print(f"\n{domain.upper()} AGENT:")
        print(f"  Precision: {m['precision']} | Recall: {m['recall']} | F1: {m['f1']}")
        print(f"  TP:{m['TP']} FP:{m['FP']} FN:{m['FN']} TN:{m['TN']}")

    print(f"\nOVERALL:")
    o = metrics["overall"]
    print(f"  Macro F1:        {o['macro_f1']}")
    print(f"  Macro Precision: {o['macro_precision']}")
    print(f"  Macro Recall:    {o['macro_recall']}")
    print(f"  False Positive Rate (clean cases): {o['false_positive_rate_on_clean']}")
    print(f"  Re-evaluation triggered: {o['reevaluation_triggered']}/{len(results)} runs")
    print(f"  Total tokens used: {o['total_tokens_used']}")
    print(f"  Avg tokens/run:    {o['avg_tokens_per_run']}")

    # Save results
    with open("evaluation/results.json", "w") as f:
        json.dump({"results": results, "metrics": metrics}, f, indent=2)
    print("\nResults saved to evaluation/results.json")