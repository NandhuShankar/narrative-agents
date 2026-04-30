import json

def parse_agent_output(raw: str) -> dict:
    """
    Parse structured JSON output from agent.
    Falls back gracefully if agent returned plain text instead of JSON.
    """
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(clean.strip())
    except json.JSONDecodeError:
        # Agent returned plain text — wrap it in the expected structure
        return {
            "verdict":    "UNKNOWN",
            "severity":   1,
            "confidence": 0.5,
            "issues":     [{"description": raw[:300], "evidence": "", "suggestion": ""}],
            "assessment": raw[:200]
        }

def consensus_score(round1: dict) -> dict:
    """
    Aggregate all agent outputs into a confidence-weighted consensus.
    Identifies critical issues requiring re-evaluation.
    """
    all_outputs = {}

    for name, output in round1["characters"].items():
        all_outputs[f"character_{name}"] = parse_agent_output(output)
    all_outputs["reader"]    = parse_agent_output(round1["reader"])
    all_outputs["world"]     = parse_agent_output(round1["world"])
    all_outputs["narrative"] = parse_agent_output(round1["narrative"])

    # Count verdicts
    verdicts   = [v["verdict"] for v in all_outputs.values()]
    violations = verdicts.count("VIOLATION")
    warnings   = verdicts.count("WARNING")
    consistent = verdicts.count("CONSISTENT")

    # Confidence-weighted severity score
    weighted_severity = sum(
        v.get("severity", 1) * v.get("confidence", 0.5)
        for v in all_outputs.values()
    ) / max(len(all_outputs), 1)

    # Overall verdict
    if violations > 0:
        overall = "VIOLATION"
    elif warnings > 0:
        overall = "WARNING"
    else:
        overall = "CONSISTENT"

    # Critical issues — high severity OR high confidence
    critical = []
    for agent, output in all_outputs.items():
        for issue in output.get("issues", []):
            if output.get("severity", 0) >= 3 or output.get("confidence", 0) > 0.85:
                critical.append({
                    "agent":      agent,
                    "issue":      issue,
                    "severity":   output.get("severity", 1),
                    "confidence": output.get("confidence", 0.5)
                })

    # Agent agreement — issues flagged by multiple agents independently
    all_descriptions = []
    for output in all_outputs.values():
        for issue in output.get("issues", []):
            all_descriptions.append(issue.get("description", "")[:80])

    return {
        "overall_verdict":   overall,
        "violations":        violations,
        "warnings":          warnings,
        "consistent":        consistent,
        "weighted_severity": round(weighted_severity, 2),
        "critical_issues":   critical,
        "agent_outputs":     all_outputs,
        "should_reevaluate": weighted_severity >= 2.5 and violations > 0
    }