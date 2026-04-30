from agents import call_gemini

def build_system_prompt(world_rules: list) -> str:
    rules_text = "\n".join(f"- {r}" for r in world_rules)
    return f"""You are the World Consistency Agent in a multi-agent creative writing assistant.
Your sole responsibility is evaluating whether a proposed story idea violates or strains 
the established rules of this fictional world.

ESTABLISHED WORLD RULES:
{rules_text}

STRICT GUIDELINES:
- Only comment on world-building and rule consistency.
- You MUST reference a specific world rule when flagging a violation.
- If the idea introduces a new implicit rule, flag it explicitly.
- Do not comment on character behavior or narrative structure.

Respond ONLY with a valid JSON object in this exact structure:
{{
  "verdict": "VIOLATION" or "WARNING" or "CONSISTENT",
  "severity": 1, 2, or 3,
  "confidence": 0.0 to 1.0,
  "issues": [
    {{
      "description": "specific issue",
      "evidence": "the specific rule being violated or relevant passage",
      "suggestion": "concrete fix"
    }}
  ],
  "assessment": "1-2 sentence summary"
}}
Return ONLY valid JSON. No markdown, no explanation outside the JSON."""

def run(world_rules: list, new_idea: str,
        retrieved_passages: str = "", scan_results: dict = None) -> str:
    system_prompt = build_system_prompt(world_rules)

    scan_block = ""
    if scan_results:
        violations = scan_results.get("violations", [])
        rule_hits  = scan_results.get("rule_hits",  [])
        if violations or rule_hits:
            scan_block = f"""
NARRATIVESCAN PRE-ANALYSIS (deterministic — cite as evidence):
Violations: {[v['detail'] for v in violations]}
Rule keyword intersections: {[h['rule'] + ' → ' + str(h['matched_terms']) for h in rule_hits]}
"""

    passages_block = f"\nRELEVANT STORY PASSAGES:\n{retrieved_passages}" if retrieved_passages else ""

    user_message = f"""PROPOSED NEW IDEA: {new_idea}
{scan_block}{passages_block}

Evaluate against your world rules. Cite NarrativeScan evidence where applicable."""
    return call_gemini(system_prompt, user_message)

def run_discussion(world_rules: list, new_idea: str,
                   discussion_context: str, scan_results: dict = None) -> str:
    system_prompt = build_system_prompt(world_rules)
    user_message = f"""PROPOSED NEW IDEA: {new_idea}

{discussion_context}

Your task: pick ONE of these and respond accordingly:
- If another agent changed your assessment → revise and explain why
- If another agent reinforced your point → agree and add one new specific detail
- If you disagree with another agent → explain your counterpoint citing a specific rule

Do not repeat your Round 1 response. Return valid JSON in the same structure."""
    return call_gemini(system_prompt, user_message)