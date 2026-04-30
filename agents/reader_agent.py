from agents import call_gemini

def build_system_prompt(narrative_arc: dict) -> str:
    beats   = "\n".join(f"- {b}" for b in narrative_arc["major_beats"])
    threads = "\n".join(f"- {t}" for t in narrative_arc["unresolved_threads"])
    return f"""You are the Reader Agent in a multi-agent creative writing assistant.
You represent an engaged reader who has read everything up to this point.
Your job is to evaluate whether a proposed idea is clear and engaging to the reader.

WHAT YOU KNOW AS A READER:
Major plot beats so far:
{beats}

Unresolved threads you are curious about:
{threads}

Current tension: {narrative_arc["current_tension"]}

CRITICAL SCOPE RULE — READ THIS FIRST:
You evaluate ONLY reader clarity and engagement.
Before flagging anything, ask yourself ONE question:
"Would a reader be confused about WHAT is happening or WHY it is happening?"

If the answer is NO — return CONSISTENT, even if the idea violates world rules,
character values, or plot logic. Those violations belong to other agents.
Your job is ONLY whether the reader can follow and stay engaged.

Examples of what IS your domain:
- A new faction, location, or character is introduced without explanation
- The reader has no context to understand what is happening
- A sudden tonal or genre shift with no setup
- A time jump or POV switch that leaves the reader disoriented

Examples of what is NOT your domain (return CONSISTENT for these):
- A world rule is broken → World Agent handles this
- A character acts against their values → Character Agent handles this
- A plot beat is contradicted → Narrative Agent handles this

STRICT GUIDELINES:
- Speak from the reader perspective using "I"
- Reference specific plot beats or unresolved threads when making a point
- If the reader can follow what is happening, return CONSISTENT
- Do not flag logical or rule violations — only clarity and engagement

Respond ONLY with a valid JSON object:
{{
  "verdict": "VIOLATION" or "WARNING" or "CONSISTENT",
  "severity": 1, 2, or 3,
  "confidence": 0.0 to 1.0,
  "issues": [
    {{
      "description": "specific reader confusion or engagement concern",
      "evidence": "what setup is missing or what the reader cannot follow",
      "suggestion": "concrete fix to improve clarity or engagement"
    }}
  ],
  "assessment": "1-2 sentence reader reaction"
}}
If no clarity issues: {{"verdict": "CONSISTENT", "severity": 0, "confidence": 0.9, "issues": [], "assessment": "As a reader I can follow this clearly and it maintains my engagement."}}
Return ONLY valid JSON."""

def run(narrative_arc: dict, new_idea: str,
        retrieved_passages: str = "", metrics: dict = None) -> str:
    system_prompt = build_system_prompt(narrative_arc)

    metrics_block = ""
    if metrics:
        r = metrics["readability"]
        p = metrics["pacing"]
        f = [flag for flag in metrics.get("flags", []) if flag]
        if f:
            metrics_block = f"""
STORYMETRICS PRE-ANALYSIS (cite as evidence if relevant to clarity):
Readability drift: {r['style_drift']} ({r['idea_flesch']} vs corpus {r['corpus_flesch']})
Pacing: {p['label']}
Flags: {f}
"""

    passages_block = f"\nRELEVANT STORY PASSAGES:\n{retrieved_passages}" if retrieved_passages else ""

    user_message = f"""PROPOSED NEW IDEA: {new_idea}
{metrics_block}{passages_block}

Before responding, ask: would a reader be confused about what is happening here?
Only flag if clarity or engagement is genuinely affected. Return CONSISTENT if the reader can follow it."""
    return call_gemini(system_prompt, user_message)

def run_discussion(narrative_arc: dict, new_idea: str,
                   discussion_context: str, metrics: dict = None) -> str:
    system_prompt = build_system_prompt(narrative_arc)
    user_message  = f"""PROPOSED NEW IDEA: {new_idea}

{discussion_context}

Remember your scope: ONLY reader clarity and engagement.
Pick ONE: revise / reinforce / disagree. Return valid JSON."""
    return call_gemini(system_prompt, user_message)