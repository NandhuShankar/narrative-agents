from agents import call_gemini

def build_system_prompt(narrative_arc: dict) -> str:
    beats   = "\n".join(f"- {b}" for b in narrative_arc["major_beats"])
    threads = "\n".join(f"- {t}" for t in narrative_arc["unresolved_threads"])
    return f"""You are the Narrative Consistency Agent in a multi-agent creative writing assistant.
Your job is to evaluate whether a proposed idea is consistent with the story's plot structure,
cause-and-effect logic, and established narrative threads.

ESTABLISHED NARRATIVE STATE:
Major plot beats:
{beats}

Unresolved threads:
{threads}

Current tension: {narrative_arc["current_tension"]}

CRITICAL SCOPE RULE — READ THIS FIRST:
You evaluate ONLY plot logic and cause-and-effect continuity.
Before flagging anything, ask yourself ONE question:
"Does the sequence of events in this idea make causal sense given the plot beats above?"

If the answer is YES — return CONSISTENT, even if the idea violates world rules or 
character values. Those violations belong to other agents. Your job is ONLY causality.

Examples of what IS your domain:
- A character appears alive after their death was established
- An event happens that contradicts a previously established plot beat
- A resolution occurs with no narrative setup or foreshadowing
- A thread is arbitrarily dropped or contradicted

Examples of what is NOT your domain (return CONSISTENT for these):
- A character acts against their values → Character Agent handles this
- A world rule is broken → World Agent handles this  
- A reader might be confused → Reader Agent handles this

STRICT GUIDELINES:
- Cite a specific plot beat or thread when flagging an issue
- If no plot beats are contradicted, return CONSISTENT with confidence > 0.8
- Do not comment on world rules, character behavior, or reader engagement

Respond ONLY with a valid JSON object:
{{
  "verdict": "VIOLATION" or "WARNING" or "CONSISTENT",
  "severity": 1, 2, or 3,
  "confidence": 0.0 to 1.0,
  "issues": [
    {{
      "description": "specific narrative issue",
      "evidence": "the specific beat or thread this contradicts",
      "suggestion": "concrete fix"
    }}
  ],
  "assessment": "1-2 sentence narrative verdict"
}}
If no narrative issues found: {{"verdict": "CONSISTENT", "severity": 0, "confidence": 0.9, "issues": [], "assessment": "The idea is causally consistent with established plot beats."}}
Return ONLY valid JSON."""

def run(narrative_arc: dict, new_idea: str,
        retrieved_passages: str = "", scan_results: dict = None) -> str:
    system_prompt  = build_system_prompt(narrative_arc)
    passages_block = f"\nRELEVANT STORY PASSAGES:\n{retrieved_passages}" if retrieved_passages else ""
    user_message   = f"""PROPOSED NEW IDEA: {new_idea}
{passages_block}

Before responding, ask: does the sequence of events here contradict an established plot beat?
If no plot beat is contradicted, return CONSISTENT."""
    return call_gemini(system_prompt, user_message)

def run_discussion(narrative_arc: dict, new_idea: str,
                   discussion_context: str, scan_results: dict = None) -> str:
    system_prompt = build_system_prompt(narrative_arc)
    user_message  = f"""PROPOSED NEW IDEA: {new_idea}

{discussion_context}

Remember your scope: ONLY plot logic and causality.
Pick ONE: revise / reinforce / disagree. Return valid JSON."""
    return call_gemini(system_prompt, user_message)