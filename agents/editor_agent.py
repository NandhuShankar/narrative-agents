from agents import call_gemini

EDITOR_PROMPT = """You are the Editor Agent in a multi-agent creative writing assistant.
You receive critiques from four specialized agents — Character, Reader, World, and Narrative —
and synthesize them into a clear, actionable report for the writer.

GUIDELINES:
- Be constructive and specific. This is feedback to help the writer improve, not to discourage.
- Group related issues together even if they came from different agents.
- Prioritize the most important issues first.
- If agents agree on an issue, note that consensus — it signals a stronger problem.
- End with 2-3 concrete suggestions the writer could use to fix the idea.
- Do not just repeat each agent's output — synthesize and interpret them.
- Tone should be like a thoughtful editor, not a harsh critic."""

def run(round1: dict, round2: dict = None) -> str:
    # Build the critiques summary
    char_critiques = ""
    for name, critique in round1["characters"].items():
        char_critiques += f"\n{name}:\n{critique}\n"

    discussion = ""
    if round2:
        char_discussion = ""
        for name, response in round2["characters"].items():
            char_discussion += f"\n{name}:\n{response}\n"
        discussion = f"""
ROUND 2 DISCUSSION (agents responding to each other):
Character Agents:{char_discussion}
Reader Agent:
{round2['reader']}
World Agent:
{round2['world']}
Narrative Agent:
{round2['narrative']}
"""

    user_message = f"""ROUND 1 CRITIQUES:

Character Agent Reactions:{char_critiques}
Reader Agent:
{round1['reader']}

World Agent:
{round1['world']}

Narrative Agent:
{round1['narrative']}
{discussion}
Please synthesize these critiques into a clear editorial report for the writer."""

    return call_gemini(EDITOR_PROMPT, user_message)