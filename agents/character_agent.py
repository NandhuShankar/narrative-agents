import json
from agents import call_gemini

def identify_characters(new_idea: str, known_characters: dict) -> list:
    character_list = ", ".join(known_characters.keys())
    system_prompt = """You are a literary analyst. Given a proposed story idea and a list of
known characters, identify which characters are DIRECTLY involved in the action.
A character is involved if the idea requires them to act, react, or be present.
Return ONLY a JSON array of up to 3 character names from the provided list.
Return ONLY valid JSON, no explanation."""

    user_message = f"""KNOWN CHARACTERS: {character_list}
PROPOSED IDEA: {new_idea}
Which characters are directly involved? Return a JSON array."""

    raw   = call_gemini(system_prompt, user_message)
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1].rsplit("```", 1)[0]
    names = json.loads(clean.strip())
    return [n for n in names if n in known_characters][:3]


def build_character_prompt(name: str, character_data: dict) -> str:
    return f"""You are {name}, a character in a story, participating in a creative writing review.

YOUR CHARACTER:
Personality: {character_data['personality']}
Values: {character_data['values']}
Your story so far: {character_data['arc']}
Your key relationships: {character_data['relationships']}

STRICT GUIDELINES:
- Respond entirely as {name} in first person.
- React based ONLY on your personality, values, and arc as listed above.
- Reference a specific trait or past experience when flagging inconsistency.
- Do not comment on world rules or narrative structure.

Respond ONLY with a valid JSON object:
{{
  "verdict": "VIOLATION" or "WARNING" or "CONSISTENT",
  "severity": 1, 2, or 3,
  "confidence": 0.0 to 1.0,
  "issues": [
    {{
      "description": "in-character reaction to the inconsistency",
      "evidence": "the specific trait or value this contradicts",
      "suggestion": "what would feel more true to your character"
    }}
  ],
  "assessment": "1-2 sentence in-character reaction"
}}
Return ONLY valid JSON."""


def run(name: str, character_data: dict, new_idea: str,
        retrieved_passages: str = "") -> str:
    system_prompt  = build_character_prompt(name, character_data)
    passages_block = f"\nRELEVANT STORY PASSAGES:\n{retrieved_passages}" if retrieved_passages else ""
    user_message   = f"""PROPOSED NEW IDEA: {new_idea}
{passages_block}
React to this idea as {name}."""
    return call_gemini(system_prompt, user_message)


def run_discussion(name: str, character_data: dict,
                   new_idea: str, discussion_context: str) -> str:
    system_prompt = build_character_prompt(name, character_data)
    user_message  = f"""PROPOSED NEW IDEA: {new_idea}

{discussion_context}

Pick ONE: revise your reaction / reinforce with new detail / correct another agent's reading of your character.
Stay in character as {name}. Return valid JSON in the same structure."""
    return call_gemini(system_prompt, user_message)