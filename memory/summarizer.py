import json
from agents import call_gemini

SUMMARIZER_PROMPT = """
You are a literary analyst. Given excerpts from a story, extract and return ONLY a JSON object 
with exactly these three keys:

"characters": A dictionary where each key is a character name and the value is an object with:
  - "personality": core personality traits as a string
  - "values": what they care about and their moral code as a string
  - "arc": key decisions and changes they have undergone so far as a string
  - "relationships": key relationships with other characters as a string

"world_rules": A list of strings, each being one established rule of this world.

"narrative_arc": An object with:
  - "major_beats": list of key plot events that have occurred
  - "unresolved_threads": list of plot threads that are open/unresolved
  - "current_tension": string describing the story's central conflict right now

Return ONLY valid JSON. No markdown, no code fences, no explanation.
"""

_summary_cache = {}

def _parse_json(raw: str) -> dict:
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(clean.strip())

def extract_memory(corpus_id: str, story_corpus: str = None) -> dict:
    """
    Extract structured memory from corpus.
    If corpus_id already cached, returns instantly.
    Otherwise retrieves representative passages via RAG and summarizes those
    rather than feeding the raw corpus — handles arbitrary length inputs.
    """
    if corpus_id in _summary_cache:
        print("  Using cached structured memory.")
        return _summary_cache[corpus_id]

    from memory.retriever import retrieve_for_summarizer
    print("  Retrieving representative passages for summarization...")
    passages = retrieve_for_summarizer(corpus_id)

    raw = call_gemini(SUMMARIZER_PROMPT, passages)
    try:
        result = _parse_json(raw)
    except json.JSONDecodeError:
        print("  JSON parse failed, retrying with stricter prompt...")
        raw = call_gemini(
            SUMMARIZER_PROMPT + "\n\nCRITICAL: Return ONLY raw JSON. No markdown, no backticks, no explanation whatsoever.",
            passages
        )
        result = _parse_json(raw)

    _summary_cache[corpus_id] = result
    return result