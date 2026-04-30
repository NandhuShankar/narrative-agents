import concurrent.futures
import time
from memory.summarizer import extract_memory
from agents import character_agent, reader_agent, world_agent, narrative_agent, editor_agent

def run_pipeline_streaming(story_corpus: str, new_idea: str):

    # Stage 0: Extract memory
    yield {"type": "status", "message": "📖 Extracting story memory..."}
    memory = extract_memory(story_corpus)
    yield {"type": "memory", "data": memory}
    yield {"type": "status", "message": "✓ Memory extracted"}

    # Stage 0.5: Identify characters
    time.sleep(2)
    yield {"type": "status", "message": "🔍 Identifying relevant characters..."}
    characters = character_agent.identify_characters(new_idea, memory["characters"])
    yield {"type": "status", "message": f"✓ Characters identified: {', '.join(characters)}"}

    # Stage 1: Round 1
    time.sleep(2)
    yield {"type": "status", "message": "⚙️ Round 1: Agents forming initial critiques..."}

    with concurrent.futures.ThreadPoolExecutor() as executor:
        char_futures = {
            name: executor.submit(character_agent.run, name, memory["characters"][name], new_idea)
            for name in characters
        }
        reader_future    = executor.submit(reader_agent.run,    memory["narrative_arc"], new_idea)
        world_future     = executor.submit(world_agent.run,     memory["world_rules"],   new_idea)
        narrative_future = executor.submit(narrative_agent.run, memory["narrative_arc"], new_idea)

        round1 = {
            "characters": {name: f.result() for name, f in char_futures.items()},
            "reader":     reader_future.result(),
            "world":      world_future.result(),
            "narrative":  narrative_future.result(),
        }

    yield {"type": "round1", "data": round1}
    yield {"type": "status", "message": "✓ Round 1 complete"}

    # Stage 2: Round 2
    time.sleep(4)
    yield {"type": "status", "message": "⚙️ Round 2: Agents discussing each other's critiques..."}

    char_block = "\n\n".join(f"{n}:\n{c}" for n, c in round1["characters"].items())
    discussion_context = f"""WHAT YOUR FELLOW AGENTS SAID IN ROUND 1:

Character Perspectives:
{char_block}

Reader Agent:
{round1['reader']}

World Agent:
{round1['world']}

Narrative Agent:
{round1['narrative']}"""

    with concurrent.futures.ThreadPoolExecutor() as executor:
        char_r2_futures = {
            name: executor.submit(
                character_agent.run_discussion,
                name, memory["characters"][name], new_idea, discussion_context
            )
            for name in characters
        }
        reader_r2    = executor.submit(reader_agent.run_discussion,    memory["narrative_arc"], new_idea, discussion_context)
        world_r2     = executor.submit(world_agent.run_discussion,     memory["world_rules"],   new_idea, discussion_context)
        narrative_r2 = executor.submit(narrative_agent.run_discussion, memory["narrative_arc"], new_idea, discussion_context)

        round2 = {
            "characters": {name: f.result() for name, f in char_r2_futures.items()},
            "reader":     reader_r2.result(),
            "world":      world_r2.result(),
            "narrative":  narrative_r2.result(),
        }

    yield {"type": "round2", "data": round2}
    yield {"type": "status", "message": "✓ Round 2 complete"}

    # Stage 3: Editor
    time.sleep(4)
    yield {"type": "status", "message": "⚙️ Editor synthesizing final report..."}
    final_report = editor_agent.run(round1, round2)
    yield {"type": "status", "message": "✓ Analysis complete"}
    yield {"type": "complete", "data": {
        "memory": memory,
        "characters": characters,
        "round1": round1,
        "round2": round2,
        "final_report": final_report
    }}