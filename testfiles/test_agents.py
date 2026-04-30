from memory.embedder import embed_corpus
from memory.summarizer import extract_memory
from memory.retriever import retrieve_for_agent
from analysis.narrative_tools import narrativescan, storymetrics
from agents.world_agent import run as world_run
from agents.reader_agent import run as reader_run
from agents.narrative_agent import run as narrative_run
from agents.character_agent import identify_characters, run as char_run
import json

corpus = """
Harry Potter is a young wizard at Hogwarts. He is brave, selfless, and values protecting others.
He would never use dark magic or kill someone. Ron Weasley is his loyal best friend.
Magic requires a wand. Wandless magic does not exist.
Dark magic is forbidden. Hogwarts is protected by powerful enchantments.
Harry suspects Snape is trying to steal something hidden beneath the school.
"""

new_idea  = "Without his wand, Harry used Avada Kedavra on the Death Eater"

corpus_id = embed_corpus(corpus)
memory    = extract_memory(corpus_id, corpus)
scan      = narrativescan(new_idea, corpus, memory)
metrics   = storymetrics(new_idea, corpus)
retrieved = {
    "world":     retrieve_for_agent(corpus_id, "world"),
    "narrative": retrieve_for_agent(corpus_id, "narrative"),
    "reader":    retrieve_for_agent(corpus_id, "reader"),
    "harry":     retrieve_for_agent(corpus_id, "character", character_name="Harry"),
}

print("=== WORLD AGENT ===")
world_out = world_run(memory["world_rules"], new_idea, retrieved["world"], scan)
print(world_out)

print("\n=== READER AGENT ===")
reader_out = reader_run(memory["narrative_arc"], new_idea, retrieved["reader"], metrics)
print(reader_out)

print("\n=== NARRATIVE AGENT ===")
narrative_out = narrative_run(memory["narrative_arc"], new_idea, retrieved["narrative"], scan)
print(narrative_out)

print("\n=== CHARACTER IDENTIFICATION ===")
chars = identify_characters(new_idea, memory["characters"])
print(f"Identified: {chars}")

print("\n=== CHARACTER AGENT: Harry Potter ===")
char_out = char_run("Harry Potter", memory["characters"]["Harry Potter"], new_idea, retrieved["harry"])
print(char_out)