from memory.embedder import embed_corpus
from memory.summarizer import extract_memory
from analysis.narrative_tools import narrativescan, storymetrics
import json

corpus = """
Harry Potter is a young wizard at Hogwarts. He is brave and selfless.
He values protecting others above all else.
Magic requires a wand. Wandless magic does not exist.
Dark magic is forbidden and punishable by Azkaban.
Hogwarts is protected by powerful enchantments.
Harry suspects Professor Snape is trying to steal something beneath the school.
"""

new_idea = "Without his wand, Harry used Avada Kedavra on the Death Eater"

corpus_id = embed_corpus(corpus)
memory    = extract_memory(corpus_id, corpus)

print("=== NARRATIVESCAN ===")
scan = narrativescan(new_idea, corpus, memory)
print(json.dumps(scan, indent=2))

print("\n=== STORYMETRICS ===")
metrics = storymetrics(new_idea, corpus)
print(json.dumps(metrics, indent=2))