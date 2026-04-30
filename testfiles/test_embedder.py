from memory.embedder import embed_corpus
from memory.retriever import retrieve_for_agent, retrieve_for_summarizer

sample = """
Harry Potter is a young wizard at Hogwarts. He is brave, loyal, and selfless.
He values protecting others above all else. His parents were killed by Voldemort.
Ron Weasley is Harry's best friend — kind, humble, and fiercely loyal to his family.
Hermione Granger is brilliant and determined. She values knowledge and justice.
Magic in this world requires a wand. Wandless magic does not exist.
Hogwarts is protected by powerful enchantments that prevent outsiders from entering.
Dark magic is forbidden and punishable by Azkaban prison.
Harry discovered a three-headed dog guarding a trapdoor on the third floor.
The trio suspects Snape is trying to steal the object hidden beneath the school.
Voldemort lost his powers after failing to kill Harry as a baby.
"""

corpus_id = embed_corpus(sample)

print("=== WORLD AGENT RETRIEVAL ===")
print(retrieve_for_agent(corpus_id, "world"))

print("\n=== CHARACTER AGENT (Harry) RETRIEVAL ===")
print(retrieve_for_agent(corpus_id, "character", character_name="Harry"))

print("\n=== SUMMARIZER RETRIEVAL ===")
print(retrieve_for_summarizer(corpus_id))