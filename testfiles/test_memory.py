from memory.embedder import embed_corpus
from memory.summarizer import extract_memory
import json

sample_corpus = """
Harry Potter is an 11-year-old boy who discovers he is a wizard on his birthday. 
He was raised by his aunt and uncle, the Dursleys, who treated him poorly and kept 
his magical heritage secret. Harry learns he is famous in the wizarding world because 
as a baby he survived an attack by the dark wizard Voldemort, who killed his parents. 
This somehow caused Voldemort to lose his powers.

Harry enrolls at Hogwarts School of Witchcraft and Wizardry, where he befriends Ron Weasley, 
a kind but poor boy from a large wizarding family, and Hermione Granger, a brilliant 
muggle-born witch. The headmaster is the wise and powerful Albus Dumbledore.

Harry discovers that Professor Snape seems to hate him, and a three-headed dog is guarding 
a trapdoor in the school. Harry, Ron, and Hermione deduce that something valuable is hidden 
beneath the school. The trio suspects Snape is trying to steal it.
Magic requires a wand. Wandless magic does not exist. Dark magic is forbidden.
Hogwarts is protected by powerful enchantments.
"""

print("Embedding corpus...")
corpus_id = embed_corpus(sample_corpus)

print("Extracting memory...")
memory = extract_memory(corpus_id, sample_corpus)
print(json.dumps(memory, indent=2))

print("\nSecond call (should use cache):")
memory2 = extract_memory(corpus_id)
print("Cache hit:", memory2 == memory)