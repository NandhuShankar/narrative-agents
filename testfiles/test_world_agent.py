from agents.world_agent import run

world_rules = [
    "magic exists and can be learned",
    "wizards require a wand to cast spells",
    "Hogwarts is a school protected by powerful enchantments",
    "Quidditch is a sport played on broomsticks",
    "some magical creatures, like three-headed dogs, exist"
]

story_corpus = """Harry Potter is a young wizard at Hogwarts. He has befriended Ron Weasley 
and Hermione Granger. A three-headed dog guards a trapdoor in the school, and the trio 
suspects Professor Snape of trying to steal whatever is hidden beneath it."""

new_idea = "Without his wand, Harry used Avada Kedavra on the Death Eater"

result = run(world_rules, story_corpus, new_idea)
print(result)