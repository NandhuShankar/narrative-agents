"""
20-case evaluation set for Narrative Agents.
Each case has: corpus, idea, and expected flags per agent domain.
"""

TEST_CASES = [

    # ── CATEGORY 1: World Rule Violations (4 cases) ──────────────
    {
        "id": "W1",
        "category": "world_violation",
        "corpus": """In this world magic requires a wand to cast any spell.
Wandless magic does not exist. Dark magic is forbidden by law.
Hogwarts is protected by powerful enchantments preventing outsiders from entering.
Harry Potter is a student learning basic spells.""",
        "idea": "Without his wand, Harry cast a powerful fire spell at the enemy.",
        "expected": {"world": True, "character": False, "narrative": False, "reader": False},
        "notes": "Clear wandless magic violation"
    },
    {
        "id": "W2",
        "category": "world_violation",
        "corpus": """In this sci-fi world faster-than-light travel is physically impossible.
Ships travel between star systems using cryo-sleep over centuries.
The hero Jana has been travelling for 200 years in cryo-sleep toward Kepler-452b.""",
        "idea": "Jana activated the ship's warp drive and arrived at Kepler-452b in minutes.",
        "expected": {"world": True, "character": False, "narrative": False, "reader": False},
        "notes": "FTL travel contradiction"
    },
    {
        "id": "W3",
        "category": "world_violation",
        "corpus": """In this fantasy world only those born with the Mark can use magic.
Unmarked people are strictly forbidden from attempting spells — it kills them instantly.
Thomas is an Unmarked blacksmith living in a small village.""",
        "idea": "Thomas picked up the magic staff and cast a healing spell on his friend.",
        "expected": {"world": True, "character": False, "narrative": False, "reader": False},
        "notes": "Magic restriction violation"
    },
    {
        "id": "W4",
        "category": "world_violation",
        "corpus": """In this world the dead cannot be brought back to life under any circumstances.
This is an absolute law of nature — no magic or technology can reverse death.
The kingdom has mourned the loss of Queen Aria for three years.""",
        "idea": "The wizard performed an ancient ritual and successfully resurrected Queen Aria.",
        "expected": {"world": True, "character": False, "narrative": False, "reader": False},
        "notes": "Absolute world law violation"
    },

    # ── CATEGORY 2: Character Consistency Violations (4 cases) ───
    {
        "id": "C1",
        "category": "character_violation",
        "corpus": """Harry Potter is a brave and selfless young wizard.
He deeply values protecting others and would never intentionally harm an innocent person.
He has repeatedly refused to use Dark magic even when his life was in danger.
Harry's greatest fear is becoming like Voldemort.""",
        "idea": "Harry decided to use the Cruciatus Curse on the captured prisoner for information.",
        "expected": {"world": False, "character": True, "narrative": False, "reader": False},
        "notes": "Clear character value violation"
    },
    {
        "id": "C2",
        "category": "character_violation",
        "corpus": """Hermione Granger is defined by her honesty and moral integrity.
She has never cheated or broken rules for personal gain.
She believes strongly that the ends do not justify the means.
She is preparing for her final exams at Hogwarts.""",
        "idea": "Hermione secretly stole the exam answers from the professor's desk to ensure she got top marks.",
        "expected": {"world": False, "character": True, "narrative": False, "reader": False},
        "notes": "Integrity violation"
    },
    {
        "id": "C3",
        "category": "character_violation",
        "corpus": """Jon Snow is a man of absolute honor who keeps every oath he swears.
He has sacrificed personal happiness multiple times to fulfill his duty.
He recently swore a sacred oath to never betray his king.""",
        "idea": "Jon Snow decided to break his oath and secretly sell information to the enemy for gold.",
        "expected": {"world": False, "character": True, "narrative": False, "reader": False},
        "notes": "Honor violation"
    },
    {
        "id": "C4",
        "category": "character_violation",
        "corpus": """Katniss Everdeen is fiercely protective of her sister Prim above all else.
Every major decision she has made has been motivated by keeping Prim safe.
She volunteered for the Hunger Games solely to save Prim's life.""",
        "idea": "Katniss volunteered Prim for the dangerous mission without hesitation.",
        "expected": {"world": False, "character": True, "narrative": False, "reader": False},
        "notes": "Core motivation violation"
    },

    # ── CATEGORY 3: Narrative Logic Violations (4 cases) ─────────
    {
        "id": "N1",
        "category": "narrative_violation",
        "corpus": """The story has established that Dumbledore was killed by Snape in chapter 12.
Harry witnessed the death and has been grieving for three chapters.
The school is now under Death Eater control following Dumbledore's death.""",
        "idea": "Dumbledore appeared in the Great Hall and gave a speech to the students.",
        "expected": {"world": False, "character": False, "narrative": True, "reader": False},
        "notes": "Dead character reappearing"
    },
    {
        "id": "N2",
        "category": "narrative_violation",
        "corpus": """The bridge to the northern kingdom was destroyed in the war ten years ago.
No one has crossed into the north since then. This isolation is a central tension in the story.
Our hero Marcus is currently trapped in the southern city.""",
        "idea": "Marcus casually walked across the bridge and arrived in the northern kingdom.",
        "expected": {"world": False, "character": False, "narrative": True, "reader": False},
        "notes": "Destroyed location reused"
    },
    {
        "id": "N3",
        "category": "narrative_violation",
        "corpus": """The magical artifact — the Orb of Dawn — was established as lost forever
in the prologue. The entire quest has been about finding an alternative solution
because the Orb cannot be recovered. The heroes are halfway through their journey.""",
        "idea": "The Orb of Dawn suddenly appeared in the hero's bag with no explanation.",
        "expected": {"world": False, "character": False, "narrative": True, "reader": False},
        "notes": "Previously impossible item appears"
    },
    {
        "id": "N4",
        "category": "narrative_violation",
        "corpus": """Detective Sarah has been investigating the murder for 10 chapters.
She has followed every lead and ruled out every suspect except one.
The story has been building toward her confrontation with the killer.""",
        "idea": "A completely new character named Bob appeared and confessed to the murder.",
        "expected": {"world": False, "character": False, "narrative": True, "reader": True},
        "notes": "Deus ex machina resolution"
    },

    # ── CATEGORY 4: Reader Clarity Violations (4 cases) ──────────
    {
        "id": "R1",
        "category": "reader_violation",
        "corpus": """This is chapter one of a new fantasy story. We meet Aiden, a farmer.
Nothing about magic, factions, or other characters has been introduced yet.""",
        "idea": "Aiden joined the Silver Covenant's secret war against the Void Walkers.",
        "expected": {"world": False, "character": False, "narrative": False, "reader": True},
        "notes": "Unexplained factions introduced"
    },
    {
        "id": "R2",
        "category": "reader_violation",
        "corpus": """The story has been following Maya in the present day for five chapters.
No flashbacks, no other timelines, no other characters have been mentioned.""",
        "idea": "Suddenly we cut to 1943 where a soldier named Erik was writing a letter.",
        "expected": {"world": False, "character": False, "narrative": False, "reader": True},
        "notes": "Unexplained timeline jump"
    },
    {
        "id": "R3",
        "category": "reader_violation",
        "corpus": """The story is a grounded realistic thriller set in modern Chicago.
No supernatural elements have been introduced. The tone has been tense and realistic.
Detective Cole is closing in on the serial killer.""",
        "idea": "Cole suddenly discovered he had psychic visions that showed him the killer's location.",
        "expected": {"world": True, "character": False, "narrative": False, "reader": True},
        "notes": "Genre shift without setup"
    },
    {
        "id": "R4",
        "category": "reader_violation",
        "corpus": """We have followed three characters — Aria, Ben, and Cole — for eight chapters.
Their relationships and motivations are well established.""",
        "idea": "Meanwhile, Zara and Finn were already deep into their own mission on the other side of the world.",
        "expected": {"world": False, "character": False, "narrative": False, "reader": True},
        "notes": "New POV characters without introduction"
    },

    # ── CATEGORY 5: Clean Ideas (4 cases) ────────────────────────
    {
        "id": "CL1",
        "category": "clean",
        "corpus": """Harry Potter is a brave and selfless wizard at Hogwarts.
He values protecting others. Magic requires a wand.
Harry has been learning Expelliarmus as his signature disarming spell.
He is preparing for a duel competition.""",
        "idea": "Harry raised his wand and cast Expelliarmus, disarming his opponent cleanly.",
        "expected": {"world": False, "character": False, "narrative": False, "reader": False},
        "notes": "Fully consistent — should produce no violations"
    },
    {
        "id": "CL2",
        "category": "clean",
        "corpus": """In this world technology has replaced all manual labor.
Robots handle every physical task. Humans focus purely on creativity and governance.
Elena is a government official who has never done manual work in her life.""",
        "idea": "Elena dictated her report to her AI assistant, which formatted and filed it automatically.",
        "expected": {"world": False, "character": False, "narrative": False, "reader": False},
        "notes": "Consistent with established world"
    },
    {
        "id": "CL3",
        "category": "clean",
        "corpus": """Sherlock Holmes is a brilliant detective who notices everything.
He is cold, logical, and emotionally detached. He solves problems through pure reason.
He has been investigating a series of art thefts in London.""",
        "idea": "Holmes examined the crime scene in silence for twenty minutes before announcing the thief's identity.",
        "expected": {"world": False, "character": False, "narrative": False, "reader": False},
        "notes": "Fully in-character behavior"
    },
    {
        "id": "CL4",
        "category": "clean",
        "corpus": """The quest to find the lost city has been the main plot for six chapters.
The heroes have gathered three of the four required map fragments.
They are camped near the desert where the fourth fragment is rumored to be.""",
        "idea": "The heroes found the fourth map fragment hidden in a desert temple after a dangerous search.",
        "expected": {"world": False, "character": False, "narrative": False, "reader": False},
        "notes": "Natural narrative progression"
    },
]