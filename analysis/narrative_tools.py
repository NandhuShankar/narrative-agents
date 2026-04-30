import re
import spacy
import textstat

nlp = spacy.load("en_core_web_sm")

# ── NARRATIVESCAN (Semgrep equivalent) ───────────────────────────

def narrativescan(new_idea: str, story_corpus: str, memory: dict) -> dict:
    """
    Deterministic narrative pattern scanner.
    Runs before any LLM call — produces hard signals agents cite as evidence.
    """
    idea_doc   = nlp(new_idea)
    corpus_doc = nlp(story_corpus[:50000])

    # 1. Named entity analysis
    idea_entities   = {ent.text for ent in idea_doc.ents}
    corpus_entities = {ent.text for ent in corpus_doc.ents}
    known_chars     = set(memory.get("characters", {}).keys())

    new_entities = idea_entities - corpus_entities - known_chars

    undefined_characters = [
        ent.text for ent in idea_doc.ents
        if ent.label_ == "PERSON"
        and ent.text not in known_chars
        and ent.text not in corpus_entities
    ]

    # 2. Tense consistency
    corpus_verbs  = [t for t in corpus_doc if t.pos_ == "VERB"]
    idea_verbs    = [t for t in idea_doc   if t.pos_ == "VERB"]
    corpus_past   = sum(1 for v in corpus_verbs if v.tag_ in ("VBD","VBN"))
    corpus_pres   = sum(1 for v in corpus_verbs if v.tag_ in ("VBZ","VBP","VBG"))
    idea_past     = sum(1 for v in idea_verbs   if v.tag_ in ("VBD","VBN"))
    idea_pres     = sum(1 for v in idea_verbs   if v.tag_ in ("VBZ","VBP","VBG"))
    corpus_tense  = "past"    if corpus_past > corpus_pres else "present"
    idea_tense    = "past"    if idea_past   > idea_pres   else "present"
    tense_conflict = corpus_tense != idea_tense and len(idea_verbs) > 2

    # 3. World rule keyword intersection
    rule_hits = []
    for rule in memory.get("world_rules", []):
        rule_tokens = {
            w for w in rule.lower().split()
            if w not in {"the","a","an","is","are","was","were","in","of","to","and","or","not"}
        }
        idea_tokens = set(new_idea.lower().split())
        overlap = rule_tokens & idea_tokens
        if overlap:
            rule_hits.append({
                "rule":          rule,
                "matched_terms": list(overlap),
                "severity":      "HIGH" if len(overlap) > 2 else "MEDIUM"
            })

    # 4. Character presence
    char_mentions = {}
    for char in known_chars:
        first_name = char.split()[0]
        char_mentions[char] = new_idea.lower().count(first_name.lower())
    mentioned_chars = [c for c, n in char_mentions.items() if n > 0]

    # 5. Pronoun ambiguity
    pronouns = [
        t.text for t in idea_doc
        if t.pos_ == "PRON" and t.text.lower() in ("he","she","they","him","her","them")
    ]
    pronoun_ambiguity = len(pronouns) > 0 and len(mentioned_chars) == 0

    # Build violations list
    violations = []
    if undefined_characters:
        violations.append({
            "type":     "UNKNOWN_CHARACTER",
            "severity": "HIGH",
            "detail":   f"Character(s) not in registry: {undefined_characters}",
            "evidence": "spaCy PERSON entity not found in character registry"
        })
    if new_entities - set(undefined_characters):
        violations.append({
            "type":     "UNDEFINED_ENTITY",
            "severity": "MEDIUM",
            "detail":   f"New proper nouns not in corpus: {list(new_entities - set(undefined_characters))}",
            "evidence": "spaCy NER scan found entities absent from source text"
        })
    if tense_conflict:
        violations.append({
            "type":     "TENSE_CONFLICT",
            "severity": "MEDIUM",
            "detail":   f"Corpus uses {corpus_tense} tense; idea uses {idea_tense} tense",
            "evidence": f"Corpus verb tags: {corpus_past}p/{corpus_pres}pr. Idea: {idea_past}p/{idea_pres}pr"
        })
    if pronoun_ambiguity:
        violations.append({
            "type":     "PRONOUN_AMBIGUITY",
            "severity": "LOW",
            "detail":   f"Pronouns {pronouns} used with no clear character reference",
            "evidence": "spaCy found pronouns without named antecedent in idea text"
        })

    return {
        "violations":      violations,
        "rule_hits":       rule_hits,
        "mentioned_chars": mentioned_chars,
        "new_entities":    list(new_entities),
        "tense_conflict":  tense_conflict,
        "clean":           len(violations) == 0
    }


# ── STORYMETRICS (Lizard equivalent) ─────────────────────────────

def storymetrics(new_idea: str, story_corpus: str) -> dict:
    """
    Prose complexity metrics.
    Produces hard numbers agents cite when evaluating pacing and clarity.
    """
    corpus_sample = story_corpus[:5000]

    idea_flesch   = textstat.flesch_reading_ease(new_idea)
    corpus_flesch = textstat.flesch_reading_ease(corpus_sample)
    idea_grade    = textstat.flesch_kincaid_grade(new_idea)
    corpus_grade  = textstat.flesch_kincaid_grade(corpus_sample)
    flesch_delta  = abs(idea_flesch - corpus_flesch)
    grade_delta   = abs(idea_grade  - corpus_grade)
    style_drift   = "HIGH"   if flesch_delta > 20 or grade_delta > 3 else \
                    "MEDIUM" if flesch_delta > 10 else "LOW"

    idea_doc      = nlp(new_idea)
    sentences     = list(idea_doc.sents)
    word_count    = len(new_idea.split())
    avg_sent_len  = word_count / max(len(sentences), 1)

    verbs         = [t for t in idea_doc if t.pos_ == "VERB"]
    action_verbs  = [t for t in verbs    if t.dep_ in ("ROOT","xcomp","advcl")]
    pacing_ratio  = len(action_verbs) / max(len(verbs), 1)
    pacing_label  = "FAST"     if pacing_ratio > 0.6 else \
                    "MODERATE" if pacing_ratio > 0.3 else "SLOW"

    dialogue_chars = len(re.findall(r'"[^"]*"', new_idea))
    dialogue_ratio = dialogue_chars / max(word_count, 1)

    flags = []
    if style_drift != "LOW":
        flags.append(
            f"Style drift {style_drift}: readability differs by "
            f"{round(flesch_delta,1)} Flesch points from corpus average"
        )
    if avg_sent_len > 35:
        flags.append(f"Avg sentence length {round(avg_sent_len,1)} words — unusually long")
    elif avg_sent_len < 8 and len(sentences) > 1:
        flags.append(f"Avg sentence length {round(avg_sent_len,1)} words — unusually short")

    return {
        "readability": {
            "idea_flesch":   round(idea_flesch,   1),
            "corpus_flesch": round(corpus_flesch, 1),
            "idea_grade":    round(idea_grade,    1),
            "corpus_grade":  round(corpus_grade,  1),
            "flesch_delta":  round(flesch_delta,  1),
            "style_drift":   style_drift,
        },
        "structure": {
            "sentence_count":   len(sentences),
            "avg_sentence_len": round(avg_sent_len, 1),
            "word_count":       word_count,
            "dialogue_ratio":   round(dialogue_ratio, 2),
        },
        "pacing": {
            "label":        pacing_label,
            "action_ratio": round(pacing_ratio, 2),
            "verb_count":   len(verbs),
        },
        "flags": flags
    }