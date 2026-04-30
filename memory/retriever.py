from memory.embedder import get_model, get_collection

# Domain-specific queries — each agent searches with different semantic intent
DOMAIN_QUERIES = {
    "world":     "rules laws constraints magic technology systems geography limits forbidden",
    "narrative": "events causes consequences plot sequence timeline turning points resolution",
    "reader":    "revealed explained introduced foreshadowed mysterious unknown secrets exposition",
    "character": "personality values decisions actions dialogue behavior emotions relationships",
}

def retrieve_for_agent(corpus_id: str, agent_type: str, n_results: int = 5, character_name: str = None) -> str:
    col   = get_collection(corpus_id)
    model = get_model()

    # Build query
    base_query = DOMAIN_QUERIES.get(agent_type, "story context")
    if agent_type == "character" and character_name:
        query = f"{character_name} {base_query}"
    else:
        query = base_query

    n = min(n_results, col.count())
    if n == 0:
        return ""

    embedding = model.encode([query]).tolist()
    results   = col.query(query_embeddings=embedding, n_results=n)
    passages  = results["documents"][0]

    return "\n\n---\n\n".join(passages)


def retrieve_for_summarizer(corpus_id: str, n_results: int = 20) -> str:
    col   = get_collection(corpus_id)
    model = get_model()

    queries = [
        "main characters personality relationships backstory",
        "world rules magic technology systems constraints",
        "major plot events story progression conflict",
    ]

    seen, all_passages = set(), []

    for query in queries:
        embedding = model.encode([query]).tolist()
        n = min(8, col.count())
        if n == 0:
            continue
        results = col.query(query_embeddings=embedding, n_results=n)
        for doc in results["documents"][0]:
            if doc not in seen:
                seen.add(doc)
                all_passages.append(doc)

    return "\n\n---\n\n".join(all_passages[:n_results])