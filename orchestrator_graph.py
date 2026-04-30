import time
import concurrent.futures
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from agents import call_gemini, reset_token_log, token_log

# ── STATE ─────────────────────────────────────────────────────────
class NarrativeState(TypedDict):
    story_corpus:  str
    new_idea:      str
    corpus_id:     Optional[str]
    memory:        Optional[dict]
    characters:    Optional[list]
    retrieved:     Optional[dict]
    scan_results:  Optional[dict]
    story_metrics: Optional[dict]
    round1:        Optional[dict]
    consensus:     Optional[dict]
    compressed:    Optional[str]
    round2:        Optional[dict]
    final_report:  Optional[str]
    token_stats:   Optional[dict]
    reeval_count:  int
    audit_trail:   list
    error:         Optional[str]

# ── NODES ─────────────────────────────────────────────────────────
def embed_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    from memory.embedder import embed_corpus
    corpus_id = embed_corpus(state["story_corpus"])
    return {
        **state,
        "corpus_id":   corpus_id,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":      "embed",
            "duration_s": round(time.time() - t0, 2),
            "corpus_id":  corpus_id,
        }]
    }

def memory_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    from memory.summarizer import extract_memory
    memory = extract_memory(state["corpus_id"], state["story_corpus"])
    return {
        **state,
        "memory": memory,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":           "memory_extraction",
            "duration_s":      round(time.time() - t0, 2),
            "character_count": len(memory.get("characters", {})),
            "rule_count":      len(memory.get("world_rules", [])),
        }]
    }

def identify_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    from agents import character_agent
    time.sleep(2)
    characters = character_agent.identify_characters(
        state["new_idea"], state["memory"]["characters"]
    )
    return {
        **state,
        "characters": characters,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":      "character_identification",
            "duration_s": round(time.time() - t0, 2),
            "characters": characters,
        }]
    }

def retrieval_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    from memory.retriever import retrieve_for_agent
    retrieved = {
        "world":      retrieve_for_agent(state["corpus_id"], "world"),
        "narrative":  retrieve_for_agent(state["corpus_id"], "narrative"),
        "reader":     retrieve_for_agent(state["corpus_id"], "reader"),
        "characters": {
            name: retrieve_for_agent(state["corpus_id"], "character", character_name=name)
            for name in state["characters"]
        }
    }
    return {
        **state,
        "retrieved": retrieved,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":      "retrieval",
            "duration_s": round(time.time() - t0, 2),
            "agents_served": list(retrieved.keys()),
        }]
    }

def tools_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    from analysis.narrative_tools import narrativescan, storymetrics
    scan    = narrativescan(state["new_idea"], state["story_corpus"], state["memory"])
    metrics = storymetrics(state["new_idea"], state["story_corpus"])
    return {
        **state,
        "scan_results":  scan,
        "story_metrics": metrics,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":            "symbolic_analysis",
            "duration_s":       round(time.time() - t0, 2),
            "scan_violations":  len(scan.get("violations", [])),
            "scan_rule_hits":   len(scan.get("rule_hits", [])),
            "style_drift":      metrics["readability"]["style_drift"],
            "pacing":           metrics["pacing"]["label"],
        }]
    }

def round1_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    time.sleep(2)
    from agents import character_agent, reader_agent, world_agent, narrative_agent

    with concurrent.futures.ThreadPoolExecutor() as ex:
        char_futures = {
            name: ex.submit(
                character_agent.run,
                name,
                state["memory"]["characters"][name],
                state["new_idea"],
                state["retrieved"]["characters"].get(name, "")
            )
            for name in state["characters"]
        }
        reader_f    = ex.submit(reader_agent.run,
                        state["memory"]["narrative_arc"],
                        state["new_idea"],
                        state["retrieved"]["reader"],
                        state["story_metrics"])
        world_f     = ex.submit(world_agent.run,
                        state["memory"]["world_rules"],
                        state["new_idea"],
                        state["retrieved"]["world"],
                        state["scan_results"])
        narrative_f = ex.submit(narrative_agent.run,
                        state["memory"]["narrative_arc"],
                        state["new_idea"],
                        state["retrieved"]["narrative"],
                        state["scan_results"])

        round1 = {
            "characters": {n: f.result() for n, f in char_futures.items()},
            "reader":     reader_f.result(),
            "world":      world_f.result(),
            "narrative":  narrative_f.result(),
        }

    return {
        **state,
        "round1": round1,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":      "round1_parallel",
            "duration_s": round(time.time() - t0, 2),
            "agents_run": len(state["characters"]) + 3,
        }]
    }

def consensus_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    from analysis.consensus import consensus_score
    consensus = consensus_score(state["round1"])
    return {
        **state,
        "consensus": consensus,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":            "consensus",
            "duration_s":       round(time.time() - t0, 2),
            "overall_verdict":  consensus["overall_verdict"],
            "weighted_severity": consensus["weighted_severity"],
            "should_reevaluate": consensus["should_reevaluate"],
        }]
    }

def compress_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    time.sleep(3)
    compressed = _compress_round1(state["round1"])
    return {
        **state,
        "compressed": compressed,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":             "summarize_and_forget",
            "duration_s":        round(time.time() - t0, 2),
            "compressed_chars":  len(compressed),
        }]
    }

def reevaluate_node(state: NarrativeState) -> NarrativeState:
    """
    Targeted re-evaluation — only re-runs agents that flagged violations.
    Passes corrective context so agents can revise if they were too strict/lenient.
    """
    t0 = time.time()
    time.sleep(3)
    from agents import character_agent, reader_agent, world_agent, narrative_agent
    from analysis.consensus import consensus_score

    consensus   = state["consensus"]
    agent_outs  = consensus.get("agent_outputs", {})

    # Build corrective context from critical issues
    violations = [
        f"{agent}: {out['issues'][0]['description']}"
        for agent, out in agent_outs.items()
        if out.get("verdict") == "VIOLATION" and out.get("issues")
    ]
    corrective = f"""PREVIOUS ROUND FLAGGED THESE VIOLATIONS:
{chr(10).join(violations)}

Re-examine the proposed idea with these specific points in mind.
If your initial assessment was too strict or missed something, revise it.
Update your confidence score accordingly."""

    # Only re-run agents that flagged violations
    violating = [
        a for a, o in agent_outs.items()
        if o.get("verdict") in ("VIOLATION", "WARNING")
    ]

    updated_round1 = dict(state["round1"])

    with concurrent.futures.ThreadPoolExecutor() as ex:
        futures = {}
        for agent_key in violating:
            if agent_key.startswith("character_"):
                name = agent_key.replace("character_", "")
                if name in state["memory"]["characters"]:
                    futures[agent_key] = ex.submit(
                        character_agent.run_discussion,
                        name,
                        state["memory"]["characters"][name],
                        state["new_idea"],
                        corrective
                    )
            elif agent_key == "reader":
                futures["reader"] = ex.submit(
                    reader_agent.run_discussion,
                    state["memory"]["narrative_arc"],
                    state["new_idea"],
                    corrective
                )
            elif agent_key == "world":
                futures["world"] = ex.submit(
                    world_agent.run_discussion,
                    state["memory"]["world_rules"],
                    state["new_idea"],
                    corrective
                )
            elif agent_key == "narrative":
                futures["narrative"] = ex.submit(
                    narrative_agent.run_discussion,
                    state["memory"]["narrative_arc"],
                    state["new_idea"],
                    corrective
                )

        for key, future in futures.items():
            if key.startswith("character_"):
                name = key.replace("character_", "")
                updated_round1["characters"][name] = future.result()
            else:
                updated_round1[key] = future.result()

    # Re-score consensus after re-evaluation
    new_consensus = consensus_score(updated_round1)

    return {
        **state,
        "round1":      updated_round1,
        "consensus":   new_consensus,
        "reeval_count": state.get("reeval_count", 0) + 1,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":           "reevaluation",
            "duration_s":      round(time.time() - t0, 2),
            "agents_rerun":    violating,
            "new_verdict":     new_consensus["overall_verdict"],
        }]
    }

def round2_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    time.sleep(4)
    from agents import character_agent, reader_agent, world_agent, narrative_agent

    with concurrent.futures.ThreadPoolExecutor() as ex:
        char_r2 = {
            name: ex.submit(
                character_agent.run_discussion,
                name,
                state["memory"]["characters"][name],
                state["new_idea"],
                state["compressed"]
            )
            for name in state["characters"]
        }
        reader_r2    = ex.submit(reader_agent.run_discussion,
                        state["memory"]["narrative_arc"],
                        state["new_idea"],
                        state["compressed"])
        world_r2     = ex.submit(world_agent.run_discussion,
                        state["memory"]["world_rules"],
                        state["new_idea"],
                        state["compressed"])
        narrative_r2 = ex.submit(narrative_agent.run_discussion,
                        state["memory"]["narrative_arc"],
                        state["new_idea"],
                        state["compressed"])

        round2 = {
            "characters": {n: f.result() for n, f in char_r2.items()},
            "reader":     reader_r2.result(),
            "world":      world_r2.result(),
            "narrative":  narrative_r2.result(),
        }

    return {
        **state,
        "round2": round2,
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":      "round2_parallel",
            "duration_s": round(time.time() - t0, 2),
            "agents_run": len(state["characters"]) + 3,
        }]
    }

def editor_node(state: NarrativeState) -> NarrativeState:
    t0 = time.time()
    time.sleep(3)
    from agents import editor_agent
    final_report = editor_agent.run(state["round1"], state["round2"])

    return {
        **state,
        "final_report": final_report,
        "token_stats": {
            "total_input":  token_log["input"],
            "total_output": token_log["output"],
            "total_calls":  token_log["calls"],
        },
        "audit_trail": state.get("audit_trail", []) + [{
            "stage":        "editor",
            "duration_s":   round(time.time() - t0, 2),
            "token_input":  token_log["input"],
            "token_output": token_log["output"],
            "total_calls":  token_log["calls"],
        }]
    }

# ── ROUTING ───────────────────────────────────────────────────────
def route_after_consensus(state: NarrativeState) -> str:
    """
    Route to re-evaluation if consensus severity is high
    and we haven't already re-evaluated once.
    """
    consensus    = state.get("consensus", {})
    reeval_count = state.get("reeval_count", 0)

    if consensus.get("should_reevaluate") and reeval_count < 1:
        return "reevaluate"
    return "compress"

# ── COMPRESS HELPER ───────────────────────────────────────────────
COMPRESS_PROMPT = """Compress these agent critiques into essential unresolved points only.
Remove resolved issues, redundant observations, and points all agents agree on.
Keep the 2-3 most important points per agent that genuinely need further discussion.
Preserve which agent raised each point. Plain text output only."""

def _compress_round1(round1: dict) -> str:
    char_block = "\n\n".join(
        f"{n}:\n{c}" for n, c in round1["characters"].items()
    )
    full = (
        f"Character Perspectives:\n{char_block}\n\n"
        f"Reader Agent:\n{round1['reader']}\n\n"
        f"World Agent:\n{round1['world']}\n\n"
        f"Narrative Agent:\n{round1['narrative']}"
    )
    return call_gemini(COMPRESS_PROMPT, full)

# ── BUILD GRAPH ───────────────────────────────────────────────────
def build_graph():
    g = StateGraph(NarrativeState)

    g.add_node("embed",      embed_node)
    g.add_node("memory",     memory_node)
    g.add_node("identify",   identify_node)
    g.add_node("retrieve",   retrieval_node)
    g.add_node("tools",      tools_node)
    g.add_node("round1",     round1_node)
    g.add_node("consensus",  consensus_node)
    g.add_node("reevaluate", reevaluate_node)
    g.add_node("compress",   compress_node)
    g.add_node("round2",     round2_node)
    g.add_node("editor",     editor_node)

    g.set_entry_point("embed")
    g.add_edge("embed",     "memory")
    g.add_edge("memory",    "identify")
    g.add_edge("identify",  "retrieve")
    g.add_edge("retrieve",  "tools")
    g.add_edge("tools",     "round1")
    g.add_edge("round1",    "consensus")

    g.add_conditional_edges(
        "consensus",
        route_after_consensus,
        {"reevaluate": "reevaluate", "compress": "compress"}
    )

    g.add_edge("reevaluate", "compress")
    g.add_edge("compress",   "round2")
    g.add_edge("round2",     "editor")
    g.add_edge("editor",     END)

    return g.compile()

pipeline = build_graph()

# ── STREAMING WRAPPER ─────────────────────────────────────────────
def run_pipeline_streaming(story_corpus: str, new_idea: str):
    reset_token_log()

    initial_state: NarrativeState = {
        "story_corpus":  story_corpus,
        "new_idea":      new_idea,
        "corpus_id":     None,
        "memory":        None,
        "characters":    None,
        "retrieved":     None,
        "scan_results":  None,
        "story_metrics": None,
        "round1":        None,
        "consensus":     None,
        "compressed":    None,
        "round2":        None,
        "final_report":  None,
        "token_stats":   None,
        "reeval_count":  0,
        "audit_trail":   [],
        "error":         None,
    }

    yield {"type": "status", "message": "📖 Embedding corpus into vector store..."}

    try:
        # Stream node-by-node using LangGraph's stream interface
        for step in pipeline.stream(initial_state):
            node_name = list(step.keys())[0]
            state     = step[node_name]

            if node_name == "embed":
                yield {"type": "status", "message": "✓ Corpus embedded and indexed"}

            elif node_name == "memory":
                yield {"type": "memory",  "data":    state.get("memory")}
                yield {"type": "status",  "message": "✓ Story memory extracted"}

            elif node_name == "identify":
                chars = state.get("characters", [])
                yield {"type": "status", "message": f"✓ Characters identified: {', '.join(chars)}"}

            elif node_name == "retrieve":
                yield {"type": "status", "message": "✓ Domain passages retrieved per agent"}

            elif node_name == "tools":
                scan = state.get("scan_results", {})
                v    = len(scan.get("violations", []))
                yield {"type": "scan",   "data":    scan}
                yield {"type": "status", "message":
                    f"✓ NarrativeScan complete — {v} violation(s) detected"}

            elif node_name == "round1":
                yield {"type": "round1", "data":    state.get("round1")}
                yield {"type": "status", "message": "✓ Round 1 critiques complete"}

            elif node_name == "consensus":
                c = state.get("consensus", {})
                yield {"type": "consensus", "data": c}
                if c.get("should_reevaluate"):
                    yield {"type": "status", "message":
                        "⚠️ High-severity violations detected — triggering re-evaluation..."}
                else:
                    yield {"type": "status", "message":
                        f"✓ Consensus: {c.get('overall_verdict')} "
                        f"(severity {c.get('weighted_severity')})"}

            elif node_name == "reevaluate":
                yield {"type": "status", "message": "✓ Re-evaluation complete"}

            elif node_name == "compress":
                yield {"type": "status", "message": "✂️ Round 1 compressed (Summarize-and-Forget)"}

            elif node_name == "round2":
                yield {"type": "round2", "data":    state.get("round2")}
                yield {"type": "status", "message": "✓ Round 2 discussion complete"}

            elif node_name == "editor":
                final_state = state
                yield {"type": "status", "message": "✓ Editorial report complete"}
                yield {
                    "type": "complete",
                    "data": {
                        "memory":       final_state.get("memory"),
                        "characters":   final_state.get("characters"),
                        "round1":       final_state.get("round1"),
                        "round2":       final_state.get("round2"),
                        "final_report": final_state.get("final_report"),
                        "consensus":    final_state.get("consensus"),
                        "scan_results": final_state.get("scan_results"),
                        "token_stats":  final_state.get("token_stats"),
                        "audit_trail":  final_state.get("audit_trail"),
                    }
                }

    except Exception as e:
        yield {"type": "error", "message": str(e)}