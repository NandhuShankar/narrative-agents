# Narrative Agents
### A Multi-Agent System for Long-Form Fiction Consistency Analysis


Narrative Agents is a multi-agent AI pipeline that helps creative writers maintain consistency in long-form fiction. A team of specialized agents evaluates your story from four perspectives simultaneously: character consistency, world-building rules, narrative logic, and reader clarity.

---
```

### The Agents

| Agent | Role |
|---|---|
| **Memory Summarizer** | Extracts character registry, world rules, and narrative arc from the corpus |
| **Character Identifier** | Identifies up to 3 characters directly involved in the new idea |
| **Character Agent (×1-3)** | Personifies each relevant character and reacts in-voice |
| **World Agent** | Flags violations of established world rules |
| **Reader Agent** | Evaluates clarity and engagement from a first-time reader's perspective |
| **Narrative Agent** | Checks plot logic and causal consistency against established beats |
| **Editor Agent** | Synthesizes all critiques into a prioritized editorial report |



## Tech Stack

| Layer | Technology |
|---|---|
| Workflow orchestration | LangGraph |
| Vector database | ChromaDB (local, persistent) |
| Embeddings | SentenceTransformers `all-MiniLM-L6-v2` |
| Deterministic NLP | spaCy `en_core_web_sm` |
| Readability metrics | textstat |
| LLM backbone | Llama 3.3 70B via Groq API |
| Backend | Python + Flask |
| Streaming | Server-Sent Events (SSE) |
| State validation | Pydantic |

---

## Installation

### Prerequisites
- Python 3.11+
- A free [Groq API key](https://console.groq.com)

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/narrative-agents.git
cd narrative-agents

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

### Environment Variables

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free key at [console.groq.com](https://console.groq.com) — no credit card required.

### Run

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

---

## Usage

1. **Paste your story corpus** in the left textarea — chapters, notes, or world-building text. Or upload a PDF.
2. **Describe your new idea** in the right textarea — a scene, plot point, or chapter summary.
3. **Click "Consult the Agents"** and watch the pipeline stream results in real time.

The system will show you:
- Extracted story memory (characters, world rules, narrative arc)
- NarrativeScan pre-analysis results
- Round 1 agent critiques with verdict, evidence, and confidence scores
- Overall consensus verdict
- Round 2 agent discussion
- Final editorial report with prioritized suggestions
- Pipeline efficiency stats and audit trail

---

## Project Structure

```
narrative-agents/
├── agents/
│   ├── __init__.py          # Groq client, token tracking, multi-model fallback
│   ├── character_agent.py   # Dynamic persona instantiation
│   ├── world_agent.py       # World rule enforcement
│   ├── reader_agent.py      # Reader engagement analysis
│   ├── narrative_agent.py   # Plot logic consistency
│   └── editor_agent.py      # Final synthesis
├── memory/
│   ├── embedder.py          # ChromaDB chunking and embedding
│   ├── retriever.py         # Domain-partitioned retrieval
│   └── summarizer.py        # Structured memory extraction
├── analysis/
│   ├── narrative_tools.py   # NarrativeScan (spaCy) + StoryMetrics (textstat)
│   └── consensus.py         # Confidence-weighted verdict aggregation
├── evaluation/
│   ├── test_cases.py        # 20-case benchmark
│   └── run_eval.py          # Evaluation runner with P/R/F1 scoring
├── static/
│   └── index.html           # Frontend (typewriter hero, streaming UI)
├── models.py                # Pydantic state models
├── orchestrator_graph.py    # LangGraph 11-node pipeline
├── app.py                   # Flask server + SSE streaming
└── .env                     # API keys (not committed)
```

---

## Running the Evaluation

```bash
python -m evaluation.run_eval
```

Runs all 20 test cases and outputs precision, recall, and F1 per agent domain. Results saved to `evaluation/results.json`.

**Note:** The full evaluation uses ~280k tokens (~56% of Groq free tier daily limit). Run in batches if needed and set `COMPLETED` list in `run_eval.py` to skip already-finished cases.

---

By Nandhu Shankar for CIS6930 Agentic AI. Claude AI assisted in certain code portions.

