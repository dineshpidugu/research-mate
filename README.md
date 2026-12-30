# python-agent

Two LLM projects built with LangChain, LangGraph and Gemini:

1. **RAG chatbot**: answers questions about a PDF (`src/docs/Final_PAPER.pdf`).
2. **Research pipeline**: agents that plan, search the web and local documents, fact check, write Python code when the topic needs it, and write an answer.

## Setup

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your-google-key
TAVILY_API_KEY=your-tavily-key
```

The Tavily key is only needed for the research pipeline.

Run all commands from the project root.

## RAG chatbot

Load the PDF into the vector database, then start the chat. Type `exit` to quit.

```bash
uv run python -m rag.ingest
uv run python -m rag.bot
```

How it works:

- Each page is split into chunks of 500 characters with 100 characters of overlap.
- Chunks are embedded with `gemini-embedding-001` and stored in ChromaDB (`chroma_langchain_db/`).
- For each question, up to 5 chunks within a distance of 0.7 are passed to `gemini-2.5-flash`.
- The chat keeps its history until you exit.

Running `rag.ingest` again replaces the chunks for that PDF.

## Research pipeline

```bash
uv run main.py
```

Enter a topic when asked.

```mermaid
flowchart LR
    planner --> websearch
    planner --> docsearch
    planner -. code needed .-> coder
    websearch --> fact_checker
    docsearch --> fact_checker
    fact_checker -. fail, at most 2 retries .-> websearch
    fact_checker -. pass or out of retries .-> final_answer
    coder --> final_answer
```

| Agent | What it does |
|---|---|
| `planner` | Writes the research plan and decides whether Python code is needed |
| `websearch` | Searches with Tavily and summarizes the results with source URLs |
| `docsearch` | Summarizes what the local documents say, with page numbers |
| `fact_checker` | Labels claims as supported, contradicted or unverified, and requests another web search if needed |
| `coder` | Generates, reviews, runs and fixes Python code, when needed |
| `final_answer` | Writes the answer from the findings and the fact check report, then adds the code result |

`final_answer` waits for all branches to finish, so it runs once.

### Code generation

The `coder` node runs alongside the searches and works from the topic only. It has its own graph in `src/python_agent/code_agent.py`:

```
generate → review → execute → finalize
```

A failed review or run goes to a correction step, at most 3 times. Code flagged as a security risk is not run.

**Warning:** approved code runs on your machine without asking you. The review, temporary folder and 10 second timeout are not a sandbox.

Example topics:

- `Write Python code to find the first 12 prime numbers and their sum` (uses the coder)
- `What is the capital of France?` (skips the coder)

## Evaluation

The chatbot is scored with [Ragas](https://docs.ragas.io/).

Generate answers for the first 4 questions in `src/datasets/paper_questions.csv`:

```bash
uv run python -m rag.collect
```

This overwrites `src/datasets/data.json`. Then score those answers:

```bash
uv run python src/evals/rag_evals.py
```

The metrics are answer relevancy, faithfulness, noise sensitivity, context recall and context precision. Noise sensitivity is better when lower; the others are better when higher.

On the Gemini free tier, scoring can be slow or fail because of rate limits.

## Project layout

| Path | Contents |
|---|---|
| `src/rag/` | PDF extraction, ingestion, retrieval and chatbot |
| `src/agents/` | The research pipeline agents |
| `src/graph/` | Pipeline state and workflow |
| `src/python_agent/` | Code generation agent |
| `src/evals/` | Ragas evaluation script |
| `src/datasets/` | Evaluation questions and answers |
| `src/docs/` | Source PDF |

## Known limitations

- Follow-up questions are searched as typed, so retrieval can miss when a question depends on earlier chat.
- The fact checker compares web claims with the Tavily snippets, not full pages. Document claims are checked against the summary only.
- The research pipeline searches with the topic, not the planner's queries. Only retries use a new query.
- The research pipeline has no evaluation yet.
