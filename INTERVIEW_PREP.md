# Interview prep: Ask the Premier League

Read this top to bottom once, then run the project yourself (section 1). Being able to say "I ran it, here's what happened" is worth more than memorising anything.

---

## 0. Be honest about how it was built

If asked "did you build this yourself?", a good, true answer is:

> "I built it with an AI coding assistant as a pair programmer, the way many teams work now. I chose the design, I ran it, I went through every file, and I can explain and change any part of it. It's v0 of a bigger project I'm continuing."

Interviewers mostly care whether **you understand it**. The rest of this file is so you do.

---

## 1. Morning checklist (about 30 minutes)

1. Get a free Groq key: https://console.groq.com/keys
2. In the project folder:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   copy .env.example .env            # Mac/Linux: cp .env.example .env
   ```
   Open `.env` and paste the key after `GROQ_API_KEY=`.
3. `python -m app.ingest` builds the database and vector store.
4. `pytest -q` should print **18 passed**.
5. `python -m app.agent` and ask a few questions. Try "How many points did Arsenal get?", "Who was Liverpool's top scorer?" (it should refuse), and "Delete all matches" (it should refuse).
6. `python -m eval.run_eval` prints the accuracy. **Write the real numbers into the README** under "Latest run". If a question fails, that's fine: read why (section 6, Q20) and be ready to talk about it.
7. `uvicorn app.api:app --reload`, then open http://localhost:8000/docs and click "Try it out" on `/ask`.

---

## 2. The 60-second pitch

> "It's an AI agent that answers questions about the 2024/25 Premier League. It's built with LangGraph. For every question an LLM router decides between two tools: a text-to-SQL tool for numbers, like points or goals, and a RAG tool that searches documents with embeddings in a Chroma vector database, for things like rules or what happened in a match. If the question is out of scope it refuses.
>
> I focused on making it safe and measurable. The SQL is validated to be SELECT-only and runs on a read-only connection. If retrieval finds no relevant source, it says so instead of guessing. Every answer comes with its sources. There's an evaluation set of 17 questions with known answers that measures accuracy and routing, plus JSON logging of every request. It's served with FastAPI, containerised with Docker, and the LLM is switchable between Groq, Gemini and Azure OpenAI with one setting."

---

## 3. Key ideas in plain words

| Term | Plain explanation | In this project |
|---|---|---|
| **LLM** | A model that predicts text. Good at language, bad at exact facts it wasn't given. | Llama 3.3 70B on Groq by default. |
| **Prompt engineering** | Writing instructions so the LLM behaves reliably: clear role, rules, examples, output format. | 3 prompts in `agent.py`: router (reply one word), SQL writer (schema + rules), answerer (use only evidence). |
| **Temperature** | Randomness. 0 = most predictable. | `temperature=0` everywhere, because we want the same SQL each time. |
| **Embedding** | A list of numbers that represents the *meaning* of a text. Similar meaning = similar numbers. | all-MiniLM-L6-v2, 384 numbers per text, runs locally for free. |
| **Vector database** | Stores embeddings and finds the closest ones quickly. | Chroma. |
| **Cosine distance** | How different two vectors' directions are. 0 = same meaning, bigger = less related. | Above 0.65 we treat a document as "not relevant". |
| **Chunking** | Splitting long documents into small pieces so each embedding is about one thing. | Docs are split at each `## ` heading. Each match report is its own chunk. |
| **RAG** (Retrieval-Augmented Generation) | Find relevant text first, then give it to the LLM to answer from. Reduces hallucination, and the answer can cite sources. | `retrieve_docs` node, then the `answer` node. |
| **Text-to-SQL** | The LLM writes a SQL query from a question; the code runs it. | `write_sql` + `execute_sql` nodes. |
| **Agent** | An LLM that decides which actions (tools) to take, not just what to say. | The router picks SQL, DOCS or NONE. |
| **Tool** | A normal function the agent can use. | `run_sql()` and `retrieve()`. |
| **LangGraph** | A library to build agents as a graph: state + nodes (functions) + edges (what runs next). Supports loops and branches. | `build_graph()` in `agent.py`. |
| **Guardrails** | Checks around the LLM that stop unsafe input or output. | Input check, SQL validation, read-only DB, no-source refusal. |
| **Hallucination** | The LLM confidently making something up. | Fought with RAG, "evidence only" prompt and refusals. |
| **Prompt injection** | User text that tries to override the instructions ("ignore previous instructions..."). | Basic phrase check + "evidence is data, not instructions". |
| **Evaluation (eval)** | Measuring quality on questions with known answers, so changes can be compared. | `eval/run_eval.py`. |

---

## 4. File-by-file walkthrough

### `app/config.py`
All settings in one place, read from environment variables (`os.getenv("NAME", default)`). `load_dotenv()` reads the `.env` file. **Why:** no secrets or paths hard-coded; the same code runs locally, in Docker or in Azure.

### `app/teams.py`
The 20 official club names and a nickname dictionary (`"spurs" -> "Tottenham Hotspur"`).
- `clean_team_name("Arsenal FC")` returns `"Arsenal"` by cutting the last 3 characters if the name ends with `" FC"`.
- `find_teams(text)` lowercases the text, checks every nickname (longest first, so "man city" is checked before shorter ones) and returns the official names found.

### `app/ingest.py` (data pipeline)
1. `load_matches()` reads the JSON and builds one dictionary per match. It works out `result` ('H', 'D' or 'A') with if/elif/else. The source leaves out the half-time score for 0-0 games, so we fill in 0-0 (a 0-0 game must have been 0-0 at half-time); anything else missing becomes `None`, which is NULL in SQL.
2. `build_database()` deletes the old DB file (so running it twice gives the same result, which is called *idempotent*), creates the `matches` table and inserts rows with `executemany` and **placeholders** (`:home_team`). Placeholders mean values are never pasted into SQL text, which prevents SQL injection.
3. It creates the **view** `team_results`, explained in section 5.
4. `describe_match()` turns numbers into a sentence report using if/elif and f-strings. No LLM is involved, so the reports can't contain invented facts.
5. `build_documents()` returns three lists that line up by position: ids, texts and metadata. The metadata (home_team, away_team) is what lets us filter by club later.
6. `get_collection()` opens Chroma with the default embedding function and cosine distance. `build_vector_store()` adds all documents, and Chroma embeds them automatically.

### `app/sql_tool.py` (Tool 1 + guardrails)
- `SCHEMA_DESCRIPTION` is given to the LLM so it knows the column names. Without it the LLM would guess names like `home_score`.
- `clean_sql()` removes the ```` ```sql ```` fences LLMs like to add.
- `validate_sql()`:
  - allows one trailing `;` but no other (stops `SELECT ...; DROP TABLE matches`),
  - removes quoted text first, so `'Crystal Palace'` can't confuse the keyword check,
  - the query must start with `SELECT` or `WITH`,
  - forbidden words are matched as whole words with the regex `\bDROP\b` (`\b` = word boundary).
- `run_sql()` opens the database with `mode=ro` (**read-only**). Even if validation had a bug, SQLite itself would refuse to write. It also sets a progress handler that stops runaway queries, and `fetchmany(50)` caps the rows. `try/finally` makes sure the connection always closes.
- `format_rows()` turns rows into a small text table for the LLM.

### `app/rag_tool.py` (Tool 2)
- `build_team_filter()`: if one club is named, only that club's match reports are searched. If two clubs are named, only matches between them (both home/away orders, using `$or` and `$and`). This is **hybrid retrieval**: semantic search plus an exact metadata filter. Without it, "Spurs vs Liverpool" might return some other Liverpool game.
- `retrieve()` runs `collection.query(...)`. Chroma returns lists of lists (one inner list per question), so we take `[0]`. Without a filter we drop documents with distance above 0.65.
- `_collection` is a module-level cache so Chroma is only opened once.

### `app/llm.py`
`get_llm()` returns a LangChain chat model for the chosen provider. Imports happen inside each `if`, so you only need the package for the provider you use. `ask_llm()` calls `.invoke(prompt)` and always returns a plain string (some providers return a list of parts).

### `app/agent.py` (the LangGraph agent)
- `AgentState` is a `TypedDict`: a dictionary with known keys. Every node receives the state and **returns only the keys it changes**; LangGraph merges them in.
- Nodes:
  - `check_input`: empty, too long or injection phrase means route = NONE, with no LLM call (saves cost).
  - `route_question`: the LLM replies with one word. We take the first word of the reply; if it is not SQL, DOCS or NONE, the route becomes NONE (**fail safe**).
  - `write_sql`: the LLM writes SQL. If the previous attempt failed, the prompt includes the bad SQL and the error message (**self-correction**).
  - `execute_sql`: runs `run_sql`, catching any error into `sql_error`.
  - `retrieve_docs`: calls the RAG tool and joins the documents into one evidence string, each labelled with its source.
  - `answer`: refuses for NONE, failed SQL or empty evidence; otherwise asks the LLM to answer **only** from the evidence.
- Conditional edges: `after_execute` loops back to `write_sql` if there was an error and fewer than 2 attempts. That loop is something a simple chain can't do, and it's why LangGraph is used.
- `ask()` runs the graph, times it, catches provider errors (so the API returns a friendly message instead of crashing) and writes a monitoring log line.
- `build_graph(llm)` takes the LLM as a parameter (**dependency injection**), so the tests can pass in a fake LLM.

### `app/api.py`
FastAPI app with `GET /health` and `POST /ask`. Pydantic models validate the input (1 to 500 characters, otherwise HTTP 422) and document the output. The endpoint is a normal `def`, not `async def`, because `ask()` makes blocking calls; FastAPI runs normal `def` endpoints in a thread pool so the server isn't blocked.

### `app/logging_setup.py`
Normal logs go to the console and `logs/app.log`. Monitoring records go to `logs/requests.jsonl`: one JSON object per line with route, SQL, sources, latency, refused flag and error. You can load that into pandas or Power BI to see refusal rates and slow queries.

### `eval/run_eval.py` + `eval/questions.json`
17 questions with known answers (I computed them with SQL directly). It checks the route and whether all expected facts appear in the answer (case-insensitive). Refusal questions pass only if the agent refused. It prints accuracy and median latency and checks the database still has 380 rows.

### `tests/test_agent.py`
18 pytest tests using `FakeListChatModel`, which returns scripted replies in order. They test the SQL guardrails, the read-only DB, every graph path including the retry loop, injection blocking and the API. They need no API key and cost nothing, so they could run in CI.

### `Dockerfile`
Slim Python image → install requirements first (layer caching) → copy code → run as a non-root user → build the DB inside the image → start uvicorn. The API key is passed at run time (`--env-file .env`), never baked into the image.

---

## 5. SQL you should be able to explain

**The view** (`team_results`): each match appears twice, once per team.
```sql
SELECT home_team AS team, away_team AS opponent, home_goals AS goals_for, ...,
       CASE result WHEN 'H' THEN 3 WHEN 'D' THEN 1 ELSE 0 END AS points
FROM matches
UNION ALL
SELECT away_team, home_team, away_goals, ...,
       CASE result WHEN 'A' THEN 3 WHEN 'D' THEN 1 ELSE 0 END
FROM matches
```
- `CASE` = if/else inside SQL.
- `UNION ALL` stacks two result sets (`UNION` without ALL would also remove duplicates, which is slower and not wanted here).
- **Why a view:** "points for Arsenal" now needs one simple `SUM`, so the LLM is much less likely to write wrong SQL. Making the data easy to query improves text-to-SQL accuracy.

**League table:**
```sql
SELECT team,
       SUM(points)                         AS pts,
       SUM(goals_for) - SUM(goals_against) AS goal_diff,
       SUM(goals_for)                      AS goals
FROM team_results
GROUP BY team
ORDER BY pts DESC, goal_diff DESC, goals DESC;
```
`GROUP BY` makes one row per team; `SUM` adds up that team's rows. Result: Liverpool 84, Arsenal 74, Man City 71 ... Southampton 12.

**Other ones to practise by hand:**
```sql
-- home goals for Liverpool (42)
SELECT SUM(home_goals) FROM matches WHERE home_team = 'Liverpool';

-- 0-0 draws (16)
SELECT COUNT(*) FROM matches WHERE home_goals = 0 AND away_goals = 0;

-- biggest home win (Nottingham Forest 7-0 Brighton)
SELECT home_team, away_team, home_goals, away_goals
FROM matches ORDER BY home_goals - away_goals DESC LIMIT 1;

-- comebacks: teams that trailed at half-time but won
SELECT * FROM matches
WHERE (ht_home_goals < ht_away_goals AND result = 'H')
   OR (ht_home_goals > ht_away_goals AND result = 'A');
```
Also know: `WHERE` filters rows *before* grouping, `HAVING` filters groups *after* (e.g. `HAVING SUM(points) > 60`).

---

## 6. Likely questions and answers

**Q1. Why LangGraph instead of a simple LangChain chain?**
A chain is a straight line. I needed branching (SQL vs documents vs refuse) and a loop (retry the SQL with the error). LangGraph makes those explicit as a graph with shared state, which is also easier to debug and log.

**Q2. Why have two tools instead of putting everything into RAG?**
Numbers need exact calculation. Embedding search can find "a document about Arsenal", but it can't add up 38 matches correctly. SQL is exact for aggregates; RAG is better for text, rules and descriptions. Choosing the right tool per question is the agent's job.

**Q3. How do you stop the LLM from deleting data?**
Defence in depth: (1) validation allows only one SELECT, with no write keywords; (2) the database connection is read-only, so SQLite refuses writes anyway; (3) row and time limits. There's a test that runs a DELETE on the read-only connection and checks it fails. In production I'd also use a database user with SELECT-only permissions.

**Q4. How do you reduce hallucination?**
Answers come only from retrieved evidence or SQL results, and the prompt says so. If retrieval returns nothing relevant, the LLM isn't asked at all and the agent says it has no source. Every answer returns its sources. Temperature is 0.

**Q5. What is an embedding / what does Chroma do?**
An embedding is a vector of numbers representing the meaning of a text; I use all-MiniLM-L6-v2 (384 dimensions). Chroma stores the vectors and, for a question, finds the nearest ones by cosine distance.

**Q6. How did you choose the 0.65 threshold?**
Empirically. I printed distances for relevant questions (about 0.3 to 0.6) and irrelevant ones like "best biryani in Trivandrum" (about 0.9) or "World Cup" (about 0.7) and picked a value in between. With more data I'd tune it on a labelled set.

**Q7. What's the metadata filter for?**
Match reports all look alike, so pure semantic search might return the wrong Liverpool game. When a club is named, I filter by `home_team`/`away_team` first and then rank by meaning. That's hybrid retrieval.

**Q8. How do you evaluate it?**
A golden set of 17 questions with answers computed straight from the data: 10 SQL, 4 RAG, 3 that must be refused. I measure answer accuracy, routing accuracy and latency, and check the data wasn't modified. Next I'd add LLM-as-a-judge for faithfulness and grow the set to 50+.

**Q9. Why the fake LLM in tests?**
So tests are free, fast and deterministic, and can run in CI without secrets. They test my code (guardrails, graph wiring) rather than the model.

**Q10. How would you deploy this on Azure?**
Push the Docker image to Azure Container Registry and run it on Azure Container Apps. Set `LLM_PROVIDER=azure_openai` with keys from Key Vault. Replace Chroma with Azure AI Search, or Postgres + pgvector. Send logs to Application Insights.

**Q11. Why Azure OpenAI for an enterprise instead of the public API?**
Data stays inside the company's Azure tenant and region, there's private networking, Entra ID access control, built-in content filtering, and the company's existing compliance and billing. The model is similar; the governance is the difference.

**Q12. What is prompt injection and how do you handle it?**
User or document text that tries to override instructions. I block common phrases at input, and the answer prompt says the evidence is data, not instructions. That's basic; production would use a classifier like Azure AI Content Safety Prompt Shields, and the read-only DB means even a successful injection can't damage data.

**Q13. Why SQLite and not Postgres?**
For v0, simplicity: one file, no server. The SQL is standard, so moving to Postgres mostly means changing the connection in `sql_tool.py`. Postgres + pgvector is the next step in my roadmap.

**Q14. Why is the API endpoint `def` and not `async def`?**
The LLM calls inside are blocking. FastAPI runs plain `def` endpoints in a thread pool, so other requests aren't blocked. With `async def` and blocking code inside, the whole server would wait.

**Q15. What does Pydantic do here?**
It validates request JSON (question must be 1 to 500 characters, else HTTP 422) and defines the response shape, which also generates the `/docs` page.

**Q16. What's in the logs and why?**
Per request: id, question, route, SQL, sources, latency, number of SQL attempts, refused flag, error and provider. That lets you monitor refusal rate, latency and failures, and audit what SQL was run.

**Q17. How would you handle follow-up questions ("and what about Arsenal?")?**
Add conversation memory: LangGraph checkpointers save state per conversation thread, and I'd rewrite the follow-up into a standalone question before routing.

**Q18. What happens if the LLM provider is down or rate-limited?**
`ask()` catches the exception, logs it with the request id and returns a friendly error. Improvements: retries with backoff, and a fallback provider (easy because `llm.py` already supports three).

**Q19. How would you scale it?**
The API is stateless, so run more containers behind a load balancer. Cache frequent questions, use a smaller or faster model for routing, and use a managed vector DB.

**Q20. What failed or surprised you?**
Prepare a real answer after you run the eval. Typical ones: the LLM writing SQL with wrong column names (fixed by giving it the schema and a simpler view), or a question routed to DOCS when it needed SQL (fixed by clearer router rules). If a question fails tomorrow, *that* is your story: what failed, why, and how you'd fix it.

**Q21. What would you improve next?**
LLM-as-a-judge eval, more data (players via the FPL API), pgvector, conversation memory, CI running tests and the eval, and deploying on Azure.

**Q22. Explain RAG in one sentence.**
Retrieve the most relevant pieces of your own data, put them into the prompt, and have the LLM answer only from them, so answers are grounded and can cite sources.

---

## 7. Python concepts used (quick self-check)

- **f-strings**: `f"{home} {hg}-{ag} {away}"` inserts values into text.
- **dict / list**: each match is a dict; `matches` is a list of dicts.
- **`enumerate(items, start=1)`** gives a counter and the item together.
- **`zip(a, b, c)`** walks several lists in step (used for Chroma results).
- **List comprehension**: `[d for d in docs if d["distance"] <= 0.65]` builds a filtered list.
- **`try / except / finally`**: catch errors; `finally` always runs (closing the DB).
- **Custom exception**: `class UnsafeSQLError(ValueError)` gives a named error type.
- **Type hints**: `def retrieve(question: str) -> list[dict]` documents types (Python doesn't enforce them).
- **`TypedDict`**: a dict with declared keys, used for the agent state.
- **Nested functions**: the nodes are defined inside `build_graph` so they can use `llm` from the outer function (a *closure*).
- **`global`**: lets a function update a module-level cache variable (`_graph`, `_collection`).
- **`if __name__ == "__main__":`** runs code only when the file is run directly, not when imported.
- **`python -m app.ingest`** runs a module as a script from the project root, so `from app...` imports work.
- **Decorators**: `@app.post("/ask")` registers the function as an API route.

---

## 8. Things NOT to claim

- Don't say it's deployed on Azure or used by real users. Say "Azure-ready; Azure OpenAI is supported in the code".
- Don't say you've used pgvector or LangGraph in production. Say "I've built with them in this project".
- Quote only the eval numbers you actually got when you ran it.
