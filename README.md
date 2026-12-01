# 🏏 Cricket Stats Agent

An interactive LangGraph text-to-SQL agent that answers plain-English Indian Premier League (IPL) cricket questions over **295,732 ball-by-ball deliveries (1,243 matches, 2008–2026)** from Cricsheet. Instead of relying on LLM memory—which hallucinates numbers and cuts off recent seasons—the agent resolves fuzzy player names, generates read-only SQLite queries with few-shot domain rules, self-corrects failed or empty queries (up to 2 retries), grounds every number strictly in SQL results, and renders interactive Plotly charts and conversation memory in Streamlit.

---

## Architecture

```mermaid
flowchart TD
    START(["User Question"]) --> router["router<br/>(stats / comparison / out_of_scope)<br/>Injects dynamic DB year range"]
    router -- "out_of_scope" --> answer_writer["answer_writer<br/>(Strict SQL-grounded response)"]
    router -- "stats / comparison" --> player_resolver["player_resolver<br/>(Fuzzy match + ambiguity detection)"]
    player_resolver -- "ambiguous player" --> answer_writer
    player_resolver -- "resolved" --> sql_writer["sql_writer<br/>(Schema + 4 few-shot IPL examples)"]
    sql_writer --> sql_executor["sql_executor<br/>(SELECT-only, mode=ro, 5s timeout)"]
    sql_executor -- "SQL error or 0 rows<br/>(max 2 retries)" --> sql_writer
    sql_executor -- "success or retries exhausted" --> answer_writer
    answer_writer --> END(["Grounded Answer + Table + Plotly Chart"])
```

### Key Engineering Features
- **Safe Read-Only SQL Execution ([`src/tools/sql_runner.py`](src/tools/sql_runner.py)):** Validates `SELECT`/`WITH` statements only, strips comments/literals before keyword checks, blocks stacked statements and DDL/DML/PRAGMA commands, opens SQLite in `mode=ro` with `PRAGMA query_only = ON`, caps rows (`max_rows=100`), and enforces hard query timeouts via `sqlite3.Connection.set_progress_handler`.
- **Fuzzy Player Resolution & Disambiguation ([`src/tools/player_resolver.py`](src/tools/player_resolver.py)):** Resolves informal names (`"Bumrah"` → `JJ Bumrah`, `"Virat Kohli"` → `V Kohli`) and catches real IPL collisions (`"Kohli"` → `T Kohli` vs `V Kohli`, `"Pandya"` → `HH Pandya` vs `KH Pandya`) by asking the user to clarify instead of guessing.
- **Provider-Agnostic LLM Config ([`src/agent/llm.py`](src/agent/llm.py)):** Switch between **Google Gemini**, **Hugging Face**, **Anthropic**, **OpenAI**, and **local Ollama** via `.env` without changing application code.
- **Dynamic Season Awareness ([`src/agent/graph.py`](src/agent/graph.py)):** Queries `SELECT MIN(year), MAX(year) FROM matches` at graph build time (`2008–2026`) so the router never rejects 2025/2026 IPL questions due to an LLM's pretraining knowledge cutoff.
- **Conversation Memory & Auto-Charts ([`app/streamlit_app.py`](app/streamlit_app.py), [`app/charts.py`](app/charts.py)):** Attaches LangGraph's `MemorySaver` checkpointer per session thread for follow-ups (`"what about in the death overs?"`) and auto-renders Plotly bar/line charts when the tabular result suits a comparison or trend.

---

## Setup & Installation

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/handsomecoder-rajat/Cric_STat.git
cd Cric_STat
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add the API key for your preferred provider (Google Gemini offers a free tier via Google AI Studio):
```bash
cp .env.example .env
```
```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
GOOGLE_API_KEY=your_api_key_here
```

### 3. Download Cricsheet Data & Build SQLite Database
```bash
python scripts/download_and_load.py
python scripts/check_data_quality.py
```
Expected output: `1,243` matches (`2008-04-18` to `2026-05-31`), `295,732` deliveries, `809` players, and `ALL CHECKS PASSED`.

### 4. Run the App, CLI, or Tests
```bash
# Streamlit web app (chat UI, SQL expander, data table, Plotly charts)
streamlit run app/streamlit_app.py

# CLI mode (prints route, resolved players, generated SQL, and answer)
python scripts/cli.py -q "Compare Bumrah and Rabada's economy in the powerplay since 2020"

# Full pytest suite (49 unit & integration tests)
python -m pytest -v

# 25-question end-to-end benchmark
python eval/run_eval.py --delay 3.0
```

---

## 5 Example Questions & Expected Outputs

> Capture screenshots of these 5 flows from `streamlit run app/streamlit_app.py` and save them under `docs/screenshots/` to display live UI captures below.

1. **Multi-Player Comparison + Bar Chart**
   *Prompt:* `"Compare Bumrah and Rabada's economy in the powerplay since 2020"`
   *Verified Result:* `JJ Bumrah` economy **7.17** (`846` runs conceded in `708` legal balls) vs `K Rabada` economy **8.85** (`1,336` runs conceded in `906` legal balls), rendered with an automatic Plotly comparison bar chart.
   ![Comparison Bar Chart](docs/screenshots/01_bumrah_vs_rabada.png)

2. **Multi-Turn Follow-Up (`MemorySaver`)**
   *Prompt:* `"What about in the death overs?"` *(asked right after Q1)*
   *Verified Result:* Retains `JJ Bumrah`, `K Rabada`, and `year >= 2020` from the conversation thread and re-runs SQL with `phase = 'death'`.
   ![Follow-Up Memory](docs/screenshots/02_followup_death_overs.png)

3. **Recent-Season Query (Cutoff Override)**
   *Prompt:* `"How many runs did Rajat Patidar score in the 2026 IPL season?"`
   *Verified Result:* Resolves `"Rajat Patidar"` → `RM Patidar` and reports **501 runs** across 14 innings in IPL 2026.
   ![IPL 2026 Query](docs/screenshots/03_patidar_2026.png)

4. **Ambiguous Name Clarification**
   *Prompt:* `"How many IPL runs has Kohli scored?"`
   *Verified Result:* Detects `T Kohli` and `V Kohli` in `players` and asks *"Which one did you mean?"* instead of guessing or running wrong SQL.
   ![Ambiguity Clarification](docs/screenshots/04_kohli_ambiguous.png)

5. **Out-of-Scope Guardrail**
   *Prompt:* `"What was Mitchell Starc's IPL 2024 auction price in crores?"`
   *Verified Result:* Routes to `out_of_scope` without running SQL and explains that auction prices are outside Cricsheet match data.
   ![Out-of-Scope Refusal](docs/screenshots/05_out_of_scope.png)

---

## Evaluation Results

Evaluated on a 25-question benchmark ([`eval/questions.json`](eval/questions.json)) graded by live SQL execution comparison against `data/cricket.db` (within `±0.05` float tolerance), ambiguity triggers, and out-of-scope refusals. Full per-question breakdown: [`eval/results.md`](eval/results.md).

**Model:** `gemini` / `gemini-3.5-flash-lite` | **Overall:** **24/25 (96.0% Execution Accuracy)** | **Retry Rate:** **0.0%** | **Avg Latency:** **5.52 s**

| Category | Total Questions | Passed | Execution Accuracy (%) | Retry Rate (%) | Avg Latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `easy` | 7 | 7 | 100.0% | 0.0% | 2.71 |
| `medium` | 7 | 7 | 100.0% | 0.0% | 11.04 |
| `hard` | 5 | 4 | 80.0% | 0.0% | 3.26 |
| `ambiguous` | 3 | 3 | 100.0% | 0.0% | 7.77 |
| `out_of_scope` | 3 | 3 | 100.0% | 0.0% | 0.76 |
| **Overall** | **25** | **24** | **96.0%** | **0.0%** | **5.52** |

---

## Limitations

- **No Batting Hand or Bowler Type in Cricsheet:** Neither Cricsheet JSON v1.3.0 nor `people.csv` includes `batting_hand` or `bowler_type` (e.g., left-arm orthodox spin). Those columns are kept `NULL` rather than invented; queries filtering by bowling style cannot be answered unless an external `data/player_styles.csv` mapping is supplied.
- **Super Over Eliminator Edge Case (`Q15`):** In Cricsheet, tied matches decided by a Super Over store the victor in `matches.eliminator` with `winner = NULL`. On `Q15` (*most wins at Wankhede Stadium*), the agent queried `winner` without `COALESCE(winner, eliminator)`, missing 1 Super Over win (`58` vs `59`).
- **In-Memory Checkpointer:** `MemorySaver` stores conversation threads in RAM, so threads reset when the Streamlit server restarts.

## Future Work

- **Player Style Enrichment:** Populate `data/player_styles.csv` (using verified `cricinfo_id` keys already stored in `players`) to enable matchup queries like *"Kohli vs left-arm spin in death overs"*.
- **Persistent Checkpointing:** Swap `MemorySaver` for `langgraph-checkpoint-sqlite` (`SqliteSaver`) to persist chat threads across server restarts.
- **Super Over Prompt Guidance:** Add an explicit few-shot note on `COALESCE(winner, eliminator)` for venue/team win counts.

## What I Learned

1. **Pretraining Cutoffs Break Data Routers:** Even with a database updated through May 2026, an LLM router trained on older data rejected 2025/2026 IPL questions as "future events" until I dynamically queried `MIN(year)`/`MAX(year)` from SQLite and injected it into the system prompt.
2. **Real-World Sports Data Is Messy:** IPL franchises changed names across seasons (`Delhi Daredevils` → `Delhi Capitals`, `Royal Challengers Bangalore` → `Royal Challengers Bengaluru`), Cricsheet leaves Super Over winners in `eliminator`, and surnames like `Kohli` collide (`T Kohli` vs `V Kohli`)—explicitly designing for these edge cases mattered more than prompt tweaking.
3. **Defense-in-Depth for Text-to-SQL:** Never trust generated SQL: combining AST/keyword validation, `mode=ro` SQLite URIs, row caps, and `set_progress_handler` timeouts keeps execution safe, while LangGraph's conditional retry loop recovers gracefully from bad queries.
4. **Eval-Driven Iteration Pays Off:** Building a 25-question SQL-verified benchmark with rate-limit pacing exposed exact failure modes (`Q15`) and gave measurable accuracy (`96.0%`) instead of guesswork.

---

## Data Attribution & License

- **Ball-by-Ball IPL Data & People Register:** Sourced from [Cricsheet](https://cricsheet.org/) (`ipl_json.zip` schema v1.3.0 and `people.csv`), licensed under the [**Open Data Commons Attribution License (ODC-By) v1.0**](http://opendatacommons.org/licenses/by/1.0/).
- **Project Code:** Licensed under the [MIT License](LICENSE).
