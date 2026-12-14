# Talent Market Scout

Human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief.

## Architecture Highlights
- **The LLM reads, Python counts:** The model extracts facts per posting (`BatchResult`); all counts, percentiles, confidence tags, and demand-outlook scores are computed deterministically in Python so every number traces to posting IDs.
- **Graph-level routing:** Ambiguity clarification (`assess_request` -> `ask_user` vs `plan_search`) and query broadening (`process_postings` -> `broaden_search` vs `Send` map-reduce `analyse_batch`) are explicit conditional edges.
- **Postings stay out of chat history:** `search_jobs` uses `response_format="content_and_artifact"`, returning a compact summary to the model while storing typed `Posting` records in state.
- **Persistence & Preferences:** `SqliteSaver` checkpoints runs for `interrupt()`/`Command(resume=...)` human-in-the-loop flows, and `SqliteStore` (with `InMemoryStore` fallback) persists user defaults.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
# For a new installation only, copy .env.example to .env
# Windows PowerShell
Copy-Item .env.example .env
# macOS/Linux
# cp .env.example .env
```

Use Python 3.13. Set ADZUNA_APP_ID and ADZUNA_APP_KEY plus the API key for the selected model. The example uses Google as primary and OpenAI as fallback. Clear LLM_FALLBACK_MODEL if only using Google. For an OpenAI-only setup use LLM_PROVIDER=openai, set LLM_MODEL to a model available on your account and clear LLM_FALLBACK_MODEL. Live runs can incur provider charges. The test suite works offline.

## Project Structure
- `backend/scout/` — LangGraph workflow (`graph.py`, `state.py`, `schemas.py`, `config.py`, `prompts.py`):
  - `nodes/` — Graph nodes (`clarify.py`, `search.py`, `analyse.py`, `brief.py`).
  - `analysis/` — Deterministic Python analytics (`dedupe.py`, `salary.py`, `skills.py`, `stats.py`, `confidence.py`).
  - `output/` — JSON and Markdown brief renderer (`render.py`).
  - `tools/` — Adzuna API tool (`adzuna.py`).
- `backend/database/` — Runtime SQLite databases (`checkpoints.db`, `preferences.db`), Adzuna disk cache (`cache/adzuna/`), and generated brief outputs (`outputs/`). All gitignored.
- `backend/cli.py` — CLI entrypoint.
- `backend/tests/` — Offline pytest suite.
- `frontend/app.py` — Streamlit UI.
- `docs/writeup.md` — Architecture and failure-mode write-up.
- `samples/` — JSON and Markdown reanalyses of cached Adzuna pages. Each preserves the original intake and clarification answers and documents the offline extraction method.

## Run Tests (Offline)
```bash
python -m pytest backend/tests -q
```

## Run CLI
```bash
python backend/cli.py "Data Analyst, Bangalore"
python backend/cli.py "Engineer, Texas"
python backend/cli.py "Data Analyst, Bangalore" --review-plan
```

## Run Streamlit UI
```bash
streamlit run frontend/app.py
```

## Search and evidence

```mermaid
flowchart TD
  A[Intake] --> B{Request clear?}
  B -->|Yes| C[Plan search]
  B -->|No| D[Pause and merge answers]
  D -->|Supported| C
  D -->|Unsupported| G
  C --> E[Optional approval]
  E --> F[Model selects Adzuna calls]
  F --> H{Enough relevant postings?}
  H -->|No, up to twice| I[Broaden plan]
  I --> F
  H -->|Enough or retries exhausted| J[Parallel skill extraction]
  H -->|Empty after retries| G[Aggregate evidence]
  J --> G
  G --> K[Pydantic brief and JSON / Markdown]
```

The model chooses queries and pages. The tool enforces the approved location and date range. The default target is 100. Below 30 relevant ads, the graph expands the date range to at least 60 days, then requests a separate nationwide comparison. Thirty gives each ad roughly three percentage points of influence on the skill share with complete extraction. This is a practical threshold, not a statistical guarantee.

Only the requested city or region counts toward local results. Area matching can exclude neighbouring towns or unfamiliar aliases. Nationwide results exclude duplicates of local ads and supply a separate pay benchmark. The largest single API count is a search estimate with overlapping results. Demand uses the filtered sample. Cached pages expire after 24 hours.

Each JSON brief contains an evidence array with source URLs, IDs, query, page, scope, pay fields, extraction results and inclusion decisions. An empty skill list means the extraction returned no skills. A null value means the ad was excluded or extraction was incomplete. The salary annual_by_id map provides the values behind the quartiles. The final narrative uses validated data directly so a second model cannot introduce new numbers.

### Interpreting confidence

| Measure | Rule and rationale |
| --- | --- |
| Demand | Low below 10 ads or with fewer than half dated. Medium at 10–29 and High from 30 when dates are adequate. Small samples can shift with a few listings. |
| Skills | Low below five distinct mentions. Medium from five because repeated mentions provide stronger evidence, while snippets limit completeness. |
| Salary | A minimum of five usable observations keeps single offers from defining the entire middle half. Low below 10, Medium from 10, High with at least 30 and 50% usable coverage. Disclosure counts non-predicted pay before exclusions. |
| Overall | High requires 30 ads, strong salary evidence, complete skill extraction, at least one skill with five mentions, adequate date coverage and no vague clarification or recorded error. Thin samples or poor extraction lower confidence. Coverage is the smallest of dated, usable salary and analysed shares. |

The outlook gives one point each for 50 relevant ads, 20 employers and at least 35% of dated ads posted within the last week. These heuristics measure volume, competition and recent activity. Zero points is Favourable, one or two Competitive, three Hard to fill. Below ten ads, with poor dates or no known employers, Competitive is a cautious assumption. No in-scope evidence leaves outlook null. Check status for no_results, unavailable, partial or complete.

### Local deployment

Run `python -m streamlit run frontend/app.py --server.address=127.0.0.1` and open http://127.0.0.1:8501. For Docker Compose, create the local .env first, then run `docker compose up --build`. The port binds to loopback. The container keeps SQLite, cache and reports in a named volume at /data. Use `docker compose down` to stop it. Keep credentials and runtime data outside the image. SQLite is intended for a single instance.

Streamlit isolates saved preferences per browser session. A new session receives a new profile. CLI runs use a separate local default profile. Use a new thread for each new query. Stored checkpoints can include job data and user answers.

The [Bangalore](samples/data_analyst_bangalore.md) and [Austin](samples/engineer_texas.md) samples use three saved pages each, matching titles and literal skill terms offline. They preserve the original data dates. Live runs use model extraction and can return different results.

## Known Limitations
- **Snippet-only skills:** Adzuna search returns title + short description snippets only; skill counts are reported as "mentioned in title or snippet" and capped at `Medium` confidence.
- **Predicted salaries excluded:** Listings with `salary_is_predicted` are excluded from pay statistics and counted separately.
- **Inferred pay periods:** Adzuna does not provide an explicit pay-period field; hourly (x2,080) and monthly (x12) values are inferred from text cues and currency-specific plausible ranges.
- **Demand-only outlook:** Postings measure employer demand, not candidate supply; niche low-volume roles are marked `Low` confidence and are not automatically `Favourable`.
- **Imperfect deduplication:** Cross-posted listings with heavily rewritten titles and snippets may still appear as distinct.

## Attribution
Data powered by [The Adzuna API](https://www.adzuna.com/).
