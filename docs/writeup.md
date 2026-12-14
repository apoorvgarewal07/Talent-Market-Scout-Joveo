# Talent Market Scout

## Architecture and state

A typed LangGraph state carries the hiring request, clarification history, search plan, tool messages, raw and filtered postings, batch results, errors and final brief. Conditional edges decide when to ask for details and when to broaden. The model selects title variants and pages through a LangChain Adzuna tool. The tool enforces the approved search area and time window.

Below 30 relevant ads, the first retry widens the dates. The second adds a national comparison. Salary and demand for the requested location stay separate. The API match count can include irrelevant or overlapping ads, so it never determines hiring difficulty.

LangGraph Send dispatches batches of 40 snippets to leave room for structured per-ad responses. The model reads job text without tools. Python counts distinct posting IDs, computes pay quartiles and fills a Pydantic brief. Each JSON report includes an evidence trail so a reviewer can check the totals.

## Human review

The graph asks up to three questions, checkpoints the run in SQLite and resumes on the same thread with Command. A vague answer gets one targeted follow-up. Optional plan review validates edits before fetching. A LangGraph Store keeps defaults between runs within the same profile.

## Failure modes and trade-offs

Snippets omit skills, so fewer than five mentions receive Low confidence and repeated mentions reach Medium. The brief withholds quartiles below five usable salaries to avoid anchoring a recommendation on individual offers. Pay periods are inferred and exchange rates use a dated table. Area matching can miss suburbs. Failed batches reduce skill coverage. API failures are distinguished from successful empty searches.

The outlook scores 50 relevant postings, 20 employers and 35% fresh ads as signals of volume, competition and activity. All three suggest Hard to fill. Sparse evidence defaults to a cautious Competitive assumption. With zero ads the report stays unrated. Ads cannot establish candidate availability.

## Next steps

Calibrate the thresholds against actual time-to-hire, add geographic boundaries for metro searches and compare repeated runs over time.
