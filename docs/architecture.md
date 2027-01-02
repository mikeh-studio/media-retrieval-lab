# Architecture

The lab is a single local Python process that serves both the HTTP API and the
browser UI. It stores everything on disk under `data/` and in the browser.

```text
Browser UI (local_preview/web), one shared nav (lab-nav.js)
  React shell (index.html): Library, Search, What’s new, Settings, Study, Local video
  Pages: catalog, evaluation, chunking, evidence (Data quality), reviews (Search feedback)
      |  same-origin requests with session cookie + CSRF token
      v
local_preview/local_api.py  ── browser_boundary.py (Host/Origin/CSRF checks)
  ingestion jobs, search, ask, summaries, study, evaluation, OCR jobs
      |
      +── catalog_client.py                            read-only catalog proxy (optional)
      |
      +── retrieval_tools.py / agentic_retrieval.py   tool policy + decision trace
      +── grounded_answer.py                           citations, confidence, abstention
      +── eval_generator.py                            Codex CLI dataset drafts
      |
      v
multilingual/
  video_library.py   per-video records and canonical transcript segments
  text_processing.py chunking, embeddings (E5), tokenization (fugashi for Japanese)
  rag_engine.py      FAISS + BM25 retrieval, hybrid fusion
  reranker.py        opt-in cross-encoder reranking
  video_routing.py   multi-vector video shortlist for library-wide Ask
      |
      v
local files (data/, gitignored) and browser storage
```

## Find and answer from selected passages

Find retrieves ranked passages through `POST /v1/search`. Search defaults to Find, with explicit Compare mode for retrieval experiments.
It shows single-pass hybrid results first, then sends the query again with
`"video_routing": "multi_vector"`, which translates it for each library language,
picks sources and returns up to 20 passages. `video_ids` limits every stage.
The snapshot request sends the first results as `first_passages`, and the server
adds the routed passages to them: the first two stay on top, then passages in the
question's language, then the rest under a language heading. If translation
fails, only passages in the question's language are added. If the reader has
already started choosing passages, they are added only when asked for.
The reader expands original canonical passages and neighboring context. Reading
a neighbor does not select it; collapsing it does not discard an explicit
selection. Library handoff retains source scope.

The optional answer action uses `/v1/evidence/snapshots`, `/context`, `/estimate`
and `/answer`. Server snapshots bind the question, source fingerprints and exact
passages; answers use that selection without a fresh retrieval or fallback video.
Deleted/reindexed sources and changed provider/model/language/budget invalidate
the selection or estimate. Issued citations are resolved to canonical text and
timestamp URLs. These are integrity checks, not semantic quality certification.
The answer also returns `doubtful_markers`, the positions of `[n]` markers whose
sentence is closer to another selected passage in the cited one's language and
shares almost no words with the cited one. A sentence is left unmarked if any
passage it cites fits. The check compares stored passage vectors with each cited
sentence, which the local embedding model encodes (about 50 ms each on a laptop).
It calls no LLM and adds no API cost.
The page asks the reader to check those sources. It misses most wrong citations,
so an unmarked citation is not a verified one.

Snapshots and estimates are bounded, process-local records. Restarting the
server requires a fresh selection/estimate. Token estimates use an explicit
character heuristic. USD estimates are upper bounds from the list prices in
`llm_models.py`, and CLI providers count as zero. Generation requires
acknowledgement only when the price is unknown. No answer is generated merely
by opening a report or reviewing an estimate.

With `"stream": true`, `/v1/evidence/answer` returns `application/x-ndjson`: any
number of `{"type":"delta","text":…}` lines, then one `result` line with the usual
response fields or one `error` line. The result replaces the streamed text,
because citations are only checked once the answer is complete. CLI providers
send no deltas.

## Compare retrieval runs

1. **Scope.** All indexed videos, chosen videos, or a catalog filter. For a
   catalog filter, the browser reads matching catalog items and keeps only the
   indexed videos among them; the result is sent as `video_ids`.
2. **Run A and Run B.** The same query runs twice through `POST /v1/search`
   with each run's settings and `feedback_tuning: false`, so stored labels
   cannot move the rankings. A single-pass run sets its mode, hybrid profile,
   reranker, and top K; an agentic run chooses its own tools, so only its
   reranker and top K are set. Labels record the mode the server actually used.
3. **Compare and label.** The browser computes rank changes between runs and
   per-query Precision@K and nDCG@K from the labels for that query. Labels are
   saved with `POST /v1/feedback/search-review` and loaded back with
   `GET /v1/feedback/search-review?query=…`.

## Direct API answer flow (`POST /v1/ask`)

1. **Scope.** The request targets selected videos, or all videos. For a library-wide request with multi-vector routing enabled, the multi-vector router ranks videos by identity, overview, and
   section vectors (dense aggregation plus lexical RRF) and keeps the top few.
2. **Retrieve.** Plain search runs dense, lexical, or hybrid retrieval. Agentic
   search chooses a tool, checks evidence sufficiency, may switch tools, and
   reads nearby context from the canonical transcript.
3. **Rank.** Fused candidates can be reranked by a cross-encoder, then adjusted
   by stored relevance feedback and diversified across the transcript.
4. **Answer.** The provider must return strict JSON with numbered citations.
   An evidence-sufficiency gate decides between `answered` and
   `insufficient_evidence`; the response includes confidence and the retrieval
   trace under `retrieval_details`.

## Summaries API

### Episode key areas (`POST /v1/summaries/key-areas`)

`POST /v1/summaries/key-areas` accepts `source_id` or `video_id`, plus
optional `language` (`en` by default, or `ja`), `provider` and `model`.
Provider and model defaults follow transcript summaries.

The response contains `overview.tldr` and `sections`. Each section
has `title`, `summary`, inclusive `start_line` and `end_line`, a time span in
seconds, and `key_points`. Each key point has `text`, `evidence_lines`,
individual `evidence` time spans, `speakers`, an overall `start` and `end`,
and a playback `url`. Sections partition the numbered transcript. Their
timestamps preserve caption gaps and overlaps. An empty `speakers` array
means no proposed name was supported by its cited lines or their turn labels.

`quality` reports the share of proposed citation references that fall in range,
the share of transcript lines covered, counts of boundary repairs and discarded
points, and `anchor_mode: "line_ids"`. Results are cached under
`data/cache/key_areas/<source_id>.json` by version, language, provider, model,
and transcript fingerprint. The response indicates cache reuse in `cached`.

Long transcripts are read in windows, up to four at a time. Each finished window
is saved, so a retry continues where it stopped. The final merge returns only the
overview and section plan; key points keep their original text and citations.

The Key areas page uses background jobs. `POST /v1/summaries/key-areas/jobs` takes
the same body and returns `job`; `GET /v1/summaries/key-areas/jobs/<job_id>`
reports `status` (`queued`, `running`, `completed` or `failed`), `stage`,
`windows_done`, `windows_total`, `error` and, once completed, `result`.

### Collection summaries (`POST /v1/summaries/collection`)

`POST /v1/summaries/collection` accepts `source_ids` (2–12 distinct indexed
IDs), `language` (`en` or `ja`), an optional `focus` string, `provider`, and
`model`. It reuses cached key areas and clusters section embeddings at cosine
similarity 0.85. Up to eight clusters are ranked by distinct source count, then
total section duration. Each theme retrieves up to eight hybrid transcript
matches within the selection. The focus guides synthesis over that evidence.

The response includes `overview`, `themes`, and an `evidence_catalog`. A theme
has `title`, `summary`, and `perspectives`. Each perspective contains a
`source_id`, a `stance` (`agrees`, `differs`, `adds`, or `only_here`), a
`statement`, and `citations` such as `["E1"]`. Resolve each ID against
`evidence_catalog[].citation_id` for its transcript excerpt, timestamp in seconds,
and playback URL. The server drops references outside the theme or the
perspective's source, then omits perspectives that have no valid citation.
`coverage` reports selected and cited source counts and the share of proposed
references that pass validation. The share is zero when there are no references.
`coverage.clusters` is the number of clusters before the theme limit.
`coverage.cluster_sizes` gives the number of sections in each returned theme's
cluster, in response order, including any `not_returned` placeholders.

`POST /v1/summaries/collection` assigns a one-based `theme_index` to each
candidate and checks returned citations against that candidate's evidence.
The server retries once for missing indices or invalid JSON. It returns cited
themes in candidate order, with `status: "not_returned"` and empty `perspectives`
for any indices still missing. The `coverage` block records `retries` and
`not_returned`. Invalid JSON on the retry produces `COLLECTION_SUMMARY_FAILED`
when no themes were returned.

## Frontend

The navigation is defined once in `local_preview/web/lab-nav.js`: Library,
Search, [What’s new](digest.md), Evaluation, and Settings. Search contains Find evidence and Compare
retrieval. Catalog, chunking, data quality, feedback, local video, and Study
remain available through Settings. The React shell imports the shared navigation;
standalone pages use `renderLabNav()`. Browser tests check both layouts.

![Current Search workspace with shared navigation and timestamped evidence](media/evidence-reader.jpg)

`local_preview/react_shell/` contains `library.jsx` (Library), `find.jsx`
(Find evidence), `workbench.jsx` (Compare retrieval), `settings.jsx` (Settings),
`lab.jsx` (shared helpers), and `App.jsx` (routing and secondary tools).
`npm run build:web` writes the bundle to `local_preview/web/assets/`, and CI fails if the
committed bundle does not match the source. The other pages are plain HTML and
JavaScript in `local_preview/web/`. Running the app does not require
Node.js.

## Data layout

| Location                          | Contents                                                                                         |
| --------------------------------- | ------------------------------------------------------------------------------------------------ |
| `data/library/`                   | Library manifest and per-video records, including `full_transcript` segments                     |
| `data/index/`                     | Transcript FAISS indexes                                                                         |
| `data/index/ocr/`                 | OCR FAISS indexes                                                                                |
| `data/frames/`, `data/processed/` | Extracted local-video frames and OCR metadata                                                    |
| `data/runtime/`                   | Search feedback, ask history, ingest logs, review batches, curation artifacts, evaluation drafts |
| `data/cache/summaries/`           | TLDR cache keyed by language, provider, model, and point count                                   |
| Browser `localStorage`            | Evaluation query sets, labels, and run snapshots                                                 |
| Browser `sessionStorage`          | Study Studio run history for the current tab                                                     |

The canonical transcript is never replaced by derived views; chunk indexes and
router artifacts can be rebuilt from it.

## Boundaries

- **Network:** the server binds to `127.0.0.1`, rejects cross-origin mutations,
  and does not trust forwarded headers. See [browser security](../BROWSER_SECURITY.md).
- **Catalog:** the public app reads catalog records from a separate private
  service through `catalog_client.py`, which accepts only a fixed read-only
  projection from an explicit loopback URL. Cataloged items are never searchable
  or ingested because they were discovered. See the [catalog browser](catalog-browser.md).
- **YouTube:** ingestion uses transcripts, metadata, and timestamp links. It does
  not download video files.
- **Local-video OCR:** frame extraction and OCR accept local files you own or
  have permission to process. See the [OCR design](multimodal_ocr_design.md).
- **Library export:** `pipelines/export_library.py` writes stored evidence
  through a [versioned contract](contracts/youtube-library-export-v1.md) without
  fetching videos or loading models.

## Experimental MCP companion

The private experimental companion is a separate source-neutral evidence
service using PostgreSQL/pgvector, not the E5/FAISS browser workbench described
above. Its MCP interface lets an authorized assistant request scoped evidence;
MCP is the protocol boundary, not the component that generates answers.

A host-prefetched client can give each returned canonical passage an issued ID,
retain its original text/version/source link, and validate the model's selected
IDs and exact quotations before rendering an answer. These mechanical checks
cannot establish relevance, speaker attribution or semantic completeness. A
stock MCP assistant does not automatically receive that host validation layer.

Assumption-first answers and multi-video synthesis remain experimental. A
reasonable stated scope must preserve explicit video constraints, distinguish
speakers/events and explain missing evidence. They are not public defaults or
verified quality improvements. The independent answer-quality and cost study
is incomplete; paused evaluation artifacts remain local.

An explicit versioned export/import can transfer stored transcripts between the
two runtimes. The export contract alone does not imply production migration,
automatic synchronization or availability of the private implementation. The
public app and its base test suite do not require private repository access.

## Evaluation report storage

`evaluation_reports.py` imports supported report envelopes into a sanitized,
content-addressed runtime store. Report adapters do not run frozen evaluations
or import private service code. Previous snapshots are not overwritten.
