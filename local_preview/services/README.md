# Local preview services

`LocalRAGService` in `local_api.py` combines the domain mixins. Shared constants
and helpers live in `_shared.py`. The service modules can be imported without
starting the API or constructing a library.

Seams are values that tests or the runtime override and that two or more modules use.
Read them from their owner at call time and override them there, never as `local_api.X`:
`_shared.X` (provider clients, `ROOT_DIR`), `cli_llm.CLI_LLM`,
and `grounded_answer.assess_*`. Helpers used by a single module are imported normally and
patched in the module that uses them (for example `search.select_evidence`).
Services never name the assembled `LocalRAGService` class.
Mixins hold no state and define no `__init__`. Put pure helpers at module scope.
List host members accessed through `self` or `cls` in `REQUIRES_HOST`. Use
`OPTIONAL_HOST` for members read only through `getattr` with a default.

| Domain | Module |
| --- | --- |
| study | `study.py` (`StudyServiceMixin`) |
| summaries | `summaries.py` (`SummaryServiceMixin`) |
| ingest | `ingest.py` (`IngestServiceMixin`) |
| search | `search.py` (`SearchServiceMixin`) |
| feedback | `feedback.py` (`FeedbackServiceMixin`) |
| ask | `ask.py` (`AskServiceMixin`) |
| ocr | `ocr.py` (`OcrServiceMixin`) |
| evidence curation | `evidence.py` (`EvidenceCurationServiceMixin`) |
| key areas, digests, topics and show pages | `digest.py` (`DigestServiceMixin`), backed by `../key_areas.py`, `../digest.py`, `../topics.py` and `../shows.py` |
| labels and evaluation | `../label_drafts.py` and `../eval_generator.py` |
| subscriptions | `../subscriptions.py` and `../subscription_ingest.py` |
| catalog | `../catalog_client.py`, called directly by the HTTP handler |

## Host (composition root)

`LocalRAGService.__init__` owns instance state and locks. The host connects
provider clients (`openai_client`, `sakana_client`) to the shared LLM gateway
(`_resolve_llm_model`, `_llm_text_response`) and wires the service factories,
including `subscription_store()`. Labels and digest requests share one digest feedback writer.
Mixins use the host's file and library helpers (`_read_json_file`,
`_read_jsonl_file`, `_count_jsonl_file`, `_resolve_existing_path`, `_library_source`)
to read the same configured library and artifacts.

The HTTP `Handler` uses only public service methods, from an explicit allowlist
(`HANDLER_SERVICE_METHODS` in `tests/test_handler_surface.py`). Inside `Handler`,
the guard rejects any other `SERVICE` use: state attributes, private names on
anything but the handler itself, aliasing, `getattr`, storing service objects on
`self`, or passing `SERVICE` to a helper that is not allowlisted. Outside `Handler`,
`SERVICE` may appear only where it is defined and in `run_server`. The guard reads
the source, so it cannot follow values returned through the handler's own helper
methods. Add a method to the allowlist on purpose: it is the surface the API
routers depend on. Access composed services
through `eval_generator()`, `label_drafts()`, `digests()`, `evidence_workspace()`,
and `evaluation_report_store()`.

Read runtime, cache, and legacy locations from `self.paths`, the immutable
`RuntimePaths` instance built by the host. Add new locations as properties in
`../runtime_paths.py`.

Search feedback and Ask history live in `self.store`. Each process loads each
cache on first use under its domain lock, importing runtime or legacy JSON
once if needed. The import ledger entry and rows commit together. An
unreadable source or failed normalization leaves the domain unclaimed.
The loader logs skipped rows and treats an entirely invalid file as a
failure. That process caches an empty result and rejects domain writes
with `StoreUnavailableError` (HTTP 503, `STORE_IMPORT_PENDING`). Repair or
move the file and restart to retry on first use.

After import, the server updates its cache only after each write commits.
Other processes see a snapshot from their first load. Reranking uses the
in-memory feedback index, so pending feedback contributes no adjustment.
See [configuration](../../docs/configuration.md) for recovery and export.

Video deletion holds `library_write_lock` and requires a completed Ask
import. Under `ask_history_lock` it commits the history deletion, updates
the cache, then removes and saves the video under `video_router_lock`.
The SQLite transaction ends before the library save. If the history write
fails, both remain. If the library save fails, retry deletion to remove
the video. Its history is already gone. Search feedback stays intact.

Scoped Ask requests capture a per-video deletion count before retrieval.
The save checks it under `ask_history_lock`, without taking
`library_write_lock`. A change skips the save and adds a warning to the
answer, even after re-ingest. Counts live only in the serving process.
Standalone history writes can still refer to unlisted videos.

Ingest (including audio), OCR and eval generator jobs live in `self.store`.
Treat snapshots as read-only and fetch again after updates. Each process holds
a UUID lock file in `runtime/job-owners/` from its first write until exit.
A job-list request creates or migrates the database if needed. Each job store
checks for dead owners on first use. A GET may run a short recovery write
transaction at most once every 30 seconds per store. If a final result still
cannot be written after two attempts, the process retries it on the next
SQLite job store operation. Eval claims are shared across processes. At claim time the
store also checks the owner of an active foreign claim inside the transaction.
Recovery marks queued or running jobs of dead owners as failed with
`JOB_INTERRUPTED` and clears their claims. The subscription poller returns
interrupted podcast releases to pending and retries them on the next poll.

The operational store is `self.store` (`local_preview/store`). Add a new numbered
migration for each schema change and never edit an applied migration.
Never acquire an in-process lock while a SQLite transaction is open.
Let `sqlite3` errors propagate out of the store transaction instead of catching
them and continuing. If SQLite rolls back after `OR ROLLBACK`, `RAISE(ROLLBACK)`,
or an I/O error, `executemany()` can write the remaining rows from a generator
in autocommit mode before `transaction()` raises `StoreError`.

### Locks

The host creates its locks in `LocalRAGService.__init__`. When two are held together, take
them in this order: `library_write_lock` first, then the narrower lock. Keep store
transactions short and innermost. Job callbacks must never touch the store.

| Lock | Guards | Taken inside `library_write_lock`? |
| --- | --- | --- |
| `library_write_lock` (reentrant) | library mutations, persistence, transcript saves, media lookup and open | outermost |
| `video_router_lock` | router build and invalidation | yes |
| `ask_history_lock` | Ask history reads and writes | yes |
| `log_lock` | ingest log files | yes |
| `feedback_lock` | search feedback writes, cache and index replacement | no |
| `lock` | lazy creation of the eval generator, label drafts, digests, evidence workspace and audio queue | no |
| `search._LEXICAL_INDEX_LOCK` | lexical index build | no |
| `key_areas_jobs._START_LOCK` | finding or queueing a key-areas job | no |
| `key_areas_jobs._RUN_LOCK` | running one key-areas job at a time | no |
