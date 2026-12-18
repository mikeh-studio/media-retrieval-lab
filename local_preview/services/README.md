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
| key areas and digests | `digest.py` (`DigestServiceMixin`), backed by `../key_areas.py` and `../digest.py` |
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

The host creates three in-memory `JobStore` instances. Ingest (including audio)
and OCR use `ingest_job_store` and `ocr_job_store`. The lazy eval generator receives
`eval_job_store`. Treat job snapshots as read-only and fetch again after updates.

The operational store is `self.store` (`local_preview/store`). Add a new numbered
migration for each schema change and never edit an applied migration. Take
`library_write_lock` first, then narrower locks, then a short store transaction.
Never acquire an in-process lock while a SQLite transaction is open.
Let `sqlite3` errors propagate out of the store transaction instead of catching
them and continuing. If SQLite rolls back after `OR ROLLBACK`, `RAISE(ROLLBACK)`,
or an I/O error, `executemany()` can write the remaining rows from a generator
in autocommit mode before `transaction()` raises `StoreError`.

### Locks

The host creates its locks in `LocalRAGService.__init__`. When two are held together, take
them in this order: `library_write_lock` first, then the narrower lock. Never acquire
`library_write_lock` while holding another lock.

| Lock | Guards | Taken inside `library_write_lock`? |
| --- | --- | --- |
| `library_write_lock` (reentrant) | library mutations, persistence, transcript saves, media lookup and open | outermost |
| `jobs_lock` | ingest job store | yes (audio completion) |
| `video_router_lock` | router build and invalidation | yes |
| `ask_history_lock` | Ask history reads and writes | yes |
| `log_lock` | ingest log files | yes |
| `ocr_lock` | OCR job store | no |
| `eval_job_store` internal lock | eval jobs and single-flight claim | no |
| `feedback_lock` | search feedback store | no |
| `lock` | lazy creation of the eval generator, label drafts, digests, evidence workspace and audio queue | no |
| `search._LEXICAL_INDEX_LOCK` | lexical index build | no |
