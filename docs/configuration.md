# Configuration

`local_preview/local_api.py` loads `.env`, then `.env.local`; `.env.local` wins.
Both are gitignored, and `.env.example` is the checked-in template.

## CLI

From the repository root, run `pip install -e . -c requirements-security.txt`
in a Python 3.11+ virtual environment. Use `pip install -e '.[dev]' -c requirements-security.txt`
to include pytest and pip-audit.

Run `mrl serve` and every `mrl eval NAME` runner from the root of that same
Git checkout. Both commands exit with code 2 if the directory containing the
imported `local_preview/` lacks a `.git` file or directory, or if the working
directory resolves elsewhere. This keeps the library and index in `data/`
aligned with the writer lock and evaluation path checks.

`mrl doctor` and `mrl eval --list` work anywhere, including with a wheel
install. Doctor reports a `workspace` warning when serve and eval would refuse
to run.

| Command | Behavior |
| --- | --- |
| `mrl serve [--host 127.0.0.1] [--port 8000] [--allow-remote]` | Start the UI and API. The defaults match `python local_preview/local_api.py`. The script still accepts a positional port. |
| `mrl doctor [--offline] [--json]` | Check Python, runtime imports and versions, the Japanese dictionary, configured model files, ffmpeg, ffprobe, provider key presence and write access to `data/`. |
| `mrl store export --out DIR` | Write imported search feedback and Ask history as JSON. |
| `mrl store backup --out FILE` | Back up the entire SQLite database, including jobs. |
| `mrl eval --list` | List `real_runner`, `experiments`, `summary.runner`, `stt.runner` and `digest.runner`. |
| `mrl eval NAME [args...]` | Forward arguments and return the runner's exit code. For example, `mrl eval experiments compare --help` runs `python -m evals.experiments compare --help`. |

Use `127.0.0.1`, `localhost` or `::1` for browser access. Serve checks all
resolved addresses and binds the first one. Other hostnames or any non-loopback
address require `--allow-remote`. Other numeric loopback addresses produce a
warning because the [browser boundary](../BROWSER_SECURITY.md) rejects those
Host headers. The flag leaves browser checks in place.

Doctor checks model files without downloading them. `--offline` also sets
`HF_HUB_OFFLINE=1`. It skips the embedding check when hashing is forced,
otherwise checking `YT_RAG_EMBED_LOCAL_PATH` or the configured model and
revision. For both embeddings and cross-encoders, `SENTENCE_TRANSFORMERS_HOME`
selects the cache exclusively when set. Otherwise doctor uses `HF_HUB_CACHE`,
the legacy `HUGGINGFACE_HUB_CACHE`, or the `hub/` directory under `HF_HOME`
(by default `~/.cache/huggingface`). Doctor accepts single-file weights and
sharded safetensors or PyTorch weights when all shards in the index are present.

A missing cross-encoder is a warning unless enabled by `YT_RAG_RERANKER`
for search or `YT_RAG_EVIDENCE_SELECTION`
for Ask. When both are enabled, doctor checks the search model and the
pinned Ask revision separately.

Exit code 0 means all required checks passed. A failed required check returns 1.
Missing EasyOCR, ffmpeg, ffprobe or optional provider keys only produce warnings.
Doctor treats the placeholder keys in `.env.example` as missing.
OCR and frame extraction need both command-line tools. Doctor doesn't test CLI
provider logins. `--json` returns a `ready` boolean and a `checks` array with
`name`, `status` and `detail` for each entry.

## Search feedback and Ask history

The server stores both in `data/runtime/mrl.sqlite3`. On first use of each
domain, it looks for `search_feedback.json` or `ask_history.json` in
`data/runtime/`. It checks `local_preview/data/` only if the runtime entry
is absent. A dangling symlink or unreadable file blocks import at that
path. If both entries are absent, the server records an empty import.

Before copying the JSON, the server checks for SQLite rows without an
import record. It saves the original bytes in
`data/runtime/backups/<UTC-timestamp>-<domain>/` with mode `0600` and
removes the new backup if the transaction rolls back. Ask retains the
20 newest entries per video. The original files stay in place. After a
successful import the server ignores them, even if they change.

If reading, normalization or backup fails, the affected domain stays
empty and rejects writes with HTTP 503 (`STORE_IMPORT_PENDING`). While
Ask history is pending, video-scoped requests to `/v1/ask` and `/v1/answer`
return 503 before retrieval or generation. Search still runs without
feedback adjustments when feedback is unavailable.
The other domain works independently. The server logs the count of invalid
rows it skips, including records with non-finite numbers (NaN or infinity)
or invalid UTF-8. If every row is invalid, the import stays pending.
New feedback and Ask records that fail these checks return HTTP 400
(`INVALID_INPUT`).

Run `mrl doctor --offline` to check for pending imports. The read-only
`store` check warns when a source file exists without an import record,
including before the server first uses that domain. Check the server log,
repair the named file or move it somewhere safe, then restart. The server
retries on first use. Moving the file lets the server use a legacy file if
present or complete an empty import if neither file exists. If backup
creation failed, check that `data/runtime/backups/` is a writable directory.
The importer tries up to five names if a backup directory already exists.

Doctor opens a database without a WAL in immutable mode. With a WAL,
it uses SQLite's normal read-only locking, which may create or update
shared memory (`-shm`). A WAL that remains without `-shm` needs recovery.
Doctor makes up to five attempts if the store is busy, locked or changing,
then warns. Run it again when writes slow down. A persistent schema
mismatch is an error. Doctor also reports an error if a domain has rows
without an import record, even when the JSON source is absent. Preserve
the JSON and back up the database before investigating.

Deleting a video also deletes its Ask history and leaves search feedback
intact. A missing video returns 404 without touching history. If the Ask
import is pending, deletion returns HTTP 503 (`STORE_IMPORT_PENDING`).
Repair the import and restart before retrying.

The server deletes history in SQLite before saving the library. If the
history transaction fails, both the video and history remain. If the
library save fails or the server crashes between the two steps, the video
remains without its history. Retry deletion to remove the video. An Ask
request already in progress still returns its answer with the warning
`history_not_saved: source was deleted`, even if the same video ID has
since been added again.

Run these commands from the server checkout while using its Python environment.

```sh
mrl store export --out ~/mrl-export
mrl store backup --out ~/mrl-backup.sqlite3
```

Both commands use the server's data root, require an existing database
and refuse to overwrite files. Export writes private JSON files from one
snapshot. It skips domains awaiting import and reports that JSON is still
their source. If SQLite contains rows for a domain without an import
record, both import and export refuse to proceed. Backup includes committed
SQLite changes even while the server is running.

### Roll back to a JSON-based version

1. Pause writes, export to a fresh directory and check which files were written.
2. Stop the server.
3. Move `data/runtime/mrl.sqlite3` and any matching `-wal` and `-shm`
   sidecars together to a safe location outside `runtime/`.
4. Copy the exported JSON files into `data/runtime/`, keeping mode `0600`.
   Leave any skipped domain's original JSON in place.
5. Run the older version. The JSON export covers feedback and Ask history.
   Keep the database copy for other state such as jobs.

## Answer providers

Search, evaluation, and the offline benchmark need no provider key. Q&A, TLDR,
and Study Studio use the provider selected in the UI.

| Variable                          | Purpose                                                                                    |
| --------------------------------- | ------------------------------------------------------------------------------------------ |
| `OPENAI_API_KEY`                  | ChatGPT provider                                                                           |
| `OPENAI_MODEL`                    | Default ChatGPT model (`gpt-6-luna` if unset)                                              |
| `ANTHROPIC_API_KEY`               | Claude provider                                                                            |
| `ANTHROPIC_MODEL`                 | Default Claude model (`claude-haiku-5-5` if unset)                                         |
| `YT_RAG_CLAUDE_CLI_MODEL`         | Default model for the `claude_cli` provider (`haiku` if unset)                             |
| `SAKANA_API_KEY`                  | Sakana AI provider                                                                         |
| `SAKANA_MODEL`, `SAKANA_BASE_URL` | Sakana model (`fugu`) and endpoint (`https://api.sakana.ai/v1`)                            |
| `YOUTUBE_API_KEY`                 | Optional YouTube Data API metadata; without it, ingestion uses best-effort oEmbed metadata |

The UI lists selectable models per provider; Study Studio maps its Economy,
Balanced, and Quality profiles to models for each provider. Both API models
(`gpt-6-luna` and `claude-haiku-5-5`) run at medium reasoning effort, and
requests reserve 8,000 extra output tokens for it.

## Embeddings

| Variable                         | Purpose                                                                                                    |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `YT_RAG_EMBED_MODEL`             | Embedding model (default `intfloat/multilingual-e5-large`, about 2.2 GB)                                   |
| `YT_RAG_FORCE_HASH_EMBEDDINGS=1` | Skip the model and use local hashing embeddings                                                            |
| `YT_RAG_EMBED_LOCAL_PATH`        | Optional path to a previously cached model snapshot; keep `YT_RAG_EMBED_MODEL` set to its logical model ID |
| `YT_RAG_EMBED_REVISION`          | Optional model revision recorded in index metadata; a changed revision makes the saved index incompatible  |
| `HF_HUB_OFFLINE=1`               | Load model files locally without a Hugging Face download                                                   |

E5-family models get `query:` and `passage:` prefixes automatically; other
models, such as `BAAI/bge-m3`, are embedded without prefixes. Changing the model
rebuilds the transcript index once on the next start. OCR indexes are skipped
with a warning until each video is re-embedded with
`python pipelines/embed_ocr.py --video-id <id>`.

For a cached snapshot, point `YT_RAG_EMBED_LOCAL_PATH` to the model's local
directory and set `YT_RAG_EMBED_REVISION` to its revision. Use the matching
logical `YT_RAG_EMBED_MODEL` so E5 query/passage prefixes stay correct. Local
paths are not saved as model identities. Changing the revision rebuilds the
index from stored chunks; expect local embedding work on startup. OCR indexes
must also be rebuilt when their embedding space changes.

Adding a source embeds only that source's chunks and appends them to the
index. Deleting a source keeps the other sources' stored vectors. Replacing or
rechunking a source still rebuilds the whole index. To re-embed every chunk in
one pass, for example after a batch ingest or a change to passage formatting,
stop the app and run:

```bash
python pipelines/reembed_library.py --dry-run
python pipelines/reembed_library.py
```

The command refuses to run on the hashing fallback unless you pass
`--allow-hash`, so a missing model never overwrites a model-built index.

### Offline mode

```bash
YT_RAG_FORCE_HASH_EMBEDDINGS=1 python local_preview/local_api.py
```

Hashing embeddings keep the app usable without the model download, but they are
not equivalent to E5 semantic retrieval. If the model is unavailable at startup,
a saved model-built index is preserved: dense search is disabled and lexical
search keeps working. New YouTube ingestion and provider-backed answers still
need network access.

## Retrieval switches

| Variable                     | Purpose                                                                                    |
| ---------------------------- | ------------------------------------------------------------------------------------------ |
| `YT_RAG_HYBRID_PROFILE`      | `baseline_rrf` (default) or `optimized_v1`                                                 |
| `YT_RAG_RERANKER=1`          | Enable cross-encoder reranking for every request                                           |
| `YT_RAG_RERANKER_MODEL`      | Cross-encoder model override                                                               |
| `YT_RAG_AGENTIC_RETRIEVAL=1` | Enable agentic search for every request                                                    |
| `YT_RAG_FEEDBACK_TUNING=0`   | Disable feedback-based score adjustment by default (Search always disables it per request) |

Each switch can also be set per request; see the [retrieval guide](retrieval.md).

### Routed Ask evidence selection

Set these variables for library-wide Ask with `video_routing=multi_vector`.
The corresponding JSON request fields override the environment.

| Environment | Request field | Default |
| --- | --- | --- |
| `YT_RAG_EVIDENCE_SELECTION` | `evidence_selection` | `merge`. Use `cross_encoder` to score the pooled candidates. |
| `YT_RAG_RERANK_CANDIDATES` | `rerank_candidates` | `50` chunks across all sources per routing stage |
| `YT_RAG_RERANK_MIN_PER_SOURCE` | `rerank_min_per_source` | `0`. Reserve this many slots per source where chunks and slots are available. |
| `YT_RAG_RERANK_MAX_PER_SOURCE` | `rerank_max_per_source` | `none`. A positive integer caps selected chunks per source. |
| `YT_RAG_RERANK_QUERY_MODE` | `rerank_query_mode` | `raw`. Use `strip_names` to remove stored source names before scoring. |
| `YT_RAG_RERANKER_MODEL` | `reranker_model` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| `YT_RAG_RERANKER_REVISION` | `reranker_revision` | `1427fd652930e4ba29e8149678df786c240d8825` for the default model |

For a custom model such as `BAAI/bge-reranker-v2-m3`, set its 40-character
Hugging Face commit. With `HF_HUB_OFFLINE=1`, cache the selected revision's
weights, model config and tokenizer files before running Ask. Replay and Ask
prediction generation always load models offline. They need the saved
`intfloat/multilingual-e5-large` revision in the Hugging Face cache. For indexes
with no recorded revision they use the cached query encoder at
`3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3` and report the missing index revision.

## Audio ingestion

Install the optional dependencies with `python -m pip install -r requirements-audio.txt`.
The default engine, `faster_whisper`, transcribes on this machine. Its first run
may download model weights. Budget several GB of free disk space for the model
cache, or set `YT_RAG_STT_MODEL` to a compatible model directory for offline use.
The `openai` engine requires `OPENAI_API_KEY` and sends 16 kHz mono WAV chunks of
up to ten minutes to OpenAI. Choose it only for audio you are permitted to send.

| Variable | Default | Purpose |
| --- | --- | --- |
| `YT_RAG_STT_ENGINE` | `faster_whisper` | Default engine. A request can select `faster_whisper` or `openai`. |
| `YT_RAG_STT_MODEL` | `large-v3-turbo` | Local model name or directory. |
| `YT_RAG_STT_COMPUTE_TYPE` | `int8` | faster-whisper compute type. |
| `YT_RAG_STT_DEVICE` | `auto` | faster-whisper device, such as `cpu` or `cuda`. |
| `YT_RAG_STT_CPU_THREADS` | `4` | Set a positive integer so faster-whisper uses an explicit CPU thread count despite the server's `OMP_NUM_THREADS=1` setting for retrieval. |
| `YT_RAG_STT_OPENAI_MODEL` | `whisper-1` | OpenAI model supporting verbose JSON and timestamp granularities. |
| `YT_RAG_STT_WORD_TIMESTAMPS` | `1` | Use `0` to request segment timestamps only. |
| `YT_RAG_AUDIO_MAX_MB` | `500` | Maximum input size in MiB for each enclosure download or local file. |
| `YT_RAG_KEEP_AUDIO` | `1` | Keep an exact playback copy under `data/media/`. Use `0` to discard the copy after indexing. |

Keep audio when citations must replay the indexed version of a podcast.
Dynamically inserted ads can move timestamps between downloads of the same
enclosure URL. With retention disabled, RSS citations use the enclosure URL
and local-file sources have no playback URL. The app leaves the original local
file alone. YouTube audio is never downloaded.

### Speaker labels

Transcripts do not say who is talking, so summaries of episodes with several
guests can leave names out or credit the wrong person. Speaker labels separate
the voices in the audio, match a voice to a name when the evidence is strong,
and show the result to the model that writes key areas and digests. They are off
by default and change nothing until switched on.

Labels need a saved audio file and word timings, so they apply to podcasts and
local files, not YouTube captions. The voices are worked out the first time an
episode is summarized and saved beside its transcript.

1. Install `pyannote.audio` 4.2, either in the app's environment or in a separate
   one named by `YT_RAG_SPEAKER_PYTHON`. The separate environment also needs
   `numpy`.
2. Accept the conditions on the
   [model page](https://huggingface.co/pyannote/speaker-diarization-community-1),
   then download the 32 MB model. The access token is typed at a hidden prompt and
   is not saved.

   ```bash
   python -m local_preview.speakers.fetch_pyannote --out data/models/speakers/pyannote
   ```

3. Set the variables below and restart the app.

| Variable | Default | Purpose |
| --- | --- | --- |
| `YT_RAG_SPEAKER_LABELS` | `0` | Use `1` to switch speaker labels on. |
| `YT_RAG_SPEAKER_PYANNOTE_FOLDER` | none | Downloaded model folder, such as `data/models/speakers/pyannote/speaker-diarization-community-1`. Use a full path or one relative to the repository. |
| `YT_RAG_SPEAKER_DEVICE` | `cpu` | `mps` uses the GPU on Apple silicon and `cuda` an NVIDIA GPU. |
| `YT_RAG_SPEAKER_PYTHON` | the app's Python | Python program of the environment that has `pyannote.audio`. |
| `YT_RAG_SPEAKER_CPU_THREADS` | `4` | CPU threads for the model. |
| `YT_RAG_SPEAKER_TIMEOUT_MINUTES` | three times the audio length, plus 10 minutes | Longest time to separate the voices in one episode. |

On one Apple silicon Mac, `mps` took about 3.5 minutes per hour of audio and `cpu`
nearly an hour. The model runs in its own process, one episode at a time, and
needs several GB of memory. It works offline with its usage reports turned off.
The process stops at its time limit, or when the app stops. Naming adds two or
three model calls per episode, or up to nine when replies are unusable. They send the
transcript to the chosen summary provider.

A voice gets a name only when two replies name the same person (AJ Mitchell and Ajay
Mitchell count as one) and no other reply contradicts them. Both must call the evidence
strong and quote a line that is really in the transcript and fits that voice. A third
reply is asked for only when one of the first two could not name a voice that the other
did. It can add a name, or remove one by contradicting it. If that question fails, the
first two decide. A person who is introduced or called by name must be the next other
voice to talk, within three minutes, so guests introduced one after another can stay
unnamed. Other voices stay unnamed, and only named voices are credited as speakers. With
several guests, the model is told not to guess who an unnamed voice is. The result is
saved with the episode. The check cannot tell whether a quote truly points to that
person, so names can still be wrong. So can the voices, most often when people talk over
each other.

Labelled and unlabelled key areas are saved apart, so switching labels on or off
generates key areas again unless that version was saved before. With labels on, a new
title, show, audio file, word timing or speaker model also generates them again.
If labelling fails, the summary fails with the reason instead of quietly going
without labels.

## Feed subscriptions

The running server polls every feed at startup and then once an hour.
`YT_RAG_FEED_POLL_MINUTES` changes the interval, and `0` turns automatic polls
off. Manual polls are available at any setting.

| Route | Request and response |
| --- | --- |
| `GET /v1/subscriptions` | Returns `subscriptions`. |
| `POST /v1/subscriptions` | Creates a subscription from `url` and optional settings. Include `id` to update an existing subscription's settings. Returns `subscription`. |
| `DELETE /v1/subscriptions/{id}` | Returns `deleted.id`. Release history and indexed sources are retained. |
| `POST /v1/subscriptions/{id}/poll` | Accepts optional `dry_run` and returns `poll`. |
| `POST /v1/subscriptions/poll-all` | Accepts optional `dry_run` and returns `polls`, with individual feed failures reported under `error`. |
| `GET /v1/releases?since=...` | Reconciles podcast jobs and returns `releases`. An optional ISO 8601 timestamp with a timezone filters inclusively by release `updated_at`. |

Subscription settings include `kind` (`youtube` or `podcast`, inferred from
the feed URL by default), `language` (`en` by default, or `ja`),
`domain_tag` (optional display text, default `null`),
`auto_ingest` (default `false`), `title_include` and `title_exclude`
(optional regexes of up to 200 characters, without nested repetition or overlapping
repeated alternatives, matched against the first 300 title characters), and `min_duration_s` (default `600`,
`0` disables the duration filter). `auto_summarize` (default `false`, requires
`auto_ingest`) [summarizes new episodes](digest.md#new-episode-summaries) with
`summary_language` (`en` or `ja`), `summary_provider` and `summary_model`
(`null` uses the default). Changing the URL or kind requires a
new subscription. Enabling auto-ingest applies to newly discovered items
and resumes pending items when re-enabled.

Polls check ETag and Last-Modified and deduplicate by feed item ID. On the first
poll with auto-ingest enabled, older or undated releases are marked `discovered`
with reason `backlog`. Releases dated at or after subscription creation are eligible
for auto-ingest, as are newly seen releases on later polls. Each subscription
can attempt five auto-ingests per poll, including any podcast jobs still in flight.
The poll result reports `ingesting_count`. Pending items carry over
to later polls, including when the feed returns HTTP 304. Failed items are tried
again once a day for seven days after discovery, after any pending items. This
covers videos whose captions arrive late. A YouTube throttle
pauses automatic YouTube ingestion across subscriptions until the reported
`retry_at` time. Server polls queue podcast transcription in the background.
Standalone CLI polls wait for their audio jobs to finish.

Release rows contain `subscription_id`, `external_id`, `title`, `link`,
`published_at`, `source_id`, `duration_seconds`, `reason`, `discovered_at`,
`updated_at`, and `status` (`discovered`, `pending`, `ingesting`, `ingested`,
`skipped`, or `failed`). Podcast rows may have a `job_id`.
A job missing or interrupted after a restart returns to `pending` with reason
`job_lost` and a cleared `job_id`, so a subsequent poll can retry it.
The duration filter uses the last YouTube caption endpoint or
measured podcast audio duration. New short sources stay out of the library,
while existing sources are preserved. For eligible sources, the feed date is
stored as `source.published_at` when available. State lives in
`data/runtime/subscriptions.json` and `data/runtime/releases.jsonl`.

```bash
.venv/bin/python -m local_preview.subscriptions list
.venv/bin/python -m local_preview.subscriptions poll --sub ID --dry-run
.venv/bin/python -m local_preview.subscriptions poll
```

A dry run fetches and filters feed metadata without modifying local state or
starting ingestion. Use the API for a live poll while the server is running.

## Catalog

| Variable                      | Purpose                                                                                            |
| ----------------------------- | -------------------------------------------------------------------------------------------------- |
| `CONTENT_LIBRARY_CATALOG_URL` | Numeric loopback URL with port of the private catalog service, for example `http://127.0.0.1:8100` |

Without it, the Catalog page shows an unavailable state; the rest of the lab
works normally. See the [catalog browser](catalog-browser.md) for its limits.

## Evaluation dataset generator

| Variable             | Purpose              |
| -------------------- | -------------------- |
| `YT_RAG_CODEX_BIN`   | Codex CLI executable |
| `YT_RAG_CODEX_MODEL` | Codex model override |

Codex authentication uses `codex login`; provider keys are not forwarded.

## Port and local-video OCR

The server listens on `127.0.0.1:8000`. Pass another port as the first argument:

```bash
python local_preview/local_api.py 8011
```

Local-video OCR also needs `ffmpeg` and `ffprobe` on `PATH`.

## Development and tests

```bash
python -m pip install pytest
python -m pytest tests/ multilingual/tests/ -q
HF_HUB_OFFLINE=1 python -m pytest multilingual/tests/test_chunking_strategies.py -q
```

The React shell needs Node.js 20.19+ or 22.12+ (required by Vite 7). The build
writes the bundle that the Python API serves to `local_preview/web/`, and CI
checks that the committed bundle matches the source.

```bash
npm ci
npm run build:web
npx playwright install chromium
npx playwright test e2e/qa-answer-mode.spec.ts
```

Unit tests and browser fixtures do not establish live ingestion or answer
quality. For real-backend checks, see
[ingestion verification](../local_preview/README.md#ingestion-verification).

### API contract tests

Run `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/test_api_contract.py -q`
to check the routes in `tests/fixtures/api_contract/routes.json` plus session,
OPTIONS and unknown-path behavior. Each route gets a synthetic library. Bodyless
POSTs run separately. The suite checks browser rejections, status codes, nested
keys and distinct array item shapes. Added keys warn. Removed keys and changed
types fail. Nullable fields can allow both `null` and a concrete type.

The suite requires a working transport and at least one route inventory scan.
It scans `local_api.Handler` when present and `local_api.create_app().routes`
when FastAPI and the factory are available, mapping `{id}` to `<id>`.
To register FastAPI, define `create_app`, add `fastapi` to `TRANSPORTS` and
return a `send` wrapper from `_adapter` using
`TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))`.
Attach the pipeline seed as `send.seed_curation` for the summary cases.
Allow the client's own event loop thread, keep service workers disabled, and
clear client cookies between requests so omitted credentials stay absent.

For intentional changes, edit the examples in `tests/test_api_contract.py` and run
`.venv/bin/python scripts/update_api_contract.py`. The updater uses Python's
default temporary directory for synthetic state. Review additions and both fixture
diffs. Ordinary refreshes preserve nullable unions and require a distinct current
match for each baseline array shape. If restoring nullable fields would merge
variants or drop an observed row, the previous array contract stays. Use
`--allow-breaking` only after reviewing removals, type or status changes, and
any narrowing of nullable fields.

## Browser defaults

Settings stores provider/model, answer language and response length defaults in
this browser. Save and Cancel are explicit; no API key value is exposed or saved
in browser preferences. Credentials still come from local server configuration.
Defaults affect future answers only; saved report snapshots remain unchanged.

Search itself remains provider-free. The selected-passage answer flow displays a
token-budget estimate before generation. Pricing is not configured in this
initial workspace implementation: USD cost is shown as unavailable and requires
explicit acknowledgement, rather than inventing a price.
