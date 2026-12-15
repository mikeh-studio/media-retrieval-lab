# Evaluation

The lab measures retrieval, summaries and answers against labeled evidence. An
offline benchmark needs no network or keys; real evaluations use reviewed labels
on local transcripts that stay out of the repository.

## Results at a glance

| Area | Data | Result | Details |
| --- | --- | --- | --- |
| Retrieval ranking | 42 English and Japanese question forms over 7 recordings; model-judged labels | nDCG@10: dense 0.626, hybrid 0.590. Translating cross-language questions adds +0.33 for BM25. | [Development study](evaluation-development-study.md) |
| Episode key areas | 8 long-form episodes; 63 owner-reviewed key points and section boundaries | Faithfulness 0.986, weighted key-point recall 0.966, boundary F1@30s 0.553. The owner agreed with 19 of 20 audited judge decisions. | [Floors](#key-areas-ask-and-collection-floors) |
| Cross-source Ask | 12 questions spanning 2–3 videos | Answer source coverage 0.71 (baseline 0.417), answer span recall 0.53 (baseline 0.333) | [Floors](#key-areas-ask-and-collection-floors) |
| Collection summaries | 3 sets with 12 gold themes each | 3 of 3 complete; judged scores await an audit | [Floors](#key-areas-ask-and-collection-floors) |
| Answer quality | — | Method added; scores await an owner audit | [Answer quality](#answer-quality) |

Each regression floor sits below its baseline by at least twice the observed
run-to-run spread. Summary scores from an LLM judge are published only after the
owner audits a sample of its decisions. The retrieval study's labels are
model-judged and not yet human-audited.

## Saved run review

![Evaluation dashboard populated with mocked demo values](media/evaluation-review.jpg)

The screenshot uses [mocked demo data](examples/evaluation-demo.json), not measured
results; import that JSON through **Import report** to explore the populated view.

**Evaluation** opens the local run-review dashboard at `/evaluation.html`.
Import an explicitly selected JSON report to review immutable local snapshots;
opening a report never launches a model or grading job. **+ Query sets** in the
Evaluation sidebar opens the existing dataset workspace, with its browser storage
and saved runs intact. Imported reports are files under
`data/runtime/evaluation_reports/`; clearing browser storage does not delete them.

Supported imports include the public offline benchmark, the local subscription
review envelope, and API held-out reports. Real reports remain in ignored runtime
data and are not bundled with the app. The public app needs no private package.
Reports from the optional private MCP companion can also be reviewed without
installing or running that companion. Only supported review fields are retained;
unknown measurements remain unknown.

The overview separates acceptance targets, initial/final retrieval ranking,
answer/citation quality, and execution/cost. Precision, Recall, MRR and nDCG are
shown only when recorded for that report and stage. ROC-AUC needs an explicit
candidate-pool contract. Synthetic fixture metrics never fill gaps in a real run.
Semantic passage recall and citation support require reviewed labels; exact text
and timestamp checks alone do not establish relevance.

CLI API-equivalent estimates are not subscription charges or provider invoices.
Reasoning tokens are already included in output. Failed-attempt inclusion follows the recorded cost basis, and absent usage is not zero. Version deltas require compatible
corpus, dataset, criteria, model/effort, stage and cutoff metadata; missing IDs
cannot certify comparability. Two acceptance targets are separate and use the
report's recorded denominators rather than assuming every dataset is Frozen60.

Metric drilldowns expose recorded question answers, canonical citations and safe
tool summaries. Where a report lacks metric-contribution links, the UI says so
before navigation rather than inventing affected questions. Question views group recorded workflow attempts by question and version comparisons scope them to the selected workflow.

## Local API contract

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
Allow the client's own event loop thread, keep service workers disabled, and
clear client cookies between requests so omitted credentials stay absent.

For intentional changes, edit the examples in `tests/test_api_contract.py` and run
`.venv/bin/python scripts/update_api_contract.py`. The updater uses Python's
default temporary directory for synthetic state. Review additions and both fixture
diffs. Use `--allow-breaking` only after reviewing removals, type or status changes.

## Offline benchmark

```bash
python -m evals.runner \
  --dataset evals/datasets/jp_core_v1.example.jsonl \
  --config evals/configs/baseline.yaml \
  --out evals/reports/latest
```

The runner needs no network access, provider keys, or model downloads. It
compares dense, lexical, baseline hybrid, optimized hybrid, and agentic retrieval,
and writes a leaderboard, per-query results, and failures to the gitignored
`evals/reports/`.

Offline benchmark runs record `scoring_version: span_overlap_v1`, and the Evaluation dashboard shows deltas only for runs with matching, recorded scoring versions.

| Run                         | Precision@5 | Recall@5 | MRR@10 | nDCG@10 |
| --------------------------- | ----------: | -------: | -----: | ------: |
| `dense`                     |      0.2000 |   1.0000 | 0.4896 |  0.6193 |
| `lexical`                   |      0.2000 |   1.0000 | 0.9375 |  0.9539 |
| `hybrid_baseline` (default) |      0.2000 |   1.0000 | 0.7917 |  0.8452 |
| `optimized_hybrid`          |      0.2000 |   1.0000 | 1.0000 |  1.0000 |
| `agentic`                   |      0.2000 |   1.0000 | 0.9375 |  0.9539 |

These numbers come from an eight-query Japanese fixture with hand-authored dense
scores. They catch regressions in the harness and scoring; they do not show that
any strategy is better on real embedding indexes. The dataset schema, metric
definitions, and caveats are in [`evals/README.md`](../evals/README.md).

The [video-routing evaluator](../evals/video_routing/README.md) scores the
video-selection stage separately, using synthetic records whose labels stay
hidden from the router.

## Label in Search

Search compares Run A and Run B on one query. Mark each result **Relevant** or
**Not relevant**; the label is saved for that query and chunk, appears in both
columns, and updates the per-query Precision@K and nDCG@K for both runs. Both
runs skip feedback tuning, so labeling does not change the rankings being
compared. **Save to query set** adds the query to the **Saved from Search**
query set in Evaluate so it can be re-run later.

![Evaluate showing the Saved from Search query set with queries saved from Search](media/evaluate-saved-from-search.png)

![Search comparing two runs with relevance labels and per-query metrics](media/search-workbench.png)

## Evaluate page

Open **Query sets** from Evaluation (`http://127.0.0.1:8000/evaluation-workbench.html`) to:

- create, import, and export query sets
- run retrieval and label results with reason codes
- score runs with Precision@K, Recall@K, MRR, and nDCG@K
- compare runs with aggregate and per-query deltas

Query sets, labels, and run snapshots are stored in browser `localStorage`.
Labels given in Search are stored separately in `data/runtime/`, feed the
server's default feedback tuning, and are listed under **Settings → Search
feedback**.

## Draft a dataset with Codex CLI

The Query sets workbench can turn one to three indexed transcripts into a six-case
retrieval draft. Install the Codex CLI and run `codex login` first.

- Each proposal stays a draft until you approve, edit, or reject it.
- The local API runs one ephemeral Codex pass in a read-only sandbox, validates
  every cited chunk against the selected videos, and does not forward provider
  API keys.
- Finalizing creates a browser query set and a JSONL dataset under the
  gitignored `data/runtime/eval_generator/`.
- `YT_RAG_CODEX_BIN` selects a CLI executable; `YT_RAG_CODEX_MODEL` overrides
  its model.

![Evaluation dataset generator turning a reviewed draft into a query set](media/evaluation-dataset-generator-query-set.png)

## Review drafted labels

Open **Label review** from the Evaluation sidebar. Choose **Summary key
points**, an indexed video with a stored transcript, and an output language
tag such as `en` or `ja`. Drafting sends up to 150,000 characters of numbered
transcript lines. It defaults to `claude_cli` with `opus`. Set
`YT_RAG_LABEL_DRAFTER=codex_cli` to use Codex, or set
`YT_RAG_LABEL_DRAFTER_MODEL` to override the selected model. Saved provenance
records the provider, model and CLI version.

Use the excerpt and timestamp link to review each item. Approve, edit, or
reject every item before finalizing. At least one item must be accepted.
Context is tied to the transcript fingerprint captured when the draft was
created. The context endpoint reports a conflict if that transcript changes.

Drafts are saved under `data/runtime/label_drafts/drafts/`. Finalizing writes
accepted labels to `data/evaluation/labels/summary_keypoints/` as JSONL. Each row
includes the source ID, fingerprint, review decision, provenance, and onset and
span timestamps in seconds. The matching manifest records the JSONL SHA-256
and counts for each review decision. Use the manifest to identify completed
datasets.

Choose **Episode sections** to draft section boundaries and titles from numbered
transcript lines. A section is a block the show itself treats as one unit, such
as a game discussion, a team preview or a run of listener questions, so loosely
structured shows and streams get as many sections as they have. Pieces under
about 90 seconds join a neighbor, and ad reads are left out. The review form accepts title and boundary edits in seconds.
Finalized rows under `data/evaluation/labels/sections/` contain `title`, `start`
and `end` with the same source and review provenance. Sections and the
multi-source tasks default to `codex_cli` with its usual model. An explicit
`YT_RAG_LABEL_DRAFTER` applies to them too, so `claude_cli` drafts with `opus`
unless `YT_RAG_LABEL_DRAFTER_MODEL` names another model. To keep the gold
independent, use a drafter that is not the system under evaluation.

### Audit retrieval labels

Retrieval relevance labels (0 = no answer support, 1 = partial, 2 = sufficient
standalone support) are judged by models. To check them against your own
judgment, grade a stratified sample blind.

1. Export the labels to JSONL outside any tracked path (or a gitignored one),
   one object per line: `item_id` (unique), `query`, `language`, `chunk_text`,
   `model_grade` (0, 1 or 2), and optional stratum fields such as
   `language_direction` and `flagged` (boolean).
2. Draw the sample:
   `python -m evals.label_agreement sample --labels labels.jsonl --n 100 --strata language_direction,model_grade,flagged --seed 42 --out sample.jsonl`.
   Every non-empty stratum gets at least one row when `n` allows, the rest is
   allocated in proportion to stratum size, and the same input and seed always
   give the same sample. Each shuffled row carries a stratum label encoded
   as a JSON array of strings. The sampler rejects UTF-8
   JSONL over the 10 MB import limit before writing the output.
3. In **Label review**, choose **Retrieval relevance audit**, import
   `sample.jsonl`, and grade each item 0, 1 or 2 (keys `0`, `1`, `2`), with an
   optional note. The model grade, the `flagged` field and the stratum are
   withheld until you grade the query and passage. Matching copies share the
   first blind grade within and across drafts, including in one batch. Notes
   stay with each item. Omitting a note preserves that item's existing note.
   A conflicting model grade blocks carryover and finalization.
   After the reveal you may still change your grade,
   but the change is stored as `post_reveal_grade` and the report counts it only
   as `revised_after_reveal`. Finalize when every item is graded.
4. Compare: `python -m evals.label_agreement report --sample sample.jsonl --owner <finalized dataset JSONL> --out report.json`.
   `--owner` also accepts any JSON or JSONL of `{item_id, owner_grade}` rows.

The report gives exact agreement, Cohen's kappa with a seeded 95% bootstrap
interval over items, linearly weighted kappa (a 0 vs 2 miss costs twice a
one-step miss), the 3x3 confusion matrix (rows are model grades, columns are
owner grades), agreement within each model grade, and two binary views: positive
(grade >= 1) and sufficient (grade == 2), each with its own kappa. Kappa is
reported as null when chance agreement leaves it undefined, for example when
every grade in a view is the same. Both commands refuse paths inside the
repository that are tracked or not gitignored.

### Speech-to-text evaluation

In **Label review**, choose **STT reference excerpts** or **Timestamp landing**
and an indexed audio source. Each task samples up to 10 stored segments with a
configurable seed (default 42). Play the audio in the review pane. For a
reference excerpt, approve the draft if it matches the audio or edit the
transcript. For timestamp landing, approve if playback lands within a second
of the expected onset, or record the actual onset minus the sample start in
seconds. Reject unusable items. Finalization writes the accepted rows and a
digest manifest under `data/evaluation/labels/<task>/`. Reference rows retain both
the corrected text and the engine draft used to start the review.

```sh
.venv/bin/python -m evals.stt.runner \
  --references data/evaluation/labels/stt_reference/dataset_EXAMPLE.manifest.json \
  --landing data/evaluation/labels/ts_landing/dataset_EXAMPLE.manifest.json \
  --drift-pairs data/stt/paired-timelines.json \
  --jobs data/stt/jobs.json \
  --out evals/reports/stt.json
```

Supply any combination of inputs. Reference scores compare each engine draft to
the reviewed excerpt and pool edit counts by engine, model, and language.
Japanese reports character error rate because the runner does not segment
Japanese into words. Report sample sizes alongside the scores and account for
the reviewers having seen the engine draft.

For drift, supply explicit pairs of the same published content as a JSON
`pairs` array. Each pair has a `pair_id`, `language`, `caption_words`, and
`stt_words`. Each word array contains `{"word":"kite","start":1.25}` rows in
timestamp order. Use the same timeline and word segmentation for both streams.
Flatten the saved `stt_words.json` segments for the STT stream when word timing
is available. The report gives the STT-minus-caption offsets at unique shared
three-word anchors, their median, and IQR. A pair with no matching anchors
reports an unavailable median and IQR.

For real-time factor (RTF), save a `GET /v1/ingest/jobs` response before stopping
the server. RTF uses engine wall time divided by audio duration. It includes
engine startup on cold jobs and excludes queue time, downloading, and indexing.
Reused transcripts have no timing sample.

### Cross-source labels and evaluation

In **Label review**, choose **Multi-source questions** or **Collection themes**
and select 2–12 sources. Both tasks are drafted from numbered transcript
excerpts, by Codex unless `YT_RAG_LABEL_DRAFTER` selects another drafter. Finalized JSONL rows include `selected_source_ids`, source fingerprints,
and owner review provenance. Question labels include `question`, `required_facts`,
and timestamped `gold_spans` across two or more sources. Theme labels include
`title` and `source_ids` for the sources that discuss the theme.

`evals.summary.cross_source` exposes `generate_ask_prediction` and
`generate_collection_prediction`. Each takes an injected callable accepting the
request fields as keyword arguments and returning the corresponding API response
dictionary. Ask generation uses library-wide `multi_vector` routing. Collection
generation uses the label's selected sources and defaults to the question as
focus when a question label is supplied.

Use `score_ask` and `score_collection` to measure the fraction of gold sources
cited and the fraction of gold timestamp spans matched by a same-source citation
under the P1 overlap rule. Pass question gold spans to score a focused collection
on the same evidence task. Pass reviewed theme rows and an explicit `judge_llm`
to `score_collection` for `theme_recall` and `stance_source_precision`.
The judge compares theme meanings and grades each perspective against its own
cited excerpts in the context of the theme. A metric is `null` when its
denominator is empty or it requires a judge and none was supplied.

### Answer quality

`evals.summary.answer_runner` scores the text of saved Ask answers against the
same reviewed multi-source questions. It splits each answer into sentence
claims, keeps the inline `[n]` markers each sentence carries, and resolves them
against the response's own citations. One judge call per answer returns two
sets of decisions:

- **Facts.** Whether the answer conveys each of the label's `required_facts`.
  A fact the answer says is missing from the evidence is not conveyed.
- **Claims.** Each claim is graded only against the excerpts it cites:
  `supported`, `partial`, `unsupported`, or `no_claim` for text that only says
  the evidence is missing. The judge also lists which cited excerpts support it.

```bash
.venv/bin/python -m evals.summary.answer_runner judge \
  --gold data/evaluation/labels/multi_source_qa/*.jsonl \
  --predictions evals/reports/ask/predictions.jsonl \
  --out evals/reports/answer-quality/judgments.jsonl \
  --judge claude_cli --model sonnet
.venv/bin/python -m evals.summary.answer_runner report \
  --gold data/evaluation/labels/multi_source_qa/*.jsonl \
  --predictions evals/reports/ask/predictions.jsonl \
  --judgments evals/reports/answer-quality/judgments.jsonl \
  --out evals/reports/answer-quality/report
```

The standalone judge rejects an existing output path before reading predictions.
For held-out predictions, it logs each case before checking the question against
the gold label. It checks the destination again under the output lock.

New Ask predictions keep the server's `timings` and `usage` inside each row's
`prediction`. Timings are milliseconds for video routing (including query
translation), chunk retrieval, cross-encoder or enabled feedback reranking, the answer provider
call, and the whole Ask pipeline (`route_ms`, `retrieve_ms`, `rerank_ms`,
`generate_ms`, `total_ms`). Skipped stages are null. For routed cross-encoder
requests, `rerank_ms` includes one-time `strip_names` pattern preparation and
pool construction, scoring and selection for each nonempty attempt, including
scorer failures. It is null if no candidates reach the scorer. The evidence
selection trace measures scoring alone.

For HTTP Ask, `total_ms` is end-to-end server time from handling the parsed
request through grounding, synchronous per-video history persistence and
response preparation. It excludes HTTP transport and judging.

Usage sums provider-reported `input_tokens`, `output_tokens`, and
`cached_input_tokens` across translation and answer calls. Input includes
reported cache reads and writes. If no provider call ran, all three counters
are zero and `usage_source` is `none`. Otherwise, a counter is null if any call
omitted it. The source is `provider` if any token total is known and
`unavailable` if all are unknown. Each prediction's `usage` also records
`translation_calls` (provider attempts) and `translation_cache_hits` (query
cache lookups that supplied a translation for at least one current target language).

Repeat aggregates pool requests across runs. They report timing distributions
with p50/p95 (linear interpolation), token sums and means with per-counter
counts, and `usage.known_cases` for requests with any known token total,
including zero-call requests. `by_translation` gives request counts and timing
and token distributions for `with_call`, `without_call` (cached or skipped),
and `unknown` (missing or null `translation_calls`). Timings must be finite
and non-negative. Counters must be non-negative integers. Missing or null
values contribute no samples.

The runner validates all saved repeats and checks that pooled telemetry
serializes as finite JSON numbers before judging or writing results. Held-out
access is recorded before each selected prediction is checked against its gold
question, even when preflight fails.

Each gold file must sit next to its `.manifest.json`, and its SHA-256 must match.
Only approved or edited rows are scored. A prediction row binds to a label by
`label_id`, `selected_source_ids` and the exact question. Judgments record the
prediction and gold hashes, the prompt version and the exact judge input, so
`report` rejects stale judgments. `report` without `--judgments` gives only the
rates that need no judge.

For every expected behavior, Ask freezes and `check` link questions through
their declared `source_family`, the evidence in `gold_spans`, and sources
reviewed for absence in `checked_source_ids`. Links are transitive and use
source IDs plus show and channel names and IDs. A held-out question remains unseen when its
source appears only as a distractor in a dev question's drafting or Ask scope
(`selected_source_ids`). If a question has no gold spans or checked sources,
declare its `source_family`. **Unpinned splits may change** under these rules.

When adding Ask questions, run `evals.summary.answer_runner freeze` with
`--pin previous.frozen.json`, all original and new `--gold` files, and a fresh
`--out` path. Existing cases keep their splits. New questions inherit the split
of any connected pinned family, and independent families are assigned to bring
the overall dev share as close to three fifths as possible. Renaming a channel
or show in the library keeps both the frozen and current names as family aliases.
Any link between pinned dev and heldout families stops the freeze, as does a
missing case or an edit to its question or gold, including the declared
`source_family`. Each case's `reviewed_sha256` covers the original declaration
before aliases are added.
The manifest records the previous dataset hash in `pinned_from` and counts
`pinned` and `new` cases under each split in `balance`.

For a legacy manifest without review hashes, `--pin` verifies `dataset_sha256`
over the original `cases` array. It rejects any added, removed or changed field
by case ID and field name, including changes to list order. Only `split` and
`reviewed_sha256` are excluded. The recorded `source_family` is the declaration
for this comparison. Both legacy adoption and review hashes apply the same
validation defaults for omitted `answerable` and, for `abstain`, empty
`required_facts` and `gold_spans`. The new manifest marks this adoption with
`legacy_adopted: true` and includes review hashes for future freezes.

Run `.venv/bin/python -m evals.summary.answer_runner check --manifest previous.frozen.json --library LIBRARY_DIR`
to audit either format under current linking rules. Every cited or checked
source must be present in the library. The `library.json` object must list
distinct source IDs in `videos`. Missing sources invalidate the audit.
The command writes its JSON report to stdout and errors to stderr.
The JSON lists each cross-split component, its case IDs and splits, and shared
names, aliases, source IDs, show IDs or channel IDs. Exit status is 0 for clean splits,
1 for bridges and 2 for invalid inputs.

| Metric | Meaning |
| --- | --- |
| `required_fact_recall` | Required facts conveyed, pooled over answerable questions, whatever the status |
| `claim_support_rate` | Graded claims (excluding `no_claim`) fully supported by their own citations |
| `claim_partial_rate`, `claim_unsupported_rate` | The other graded claims |
| `claim_uncited_rate` | Graded claims with no resolvable citation marker |
| `citation_precision` | Resolved (claim, citation) pairs whose excerpt supports the claim |
| `false_abstention_rate` | Answerable questions returned as `insufficient_evidence` |
| `correct_abstention_rate` | Unanswerable questions returned as `insufficient_evidence` |
| `marker_resolution_rate` | Inline markers that resolve to a returned citation |
| `cited_claim_rate` | Claims that carry at least one marker |

The report breaks the rates down by status and language. `insufficient_evidence`
responses can still carry a cited partial answer, so their claims and facts are
scored too. A label is answerable unless it sets `"answerable": false`. The
current labels are all answerable, so `correct_abstention_rate` is unavailable
until unanswerable questions are reviewed. `report` writes
`judge_audit_sample.jsonl` with 20 fact and claim decisions (seed 42). Publish
judged rates only after the owner agrees with at least 0.85 of them.

## Summary evaluation

The summary evaluator measures the coverage of owner-reviewed key points, where
summaries take a reader in the transcript, and whether the cited passage supports
each claim. `score` and `report` operate on saved files and run offline.

```bash
.venv/bin/python -m evals.summary.runner report \
  --gold evals/datasets/summary_synthetic_v1.gold.jsonl \
  --manifest evals/datasets/summary_synthetic_v1.manifest.json \
  --predictions evals/fixtures/summary_synthetic_v1.predictions.jsonl \
  --out evals/reports/summary-synthetic
```

The bundled English and Japanese fixtures use invented transcripts and
hand-written predictions and judgments. Add
`--judgments evals/fixtures/summary_synthetic_v1.judgments.jsonl` and use a fresh
output directory to exercise the judged report offline.

Keep source transcripts, reviewed gold, generated predictions, judge decisions
and reports under gitignored `data/` or `evals/reports/`. A gold JSONL row
declares `"schema": "summary-gold/v1"` and contains `source_id`, `language`
(`en` or `ja`), `source_fingerprint`, `duration_s`, and `key_points`.
Optional `sections` contain `start` and `title` and can retain the reviewed
`end` from finalized Episode sections labels. When assembling gold from
finalized **Summary key points** labels, group them by source, retain the
transcript fingerprint, and map each label's `span_start` and `span_end` to
a `{start,end}` entry in `spans`. Each point retains its `id`, reviewed
`text`, `importance` from 1 to 3, and `onset` in seconds. Put the exact gold
file SHA-256 in the manifest's `sha256` field. The evaluator checks that digest
and verifies the stored transcript fingerprint before generation or judging.

Use `generate --gold … --manifest … --provider … --out predictions.jsonl`
against the stored library. The provider choices are `codex_cli`, `claude_cli`,
`chatgpt`, `claude` and `sakana`. `--model` and `--system` can identify
the run. Use `--system key_areas` to generate episode sections and score their
flattened, cited key points. Prediction rows record the model, provider, output language, cache hit
and CLI version when available. Older cache entries can lack item-level
timestamp provenance. Use `--data-dir` to select the stored library or
`--transcripts` to supply a JSON file with the same shape as the
[synthetic transcript fixture](../evals/fixtures/summary_synthetic_v1.json).

Use `judge --gold … --manifest … --predictions … --judge claude_cli --out judgments.jsonl`
to opt into semantic judging. The other judge choices are `codex_cli`,
`claude` and `chatgpt`. Each run first makes one-to-one semantic matches,
then grades faithfulness. The faithfulness window is the anchored segment plus
45 seconds on either side. A fallback timestamp uses a window centered on its
start. For a matched prediction, the window also includes the transcript lines
of the matched gold point's spans, capped at 600 seconds from the first span
start (`window_policy: anchor_plus_matched_gold_v1`). The judge checks each
substantive claim against the supplied lines. A claim missing from those lines
caps the item at partial, even if the episode states it elsewhere
(`prompt_version: strict_claims_v2`). Speaker attribution and minor
transcription variants of a name are not graded. Judgment rows bind to the
exact gold and prediction rows and record judge provenance, the window policy,
the prompt version and the excerpts used for faithfulness. Scoring rejects
judgments that mix window policies or prompt versions.

The CLI providers use existing local subscription logins. The Codex default
model is `gpt-6-luna` (`YT_RAG_CODEX_LLM_MODEL`) and the Claude default is
`sonnet` (`YT_RAG_CLAUDE_CLI_MODEL`). Set `YT_RAG_CODEX_BIN` or
`YT_RAG_CLAUDE_BIN` to override discovery. Claude Code must support
`--safe-mode` and the isolation flags used by the runner. Generation runs in
temporary working directories with a sanitized environment and a five-minute
timeout.

| Metric | Calculation |
| --- | --- |
| `anchor_resolution_rate` | Resolved anchors divided by items with known timestamp provenance. |
| `ts_hit@15s`, `ts_hit@30s`, `ts_mae_s` | Inclusive hit rates and mean absolute error between predicted start and the matched point's onset. Judgments supply the matches when present. Otherwise the timestamp proxy makes a deterministic one-to-one pairing within 30 seconds of a gold span. |
| `ts_in_span` | Share of matched pairs whose predicted start falls inside any span of the matched gold point, with inclusive bounds and no margin. Uses the same pairs as the timestamp hit rates. |
| `keypoint_span_recall@30s` | Share of gold points with any predicted start between 30 seconds before a span begins and 30 seconds after it ends. A prediction may cover multiple points for this proxy. |
| `duplicate_anchor_rate` | Resolved anchors beyond the first use of the same start/end pair, divided by resolved anchors. |
| `language_match_rate` | Share of item texts matching the gold language by Japanese or Latin script. Mixed script containing Japanese characters counts as Japanese. |
| `keypoint_recall_w`, `keypoint_precision` | Importance covered divided by total gold importance, and matched items divided by predicted items. Both require judge decisions. |
| `faithfulness_rate`, `partial_rate` | Items graded supported or partial, respectively, divided by all judged items. |
| `boundary_f1@15s`, `boundary_f1@30s` | Compare internal section start times in seconds, excluding each plan's first section. Greedily pair the closest boundaries within the tolerance, one-to-one. F1 is twice the match count divided by the total boundary count, or 1 if both counts are zero. |
| `window_diff` | Share of windows with different gold and predicted boundary counts. Use one-second bins and a window width of half the mean gold section length, rounded down and clamped to fit the timeline. |
| `pk` | Share of windows where gold and prediction disagree on whether any boundary falls in `(i, i+k]`. Uses the same one-second bins and window width as `window_diff`. Lower is better. |
| `section_coverage` | Union of predicted section time spans divided by source duration. |
| `section_count_ratio`, `section_count_off_rate` | Predicted sections divided by gold sections, pooled over sources. The off rate is the share of sources with fewer than half or more than twice the gold section count. Both are reported without a floor; they separate under- or over-splitting from misplaced boundaries. |

Results contain per-source counts and per-system micro-aggregates. Rates
with a zero denominator are unavailable. Span proximity measures timestamp
coverage. Meaning and claim support require semantic review.
Boundary metrics require gold and predicted sections. Time coverage only
requires predicted sections.

`score` writes `results.json`. `report` also writes `summary.md` and a
fixed-seed `judge_audit_sample.jsonl` containing up to 20 individual decisions.
Both commands require a fresh results path. To review a sample, open **Label
review**, choose **Judge audit**, and import that JSONL file. Mark every decision
**Agree** or **Disagree** and finalize. The manifest under
`data/evaluation/labels/judge_audit/` records the sample digest and agreement
rate. Publish judged numbers only if owner agreement on the audit sample is
at least **0.85**. The sample contains only machine decisions and their review
inputs until an owner records their judgments.

### Collection clustering sweep

This command compares collection clustering thresholds using cached key areas.

```sh
python -m evals.summary.cluster_sweep --data-dir data \
  --source-ids example-a,example-b --source-ids example-c,example-d \
  --language en --thresholds 0.80,0.85,0.88,0.90 \
  --out evals/reports/collection-clusters.json
```

The sweep loads the app's `.env` defaults and `.env.local` overrides, then
forces offline model loading. Use a local model snapshot and a fresh `--out`
path for each run. If several cached key-area entries match a
source and language, filter by cache key with `--provider` and `--model`. The
report records ranked cluster sizes, distinct-source counts, and source IDs for
every threshold, along with cache and embedding metadata.

### Summary baseline

The owner approved this baseline and its regression floors on 2026-11-19. A
later run on the same gold that scores below a floor counts as a regression.
The gold, predictions and judgments stay private. The digests identify the
exact files.

| Item | Value |
| --- | --- |
| Gold | 9 owner-reviewed sources (6 English, 3 Japanese, 10.6 hours), 71 key points (48 English, 23 Japanese). SHA-256 `70c5118f0075f9b515fef30b4ea19d3e114ecd6711293f5e371f35ef185082d2` |
| System | `codex_cli:gpt-6-luna` (codex-cli 0.166.0), 5 items per source, 45 items. Predictions SHA-256 `0e413bb4c6d5204f52c0158e7e243cb92940bc22fe5ccef4402d1d22207aa415` |
| Judge | `claude_cli:sonnet` (Claude Code 2.1.283), `anchor_plus_matched_gold_v1`, `strict_claims_v2`. Judgments SHA-256 `80b2a40f5e63361063dba8b67a4da4898f55fe281e55f6885d962b75bdf01877` |
| Judge audit | The owner agreed with 18 of 20 sampled decisions (0.90): 10 of 10 matches and 8 of 10 faithfulness grades. In both disagreements, the judge graded an item supported when some of its claims were absent from the supplied lines. The strict prompt was written in response. On the same sample it agrees with all 20 owner decisions, but that recheck is not an independent estimate. |

| Metric | Baseline | Regression floor | Goal |
| --- | ---: | ---: | ---: |
| `faithfulness_rate` | 0.556 | 0.50 | 0.90 |
| `ts_hit@30s` | 0.581 | 0.50 | 0.80 |
| `keypoint_recall_w` | 0.634 | 0.58 | — |
| `keypoint_precision` | 0.956 | 0.90 | — |
| `anchor_resolution_rate` | 0.733 | 0.70 | — |
| `ts_hit@15s` | 0.488 | — | — |
| `ts_mae_s` | 382 | — | — |
| `keypoint_span_recall@30s` | 0.606 | — | — |
| `partial_rate` | 0.422 | — | — |
| `duplicate_anchor_rate` | 0.000 | — | — |
| `language_match_rate` | 1.000 | — | — |

The floors sit a few points below the baseline. One item out of 45 moves a
rate by about 0.02, and repeated generations vary. The goals are targets, not
gates.

### Key areas, Ask and collection floors

The owner approved these regression floors on 2026-11-24. They use the same
generator and judge as the summary baseline. Key-area gold covers the same 9
sources and 71 key points, plus 120 owner-reviewed sections (gold SHA-256
`700b5aa5632b67f1b9a8ce12f3f847b41c28c4766b4e785ca5eb7d2025699f73`). Key-area
floors were set after two independent generations. Each floor sits at least
twice the run-to-run spread below the lower run. Judged floors apply after the
owner audits the matching judge sample. Until then, their baselines are not
published.

The key-area baseline is the current pipeline (`KEY_AREAS_VERSION` 3) on 8 of the
9 sources, 63 key points (gold subset SHA-256
`2b46ef26fff01698595dd2c2d54132b37dc7a46a4cfa6e3c1057ceda911e1e5c`). The
214-minute source is excluded because its generation exceeds the five-minute
provider timeout.

| Item | Value |
| --- | --- |
| Predictions | SHA-256 `0c6ab70160783d920b3c5f15f3962a1d1dc65bea199611c4524ea717bf73d53a` |
| Judgments | `claude_cli:sonnet`, `strict_claims_v2`. SHA-256 `bbc61bf6dc9c6b86782ff49e1e34e1e224a7258ae813204ce0929f5925db4966` |
| Judge audit | On 2026-11-25 the owner agreed with 19 of 20 sampled decisions (0.95): 8 of 8 matches and 11 of 12 faithfulness grades. In the one disagreement, the judge graded an item supported, but its claim described passing chatter rather than the discussion. |

| Key areas | Baseline | Regression floor |
| --- | ---: | ---: |
| `faithfulness_rate` (judged) | 0.986 | 0.95 |
| `keypoint_recall_w` (judged) | 0.966 | 0.90 |
| `ts_in_span` (judged pairing) | 0.918 | 0.80 |
| `keypoint_span_recall@30s` | 1.000 | 0.90 |
| `boundary_f1@30s` | 0.553 | 0.38 |
| `section_coverage` | 0.998 | 0.99 |
| `anchor_resolution_rate`, `language_match_rate` | 1.000 | 1.00 |

`ts_in_span` uses judge matches (`timestamp_pairing: judge`, 56 of 61 pairs). Compare it with the floor only under that pairing; the span proxy pairs points differently and gives 0.810 (51 of 63) on the same predictions.

`ts_hit@15s`, `ts_hit@30s`, `window_diff`, `pk`, `section_count_ratio` and
`section_count_off_rate` are reported without a floor. Key-area points start at
their first cited line rather than the gold onset, so `ts_in_span` replaces
`ts_hit@30s` as their timestamp gate. `keypoint_precision` has no floor. One-to-one
matching caps it at the gold point count divided by the prediction count.

Ask uses 12 cross-source questions with `video_routing: "multi_vector"` and the
default of ten chunks. One question moves a rate by about 0.08.

| Ask | Baseline | Regression floor |
| --- | ---: | ---: |
| Gold-source routing recall | 0.833 | 0.70 |
| `answer_source_coverage` | 0.417 | 0.30 |
| `answer_span_recall` | 0.333 | 0.20 |

On 2026-11-28, with the current answer prompt and [routing](retrieval.md)
defaults, the same 12 questions gave `answer_source_coverage` 0.71 and
`answer_span_recall` 0.53 (one run; runs differ by about 0.04). Most of the gain
comes from answering the covered parts of a question instead of declining it.
The baseline and floors above stay as approved until the owner re-baselines them.

Collections use three owner-labeled sets (one Japanese, two English) with 12 gold
themes each. They run at a cosine threshold of 0.85, without a focus. The
baseline below uses version 2 key areas; version 3 changes the sections supplied
to clustering, so the collections have not yet been re-run on it.

| Collections | Baseline | Regression floor |
| --- | ---: | ---: |
| Summaries with no failure and no `not_returned` theme | 3/3 | 3/3 |
| `theme_recall` (judged) | pending audit | 0.45 |
| `stance_source_precision` (judged) | pending audit | 0.75 |

Collection span recall is not gated until a focused run exists.

## Assisted labeling

`local_preview/review_agent_workflow.py` batches live `/v1/search` results,
renders reviewer prompts, builds adjudication inputs, and applies approved labels
through `/v1/feedback/search-review`. The commands are in the
[local app guide](../local_preview/README.md#assisted-labeling-workflow).

## Data quality (evidence curation)

`pipelines/curate_evidence.py` turns ingested transcript chunks into local
evidence artifacts with heuristic quality signals, topic tags, retrieval
eligibility, and a quality report. It calls no external services.

```bash
python pipelines/curate_evidence.py \
  --dataset-id demo_transcript_evidence \
  --dataset-version v1 \
  --language ja \
  --limit 200
```

Inspect the output under **Settings → Data quality** (`http://127.0.0.1:8000/evidence.html`).

## Limits

- Labels come from a single reviewer; inter-rater agreement and adjudication UI
  are not implemented.
- Answer-quality scores are unpublished until the owner audits the judge. No
  unanswerable questions are labeled, so correct abstention is not measured.
