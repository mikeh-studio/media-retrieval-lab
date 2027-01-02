# Media Retrieval Lab Benchmarks

This package provides a reproducible offline benchmark for transcript retrieval.
It runs without YouTube access, provider keys, Hugging Face downloads, or paid API
calls by using a checked-in fixture corpus.

## Run

From the repository root:

```bash
python -m evals.runner \
  --dataset evals/datasets/jp_core_v1.example.jsonl \
  --config evals/configs/baseline.yaml \
  --out evals/reports/latest
```

Outputs:

- `evals/reports/latest/results.json` - run metrics and threshold checks.
- `evals/reports/latest/leaderboard.md` - dense, lexical, hybrid, and agentic comparison.
- `evals/reports/latest/failures.md` - query execution failures and threshold failures.
- `evals/reports/latest/per_query_results.jsonl` - one row per query/run.
- `evals/reports/latest/per_query/*.jsonl` - per-run query details.

The default config runs each query 5 times per retrieval configuration and
uses the median latency to reduce timer noise on the small fixture corpus.
Generated reports are ignored by git; rerun the command to refresh them locally.

## Dataset Schema

Each JSONL row contains:

- `id`
- `language`
- `query`
- `query_type`
- `difficulty`
- `gold_evidence`
- `required_facts`
- `notes`

Gold evidence uses timestamp spans in seconds, for example
`{"video_id": "...", "start": 120, "end": 180}`. `source_id` is accepted as
an alias for `video_id`. Both timestamps must be finite, and `start` must be
less than or equal to `end`. A result from the same video matches when its
overlap with the gold span, divided by the shorter duration, meets
`span_min_overlap_ratio` in the benchmark config (default `0.5`). If `start`
equals `end`, a result matches when it contains that point, including either
endpoint. Results need timestamps to match a span.
The agentic benchmark scores the original retrieved span when a result also
includes expanded context.

Labels may include an integer `grade` and retain `legacy_chunk_index` and
`chunking_version` as provenance. Rows without timestamps fall back to exact
chunk-index matching and accept the older `chunk_index` field. If both sides
provide a chunking version, a mismatch raises an error for legacy matching.
Use `python -m evals.migrate_gold_spans --dataset IN --corpus CORPUS --out OUT`
to convert legacy labels using the corpus that defined their chunk indexes.

Video-routing `gold_chunks` refer to fixture-defined chunks and remain
chunk-indexed. Real-eval judgments also remain chunk-indexed because they are
pinned to a hashed frozen corpus.

## Metrics

- `Precision@K`: share of the top K ranks containing gold evidence.
- `gold_recall@K`: share of gold evidence found in the top K results.
- `MRR@10`: reciprocal rank of the first gold hit in the top 10.
- `nDCG@10`: rank-sensitive score for gold hits in the top 10.
- `mean_latency_ms`: average retrieval latency per query.
- `p95_latency_ms`: 95th percentile retrieval latency.
- `failed_query_count`: query executions that raised errors.

## Retrieval Change

The app still exposes the same retrieval modes: `dense`, `lexical`, and
`hybrid`. The production default for `hybrid` remains `baseline_rrf`, the
existing rank-based reciprocal-rank fusion behavior.

Agentic search is an orchestration strategy, not a fourth retrieval mode. A run
with `strategy: "agentic"` deterministically chooses BM25 or E5 + FAISS, tries
the other search tool when evidence is weak, and calls `read_context` on the
persisted raw transcript around strong timestamp anchors. Its per-query report
includes the complete tool trace and requires no provider key.

`optimized_v1` is an explicit benchmark candidate. It combines normalized dense
and lexical scores with equal weights plus a small dual-signal bonus. It is not
the default app profile. To try it locally, pass
`retrieval_profile: "optimized_v1"` to the local API request body or set
`YT_RAG_HYBRID_PROFILE=optimized_v1` before starting `local_preview/local_api.py`.

Run configs may also set `reranker: "cross_encoder"` to benchmark the opt-in
cross-encoder reranking stage. Reranking needs the model download; on offline
machines it is skipped gracefully and the run reports pass-through results
with the load error recorded in `retrieval_details.reranker`.

The weighted profile is intentionally treated as candidate evidence only. The
checked-in fixture uses deterministic, hand-authored dense scores so it is useful
for regression testing the harness, not for proving that a new default
generalizes to real embedding indexes.

The implementation is intentionally narrow:

- no ingestion format migration; existing `full_transcript.segments` is canonical
- no UI route changes
- no paid API calls
- no network dependency in the benchmark
- no replacement of the existing dense, lexical, feedback, or diversity stages
- no default production flip away from RRF

## Fixture caveats

The runner compares dense, lexical, baseline hybrid, optimized hybrid, and
agentic retrieval. On the small fixture it reports small-sample mode and
uses absolute pass/fail checks instead of claiming stable relative percentages.
Use a larger project-specific dataset before making production-quality
percentage claims.

Known scoring caveat: `optimized_v1` uses min-max normalization over the current
candidate pool. Rankings can shift if `candidate_k` or corpus scope changes, and
the lowest returned dense or lexical candidate normalizes to the same `0.0`
value used for a chunk absent from that signal.

Fixture calibration note: the hand-authored `dense_scores` in
`fixtures/jp_core_v1_corpus.json` are calibrated against the morphological
(fugashi) lexical tokenizer's BM25 score distribution. If lexical tokenization
changes, adversarial scenarios (a distractor with the top dense score that
lexical evidence must overcome, e.g. `jp_core_003`) may need recalibrating.

## Frozen Ask evaluation

Draft a batch of up to eight questions using source IDs from the local library.
Set `SOURCE_A` and `SOURCE_B` to the IDs you want to use.

```bash
.venv/bin/python -m evals.summary.answer_runner draft \
  --sources "$SOURCE_A" "$SOURCE_B" \
  --types single_source=2 comparison=1 unanswerable=1 false_premise=1 \
  --language en --drafter codex_cli --model gpt-6-luna \
  --workspace evals/reports/ask-labels
```

Use the same workspace in local preview by setting
`YT_RAG_LABEL_WORKSPACE="$PWD/evals/reports/ask-labels"` in the server's
environment. Open the Labels page on that server to review and finalize the
draft. The draft command reads the specified library and writes pending drafts
to the workspace. Negative questions list checked sources and must fit the
complete selected transcripts in the drafting budget. During review, check
that an unanswerable question has no answer in the library you plan to
evaluate and that a false premise has transcript evidence for the correction.

Combine finalized JSONL files with their sibling manifests. Add paths to older
reviewed batches to `--gold` if they belong in the frozen set.

```bash
.venv/bin/python -m evals.summary.answer_runner freeze \
  --gold evals/reports/ask-labels/evaluation/labels/multi_source_qa/*.jsonl \
  --library data/library --out evals/reports/ask.frozen.json
```

Freeze writes one private, content-hashed manifest and prints question,
language, and type counts by split. A question can connect several show or
channel families, which all travel together. The command uses a stable hash
to order families and chooses the closest feasible split to 60% dev by
question count. Abstention questions with checked sources use only the first
checked source's family. Freeze requires two nonempty splits and warns if dev
falls outside 50–70% of questions or either split is missing a language.
Legacy rows with no type appear as `untyped`.

Run Ask against the full library served on local preview. The answer runner
uses the loopback Ask endpoint and passes each question without gold evidence
or source hints. Use a fresh output directory for each configuration. Codex CLI
text runs use medium reasoning effort.

```bash
.venv/bin/python -m evals.summary.answer_runner run \
  --manifest evals/reports/ask.frozen.json --split dev --repeats 3 \
  --ask-provider codex_cli --ask-model gpt-6-luna \
  --judge codex_cli --model gpt-6-luna --out evals/reports/ask-baseline
```

Pass `--library data` to run Ask in-process against a temporary copy of the
library. This mode requires explicit `--ask-provider`, `--ask-model` and
`--top-k`. It accepts the same evidence-selection flags and cached
`--translations` as `predict`. Every repeat and the aggregate record the
effective Ask configuration, and `compare` lists the settings that differ.

Add `--answer-path search` to an in-process run to answer the way the Search page
does when every result stays selected: the quick first results merged with the
routed ones in page order, the selected-passage prompt, its output limit and no
retrieval-score gate. The question's language is detected, as on the page, and
`--video-top-k` defaults to the page's 5 instead of 3. Pass `--top-k 20` to match
the page. One difference remains: runs keep saved relevance feedback off so that
they repeat, while the page's routed search can use it. The default, `ask`, is the
Ask endpoint.

The draft command and live Ask runs use the specified providers. For offline
scoring, pass `--predictions RUN1.jsonl RUN2.jsonl RUN3.jsonl` and omit
`--judge` to score three independent exports without provider calls.
Each file must cover the selected split, and new exports use `case_id` to
disambiguate question IDs across batches. The older `judge` and `report`
commands still accept reviewed `--gold` files and legacy prediction IDs.
Heldout runs require `--split heldout --confirm-heldout` and record each case
access in the report and in `heldout-access.jsonl` in that run's output
directory. The standalone `judge` command writes an audit file beside its
judgments.

Each repeat saves predictions, scores, and any judgments and audit sample in
its own directory. The aggregate includes the dataset hash, run configuration,
and mean, min, max, and sample standard deviation of each metric overall, by
language, and by question type. Standard deviation is zero for a single
observation. The original fact and claim rates still pool their counts.
Routing precision pools unique sources from the last routed scope before any
global fallback and covers answerable questions only. The
`off_source_chunks` metric uses the returned chunks, so it captures leakage
from fallback retrieval. Non-gold routed-source counts are averaged over
questions with routing traces, with a separate average for abstention questions.
Abstention and premise correction rates include the number of questions
scored. Typed rows require a behavior judgment to count toward those rates.
Legacy unanswerable rows still use the response status for abstention.

```bash
.venv/bin/python -m evals.summary.answer_runner compare \
  evals/reports/ask-baseline/aggregate.json \
  evals/reports/ask-candidate/aggregate.json
```

The comparison requires identical hashes, splits, and question IDs. It
reports candidate minus baseline with a seeded, paired 95% bootstrap interval.
Each draw resamples questions with their whole set of repeat observations
and recomputes the pooled rates. Draws with no defined rate on either side
are omitted and the valid draw count is reported. Metrics without eligible
observations on one or both sides are marked skipped with the reason.
