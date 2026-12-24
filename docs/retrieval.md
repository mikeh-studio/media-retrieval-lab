# Retrieval

Every retrieval path starts from the same evidence: chunks derived from the
canonical timestamped transcript (`full_transcript.segments`). The default
pipeline is plain hybrid search; everything else on this page is opt-in.

## Retrieval modes

| Mode | How it ranks |
| --- | --- |
| `dense` | E5 embeddings in a FAISS index (`intfloat/multilingual-e5-large` by default) |
| `lexical` | BM25. Japanese text is tokenized with fugashi morphological analysis, falling back to character bigrams |
| `hybrid` | Fuses dense and lexical rankings. The default profile is `baseline_rrf` (reciprocal-rank fusion) |

`optimized_v1` is a benchmark candidate hybrid profile that combines normalized
dense and lexical scores plus a small bonus for chunks found by both. It is not
the default. Opt in per request with `"retrieval_profile": "optimized_v1"` or
globally with `YT_RAG_HYBRID_PROFILE=optimized_v1`. Its min-max normalization
depends on the candidate pool, so rankings can shift with `candidate_k` or corpus
scope; see the [benchmark caveats](../evals/README.md#fixture-caveats).

After fusion, results are adjusted by stored relevance feedback (disable with
`YT_RAG_FEEDBACK_TUNING=0`) and diversified so one passage does not fill the list.

## Search request options

`POST /v1/search` also accepts:

| Field | Effect |
| --- | --- |
| `video_ids` | List of indexed video IDs to search (up to 500). Omit it to search the whole library; an empty list returns no results. Unknown IDs return `404`. |
| `feedback_tuning` | `false` skips the relevance-feedback adjustment for this request; omit it to use the server default. The Search workbench always sends `false`, so labels never reshape the rankings being compared. |

Both apply to plain and agentic search.

## Cross-encoder reranking

Rescores fused candidates with a multilingual cross-encoder
(`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` by default) before feedback tuning
and diversity selection.

- Per request: `"reranker": "cross_encoder"` on `/v1/search` or `/v1/ask`
- Globally: `YT_RAG_RERANKER=1`; change the model with `YT_RAG_RERANKER_MODEL`

If the model cannot be downloaded, reranking is skipped and the load error is
reported in `retrieval_details.reranker`.

## Agentic search

Agentic search is an orchestration strategy, not a fourth retrieval mode. Its
policy is deterministic and needs no provider key:

1. Choose Japanese BM25 or E5 + FAISS for the query.
2. Assess whether the results are sufficient evidence.
3. If evidence is weak, try the other search tool.
4. Call `read_context` around strong timestamp anchors in the canonical transcript.

Enable it per request with `"agentic": true` on `/v1/search` or `/v1/ask`, or
globally with `YT_RAG_AGENTIC_RETRIEVAL=1`. The full tool trace is returned in
`retrieval_details.agentic_retrieval`. If no path reaches sufficient evidence,
the strongest attempted result set is returned and the normal
insufficient-evidence answer behavior still applies.

## Video-first routing

A library-wide `/v1/ask` request with `video_routing: "multi_vector"` first
shortlists relevant videos (five unless `video_top_k` is set, plus near ties), then retrieves
chunks from them. The router builds identity (title and channel), overview, and
timestamped section vectors for each video. Router artifacts are stored
separately from the chunk index and rebuilt when video inputs change.
With `video_routing: "multi_vector"` and no `video_id`, Ask defaults to 20
chunks unless `k` or `top_k` is supplied. `k` is capped at 20 for search and
routed retrieval.

A profile samples only a few sections of a long transcript, so a topic covered
in one passage can be missed. Each video's dense score is therefore the mean of
its profile score and its chunk score: 0.7 times its best chunk's cosine plus
0.3 times its second best. Each routing result reports `profile_dense_score` and
`chunk_score`. Set `YT_RAG_VIDEO_ROUTER_SCORE=profile` to rank by profiles alone.

For a multilingual query expansion, each language variant uses the same
relevance formula before shortlisting and during fusion. The score is the
aggregated embedding cosine plus 0.25 times normalized token overlap. Translated
variants use the same weights as the original. Each candidate's
`variant_hits` includes the raw signals and the combined `relevance_score`.

Embedding scores are compressed, so the best match in an unrelated language pool
can score almost as high as a real match. Before merging, each video is scored
by how far its relevance sits above the 25th percentile of its own language pool
(`pool_score`), with raw relevance breaking ties. The median is a poor baseline
when many sources in one pool share a topic: it rises with them and hides a real
match, while a low percentile follows the pool's unrelated sources.

A pool of fewer than three videos has no percentile of its own, which happens
when a language has only one or two sources in the library. Such a pool is
scored against its sources' backgrounds instead: each source's mean relevance on
a fixed list of unrelated everyday questions
(`BACKGROUND_QUERIES` in `multilingual/video_routing.py`), written in the
language of the query that searches the pool: the pool's own language, or the
original language when translation failed. The background holds
the embedding model's bias for that language and source. The larger pools supply
the query's offset, how far their 25th percentile sits above their own sources'
backgrounds, which is added to the small pool's background so both land on the
same scale. When every pool is small, each is scored against its backgrounds
alone. Backgrounds are computed on first use, only when a small pool is routed,
and cached per source until the library changes; `background_languages` in the
routing details lists the pools scored this way. A language with no background
list, or a failed background lookup (including one whose chunk scores were
unavailable, which is retried on the next query), or a query whose own routing
lost its chunk scores, falls back to scoring the small pool
against every candidate, as does `zscore`. Add a translation of the list when
adding a language.

Set
`YT_RAG_ROUTING_POOL_NORMALIZATION` to `median` or `zscore` for the older
baselines, or to `none` to merge raw relevance scores.

In a crowded topic the right source often scores just below the cut, so up to
three more sources are routed when their score is within 0.005 of the last
routed one, to at most ten. Set `YT_RAG_ROUTING_SCORE_MARGIN` to change the
margin, or to `0` to route exactly `video_top_k` sources.

When the routed videos span several languages, chunks from each language search
are merged by rank, alternating between languages. Set
`YT_RAG_MULTILINGUAL_CHUNK_MERGE=dense` to merge by dense similarity instead.
Alternating gives a language an equal share of the `k` chunks even when its
sources only reached the shortlist as near ties. That equal share is the
default. An optional pool gap, `YT_RAG_MULTILINGUAL_POOL_GAP` (for example
`0.02`), ranks a language after the others under rank merge when its best
routed source scores more than the gap below the best language's (on the
routing's pool-relative score, before any translated-query penalty); it then
only fills the slots they leave. In bilingual development checks, the gap often
left one language with no chunks and reduced retrieval of cross-language gold
passages, so it stays off by default. The gap is in relevance units, so it applies to the
`percentile` and `median` baselines only; under `zscore` the languages stay
level. The exception is a trailing language whose evidence passed when no
leading language's did. Eval runs record the setting as `pool_gap` in their
config. When a gap is set and the shortlist already
covers the whole library, so no wider scope is left, and the gap cost the
evidence, the same chunks are merged again with every language level
(`pool_gap_lifted` on the routing stage).
`multilingual_retrieval.pool_strengths` and `trailing_languages` record the
scores and which languages were ranked last.
At the `k` cut, a tie goes to the chunk from a language whose evidence passed
the sufficiency check. After the merge, routing decides once on the chunks it
kept: each language's kept chunks are rechecked against that language's
question, retrieval mode, ranks and scores, and the kept chunks of all languages
are also judged together, so excerpts that corroborate each other across
languages count. Routing stops at a scope only if that decision passes;
otherwise it widens as for insufficient evidence. Ask's final evidence check
reuses the same decision when it answers from exactly those chunks
(`answer_grounding.evidence`), so routing and Ask never disagree.
`video_routing.stages[].sufficient_before_merge` records the check before the
merge.
Stored relevance feedback still adjusts each chunk's score. If a language search
has no dense scores (lexical mode, or a hybrid search that fell back to lexical)
or was reranked by the cross-encoder, the dense merge falls back to rank. `retrieval_details.video_routing.fusion` and
`multilingual_retrieval.fusion` report which methods ran.

```json
{
  "question": "How does fermentation timing affect the starter?",
  "video_routing": "multi_vector",
  "video_top_k": 5,
  "agentic": true
}
```

Routing details, selected video IDs, fallbacks, and latency are returned under
`retrieval_details.video_routing`. Router quality is measured separately by the
[video-routing evaluator](../evals/video_routing/README.md).

### Cross-encoder evidence selection

Set `"evidence_selection": "cross_encoder"` on a library-wide `/v1/ask` or
`/v1/answer` request with `"video_routing": "multi_vector"`. Each language search
contributes to one bounded pool. Each source gets a quota of the candidate budget
divided by the number of routed sources, rounded up, with a minimum of three.
The pool fills round-robin by each source's retrieval rank. Shortages leave
slots for other sources, and the total stays within the candidate budget. The cross-encoder
scores each chunk against the original or translated query for its language in a
single batch. Ask keeps the highest-scoring chunks up to `k` (20 by default).
Increasing `rerank_min_per_source` reserves slots in rounds across available sources.
Use `rerank_max_per_source` to cap the selected chunks per source. The usual
per-video diversity cap is bypassed, and feedback-tuning adjustments have no
effect on the rerank order. A strict cap can return fewer than `k` chunks.

`rerank_query_mode=strip_names` removes stored episode titles, show names and
channel names from the scoring query only. Matching normalizes punctuation and
Unicode. The original text is used if no name matches or if the remaining
content has fewer than four characters or falls below 30% of the original.
`raw` uses the language variant as written. Use `strip_names` to reduce
sensitivity to source framing. Cross-encoder scoring adds latency.

`retrieval_details.evidence_selection` records the effective method, checkpoint,
candidate counts per source, rerank scores, selected source IDs and latency.
`untranslated_variant` marks when chunks were scored with the original query
because a translation was missing. The evidence gate uses retrieval scores.
Each `video_routing.stages[].evidence_selection` has its own trace. If scoring fails,
Ask uses the language merge and records the error. The default `merge` path
keeps its existing response format.

Use `python -m evals.video_routing.replay --help` to measure top-ten labeled
passage hits, off-source chunks and rerank p50/p95 for reviewed Ask questions
and summary key points, using the labeled statement as the key-point query.
It accepts saved translations from Ask prediction traces
or JSONL rows with `query`, `language` and a `translations` language-to-text map.
The report counts missing translations that use the original-query fallback.
`python -m evals.summary.answer_runner predict --help` accepts the same selection
options and generates predictions for the existing `judge` and `report` commands.
Both runners copy the saved library to temporary storage before loading it.

## Grounded answers

`/v1/ask` sends the retrieved evidence to the selected provider and requires
strict JSON with numbered citations. The evidence-sufficiency gate classifies
each chunk against the language the query was tokenized in. For cross-lingual
matches it uses the normalized dense score instead of lexical overlap. When a
question lists several parts (split at commas, semicolons, "and" and "or") and
no excerpt matches the whole question, an excerpt that matches one part still
passes with reason `partial_question_support`, a warning and confidence capped
at `medium`. The
response status is `answered`, `insufficient_evidence`, or `error`, with a
`high`, `medium`, or `low` confidence level. Sampling temperature is kept at
`0.2` for models that accept it.

When the evidence covers only some parts of a question, the model answers those
parts with citations, says which parts the excerpts do not cover, adds a warning
and caps confidence at `medium`. It returns `insufficient_evidence` only when
the excerpts answer no part of the question and correct nothing in it.
Before answering, the model lists the details the question takes for granted and
marks each one `supported`, `contradicted` or `not_covered`. If one is
contradicted, the answer opens by saying which part of the question is wrong and
what the excerpts say instead. Missing evidence never counts as a contradiction,
and neither does an excerpt about a different season, episode or segment.
The model also lists the parts it answered. If that list is empty, the code sets
`insufficient_evidence`, so related facts alone never show as an answer.

Models often put one marker after several sentences ("A. B. [1]"). The code
copies it to the uncited sentences right before it on the same line, so each
sentence shows its source. It skips sentences that only say something is missing
and never adds a marker after the last cited sentence.

The sufficiency thresholds are hand-tuned and not yet measured by answer-level
evaluation.

## Caching and failure diagnostics

Lexical search reuses bounded document-token and scope-statistics caches. Keys
include ordered original text, language and tokenizer version, so edits, deletion,
rechunking and scope changes invalidate the relevant statistics. Citation metadata
is always taken from the current library rows. BM25 scoring and tie order remain
unchanged.

Scoped dense search on `IndexFlatIP` selects only the requested videos' vectors,
then ranks the entire selection before truncation to preserve full-search tie
order. Other index types retain the existing full-search path.

Retrieval `details` includes `status`, total `duration_ms`, and per-stage `dense`
and `lexical` status/timing. A failed stage reports its exception type without its
message; hybrid search can return surviving results with status `degraded`. An
empty successful search reports `no_matches`. The evaluation runner counts
`error` and `degraded` responses as failed queries while retaining their diagnostics.
These stage fields describe dense/lexical retrieval, not provider-answer success.

Synthetic parity/timing checks can be run with:

```sh
python -m evals.benchmark_lexical --help
python -m evals.benchmark_scoped_vectors --help
```

The benchmarks check ranking parity on synthetic data. Timing depends on the local
environment and does not establish real-corpus relevance or answer quality.

Agentic traces retain status, stage details and timing for every search attempt.
A successful fallback keeps an earlier failure visible as `degraded`; evaluations
inspect the complete attempt trace rather than only the selected result. Multi-language
retrieval preserves each language's diagnostics under
`multilingual_retrieval.language_details` and combines stage statuses and durations.
The cache uses the active morphological/bigram tokenizer version, including backend
changes within the same service process.
