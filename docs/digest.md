# What's-new digest

Open **What's new** in the local app to add feeds, check for releases, and
build a digest for a range of calendar dates in your local time zone. The
digest window selects indexed sources, including sources added outside feed
subscriptions. Open a citation's timestamp to play the source in the app.

## New-episode summaries

Choose **Summarize new episodes** on a subscription. While the app is running,
each episode it indexes from then on is summarized without a further click and
appears under **New episodes**: the gist, an outline that plays each section,
and the key points, with any that disagree with an earlier source set apart. The provider, model and
language are copied from Settings when you turn the option on, so turn it off
and on again after changing them. Each summary makes the same model calls as a
digest of one release.

Episodes indexed before the option was turned on are left alone. Choose
**Summarize** beside one in the release list to request it. A failed summary
shows its error and is retried once a day, for three attempts in all. Closing
the app mid-summary requeues it for the next start.

- `GET /v1/release-summaries` returns `summaries`, newest release first, with
  `status` (`queued`, `running`, `ready` or `failed`), `tldr`, `digest_id` and
  `error`.
- `POST /v1/release-summaries` accepts `source_id` and optional `language`,
  `provider` and `model`. It returns `202` with `summary`. An active or finished
  summary is returned unchanged, and a failed one is queued again.
- State is saved in `data/runtime/release_summaries.json`. Each finished summary
  is an ordinary saved digest.

## Show pages and topics

Choose **Open show pages** in What's new, or go to `#/shows`, to see the best
clips of one podcast or channel across its episodes. Clips are the highlights in
each episode's newest saved digest, so an episode takes part once it has been
summarized. The page lists the others with a **Summarize** button.

You decide which topics count. **Suggest topics** sends up to 100 of your newest
questions, and the names of topics you follow, to the provider chosen in Settings and shows each proposed topic with
the questions behind it, at least two for each. Nothing changes until you follow one. You can also edit,
type or remove topics. A dismissed or removed topic is not suggested again.
Questions come from Search, which saves them on this computer from this version
on, from Ask about a single episode, and from search feedback.

**Find clips for my topics** sends the highlights, the transcript around each one and
your topics to the same provider. For each summarized episode, one request reads the
clips with their transcript and proposes topics, and a second, stricter one checks each
proposal against the clip's own text. Checks go out 40 proposals at a time. If the first
request finds no topic for any clip, it is sent once more, and a request with an unusable
reply is also repeated once. An episode summarized before its transcript was tracked is
matched without the transcript. Each clip appears once, under its best topic, with a one-line
reason. Clips are ordered by relevance, then importance, then date. Highest-rated
highlights that match no topic appear under **Other highlights**. Results are saved, so
only new summaries and new or renamed topics are checked later. After an update that
changes how clips are matched, earlier results leave the page until you choose **Find
clips for my topics** again. Otherwise, episodes that fail keep their earlier results. Choosing
**Find clips for my topics** again continues with episodes not checked yet. A model can
judge the same clip differently from one run to the next, so **Check all clips again**
replaces the saved results.

Vote on a clip to overrule the model. 👎 hides it under that topic, or everywhere if it
was outside your topics. A clip that also fits another topic moves there. **Hidden by your
votes** lists each 👎 with its own undo. 👍 keeps a clip at the top, even if a later check
would drop it from its topic. Votes in What's new count as votes
outside topics. When votes on a clip disagree, the newest counts. Renaming a topic drops
its votes. Votes are not sent to the model and do not change how other clips are
picked. They belong to one summary, so they no longer hide or keep a clip after its
episode is summarized again.

- `GET /v1/topics` returns `items` and `question_count`. `POST /v1/topics`
  accepts `name` to add a topic, or `id` with `name`, `status` (`approved` or
  `dismissed`) or both. `POST /v1/topics/suggest` replaces open suggestions.
- `GET /v1/shows` lists shows. `GET /v1/shows/{id}` returns one page and
  `POST /v1/shows/{id}/match` checks its clips, all of them with `"recheck": true`. The two calls that use a model
  accept `provider`, `model` and `language`.
- `POST /v1/shows/{id}/votes` accepts `digest_id`, `claim_id`, `rating` (`up`, `down` or
  `null` to clear it) and optional `topic_id`, and returns the page. On the page,
  `vote_topic_id` says which topic a clip's `rating` belongs to.
- State is saved in `questions.json`, `topics.json`, `show_matches.json` and
  `clip_votes.json` under
  `data/runtime/`, readable only by you. To clear the questions saved from Search,
  delete `questions.json` and dismiss the open suggestions, which quote them.
  A damaged file is kept beside the new one, with `.damaged-` in its name.
- An episode that is indexed again with a different transcript loses its clips until
  it is summarized again. Shows are told apart by name, so two shows with the same
  name on one platform share a page.

## Build a digest

Build a digest from indexed sources with `POST /v1/digest/whats-new`. Send
`{"source_ids":["source_id"],"language":"en"}` or
`{"window":{"start":"2026-03-01T00:00:00Z","end":"2026-03-08T00:00:00Z"}}`.
The window includes its start and excludes its end. The request accepts the
same `provider` and `model` options as key areas, and language defaults to
`en`. The route returns `201` with `{"ok":true,"digest":{...}}`. An empty
window saves an empty digest. Browser writes use the standard browser session
and CSRF token.

The release date comes from stored publication metadata, then `ingested_at`.
For older records, the digest can use the stored transcription creation time
or recover a successful ingest timestamp from the ingest log. The digest
reports this effective date in `published_at`. A source with no usable date
is excluded from windows and prior scopes. An explicit selection of such a
source returns an input error. Equal dates are excluded from the prior scope.

Each release uses up to 12 distinct, line-cited points from key areas. When
key areas carry no importance ratings, one model call per release picks the
points worth telling and rates them 1–3. It prefers reasoning, stories and
disputed opinions over box scores, and leaves out ads and small talk. Points
without a rating otherwise use 1. A hybrid query retrieves five
results per claim and per translated variant. Translations target languages
of earlier sources and search within the corresponding earlier sources.
The classifier receives all claims and their passages in one call per release
with claims, plus a second call for any claims the first reply left out or got
wrong. Earlier source IDs and all retrieved passages are saved with the
claims, including covered claims. Passage IDs are local to a claim. A
`covered`, `extends`, or `contradicts` prediction with no resolvable passage
ID becomes `new` and is flagged as `downgraded`. A `new` prediction describes
the available retrieval evidence. Citation validity measures ID resolution
and does not measure semantic support.

Highlights rank by importance multiplied by 1.0 for `new` or `contradicts`,
or 0.6 for `extends`. The page lists `extends` points without their earlier
passages, because those matches were too loose to help on real episodes. The release also reports `covered_count` and a
`disagreements` list with the contradiction highlights. Digest quality
aggregates checked claims, downgraded claims, and the fraction of submitted
citation IDs that resolve. Repeated IDs receive credit once per claim. The
fraction is null when no citations were submitted. `usage` contains classifier
token counts if supplied by the configured generation adapter.

- `GET /v1/digest/{id}` returns the saved digest. `GET /v1/digests` lists
  summary metadata, release titles, and the number of reviewable claims.
- `POST /v1/digest/{id}/feedback` accepts
  `{"item_id":"<highlight claim_id>","rating":"up","note":"optional"}`.
  Ratings are `up` or `down`. Feedback is recorded locally.
- Digests and feedback are owner-readable and owner-writable under
  `data/runtime/digests/` and `data/runtime/digest_feedback.jsonl`.

## Review and score

In Label review, choose **Digest novelty** and select a saved digest. The
draft includes `new` and `contradicts` claims with the actual retrieved
passages and citation references. Approve a `new` claim if it is genuinely
new relative to the prior evidence. Approve a contradiction if the cited
evidence establishes an incompatible earlier assertion. Finalization retains
approvals and rejections so both count toward precision. The same task is
available through `POST /v1/labels/jobs` with
`{"task":"digest_novelty","digest_id":"<id>"}`.

Run offline scoring with `.venv/bin/python -m evals.digest.runner --digest
<saved-digest.json> --labels <finalized-labels.jsonl> --preferences
<choices.jsonl>`. Any of those files can be supplied independently. Precision
is the owner approval rate within each proposed relation. Evidence validity
uses citation resolution across all claims in the supplied digest, or the
labeled claims when only labels are supplied. Each preference row is
`{"choice":"digest"}`, `{"choice":"baseline"}`, or `{"choice":"tie"}`. Ties
count as half a win. Metrics with no observations are null.
`--self-novelty` and `--empty-library` run synthetic checks without provider
calls.
