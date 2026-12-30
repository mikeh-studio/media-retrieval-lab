import React, { useEffect, useRef, useState } from "react";
import {
  apiRequest,
  formatSeconds,
  FriendlyError,
  safeExternalUrl,
  YOUTUBE_ID_PATTERN,
} from "./lab.jsx";
import { PROVIDER_LABELS, usablePreferences } from "./settings.jsx";
import { PlayerPanel } from "./studio-controls.jsx";

const RELEASE_REASONS = {
  title_include: "Title did not match the include filter",
  title_exclude: "Title matched the exclude filter",
  invalid_video_id: "Invalid YouTube video ID",
  missing_enclosure: "Feed item has no audio enclosure",
  min_duration_s: "Shorter than the minimum duration",
  duration_unavailable: "Duration unavailable",
  already_indexed: "Already indexed",
  rate_limited: "YouTube rate limit",
  request_blocked: "YouTube blocked the request",
  ingest_failed: "Ingestion failed",
  source_missing: "Indexed source unavailable",
  backlog: "Published before subscription or undated",
  job_lost: "Audio job unavailable. Check again to retry.",
};
const HIGHLIGHT_GROUPS = [
  // On real episodes no "extends" match pointed at a related earlier claim, so
  // those points are listed without the comparison.
  [["new", "extends"], "Key points"],
  [["contradicts"], "Disagrees with prior episodes"],
];

const SUMMARIES_SHOWN = 5;
export const isActive = (summary) => summary.status === "queued" || summary.status === "running";

export async function summaryOptions(sourceLanguage) {
  const { provider, model, language } = await usablePreferences();
  return { provider, model: model || null, language: language === "match" ? sourceLanguage : language };
}

// refreshDelay(rows) returns the milliseconds until the next refresh, or null for none.
export function useRows(path, field, refreshDelay) {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [revision, setRevision] = useState(0);
  const delay = refreshDelay?.(rows) ?? null;

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    apiRequest(path).then((payload) => {
      if (!cancelled) setRows(Array.isArray(payload[field]) ? payload[field] : []);
    }).catch((failure) => {
      if (!cancelled) setError(failure);
    }).finally(() => {
      if (!cancelled) setLoading(false);
    });
    return () => { cancelled = true; };
  }, [path, field, revision]);

  useEffect(() => {
    if (loading || error || !delay) return;
    const timer = setTimeout(() => setRevision((value) => value + 1), delay);
    return () => clearTimeout(timer);
  }, [delay, rows, loading, error]);

  return { rows, loading, error, refresh: () => setRevision((value) => value + 1) };
}

function SubscriptionForm({ busy, onAdd }) {
  const [kind, setKind] = useState("youtube");
  const [autoIngest, setAutoIngest] = useState(false);
  const youtube = kind === "youtube";

  function submit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    const feed = data.get("feed").trim();
    if (!feed) return;
    onAdd({
      kind,
      url: youtube ? `https://www.youtube.com/feeds/videos.xml?channel_id=${encodeURIComponent(feed)}` : feed,
      language: data.get("language"),
      domain_tag: data.get("domain_tag").trim() || null,
      title_include: data.get("title_include") || null,
      title_exclude: data.get("title_exclude") || null,
      min_duration_s: Number(data.get("min_duration_s")),
      auto_ingest: data.has("auto_ingest"),
    }, data.has("auto_summarize")).then((added) => {
      if (!added) return;
      form.reset();
      setAutoIngest(false);
    });
  }

  return (
    <form onSubmit={submit}>
      <fieldset className="grid whats-new-form" disabled={busy}>
        <label>
          Feed type
          <select value={kind} onChange={(event) => setKind(event.target.value)}>
            <option value="youtube">YouTube</option>
            <option value="podcast">Podcast RSS</option>
          </select>
        </label>
        <label>
          {youtube ? "YouTube channel ID" : "RSS feed URL"}
          <input key={kind} name="feed" type={youtube ? "text" : "url"} required
            pattern={youtube ? "UC[A-Za-z0-9_\\-]{22}" : undefined}
            title={youtube ? "A 24-character channel ID starting with UC" : undefined} />
        </label>
        <label>
          Source language
          <select name="language">
            <option value="en">English</option>
            <option value="ja">Japanese</option>
          </select>
        </label>
        <label>Domain tag<input name="domain_tag" /></label>
        <label>Include title (regex)<input name="title_include" /></label>
        <label>Exclude title (regex)<input name="title_exclude" /></label>
        <label>Minimum duration (seconds)<input name="min_duration_s" type="number" min="0" defaultValue="600" required /></label>
        <label className="whats-new-checkbox">
          <input name="auto_ingest" type="checkbox" checked={autoIngest}
            onChange={(event) => setAutoIngest(event.target.checked)} />
          Automatically index eligible releases
        </label>
        <label className="whats-new-checkbox">
          <input name="auto_summarize" type="checkbox" disabled={!autoIngest} />
          Summarize them with my provider from Settings
        </label>
        <button className="btn" type="submit">Add subscription</button>
      </fieldset>
    </form>
  );
}

function Subscriptions({ subscriptions, refreshReleases }) {
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);
  const [notice, setNotice] = useState("");

  async function save(body, summarize, busyState, message) {
    setBusy(busyState);
    setError(null);
    setNotice("");
    try {
      const options = summarize ? await summaryOptions(body.language) : null;
      await apiRequest("/v1/subscriptions", {
        method: "POST",
        body: options ? {
          ...body, auto_summarize: true, summary_language: options.language,
          summary_provider: options.provider, summary_model: options.model,
        } : body,
      });
      subscriptions.refresh();
      setNotice(message);
      return true;
    } catch (failure) {
      setError(failure);
      return false;
    } finally {
      setBusy(null);
    }
  }

  const add = (body, summarize) => save(body, summarize, { adding: true }, "Subscription added.");

  function toggleSummaries(row) {
    if (row.auto_summarize) {
      return save({ id: row.id, auto_summarize: false }, false, { saving: true }, "Automatic summaries are off.");
    }
    return save(
      { id: row.id, language: row.language, auto_ingest: true }, true, { saving: true },
      "New episodes will be indexed and summarized while the app is running.",
    );
  }

  async function poll(id) {
    setBusy({ polling: id });
    setError(null);
    setNotice("");
    try {
      const { poll: result } = await apiRequest(`/v1/subscriptions/${encodeURIComponent(id)}/poll`, {
        method: "POST", body: {},
      });
      const retry = result.retry_at ? ` YouTube retry after ${new Date(result.retry_at).toLocaleString()}.` : "";
      setNotice(`Check complete. ${result.new_count} new, ${result.attempted_count} attempted, ${result.pending_count} pending, ${result.ingesting_count} ingesting.${retry}`);
    } catch (failure) {
      setError(failure);
    } finally {
      subscriptions.refresh();
      refreshReleases();
      setBusy(null);
    }
  }

  return (
    <section className="panel" aria-labelledby="whats-new-subscriptions">
      <h2 className="section-title" id="whats-new-subscriptions">Subscriptions</h2>
      <SubscriptionForm busy={Boolean(busy)} onAdd={add} />
      <FriendlyError error={error} />
      <p className="lab-hint" role="status">{busy?.adding ? "Adding subscription…" : busy?.polling ? "Checking for releases…" : busy?.saving ? "Saving…" : notice}</p>
      <FriendlyError error={subscriptions.error} title="Could not load subscriptions." onRetry={subscriptions.refresh} />
      {subscriptions.loading && !subscriptions.rows.length ? <p role="status">Loading subscriptions…</p> : null}
      {!subscriptions.loading && !subscriptions.error && !subscriptions.rows.length ? <p>No subscriptions yet.</p> : null}
      {subscriptions.rows.length ? (
        <ul className="whats-new-feeds">
          {subscriptions.rows.map((row) => {
            const identifier = row.kind === "youtube" ? new URL(row.url).searchParams.get("channel_id") || row.url : row.url;
            return (
              <li key={row.id}>
                <div>
                  <strong>{identifier}</strong>
                  <p className="lab-muted">
                    {[row.kind === "youtube" ? "YouTube" : "Podcast RSS", row.language === "ja" ? "Japanese" : "English",
                      row.domain_tag, row.auto_ingest ? "Auto-index on" : "Auto-index off",
                      row.auto_summarize && `Summaries on (${PROVIDER_LABELS[row.summary_provider || "chatgpt"]})`].filter(Boolean).join(" · ")}
                  </p>
                  <p className="lab-muted">
                    {[
                      row.title_include && `Include: ${row.title_include}`,
                      row.title_exclude && `Exclude: ${row.title_exclude}`,
                      row.min_duration_s > 0 && `Minimum duration: ${formatSeconds(row.min_duration_s)}`,
                    ].filter(Boolean).join(" · ")}
                  </p>
                </div>
                <span className="whats-new-actions">
                  <button className="btn secondary" type="button" onClick={() => toggleSummaries(row)} disabled={Boolean(busy)}>
                    {row.auto_summarize ? "Stop summaries" : "Summarize new episodes"}
                  </button>
                  <button className="btn secondary" type="button" onClick={() => poll(row.id)} disabled={Boolean(busy)}>
                    {busy?.polling === row.id ? "Checking…" : "Check now"}
                  </button>
                </span>
              </li>
            );
          })}
        </ul>
      ) : null}
    </section>
  );
}

function Releases({ releases, subscriptions, summaries }) {
  const [requesting, setRequesting] = useState(null);
  const [error, setError] = useState(null);

  async function summarize(row) {
    setRequesting(row.source_id);
    setError(null);
    try {
      const subscription = subscriptions.rows.find((sub) => sub.id === row.subscription_id);
      await requestSummary(row.source_id, subscription?.language || "en");
      summaries.refresh();
    } catch (failure) {
      setError(failure);
    } finally {
      setRequesting(null);
    }
  }

  const rows = [...releases.rows].sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at));
  return (
    <section className="panel" aria-labelledby="whats-new-releases">
      <h2 className="section-title" id="whats-new-releases">Releases</h2>
      <FriendlyError error={releases.error} title="Could not load releases." onRetry={releases.refresh} />
      <FriendlyError error={error} title="Could not start the summary." />
      {releases.loading && !rows.length ? <p role="status">Loading releases…</p> : null}
      {!releases.loading && !releases.error && !rows.length ? <p>No releases yet. Check a subscription to find releases.</p> : null}
      {rows.length ? (
        <div className="lab-table-wrap" role="region" aria-label="Release history" tabIndex={0}>
          <table className="lab-table">
            <thead><tr><th scope="col">Release</th><th scope="col">Status</th><th scope="col">Reason</th><th scope="col">Summary</th></tr></thead>
            <tbody>
              {rows.map((row) => {
                const link = safeExternalUrl(row.link);
                const title = row.title || row.external_id;
                const summary = row.source_id && summaries.rows.find((item) => item.source_id === row.source_id);
                return (
                  <tr key={JSON.stringify([row.subscription_id, row.external_id])}>
                    <td>{link ? <a href={link} target="_blank" rel="noreferrer">{title}</a> : title}</td>
                    <td className="whats-new-release-status">{row.status}</td>
                    <td>{RELEASE_REASONS[row.reason] || row.reason || "—"}</td>
                    <td>
                      {summary ? SUMMARY_STATUS[summary.status] : row.status === "ingested" && !summaries.error ? (
                        <button className="btn secondary" type="button" aria-label={`Summarize ${title}`}
                          disabled={Boolean(requesting) || summaries.loading} onClick={() => summarize(row)}>
                          {requesting === row.source_id ? "Starting…" : "Summarize"}
                        </button>
                      ) : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}

function dateInputValue(date) {
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${date.getFullYear()}-${month}-${day}`;
}

function defaultWindow() {
  const end = new Date();
  const start = new Date(end);
  start.setDate(start.getDate() - 6);
  return { start: dateInputValue(start), end: dateInputValue(end) };
}

export function TimestampButton({ title, start, onPlay }) {
  return (
    <button className="btn secondary" type="button" onClick={(event) => onPlay(event.currentTarget)}
      aria-label={`Play ${title} at ${formatSeconds(start)}`}>
      {formatSeconds(start)}
    </button>
  );
}

function Highlight({ claim, release, digestId, onPlay }) {
  const [rating, setRating] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const compared = claim.relation === "contradicts";
  const prior = compared ? claim.prior_passages.filter((row) => claim.prior.includes(row.passage_id)) : [];

  async function vote(value) {
    if (value === rating) return;
    setSaving(true);
    setError(null);
    try {
      await apiRequest(`/v1/digest/${encodeURIComponent(digestId)}/feedback`, {
        method: "POST", body: { item_id: claim.claim_id, rating: value },
      });
      setRating(value);
    } catch (failure) {
      setError(failure);
    } finally {
      setSaving(false);
    }
  }

  return (
    <li className="whats-new-highlight">
      <p><strong>{claim.text}</strong></p>
      {claim.reason && compared ? <p>{claim.reason}</p> : null}
      <div className="whats-new-citation">
        <span>New release: {release.title} · lines {claim.evidence_lines.join(", ")}</span>
        <TimestampButton title={release.title} start={claim.start}
          onPlay={(button) => onPlay({ id: release.source_id, title: release.title, start: claim.start }, button)} />
      </div>
      {prior.map((row) => (
        <div className="whats-new-citation" key={row.passage_id}>
          <span>Prior episode: {row.title}</span>
          <TimestampButton title={row.title} start={row.start}
            onPlay={(button) => onPlay({ id: row.source_id, title: row.title, start: row.start }, button)} />
          <blockquote>{row.text}</blockquote>
        </div>
      ))}
      <div className="whats-new-feedback">
        {[["up", "👍", "Thumbs up"], ["down", "👎", "Thumbs down"]].map(([value, icon, label]) => (
          <button type="button" className="btn secondary" key={value} aria-label={label}
            aria-pressed={rating === value} disabled={saving} onClick={() => vote(value)}>
            <span aria-hidden="true">{icon}</span>
          </button>
        ))}
        <span className="lab-muted" role="status">{saving ? "Saving…" : rating ? "Feedback saved." : ""}</span>
      </div>
      <FriendlyError error={error} title="Could not save feedback." />
    </li>
  );
}

export function DigestPlayer({ playback, onClose }) {
  const [video, setVideo] = useState(null);
  const [error, setError] = useState(null);
  const closeButton = useRef(null);
  const youtube = YOUTUBE_ID_PATTERN.test(playback.id);

  useEffect(() => { closeButton.current.focus(); }, [playback]);

  useEffect(() => {
    if (youtube) return;
    let cancelled = false;
    apiRequest("/v1/videos").then(({ videos }) => {
      if (cancelled) return;
      const source = videos.find((row) => row.video_id === playback.id);
      if (source) setVideo(source);
      else setError(new Error("This source is no longer in the library."));
    }).catch((failure) => {
      if (!cancelled) setError(failure);
    });
    return () => { cancelled = true; };
  }, [playback.id, youtube]);

  return (
    <div className="whats-new-player">
      <button ref={closeButton} className="btn secondary" type="button" onClick={onClose}>Close player</button>
      <FriendlyError error={error} title="Could not open playback." />
      {youtube || video ? (
        <PlayerPanel videoId={playback.id} title={playback.title} startSeconds={playback.start} video={video} />
      ) : !error ? <p role="status">Loading audio source…</p> : null}
    </div>
  );
}

function DigestReport({ digest }) {
  const [playback, setPlayback] = useState(null);
  const trigger = useRef(null);

  function closePlayer() {
    setPlayback(null);
    trigger.current?.focus();
  }

  function play(source, button) {
    trigger.current = button;
    setPlayback(source);
  }

  if (!digest.releases.length) return <p role="status">No indexed sources in this window.</p>;
  return (
    <div className="whats-new-results">
      {playback ? <DigestPlayer key={playback.id} playback={playback} onClose={closePlayer} /> : null}
      {digest.releases.map((release) => (
        <article className="whats-new-release" key={release.source_id}>
          <h3>{release.title}</h3>
          <p className="lab-muted">
            {[release.show, new Date(release.published_at).toLocaleDateString()].filter(Boolean).join(" · ")}
          </p>
          {release.tldr ? <p className="whats-new-gist">{release.tldr}</p> : null}
          {release.sections?.some((section) => section.title) ? (
            <details className="whats-new-outline">
              <summary>What the episode covers</summary>
              <ol>
                {release.sections.map((section) => (
                  <li key={section.start}>
                    <TimestampButton title={`${release.title}: ${section.title}`} start={section.start}
                      onPlay={(button) => play({ id: release.source_id, title: release.title, start: section.start }, button)} />
                    <div><strong>{section.title}</strong><p>{section.summary}</p></div>
                  </li>
                ))}
              </ol>
            </details>
          ) : null}
          <h4>Highlights</h4>
          {!release.highlights.length ? <p>No highlights for this release.</p> : null}
          {HIGHLIGHT_GROUPS.map(([relations, label]) => {
            const claims = release.highlights.filter((claim) => relations.includes(claim.relation));
            if (!claims.length) return null;
            return (
              <div className="whats-new-group" key={label}>
                <h5>{label}</h5>
                <ul>
                  {claims.map((claim) => <Highlight key={claim.claim_id} claim={claim} release={release}
                    digestId={digest.digest_id} onPlay={play} />)}
                </ul>
              </div>
            );
          })}
          <p className="lab-muted">Covered by prior episodes: {release.covered_count}</p>
        </article>
      ))}
    </div>
  );
}

export const SUMMARY_STATUS = { queued: "Waiting", running: "In progress", ready: "Ready", failed: "Failed" };

export async function requestSummary(sourceId, sourceLanguage) {
  await apiRequest("/v1/release-summaries", {
    method: "POST", body: { source_id: sourceId, ...await summaryOptions(sourceLanguage) },
  });
}

function EpisodeSummary({ summary, initiallyOpen, onChange }) {
  const [open, setOpen] = useState(initiallyOpen);
  const [digest, setDigest] = useState(null);
  const [error, setError] = useState(null);
  const [retrying, setRetrying] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const ready = summary.status === "ready";

  useEffect(() => {
    if (!open || !ready) return;
    let cancelled = false;
    setError(null);
    apiRequest(`/v1/digest/${encodeURIComponent(summary.digest_id)}`).then((payload) => {
      if (!cancelled) setDigest(payload.digest);
    }).catch((failure) => {
      if (!cancelled) setError(failure);
    });
    return () => { cancelled = true; };
  }, [open, ready, summary.digest_id, attempt]);

  async function retry() {
    setRetrying(true);
    setError(null);
    try {
      await requestSummary(summary.source_id, summary.language);
      onChange();
    } catch (failure) {
      setError(failure);
    } finally {
      setRetrying(false);
    }
  }

  const showing = open && ready && digest;
  return (
    <li>
      {showing ? <DigestReport digest={digest} /> : (
        <article className="whats-new-release">
          <h3>{summary.title}</h3>
          <p className="lab-muted">
            {[summary.show, summary.published_at && new Date(summary.published_at).toLocaleDateString()].filter(Boolean).join(" · ")}
          </p>
          {ready ? <p>{summary.tldr}</p> : null}
          {isActive(summary) ? <p role="status">{summary.status === "running" ? "Writing the summary…" : "Waiting to be summarized."}</p> : null}
          {summary.status === "failed" ? <p role="alert">Could not summarize this episode. {summary.error?.message}</p> : null}
        </article>
      )}
      <FriendlyError error={error} title="Could not open the summary."
        onRetry={ready ? () => setAttempt((value) => value + 1) : undefined} />
      {ready ? (
        <button className="btn secondary" type="button" aria-expanded={Boolean(showing)}
          aria-label={`${showing ? "Close" : "Read"} summary of ${summary.title}`}
          disabled={open && !digest && !error} onClick={() => setOpen(!open)}>
          {showing ? "Close summary" : open && !error ? "Opening…" : "Read summary"}
        </button>
      ) : null}
      {summary.status === "failed" ? (
        <button className="btn secondary" type="button" aria-label={`Retry summary of ${summary.title}`}
          disabled={retrying} onClick={retry}>{retrying ? "Starting…" : "Try again"}</button>
      ) : null}
    </li>
  );
}

function EpisodeSummaries({ summaries }) {
  const [showAll, setShowAll] = useState(false);
  const { rows } = summaries;
  const newest = rows.find((row) => row.status === "ready")?.source_id;
  const shown = showAll ? rows : rows.slice(0, SUMMARIES_SHOWN);
  return (
    <section className="panel" aria-labelledby="whats-new-summaries">
      <h2 className="section-title" id="whats-new-summaries">New episodes</h2>
      <FriendlyError error={summaries.error} title="Could not load summaries." onRetry={summaries.refresh} />
      {summaries.loading && !rows.length ? <p role="status">Loading summaries…</p> : null}
      {!summaries.loading && !summaries.error && !rows.length ? (
        <p>No summaries yet. Choose “Summarize new episodes” on a subscription, and each new episode will be ready to read here.</p>
      ) : null}
      {rows.length ? (
        <ul className="whats-new-summaries">
          {shown.map((row) => <EpisodeSummary key={`${row.source_id}:${row.status === "ready"}`} summary={row}
            initiallyOpen={row.source_id === newest} onChange={summaries.refresh} />)}
        </ul>
      ) : null}
      {rows.length > shown.length ? (
        <button className="btn secondary" type="button" onClick={() => setShowAll(true)}>Show {rows.length - shown.length} older</button>
      ) : null}
    </section>
  );
}

function Digest() {
  const [windowDates, setWindowDates] = useState(defaultWindow);
  const [digest, setDigest] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  async function build(event) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const start = new Date(`${windowDates.start}T00:00:00`);
    const end = new Date(`${windowDates.end}T00:00:00`);
    end.setDate(end.getDate() + 1);
    setBusy(true);
    setError(null);
    try {
      const result = await apiRequest("/v1/digest/whats-new", {
        method: "POST",
        body: { window: { start: start.toISOString(), end: end.toISOString() }, language: data.get("language") },
      });
      setDigest(result.digest);
    } catch (failure) {
      setError(failure);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel" aria-labelledby="whats-new-digest">
      <h2 className="section-title" id="whats-new-digest">Digest</h2>
      <p className="section-desc">Compare sources indexed in your library with earlier episodes. Dates use your local time zone.</p>
      <form onSubmit={build}>
        <fieldset className="grid whats-new-form" disabled={busy}>
          <label>Start date<input type="date" value={windowDates.start} required
            onChange={(event) => setWindowDates({ ...windowDates, start: event.target.value })} /></label>
          <label>End date (inclusive)<input type="date" value={windowDates.end} min={windowDates.start} required
            onChange={(event) => setWindowDates({ ...windowDates, end: event.target.value })} /></label>
          <label>
            Output language
            <select name="language">
              <option value="en">English</option>
              <option value="ja">Japanese</option>
            </select>
          </label>
          <button className="btn" type="submit">Build digest</button>
        </fieldset>
      </form>
      {busy ? <p role="status">Building digest…</p> : null}
      <FriendlyError error={error} title="Could not build digest." />
      {digest ? <DigestReport key={digest.digest_id} digest={digest} /> : null}
    </section>
  );
}

export function WhatsNewPage() {
  const subscriptions = useRows("/v1/subscriptions", "subscriptions");
  const releases = useRows("/v1/releases", "releases", (rows) => rows.some((row) =>
    row.status === "ingesting" && subscriptions.rows.some((sub) => sub.id === row.subscription_id)) ? 3000 : null);
  const summaries = useRows("/v1/release-summaries", "summaries", (rows) =>
    rows.some(isActive) ? 3000 : subscriptions.rows.some((sub) => sub.auto_summarize) ? 15000 : null);
  return (
    <div className="whats-new-page">
      <h1>What's new</h1>
      <p className="section-desc">Looking for the best clips across episodes? <a href="#/shows">Open show pages</a></p>
      <EpisodeSummaries summaries={summaries} />
      <Subscriptions subscriptions={subscriptions} refreshReleases={releases.refresh} />
      <Releases releases={releases} subscriptions={subscriptions} summaries={summaries} />
      <Digest />
    </div>
  );
}
