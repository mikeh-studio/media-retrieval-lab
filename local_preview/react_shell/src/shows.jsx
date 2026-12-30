import React, { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { apiRequest, FriendlyError, navigate } from "./lab.jsx";
import {
  DigestPlayer,
  isActive,
  requestSummary,
  SUMMARY_STATUS,
  summaryOptions,
  TimestampButton,
  useRows,
} from "./whats-new.jsx";

const CLIPS_SHOWN = 5;
const EPISODES_SHOWN = 5;
const QUESTIONS_SHOWN = 3;
const QUESTIONS_SENT = 100;

// Finding clips continues when another page is opened, so its state outlives the page.
let runs = {};
const listeners = new Set();

function subscribeToRuns(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function setRun(showId, run) {
  runs = { ...runs, [showId]: run };
  listeners.forEach((listener) => listener());
}

async function findClips(showId, episodeLanguage, recheck) {
  setRun(showId, { busy: true });
  try {
    const { provider, model, language } = await summaryOptions(episodeLanguage);
    await apiRequest(`/v1/shows/${showId}/match`, { method: "POST", body: { provider, model, language, recheck } });
    setRun(showId, null);
  } catch (failure) {
    setRun(showId, { error: failure });
  }
}

function readShowId() {
  // Show IDs need no decoding. Any other address opens the list.
  return window.location.hash.match(/^#\/shows\/(show_[0-9a-f]+)$/)?.[1] || null;
}

function shortDate(value) {
  return value ? new Date(value).toLocaleDateString() : null;
}

function count(number, noun) {
  return `${number} ${noun}${number === 1 ? "" : "s"}`;
}

function Topic({ topic, busy, onSave }) {
  const [editing, setEditing] = useState(false);
  const suggested = topic.status === "suggested";
  const editButton = useRef(null);
  const cancelled = useRef(false);

  useEffect(() => {
    if (!editing && cancelled.current) editButton.current.focus();
    cancelled.current = false;
  }, [editing]);

  async function rename(event) {
    event.preventDefault();
    const name = new FormData(event.currentTarget).get("name").trim();
    if (name && await onSave({ id: topic.id, name, status: "approved" }, `Following “${name}”.`)) setEditing(false);
  }

  return (
    <li className="shows-topic">
      {editing ? (
        <form className="shows-inline" onSubmit={rename}>
          <label>Topic name<input name="name" defaultValue={topic.name} maxLength={60} required autoFocus /></label>
          <button className="btn" type="submit" disabled={busy}>{suggested ? "Save and follow" : "Save"}</button>
          <button className="btn secondary" type="button" onClick={() => { cancelled.current = true; setEditing(false); }}>Cancel</button>
        </form>
      ) : (
        <>
          <div>
            <strong>{topic.name}</strong>
            {suggested && topic.questions.length ? (
              <p className="lab-muted">
                You asked: {topic.questions.slice(0, QUESTIONS_SHOWN).map((text) => `“${text}”`).join(", ")}
                {topic.questions.length > QUESTIONS_SHOWN ? ` and ${topic.questions.length - QUESTIONS_SHOWN} more` : ""}
              </p>
            ) : null}
          </div>
          <span className="whats-new-actions">
            {suggested ? (
              <button className="btn" type="button" disabled={busy} aria-label={`Follow ${topic.name}`}
                onClick={() => onSave({ id: topic.id, status: "approved" }, `Following “${topic.name}”.`)}>Follow</button>
            ) : null}
            <button ref={editButton} className="btn secondary" type="button" disabled={busy} aria-label={`Edit ${topic.name}`}
              onClick={() => setEditing(true)}>Edit</button>
            <button className="btn secondary" type="button" disabled={busy}
              aria-label={`${suggested ? "Dismiss" : "Remove"} ${topic.name}`}
              onClick={() => onSave({ id: topic.id, status: "dismissed" },
                suggested ? `“${topic.name}” won't be suggested again.` : `Stopped following “${topic.name}”.`)}>
              {suggested ? "Dismiss" : "Remove"}
            </button>
          </span>
        </>
      )}
    </li>
  );
}

function Topics({ showId, onChange }) {
  const [topics, setTopics] = useState(null);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);
  const [notice, setNotice] = useState("");
  const heading = useRef(null);

  async function run(state, action, message) {
    setBusy(state);
    setError(null);
    setNotice("");
    try {
      const result = await action();
      setNotice(typeof message === "function" ? message(result) : message);
      return true;
    } catch (failure) {
      setError(failure);
      return false;
    } finally {
      setBusy(null);
    }
  }

  const load = async () => setTopics((await apiRequest("/v1/topics")).topics);
  useEffect(() => { run("loading", load, ""); }, []);
  useEffect(() => { setNotice(""); }, [showId]);

  const save = (body, message) => run("saving", async () => {
    await apiRequest("/v1/topics", { method: "POST", body });
    await load();
    onChange();
    // A changed topic can move or disappear, and would take the focus with it.
    if (body.id) heading.current?.focus();
  }, message);

  const suggest = () => run("suggesting", async () => {
    const { provider, model } = await summaryOptions("en");
    const result = await apiRequest("/v1/topics/suggest", { method: "POST", body: { provider, model } });
    setTopics(result.topics);
    return result.topics.items.filter((row) => row.status === "suggested").length;
  }, (found) => (found ? `${count(found, "suggestion")} to review.` : "No new topics stand out in your questions yet."));

  async function add(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const name = new FormData(form).get("name").trim();
    if (name && await save({ name }, `Following “${name}”.`)) form.reset();
  }

  const items = topics?.items || [];
  const followed = items.filter((row) => row.status === "approved");
  const suggestions = items.filter((row) => row.status === "suggested");
  const list = (rows) => (
    <ul className="shows-topics">
      {rows.map((row) => <Topic key={row.id} topic={row} busy={Boolean(busy)} onSave={save} />)}
    </ul>
  );
  return (
    <section className="panel" aria-labelledby="shows-topics">
      <h2 className="section-title" id="shows-topics" ref={heading} tabIndex={-1}>Your topics</h2>
      <p className="section-desc">Show pages group clips by the topics you follow. Suggestions come from your past searches and count only once you follow them.</p>
      {topics && !followed.length ? <p>You don't follow any topics yet.</p> : null}
      {followed.length ? list(followed) : null}
      {suggestions.length ? <><h3>Suggested from your questions</h3>{list(suggestions)}</> : null}
      <form className="shows-inline" onSubmit={add}>
        <label>Add a topic<input name="name" maxLength={60} required placeholder="Contract negotiations" /></label>
        <button className="btn secondary" type="submit" disabled={Boolean(busy)}>Add</button>
        <button className="btn" type="button" disabled={Boolean(busy) || !topics?.question_count} onClick={suggest}>Suggest topics</button>
      </form>
      {topics ? (
        <p className="lab-hint">
          {topics.question_count
            ? `Suggesting sends your ${count(Math.min(topics.question_count, QUESTIONS_SENT), "most recent question")} and the names of topics you follow to your provider from Settings.`
            : "No saved questions yet. Questions you ask on the Search page are saved on this computer and can then suggest topics."}
        </p>
      ) : null}
      <p className="lab-hint" role="status">
        {{ loading: "Loading topics…", saving: "Saving…", suggesting: "Reading your questions…" }[busy] || notice}
      </p>
      <FriendlyError error={error} />
    </section>
  );
}

function Clip({ clip, topicId, voting, onVote, onPlay }) {
  return (
    <li className="whats-new-highlight">
      <p><strong>{clip.text}</strong></p>
      {clip.reason ? <p>Why it's here: {clip.reason}</p> : null}
      <div className="whats-new-citation">
        <span>{[clip.title, shortDate(clip.published_at)].filter(Boolean).join(" · ")}</span>
        <TimestampButton title={clip.title} start={clip.start}
          onPlay={(button) => onPlay({ id: clip.source_id, title: clip.title, start: clip.start }, button)} />
      </div>
      <div className="whats-new-feedback">
        {[["up", "👍", "Keep at the top"], ["down", "👎", "Hide"]].map(([rating, icon, label]) => (
          <button type="button" className="btn secondary" key={rating} aria-label={`${label}: ${clip.text}`} title={label}
            aria-pressed={clip.rating === rating} disabled={voting}
            onClick={(event) => onVote(clip, ...(clip.rating === rating ? [clip.vote_topic_id, null] : [topicId, rating]), event.currentTarget)}>
            <span aria-hidden="true">{icon}</span>
          </button>
        ))}
      </div>
    </li>
  );
}

function ClipGroup({ title, note, clips, empty, topicId = null, ...clipProps }) {
  const [showAll, setShowAll] = useState(false);
  const shown = showAll ? clips : clips.slice(0, CLIPS_SHOWN);
  return (
    <article className="whats-new-release whats-new-group">
      <h3>{title}</h3>
      {note ? <p className="lab-muted">{note}</p> : null}
      {clips.length ? (
        <ul>{shown.map((clip) => <Clip key={`${clip.digest_id}:${clip.claim_id}`} clip={clip} topicId={topicId} {...clipProps} />)}</ul>
      ) : <p>{empty}</p>}
      {clips.length > shown.length ? (
        <button className="btn secondary" type="button" aria-label={`Show ${clips.length - shown.length} more for ${title}`}
          onClick={() => setShowAll(true)}>Show {clips.length - shown.length} more</button>
      ) : null}
    </article>
  );
}

function HiddenClips({ show, voting, onVote }) {
  if (!show.hidden_clips.length) return null;
  const names = Object.fromEntries(show.topics.map((topic) => [topic.id, topic.name]));
  return (
    <details className="whats-new-release">
      <summary>Hidden by your votes ({show.hidden_clips.length})</summary>
      <ul className="shows-topics">
        {show.hidden_clips.map((clip) => (
          <li className="shows-topic" key={`${clip.digest_id}:${clip.claim_id}:${clip.vote_topic_id}`}>
            <div>
              {clip.text}
              <p className="lab-muted">{[clip.title, names[clip.vote_topic_id]].filter(Boolean).join(" · ")}</p>
            </div>
            <button className="btn secondary" type="button" disabled={voting}
              aria-label={`Undo 👎${clip.vote_topic_id ? ` for ${names[clip.vote_topic_id]}` : ""}: ${clip.text}`}
              onClick={(event) => onVote(clip, clip.vote_topic_id, null, event.currentTarget)}>Undo 👎</button>
          </li>
        ))}
      </ul>
    </details>
  );
}

function Episodes({ show, summaries }) {
  const [showAll, setShowAll] = useState(false);
  const [requesting, setRequesting] = useState(null);
  const [error, setError] = useState(null);
  const waiting = show.episodes.filter((row) => !row.summarized);
  if (!waiting.length) return null;

  async function summarize(row) {
    setRequesting(row.source_id);
    setError(null);
    try {
      await requestSummary(row.source_id, row.language === "ja" ? "ja" : "en");
      summaries.refresh();
    } catch (failure) {
      setError(failure);
    } finally {
      setRequesting(null);
    }
  }

  const shown = showAll ? waiting : waiting.slice(0, EPISODES_SHOWN);
  return (
    <article className="whats-new-release">
      <h3>Not summarized yet</h3>
      <p className="lab-muted">Clips come from episode summaries. Summarize an episode to add its clips here.</p>
      <ul className="shows-topics">
        {shown.map((row) => {
          const summary = summaries.rows.find((item) => item.source_id === row.source_id);
          const pending = summary && isActive(summary);
          const failed = summary?.status === "failed";
          return (
            <li className="shows-topic" key={row.source_id}>
              <div>
                <strong>{row.title}</strong>
                <p className="lab-muted">
                  {[shortDate(row.published_at), pending && SUMMARY_STATUS[summary.status]].filter(Boolean).join(" · ")}
                </p>
                {failed ? <p role="alert">{summary.error?.message}</p> : null}
              </div>
              {pending ? null : (
                <button className="btn secondary" type="button" aria-label={`${failed ? "Try again" : "Summarize"}: ${row.title}`}
                  disabled={Boolean(requesting) || summaries.loading} onClick={() => summarize(row)}>
                  {requesting === row.source_id ? "Starting…" : failed ? "Try again" : "Summarize"}
                </button>
              )}
            </li>
          );
        })}
      </ul>
      {waiting.length > shown.length ? (
        <button className="btn secondary" type="button" onClick={() => setShowAll(true)}>Show {count(waiting.length - shown.length, "more episode")}</button>
      ) : null}
      <FriendlyError error={error} title="Could not start the summary." />
      <FriendlyError error={summaries.error} title="Could not check summary progress." onRetry={summaries.refresh} />
    </article>
  );
}

function voteNotice(show, clip, rating) {
  const has = (clips) => clips.some((row) => row.digest_id === clip.digest_id && row.claim_id === clip.claim_id);
  const topic = show.topics.find((row) => has(row.clips));
  const visible = topic || has(show.other_clips);
  if (rating === "up") return "Kept at the top.";
  if (rating === "down") {
    return `${visible ? `Moved to ${topic?.name || "Other highlights"}.` : "Hidden."} You can undo this under Hidden by your votes.`;
  }
  if (visible) return "Vote removed.";
  return has(show.hidden_clips)
    ? "Vote removed. Another 👎 still hides this clip."
    : "Vote removed. This clip fits none of your topics and isn't among its episode's strongest points, so it isn't shown.";
}

function Show({ showId, revision }) {
  const run = useSyncExternalStore(subscribeToRuns, () => runs[showId]);
  const [show, setShow] = useState(null);
  const [error, setError] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const [playback, setPlayback] = useState(null);
  const [voting, setVoting] = useState(false);
  const [notice, setNotice] = useState("");
  const heading = useRef(null);
  const trigger = useRef(null);
  // A page requested before a vote was saved must not replace the one that includes it.
  const votes = useRef({ changes: 0, pending: false, reload: false });
  const summaries = useRows("/v1/release-summaries", "summaries", (rows) => (rows.some(isActive) ? 3000 : null));
  const matching = Boolean(run?.busy);
  const ready = summaries.rows.filter((row) => row.status === "ready").map((row) => row.digest_id).join();
  const path = `/v1/shows/${encodeURIComponent(showId)}`;

  useEffect(() => {
    let cancelled = false;
    const { changes } = votes.current;
    setError(null);
    apiRequest(path).then((payload) => {
      if (cancelled) return;
      if (votes.current.pending) votes.current.reload = true;
      else if (votes.current.changes !== changes) setAttempt((value) => value + 1);
      else setShow(payload.show);
    }).catch((failure) => {
      if (!cancelled) setError(failure);
    });
    return () => { cancelled = true; };
  }, [path, revision, ready, attempt, matching]);

  const startFinding = (recheck) => findClips(showId, show.episodes[0]?.language === "ja" ? "ja" : "en", recheck);

  async function vote(clip, topicId, rating, button) {
    votes.current.pending = true;
    setVoting(true);
    setNotice("");
    setError(null);
    try {
      const { digest_id, claim_id } = clip;
      const payload = await apiRequest(`${path}/votes`, { method: "POST", body: { digest_id, claim_id, topic_id: topicId, rating } });
      setShow(payload.show);
      setNotice(voteNotice(payload.show, clip, rating));
    } catch (failure) {
      setError(failure);
    } finally {
      const { changes, reload } = votes.current;
      votes.current = { changes: changes + 1, pending: false, reload: false };
      if (reload) setAttempt((value) => value + 1);
      setVoting(false);
      // The button was disabled, and may have moved or left the page. Leave focus alone if it is elsewhere.
      requestAnimationFrame(() => {
        if ([null, document.body, button].includes(document.activeElement)) {
          (button.isConnected ? button : heading.current)?.focus();
        }
      });
    }
  }

  function play(source, button) {
    trigger.current = button;
    setPlayback(source);
  }

  function closePlayer() {
    setPlayback(null);
    trigger.current?.focus();
  }

  if (!show) {
    return error
      ? <FriendlyError error={error} title="Could not load this show." onRetry={() => setAttempt((value) => value + 1)} />
      : <p role="status">Loading show…</p>;
  }
  const summarized = show.episodes.filter((row) => row.summarized).length;
  return (
    <section className="panel whats-new-results" aria-labelledby="show-name">
      <div>
        <h2 className="section-title" id="show-name" ref={heading} tabIndex={-1}>{show.name}</h2>
        <p className="lab-muted">{summarized} of {count(show.episodes.length, "episode")} summarized</p>
      </div>
      {playback ? <DigestPlayer key={playback.id} playback={playback} onClose={closePlayer} /> : null}
      {show.unchecked_count ? (
        <div className="shows-inline">
          <p>{count(show.unchecked_count, "episode")} not yet checked for your topics.</p>
          <button className="btn" type="button" disabled={matching} onClick={() => startFinding(false)}>
            {matching ? "Finding clips…" : "Find clips for my topics"}
          </button>
        </div>
      ) : show.topics.length && summarized ? (
        <div>
          <button className="btn secondary" type="button" disabled={matching} onClick={() => startFinding(true)}>
            {matching ? "Checking again…" : "Check all clips again"}
          </button>
        </div>
      ) : null}
      <p className="lab-hint" role="status">{matching ? "Your provider is comparing the clips with your topics. This can take a few minutes." : notice}</p>
      <FriendlyError error={error || run?.error} title="Could not update this show." />
      {show.topics.map((topic) => (
        <ClipGroup key={topic.id} title={topic.name} clips={topic.clips} topicId={topic.id} voting={voting} onVote={vote} onPlay={play}
          empty={show.unchecked_count ? "No clips found yet." : "No clips on this topic in the summarized episodes."} />
      ))}
      {show.other_clips.length ? (
        <ClipGroup title={show.topics.length ? "Other highlights" : "Highlights"} clips={show.other_clips} voting={voting} onVote={vote} onPlay={play}
          note="Rated among the strongest points of their episodes." />
      ) : null}
      <HiddenClips show={show} voting={voting} onVote={vote} />
      <Episodes show={show} summaries={summaries} />
    </section>
  );
}

function ShowList() {
  const shows = useRows("/v1/shows", "shows");
  return (
    <section className="panel" aria-labelledby="shows-list">
      <h2 className="section-title" id="shows-list">Choose a show</h2>
      <FriendlyError error={shows.error} title="Could not load shows." onRetry={shows.refresh} />
      {shows.loading && !shows.rows.length ? <p role="status">Loading shows…</p> : null}
      {!shows.loading && !shows.error && !shows.rows.length ? <p>No shows yet. Add episodes in Library or subscribe to a feed in What's new.</p> : null}
      <ul className="shows-topics">
        {shows.rows.map((row) => (
          <li className="shows-topic" key={row.show_id}>
            <div>
              <strong>{row.name}</strong>
              <p className="lab-muted">{row.summarized_count} of {count(row.episode_count, "episode")} summarized</p>
            </div>
            <a className="btn secondary" href={`#/shows/${encodeURIComponent(row.show_id)}`} aria-label={`Open ${row.name}`}>Open</a>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function ShowsPage() {
  const [showId, setShowId] = useState(readShowId);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    const onHashChange = () => setShowId(readShowId());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  return (
    <div className="whats-new-page">
      <h1>Shows</h1>
      {showId ? (
        <>
          <p><button className="btn secondary" type="button" onClick={() => navigate("/shows")}>All shows</button></p>
          <Show key={showId} showId={showId} revision={revision} />
        </>
      ) : <ShowList />}
      <Topics showId={showId} onChange={() => setRevision((value) => value + 1)} />
    </div>
  );
}
