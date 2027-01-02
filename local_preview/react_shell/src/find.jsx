import React, { useEffect, useRef, useState } from "react";
import {
  apiRequest,
  apiStreamRequest,
  formatRange,
  safeExternalUrl,
} from "./lab.jsx";
import { SEARCH_SCOPE_HANDOFF_KEY } from "./library.jsx";
import { readPreferences, usablePreferences } from "./settings.jsx";

function initialScope() {
  try {
    const value = JSON.parse(
      sessionStorage.getItem(SEARCH_SCOPE_HANDOFF_KEY) || "null",
    );
    return value?.mode === "videos" && Array.isArray(value.videoIds)
      ? value.videoIds.map(String)
      : [];
  } catch (_) {
    return [];
  }
}
const QUERY_STORAGE_KEY = "yt_rag_workspace_find_query";
function initialQuery() {
  try {
    return sessionStorage.getItem(QUERY_STORAGE_KEY) || "";
  } catch (_) {
    return "";
  }
}
function key(row) {
  return `${row.video_id}:${row.chunk_index}`;
}
function ref(row) {
  return { video_id: row.video_id, chunk_index: row.chunk_index };
}
function resultsOf(response) {
  return Array.isArray(response?.results) ? response.results : [];
}
// Rounds up, so the figure shown stays an upper bound.
function formatCost(cost) {
  const digits = Math.max(2, 1 - Math.floor(Math.log10(cost)));
  const scale = 10 ** digits;
  return `$${(Math.ceil(cost * scale - 1e-9) / scale).toFixed(digits)}`;
}
const LANGUAGE_NAMES = { en: "English", ja: "Japanese" };
function passageDomId(id) {
  return `passage-${id.replace(/[^\w-]/g, "-")}`;
}
// A passage can also appear in another passage's surrounding transcript.
function contextDomId(parent, id) {
  return `${passageDomId(parent)}-context-${passageDomId(id)}`;
}
function plural(count, noun) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}
function range(row) {
  return formatRange(row.start_seconds ?? row.start, row.end_seconds ?? row.end);
}
// Words, or character pairs for Japanese, that hint which lines back a sentence.
function terms(text) {
  const value = String(text || "").toLowerCase();
  const pairs = (value.match(/[\u3040-\u30ff\u4e00-\u9fff]+/g) || []).flatMap(
    (part) => Array.from({ length: part.length - 1 }, (_, i) => part.slice(i, i + 2)),
  );
  return new Set([...(value.match(/[a-z0-9]{4,}/g) || []), ...pairs]);
}
const EXCERPT_LENGTH = 240;
// The part of a passage that shares the most words with the sentences citing it.
function excerpt(text, sentences) {
  const value = String(text || "").trim();
  if (value.length <= EXCERPT_LENGTH) return value;
  const wanted = [...terms(sentences)];
  let best = 0;
  let bestScore = 0;
  for (let start = 0; start < value.length - EXCERPT_LENGTH / 2; start += 20) {
    const part = value.slice(start, start + EXCERPT_LENGTH).toLowerCase();
    const score = wanted.filter((term) => part.includes(term)).length;
    if (score > bestScore) [best, bestScore] = [start, score];
  }
  // Start and end on a word where the text has spaces.
  const from = best && value.slice(best - 1, best + 30).search(/\s/);
  const start = from > 0 ? best + from : best;
  let end = Math.min(value.length, start + EXCERPT_LENGTH);
  const space = value.lastIndexOf(" ", end);
  if (end < value.length && space > end - 30) end = space;
  return `${start ? "…" : ""}${value.slice(start, end).trim()}${end < value.length ? "…" : ""}`;
}

export function FindWorkspace() {
  const [videos, setVideos] = useState([]);
  const [scope, setScope] = useState(initialScope);
  const [query, setQuery] = useState(initialQuery);
  const [picker, setPicker] = useState(false);
  const [filter, setFilter] = useState("");
  const [run, setRun] = useState({
    mode: "hybrid",
    profile: "baseline_rrf",
    reranker: "none",
    k: 5,
    acrossLanguages: true,
  });
  const [improvement, setImprovement] = useState(null);
  const [draft, setDraft] = useState(null);
  const [rows, setRows] = useState([]);
  const [selected, setSelected] = useState([]);
  const [snapshot, setSnapshot] = useState(null);
  const [contexts, setContexts] = useState({});
  const [expandedContexts, setExpandedContexts] = useState({});
  const [estimate, setEstimate] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [ack, setAck] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [active, setActive] = useState("");
  // revision changes with the search itself; action with anything done to it.
  const revision = useRef(0);
  const action = useRef(0);
  const touched = useRef(false);
  const estimateRef = useRef(null);
  const answerRef = useRef(null);
  const citationRef = useRef(null);
  const removed = useRef(new Set());
  useEffect(() => {
    (answer
      ? answerRef.current
      : estimate
        ? estimateRef.current
        : null
    )?.scrollIntoView({ block: "nearest" });
  }, [estimate, answer]);
  useEffect(() => {
    let live = true;
    apiRequest("/v1/videos")
      .then((p) => {
        if (live) setVideos(Array.isArray(p?.videos) ? p.videos : []);
      })
      .catch(() => {});
    return () => {
      live = false;
      revision.current += 1;
      action.current += 1;
    };
  }, []);
  function invalidate(clearRows = true) {
    revision.current += 1;
    action.current += 1;
    touched.current = false;
    setImprovement(null);
    setDraft(null);
    setSnapshot(null);
    setEstimate(null);
    setAnswer(null);
    setAck(false);
    setError("");
    setLoading(false);
    if (clearRows) {
      removed.current.clear();
      setRows([]);
      setSelected([]);
      setContexts({});
      setExpandedContexts({});
    }
  }
  useEffect(() => {
    function preferencesChanged(event) {
      if (event.key === "youtube-rag-workspace-preferences-v1") {
        action.current += 1;
        setLoading(false);
        setDraft(null);
        setEstimate(null);
        setAnswer(null);
        setAck(false);
      }
    }
    window.addEventListener("storage", preferencesChanged);
    return () => window.removeEventListener("storage", preferencesChanged);
  }, []);
  function changeScope(next) {
    invalidate();
    setScope(next);
    try {
      sessionStorage.setItem(
        SEARCH_SCOPE_HANDOFF_KEY,
        JSON.stringify({ mode: "videos", videoIds: next, at: Date.now() }),
      );
    } catch (_) {}
  }
  function snapshotFor(config, found, first) {
    return apiRequest("/v1/evidence/snapshots", {
      method: "POST",
      body: {
        query: config.query,
        video_ids: scope.length
          ? scope
          : videos.map((v) => String(v.video_id)),
        config,
        passages: found.map(ref),
        first_passages: first?.map(ref),
      },
    });
  }
  function show(snap) {
    const passages = snap.passages || [];
    setSnapshot(snap);
    setRows(passages);
    setSelected(passages.map(key));
    setActive(passages.length ? key(passages[0]) : "");
  }
  // Adds passages below the ones already shown. New ones start selected, unless
  // the reader removed them from surrounding transcript; earlier choices stay.
  function addPassages(snap, shown) {
    const before = new Set(shown.map(key));
    const added = snap.passages.map(key).filter((id) => !before.has(id) && !removed.current.has(id));
    setSnapshot(snap);
    setRows(snap.passages);
    setSelected((prev) => [...new Set([...prev, ...added])]);
    setActive((prev) => prev || key(snap.passages[0]));
  }
  async function search(e) {
    e.preventDefault();
    if (!query.trim()) return;
    invalidate();
    const rev = revision.current;
    setLoading(true);
    const body = {
      query: query.trim(),
      video_ids: scope.length ? scope : undefined,
      retrieval_mode: run.mode,
      retrieval_profile: run.mode === "hybrid" ? run.profile : undefined,
      reranker: run.reranker,
      k: Number(run.k),
      feedback_tuning: false,
    };
    let shown = [];
    try {
      const response = await apiRequest("/v1/search", { method: "POST", body });
      if (rev !== revision.current) return;
      const found = resultsOf(response);
      if (response?.retrieval_details?.reranker?.error)
        setError(
          `Search degraded: ${response.retrieval_details.reranker.error}`,
        );
      if (found.length) {
        const snap = await snapshotFor(body, found);
        if (rev !== revision.current) return;
        shown = snap.passages || [];
        show(snap);
      }
    } catch (err) {
      if (rev === revision.current) setError(err?.message || String(err));
      return;
    } finally {
      if (rev === revision.current) setLoading(false);
    }
    if (run.acrossLanguages) await improve(body, rev, shown);
  }
  async function improve(first, rev, shown) {
    setImprovement({ note: "Looking for more passages in every language…" });
    try {
      const { provider, model } = await usablePreferences();
      if (rev !== revision.current) return;
      const body = {
        ...first,
        video_routing: "multi_vector",
        k: 20,
        provider,
        model: model || undefined,
      };
      const response = await apiRequest("/v1/search", { method: "POST", body });
      if (rev !== revision.current) return;
      const expansion =
        response?.retrieval_details?.video_routing?.query_expansion;
      // Without a translation, matches in another language are mostly noise.
      const failed = Boolean(expansion?.error);
      const found = resultsOf(response).filter(
        (row) => !failed || row.language === expansion.query_language,
      );
      const before = new Set(shown.map(key));
      const count = found.filter((row) => !before.has(key(row))).length;
      const note = failed
        ? `Couldn't translate your question, so only ${LANGUAGE_NAMES[expansion.query_language] || "same-language"} passages were added.`
        : count
          ? `Added ${plural(count, "passage")}.`
          : "No more passages found.";
      if (!count) {
        setImprovement({
          note: failed ? "Couldn't translate your question. Showing the first results." : note,
        });
        return;
      }
      const snap = await snapshotFor(body, found, shown);
      if (rev !== revision.current) return;
      if (touched.current) {
        setImprovement({
          note: failed
            ? "Couldn't translate your question. More passages in its language are ready."
            : "More passages are ready.",
          ready: { snap, note, shown, count },
        });
        return;
      }
      addPassages(snap, shown);
      setImprovement({ note });
    } catch (_) {
      if (rev === revision.current)
        setImprovement({
          note: "Couldn't look for more passages. Showing the first results.",
        });
    }
  }
  function showMore() {
    const { snap, note, shown } = improvement.ready;
    action.current += 1;
    setLoading(false);
    setDraft(null);
    setEstimate(null);
    setAnswer(null);
    setAck(false);
    setError("");
    addPassages(snap, shown);
    setImprovement({ note });
  }
  function toggle(row) {
    action.current += 1;
    touched.current = true;
    setLoading(false);
    setDraft(null);
    setEstimate(null);
    setAnswer(null);
    setAck(false);
    if (selected.includes(key(row))) removed.current.add(key(row));
    else removed.current.delete(key(row));
    setSelected((prev) =>
      prev.includes(key(row))
        ? prev.filter((x) => x !== key(row))
        : [...prev, key(row)],
    );
  }
  async function context(row) {
    const id = key(row);
    touched.current = true;
    if (expandedContexts[id]) {
      setExpandedContexts((prev) => ({ ...prev, [id]: false }));
      return;
    }
    if (contexts[id]) {
      setExpandedContexts((prev) => ({ ...prev, [id]: true }));
      return;
    }
    const passage = snapshot?.passages?.find((p) => key(p) === id);
    if (!passage) {
      setError("Refresh search to read surrounding transcript.");
      return;
    }
    const rev = revision.current;
    try {
      const data = await apiRequest("/v1/evidence/context", {
        method: "POST",
        body: { snapshot_id: snapshot.snapshot_id, passage_id: passage.id },
      });
      if (rev === revision.current) {
        setContexts((prev) => ({
          ...prev,
          [id]: (data.passages || []).filter((p) => key(p) !== id),
        }));
        setExpandedContexts((prev) => ({ ...prev, [id]: true }));
      }
    } catch (err) {
      if (rev === revision.current) setError(err?.message || String(err));
    }
  }
  async function reviewEstimate() {
    const act = ++action.current;
    touched.current = true;
    const prefsVersion = JSON.stringify(readPreferences());
    setLoading(true);
    setError("");
    setDraft(null);
    setEstimate(null);
    setAnswer(null);
    setAck(false);
    try {
      const all = [...rows, ...Object.values(contexts).flatMap((x) => x || [])];
      const chosen = all.filter(
        (r, i) =>
          selected.includes(key(r)) &&
          all.findIndex((v) => key(v) === key(r)) === i,
      );
      const snap = await apiRequest("/v1/evidence/snapshots", {
        method: "POST",
        body: {
          query: query.trim(),
          video_ids: scope.length
            ? scope
            : videos.map((v) => String(v.video_id)),
          config: {
            retrieval_mode: run.mode,
            retrieval_profile: run.profile,
            reranker: run.reranker,
            k: Number(run.k),
          },
          passages: chosen.map(ref),
        },
      });
      if (act !== action.current) return;
      const ids = (snap.passages || []).map((p) => p.id);
      const prefs = await usablePreferences();
      if (act !== action.current) return;
      const settings = {
        provider: prefs.provider,
        model: prefs.model || undefined,
        max_output_tokens: Number(prefs.max_output_tokens),
        answer_language:
          prefs.language === "match" ? undefined : prefs.language,
      };
      const data = await apiRequest("/v1/evidence/estimate", {
        method: "POST",
        body: { snapshot_id: snap.snapshot_id, passage_ids: ids, ...settings },
      });
      if (
        act !== action.current ||
        prefsVersion !== JSON.stringify(readPreferences())
      )
        return;
      setEstimate({ ...data, snapshot: snap, ids, settings, prefsVersion });
    } catch (err) {
      if (act === action.current) setError(err?.message || String(err));
    } finally {
      if (act === action.current) setLoading(false);
    }
  }
  async function generate() {
    if (!estimate || (estimate.estimated_cost == null && !ack)) return;
    if (estimate.prefsVersion !== JSON.stringify(readPreferences())) {
      setEstimate(null);
      setAck(false);
      setError("Answer defaults changed. Review the estimate again.");
      return;
    }
    const act = ++action.current;
    const current = () =>
      act === action.current &&
      estimate.prefsVersion === JSON.stringify(readPreferences());
    setLoading(true);
    setError("");
    setAnswer(null);
    setDraft("");
    try {
      const result = await apiStreamRequest("/v1/evidence/answer", {
        body: {
          snapshot_id: estimate.snapshot.snapshot_id,
          passage_ids: estimate.ids,
          estimate_id: estimate.estimate_id,
          cost_acknowledged: ack,
          ...estimate.settings,
          stream: true,
        },
        onDelta: (text) => {
          if (current()) setDraft((prev) => (prev || "") + text);
        },
      });
      if (current()) setAnswer(result);
    } catch (err) {
      if (act === action.current) setError(err?.message || String(err));
    } finally {
      if (act === action.current) {
        setDraft(null);
        setLoading(false);
      }
    }
  }
  const title = (row) =>
    row.video_title ||
    videos.find((v) => String(v.video_id) === String(row.video_id))?.title ||
    row.video_id;
  const numberOf = (id) => rows.findIndex((row) => key(row) === id) + 1;
  // Opens the passage's surrounding transcript first when it sits in there.
  function readPassage(id) {
    const parent = numberOf(id)
      ? null
      : Object.keys(contexts).find((x) => contexts[x]?.some((r) => key(r) === id));
    if (parent) setExpandedContexts((prev) => ({ ...prev, [parent]: true }));
    else setActive(id);
    requestAnimationFrame(() => {
      const target = document.getElementById(
        parent ? contextDomId(parent, id) : passageDomId(id),
      );
      target?.scrollIntoView({ block: "start" });
      target?.focus({ preventScroll: true });
    });
  }
  function backToAnswer() {
    const citation = citationRef.current?.isConnected ? citationRef.current : null;
    const target = citation || answerRef.current;
    target?.scrollIntoView({ block: citation ? "center" : "start" });
    target?.focus({ preventScroll: true });
  }
  // The answer numbers passages by their place in the selection; show the
  // numbers used in the list instead.
  const cited = (number) => {
    const row = estimate?.snapshot?.passages?.[Number(number) - 1];
    return row ? { row, id: key(row), label: numberOf(key(row)) || "context" } : null;
  };
  function withCitations(text, doubtful = []) {
    let position = -1;
    return String(text || "")
      .split(/(\[\d+\])/)
      .map((part, i, parts) => {
        if (!/^\[\d+\]$/.test(part)) return part;
        position += 1;
        const source = cited(part.slice(1, -1));
        const last = !/^\s*$/.test(parts[i + 1]) || i + 2 >= parts.length;
        return (
          <React.Fragment key={i}>
            {source ? (
              <button
                type="button"
                className="workspace-citation"
                aria-label={`Read passage ${source.label}, ${title(source.row)}, ${range(source.row)}`}
                onClick={(e) => {
                  citationRef.current = e.currentTarget;
                  readPassage(source.id);
                }}
              >
                [{source.label}]
              </button>
            ) : (
              part
            )}
            {last && doubtful.includes(position) ? (
              <span className="workspace-doubt">
                {" "}
                Check this source. It may not support this sentence.
              </span>
            ) : null}
          </React.Fragment>
        );
      });
  }
  function sentencesCiting(number) {
    return String(answer?.answer || "")
      .split(/(?<=\])(?!\s*\[)/)
      .filter((part) => part.includes(`[${number}]`))
      .join(" ");
  }
  const queryLanguage = snapshot?.query_language;
  // Where the trailing run of passages in another language starts.
  let otherFrom = rows.length;
  while (
    queryLanguage &&
    otherFrom > 0 &&
    rows[otherFrom - 1].language &&
    rows[otherFrom - 1].language !== queryLanguage
  )
    otherFrom -= 1;
  const otherLabel = `In ${
    [...new Set(rows.slice(otherFrom).map((row) => LANGUAGE_NAMES[row.language]))]
      .filter(Boolean)
      .join(" and ") || "other languages"
  }`;
  const startsSource = (i) =>
    i === 0 ||
    i === otherFrom ||
    String(rows[i - 1].video_id) !== String(rows[i].video_id);
  function passage(row, index, parent = null) {
    const id = key(row);
    const url = safeExternalUrl(row.url);
    return (
      <article
        className="workspace-passage"
        key={`${parent ? "neighbor-" : ""}${id}`}
        id={parent ? contextDomId(parent, id) : passageDomId(id)}
        tabIndex={-1}
      >
        <div className="workspace-passage-head">
          <strong>{parent ? "Context" : index + 1}</strong>
          <span>
            {url ? (
              <a href={url} target="_blank" rel="noreferrer">
                {range(row)}{" "}
                ↗
              </a>
            ) : (
              range(row)
            )}
          </span>
          <label>
            <input
              type="checkbox"
              checked={selected.includes(id)}
              onChange={() => toggle(row)}
            />{" "}
            Include in answer
          </label>
          {url ? (
            <a
              className="workspace-open-video"
              href={url}
              target="_blank"
              rel="noreferrer"
              aria-label={`Open ${title(row)} at ${range(row)}`}
            >
              ▷ Open video at timestamp ↗
            </a>
          ) : null}
        </div>
        <p className="workspace-speaker">
          Speaker not identified · Original transcript
        </p>
        <p className="workspace-transcript">{row.text}</p>
        {!parent ? (
          <div>
            <button
              type="button"
              className="workspace-link"
              onClick={() => context(row)}
              aria-expanded={Boolean(expandedContexts[id])}
            >
              ⌄ Read surrounding transcript
            </button>{" "}
            <span className="lab-muted">
              Context is not included until selected.
            </span>
            {expandedContexts[id] ? (
              <div className="workspace-context">
                {contexts[id].length ? (
                  contexts[id].map((r, i) => passage(r, i, id))
                ) : (
                  <p>No surrounding transcript available.</p>
                )}
              </div>
            ) : null}
          </div>
        ) : null}
      </article>
    );
  }
  return (
    <div className="workspace-find">
      <form onSubmit={search} className="workspace-query">
        <div>
          <input
            aria-label="Query"
            placeholder="Search your transcripts"
            value={query}
            onChange={(e) => {
              invalidate();
              setQuery(e.target.value);
              try {
                sessionStorage.setItem(QUERY_STORAGE_KEY, e.target.value);
              } catch (_) {}
            }}
          />
          <button className="btn" disabled={loading || !query.trim()}>
            {loading ? "Searching…" : "Find passages"}
          </button>
        </div>
        <div className="workspace-scope">
          {scope.length ? (
            scope.map((id) => (
              <span className="workspace-chip" key={id}>
                {videos.find((v) => String(v.video_id) === id)?.title || id}
                <button
                  type="button"
                  aria-label={`Remove ${id}`}
                  onClick={() => changeScope(scope.filter((v) => v !== id))}
                >
                  ×
                </button>
              </span>
            ))
          ) : (
            <span className="workspace-chip">All indexed videos</span>
          )}
          <button
            type="button"
            className="workspace-link"
            onClick={() => setPicker(!picker)}
            aria-expanded={picker}
          >
            Change sources
          </button>
          <details>
            <summary>Advanced</summary>
            <label>
              Mode{" "}
              <select
                value={run.mode}
                onChange={(e) => {
                  invalidate();
                  setRun({ ...run, mode: e.target.value });
                }}
              >
                <option value="hybrid">Hybrid</option>
                <option value="dense">Dense</option>
                <option value="lexical">Lexical</option>
              </select>
            </label>
            <label>
              Reranker{" "}
              <select
                value={run.reranker}
                onChange={(e) => {
                  invalidate();
                  setRun({ ...run, reranker: e.target.value });
                }}
              >
                <option value="none">Off</option>
                <option value="cross_encoder">Cross-encoder</option>
              </select>
            </label>
            <label>
              Top K{" "}
              <input
                type="number"
                min="1"
                max="20"
                value={run.k}
                onChange={(e) => {
                  invalidate();
                  setRun({ ...run, k: e.target.value });
                }}
              />
            </label>
            <label className="workspace-toggle">
              <input
                type="checkbox"
                checked={run.acrossLanguages}
                onChange={(e) => {
                  invalidate();
                  setRun({ ...run, acrossLanguages: e.target.checked });
                }}
              />{" "}
              Search across languages
            </label>
            <a href="/chunking.html">Index experiments</a>
          </details>
        </div>
        {picker ? (
          <div className="workspace-picker">
            <input
              aria-label="Filter sources"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Search sources"
            />
            <button
              className="btn secondary"
              type="button"
              disabled={!scope.length}
              onClick={() => changeScope([])}
            >
              Search all indexed videos
            </button>
            {videos
              .filter((v) =>
                `${v.title || ""} ${v.video_id}`
                  .toLowerCase()
                  .includes(filter.toLowerCase()),
              )
              .map((v) => (
                <label key={v.video_id}>
                  <input
                    type="checkbox"
                    checked={scope.includes(String(v.video_id))}
                    onChange={() =>
                      changeScope(
                        scope.includes(String(v.video_id))
                          ? scope.filter((x) => x !== String(v.video_id))
                          : [...scope, String(v.video_id)],
                      )
                    }
                  />{" "}
                  {v.title || v.video_id}
                </label>
              ))}
          </div>
        ) : null}
      </form>
      {error ? (
        <div className="friendly-error" role="alert">
          {error}
        </div>
      ) : null}
      <div
        className="workspace-improvement"
        role="status"
        data-testid="search-improvement"
      >
        {improvement ? <span>{improvement.note}</span> : null}
        {improvement?.ready ? (
          <button
            className="btn secondary"
            type="button"
            disabled={loading}
            onClick={showMore}
          >
            Add {plural(improvement.ready.count, "passage")}
          </button>
        ) : null}
      </div>
      {rows.length ? (
        <div className="workspace-reader">
          <aside>
            <h2>
              Passages <span>{rows.length}</span>
            </h2>
            {rows.map((r, i) => (
              <React.Fragment key={key(r)}>
                {i === otherFrom ? (
                  <p className="workspace-language">{otherLabel}</p>
                ) : null}
                {startsSource(i) && (
                  <h3 className="workspace-sidebar-source" title={title(r)}>
                    {title(r)}
                  </h3>
                )}
                <a
                  className={active === key(r) ? "active" : ""}
                  href={`#${passageDomId(key(r))}`}
                  aria-label={`Passage ${i + 1}, ${title(r)}, ${range(r)}: ${String(r.text || "").slice(0, 100)}`}
                  onClick={(e) => {
                    e.preventDefault();
                    touched.current = true;
                    setActive(key(r));
                    document
                      .getElementById(passageDomId(key(r)))
                      ?.scrollIntoView({ behavior: "smooth", block: "start" });
                  }}
                >
                  <strong>
                    {i + 1} ·{" "}
                    {range(r)}
                  </strong>
                  <span>{String(r.text || "").slice(0, 100)}…</span>
                </a>
              </React.Fragment>
            ))}
          </aside>
          <div className="workspace-reading">
            <div
              className="workspace-reading-scroll"
              tabIndex={0}
              aria-label="Original passages"
            >
              <h2>Original passages</h2>
              {rows.map((r, i) => (
                <React.Fragment key={key(r)}>
                  {i === otherFrom ? (
                    <p className="workspace-language">{otherLabel}</p>
                  ) : null}
                  {startsSource(i) && (
                    <h3 className="workspace-reading-source">{title(r)}</h3>
                  )}
                  {passage(r, i)}
                </React.Fragment>
              ))}
              {estimate ? (
                <section className="workspace-estimate" ref={estimateRef}>
                  <h2>Review answer</h2>
                  <p>
                    {estimate.ids.length} selected passages ·{" "}
                    {estimate.settings.provider}{" "}
                    {estimate.settings.model || "configured default"} · up to{" "}
                    {estimate.settings.max_output_tokens} output tokens
                  </p>
                  <p>
                    Estimated input tokens:{" "}
                    {estimate.input_tokens_estimate ?? "unavailable"}
                  </p>
                  {estimate.estimate_basis ? (
                    <p>{estimate.estimate_basis}</p>
                  ) : null}
                  {estimate.estimated_cost == null ? (
                    <p>Estimated cost unavailable.</p>
                  ) : estimate.estimated_cost === 0 ? (
                    <p>{estimate.price_basis || "No added cost."}</p>
                  ) : (
                    <>
                      <p>
                        Estimated cost: up to{" "}
                        {formatCost(estimate.estimated_cost)}
                      </p>
                      {estimate.price_basis ? (
                        <p>{estimate.price_basis}</p>
                      ) : null}
                    </>
                  )}
                  {estimate.estimated_cost == null ? (
                    <label>
                      <input
                        type="checkbox"
                        checked={ack}
                        onChange={(e) => setAck(e.target.checked)}
                      />{" "}
                      I understand the cost is unavailable and generation may
                      incur charges.
                    </label>
                  ) : null}
                  <p>
                    <button
                      className="btn"
                      type="button"
                      disabled={
                        loading || (estimate.estimated_cost == null && !ack)
                      }
                      onClick={generate}
                    >
                      {draft === null ? "Generate answer" : "Generating…"}
                    </button>
                  </p>
                  <p
                    className="workspace-transcript"
                    aria-live="polite"
                    data-testid="answer-stream"
                  >
                    {draft ? withCitations(draft) : draft}
                  </p>
                </section>
              ) : null}
              {answer ? (
                <section
                  className="workspace-answer"
                  ref={answerRef}
                  tabIndex={-1}
                >
                  <h2>Answer from selected passages</h2>
                  <p data-testid="answer-status" role="status">
                    {answer.status === "answered"
                      ? "Answered from evidence"
                      : answer.status === "insufficient_evidence"
                        ? "Insufficient evidence"
                        : answer.status === "error"
                          ? "Answer unavailable"
                          : "Answer status unavailable"}
                    {answer.confidence
                      ? ` · Confidence: ${answer.confidence}`
                      : ""}
                  </p>
                  <p className="workspace-answer-text">
                    {typeof answer.answer === "string"
                      ? withCitations(answer.answer, answer.doubtful_markers)
                      : JSON.stringify(answer.answer || answer)}
                  </p>
                  {Array.isArray(answer.warnings) && answer.warnings.length ? (
                    <ul>
                      {answer.warnings.map((warning, i) => (
                        <li key={i}>{String(warning)}</li>
                      ))}
                    </ul>
                  ) : null}
                  {answer.status === "error" ? (
                    <button
                      className="btn secondary"
                      type="button"
                      disabled={loading}
                      onClick={generate}
                    >
                      Retry generation
                    </button>
                  ) : null}
                  {Array.isArray(answer.citations) && answer.citations.length ? (
                    <ul className="workspace-sources">
                      {answer.citations.map((c, i) => {
                        const source = cited(c.citation_id);
                        const name = `${c.video_title || c.video_id || `Citation ${i + 1}`} ${c.timestamp_range_label || ""}`;
                        return (
                          <li key={i}>
                            {source ? `[${source.label}] ` : ""}
                            {c.url && safeExternalUrl(c.url) ? (
                              <a href={c.url} target="_blank" rel="noreferrer">
                                {name}
                              </a>
                            ) : (
                              name
                            )}
                            <p>{excerpt(c.text, sentencesCiting(c.citation_id))}</p>
                          </li>
                        );
                      })}
                    </ul>
                  ) : null}
                </section>
              ) : null}
            </div>
            <footer>
              <span>{plural(selected.length, "passage")} selected</span>
              {answer ? (
                <button
                  className="workspace-link"
                  type="button"
                  onClick={backToAnswer}
                >
                  Back to answer
                </button>
              ) : null}
              <button
                className="btn"
                disabled={!selected.length || loading}
                type="button"
                onClick={reviewEstimate}
              >
                Review cost and answer →
              </button>
            </footer>
          </div>
        </div>
      ) : (
        <div className="search-empty">
          {loading
            ? "Finding passages…"
            : "Search your indexed transcripts to read original passages."}
        </div>
      )}
    </div>
  );
}
