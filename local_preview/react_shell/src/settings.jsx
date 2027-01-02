import React, { useEffect, useState } from "react";
import { apiRequest } from "./lab.jsx";

export const PREFERENCES_KEY = "youtube-rag-workspace-preferences-v1";
const RESPONSE_TOKENS = { concise: 800, detailed: 1000 };
export const DEFAULT_PREFERENCES = {
  provider: "chatgpt",
  model: "",
  max_output_tokens: RESPONSE_TOKENS.concise,
  language: "match",
  response_length: "concise",
};
export function readPreferences() {
  try {
    return {
      ...DEFAULT_PREFERENCES,
      ...JSON.parse(localStorage.getItem(PREFERENCES_KEY) || "{}"),
    };
  } catch (_) {
    return { ...DEFAULT_PREFERENCES };
  }
}

export const PROVIDER_LABELS = {
  chatgpt: "OpenAI",
  claude: "Anthropic",
  sakana: "Sakana",
  codex_cli: "Codex CLI",
  claude_cli: "Claude CLI",
};
function loadWorkspaceSettings() {
  return apiRequest("/v1/workspace/settings").catch(() => null);
}
// "" means the configured default; a model the server dropped falls back to it.
function offeredModel({ provider, model }, server) {
  const entry = server?.providers?.find((p) => p.id === provider);
  if (!model || !entry) return model;
  return entry.default_model === model ||
    entry.models?.some((option) => option.id === model)
    ? model
    : "";
}
export async function usablePreferences() {
  const server = await loadWorkspaceSettings();
  const preferences = readPreferences();
  return { ...preferences, model: offeredModel(preferences, server) };
}

export function SettingsPage() {
  const [saved, setSaved] = useState(readPreferences);
  const [draft, setDraft] = useState(saved);
  const [section, setSection] = useState("Providers & costs");
  const [status, setStatus] = useState("");
  const [server, setServer] = useState(null);
  useEffect(() => {
    loadWorkspaceSettings().then(setServer);
  }, []);
  const providerIds = server?.providers?.length
    ? server.providers.map((p) => p.id)
    : ["chatgpt", "claude", "sakana"];
  if (!providerIds.includes(draft.provider)) providerIds.push(draft.provider);
  const entry = server?.providers?.find((p) => p.id === draft.provider);
  const model = offeredModel(draft, server);
  const models = [...(entry?.models || [])];
  for (const id of [entry?.default_model, model]) {
    if (id && !models.some((option) => option.id === id))
      models.push({ id, label: id });
  }
  const update = (key, value) => {
    setDraft((prev) => ({ ...prev, [key]: value }));
    setStatus("");
  };
  function save() {
    try {
      const next = { ...draft, model };
      localStorage.setItem(PREFERENCES_KEY, JSON.stringify(next));
      setDraft(next);
      setSaved(next);
      setStatus("Defaults saved on this browser.");
    } catch (_) {
      setStatus("Could not save defaults in this browser.");
    }
  }
  return (
    <section className="workspace-settings">
      <aside>
        <h1>Settings</h1>
        <p>Defaults for future searches and answers.</p>
        {["General", "Providers & costs", "Retrieval", "Data & storage"].map(
          (name) => (
            <button
              type="button"
              className={section === name ? "active" : ""}
              onClick={() => setSection(name)}
              key={name}
            >
              {name}
            </button>
          ),
        )}
      </aside>
      <div className="workspace-settings-content">
        <h1>{section}</h1>
        {section === "Providers & costs" ? (
          <>
            <h2>Answer provider</h2>
            <label>
              Default provider
              <select
                value={draft.provider}
                onChange={(e) => {
                  update("provider", e.target.value);
                  update("model", "");
                }}
              >
                {providerIds.map((id) => (
                  <option key={id} value={id}>
                    {PROVIDER_LABELS[id] || id}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Model
              <select
                value={model}
                onChange={(e) => update("model", e.target.value)}
              >
                <option value="">Use configured default</option>
                {models.map((option) => (
                  <option key={option.id} value={option.id}>
                    {option.label || option.id}
                  </option>
                ))}
              </select>
            </label>
            <p>
              Credential state:{" "}
              {server?.providers?.find((p) => p.id === draft.provider)
                ?.configured === true
                ? "Configured"
                : server?.providers?.find((p) => p.id === draft.provider)
                      ?.configured === false
                  ? "Not configured"
                  : "Not checked"}
              . Credentials are read from local configuration.
            </p>
            <details>
              <summary>Setup instructions</summary>
              <p>
                Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or SAKANA_API_KEY in your
                local environment before starting the backend. Restart the
                backend after changing a key. Credentials are never entered or
                saved on this page.
              </p>
            </details>
            <h2>Before spending</h2>
            <p>
              Review an estimate before generation. If cost is unavailable,
              acknowledgement is required. Answers always wait for your review.
              Searching across languages sends your query to the chosen provider
              for translation.
            </p>
            <h2>Answer defaults</h2>
            <label>
              Output language
              <select
                value={draft.language}
                onChange={(e) => update("language", e.target.value)}
              >
                <option value="match">Match the question</option>
                <option value="en">English</option>
                <option value="ja">Japanese</option>
              </select>
            </label>
            <label>
              Response length
              <select
                value={draft.response_length}
                onChange={(e) => {
                  update("response_length", e.target.value);
                  update("max_output_tokens", RESPONSE_TOKENS[e.target.value]);
                }}
              >
                <option value="concise">Concise</option>
                <option value="detailed">Detailed</option>
              </select>
            </label>
            <p>
              The first search results are local. To skip translation, turn off
              Search across languages under Advanced in Search.
            </p>
          </>
        ) : section === "Retrieval" ? (
          <>
            <p>
              Search settings are chosen in Advanced. Index experiments change
              the indexed representation and can invalidate passage identities.
            </p>
            <a href="/chunking.html">Open index experiments</a>
            <p>
              <a href="/reviews.html">Search feedback</a>
            </p>
          </>
        ) : section === "Data & storage" ? (
          <>
            <p>
              Preferences are stored in this browser. Existing saved query sets
              and runs are preserved.
            </p>
            <a href="/evidence.html">Data quality</a>
          </>
        ) : (
          <>
            <p>Manage your collection and other tools.</p>
            <p>
              <a href="/catalog.html">Catalog metadata</a> ·{" "}
              <a href="/index.html#/local-video">Local files and OCR</a> ·{" "}
              <a href="/index.html#/study">Study</a>
            </p>
          </>
        )}
        <footer>
          <span>
            Changes apply to future runs. Saved evidence and results stay
            unchanged.
          </span>
          <button
            className="btn secondary"
            type="button"
            onClick={() => {
              setDraft(saved);
              setStatus("Changes cancelled.");
            }}
          >
            Cancel
          </button>
          <button className="btn" type="button" onClick={save}>
            Save defaults
          </button>
        </footer>
        {status ? <p role="status">{status}</p> : null}
      </div>
    </section>
  );
}
