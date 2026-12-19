CREATE TABLE search_feedback (
    seq INTEGER PRIMARY KEY,
    key TEXT UNIQUE NOT NULL,
    video_id TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX search_feedback_video ON search_feedback(video_id);

CREATE TABLE ask_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX ask_history_video_recent ON ask_history(video_id, created_at DESC, id DESC);

CREATE TABLE deleted_sources (
    video_id TEXT PRIMARY KEY NOT NULL,
    deleted_at TEXT NOT NULL,
    confirmed_at TEXT
);
