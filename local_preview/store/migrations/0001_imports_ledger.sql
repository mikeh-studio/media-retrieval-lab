CREATE TABLE imports (
    domain TEXT PRIMARY KEY NOT NULL,
    imported_at TEXT NOT NULL,
    backup_dir TEXT,
    source_files TEXT NOT NULL,
    row_count INTEGER NOT NULL
);
