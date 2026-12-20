"""Keep feedback and Ask imports away from the developer's library."""

import tempfile

import pytest

from local_preview.runtime_paths import RuntimePaths


@pytest.fixture(autouse=True)
def guard_history_sources(monkeypatch, tmp_path):
    """Check both candidates before even probing a JSON file for existence."""
    # Shared service factories use mkdtemp() to create multiple libraries.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    root = tmp_path.resolve()

    def guarded(prop):
        def checked(paths):
            path = prop.fget(paths)
            if not path.resolve().is_relative_to(root):
                pytest.fail(f"History source outside tmp_path: {path}")
            return path
        return property(checked)

    for name in ("feedback_file", "legacy_feedback_file", "ask_history_file", "legacy_ask_history_file"):
        monkeypatch.setattr(RuntimePaths, name, guarded(getattr(RuntimePaths, name)))
