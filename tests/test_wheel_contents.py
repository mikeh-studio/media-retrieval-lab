"""Exercise the CI check without building or installing a package."""

from zipfile import ZipFile

import pytest

from scripts import check_wheel_contents as checker


@pytest.mark.parametrize("change", [
    None, "local_preview/web/index.html", "local_preview/cli.py",
    "local_preview/schemas/test.json", "evals/summary/runner.py",
    "data/private.json", "reports/run.json", "evals/reports/run.json",
])
def test_check_wheel(tmp_path, monkeypatch, change):
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    schema = tmp_path / "local_preview/schemas/test.json"
    schema.parent.mkdir(parents=True)
    schema.touch()
    files = {
        "local_preview/web/index.html", "local_preview/cli.py", "local_preview/schemas/test.json",
        *(f"evals/{name.replace('.', '/')}.py" for name in checker.RUNNERS),
    }
    if change:
        files.symmetric_difference_update({change})
    path = tmp_path / "test.whl"
    with ZipFile(path, "w") as wheel:
        for name in files:
            wheel.writestr(name, "")
    if change:
        with pytest.raises(ValueError) as exc:
            checker.check_wheel(path)
        assert change in str(exc.value)
    else:
        checker.check_wheel(path)
