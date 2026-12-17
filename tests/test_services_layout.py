"""Check domain imports and method lookup on the assembled service."""

import inspect
import subprocess
import sys


def test_services_layout(monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    # Other tests may already have loaded the API in the pytest process.
    check_imports = """
import sys
import local_preview.services.study
import local_preview.services.summaries
assert "local_preview.local_api" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", check_imports], check=True)

    from local_preview.local_api import LocalRAGService
    from local_preview.services.study import StudyServiceMixin
    from local_preview.services.summaries import SummaryServiceMixin

    for mixin in (StudyServiceMixin, SummaryServiceMixin):
        assert issubclass(LocalRAGService, mixin)
        for name, method in vars(mixin).items():
            if inspect.isroutine(method):
                assert inspect.getattr_static(LocalRAGService, name) is method
