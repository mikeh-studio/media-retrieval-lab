"""Injected speaker separation adapter for offline tests."""


class FakeEngine:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def diarize(self, path, num_speakers=None):
        self.calls.append((path, num_speakers))
        return self.result
