"""Offline checks for line-grounded key areas and the local summary route."""

import json
import re
import socket
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from local_preview import key_areas
from local_preview.ask_telemetry import AskTelemetry, begin_provider_call
from local_preview.key_areas import KeyAreasGenerationError, build_key_areas
from local_preview.section_rule import NO_SECTION_TARGET, SECTION_RULE
from local_preview.speakers.voices import LineLabel
from local_preview.transcript_lines import fingerprint_lines, numbered_lines
from tests.test_eval_generator_api import _request, local_api
from tests.test_local_api_summary_and_retrieval import _make_service


SOURCE_ID = "demoDrum001"
ROUTE = "/v1/summaries/key-areas"


def _segments(texts):
    return [
        {"start": 3.5 + 40 * index, "end": 25.75 + 40 * index, "text": text}
        for index, text in enumerate(texts)
    ]


def _point(refs, speakers=()):
    return {
        "text": "The rehearsal changed.",
        "evidence_lines": refs,
        "speakers": list(speakers),
    }


def _section(start, end, *points):
    return {
        "title": f"Rehearsal {start}",
        "summary": "The team worked through the setup.",
        "start_line": start,
        "end_line": end,
        "key_points": list(points),
    }


def _draft(*sections):
    return {"overview": {"tldr": "The team rehearsed."}, "sections": list(sections)}


class FakeLLM:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        payload = next(self.responses)
        return {
            "text": payload if isinstance(payload, str) else json.dumps(payload),
            "provider": kwargs["provider"],
            "model": kwargs["model"],
            "cli_version": "fixture-cli",
        }


def _build(segments, llm, **kwargs):
    return build_key_areas(
        segments,
        **{
            "language": "en",
            "source_meta": {"source_id": SOURCE_ID},
            "participants": [],
            "provider": "codex_cli",
            "model": "fixture-model",
            "llm": llm,
            **kwargs,
        },
    )


@pytest.fixture
def one_worker(monkeypatch):
    """Draft windows in order, so a scripted FakeLLM matches them."""
    monkeypatch.setattr(key_areas, "MAX_WINDOW_WORKERS", 1)


class WindowLLM:
    """Answer each window from its first line ID, in any call order."""

    def __init__(self, draft, merge):
        self.draft = draft
        self.merge = merge
        self.windows = []
        self.merges = []

    def __call__(self, **kwargs):
        message = kwargs["user_message"]
        if "BEGIN WINDOW DRAFTS" in message:
            self.merges.append(kwargs)
            payload = self.merge
        else:
            first = int(re.search(r"BEGIN TRANSCRIPT\n\[(\d+)\]", message)[1])
            self.windows.append(first)
            payload = self.draft(first)
        return {"text": payload if isinstance(payload, str) else json.dumps(payload)}


def _long_segments(windows):
    """Two lines fill one window."""
    return _segments(["La " * 1000 for _ in range(2 * windows)])


def _named_point(text, refs, speakers=()):
    return {**_point(refs, speakers), "text": text}


def _texts(result):
    return [
        [point["text"] for point in section["key_points"]]
        for section in result["sections"]
    ]


def test_repairs_section_boundaries_merges_and_validates_citations():
    segments = _segments(
        [
            "Mira Bell: Use the small drum.",
            "Leave a beat of silence.",
            ">> Use a soft mallet.",
            "An extra mallet is in the closet.",
            "Ivo Reed Fox: Try the echo.",
            "It sounds fine from the last row.",
            "Some chairs are by the door.",
            "We will start at noon.",
        ]
    )
    llm = FakeLLM(
        _draft(
            _section(5, 6, _point([5, 7], ["Ivo Reed Fox"])),
            _section(-3, 2, _point([1, 2, 2, 5, False, 0, "1"])),
            _section(2, 4, _point([3, 5], ["Mira Bell"]), _point([7])),
            _section(3, 3, _point([3])),
            _section(8, 99),
        )
    )
    result = _build(segments, llm)
    assert result["overview"] == {"tldr": "The team rehearsed."}
    first, second = result["sections"]
    assert [
        (row["start_line"], row["end_line"], row["start"], row["end"])
        for row in (first, second)
    ] == [(1, 4, 3.5, 145.75), (5, 8, 163.5, 305.75)]
    point, next_point = first["key_points"]
    assert point["evidence_lines"] == [1, 2]
    assert point["evidence"] == [
        {"start": 3.5, "end": 25.75},
        {"start": 43.5, "end": 65.75},
    ]
    assert (point["start"], point["end"], point["url"]) == (
        3.5,
        65.75,
        f"https://www.youtube.com/watch?v={SOURCE_ID}&t=3s",
    )
    assert next_point["evidence_lines"] == [3] and next_point["speakers"] == []
    assert second["key_points"][0]["speakers"] == ["Ivo Reed Fox"]
    assert result["quality"] == {
        "citation_validity": 6 / 13,
        "section_coverage": 1.0,
        "repaired_boundaries": 7,
        "dropped_key_points": 2,
        "anchor_mode": "line_ids",
    }


def test_extends_ends_and_enforces_section_count_with_caption_overlap():
    segments = _segments(["Set up.", "Check.", "Try.", "Repeat.", "Begin.", "Wrap up."])
    segments[1]["end"] = 148
    result = _build(
        segments,
        FakeLLM(_draft(_section(2, 2), _section(3, 3), _section(5, 5))),
        max_sections=2,
        min_section_seconds=0,
    )
    first, second = result["sections"]
    assert (first["start_line"], first["end_line"], first["end"]) == (1, 2, 148)
    assert (second["start_line"], second["end_line"]) == (3, 6)


def test_default_keeps_all_drafted_blocks_and_requires_ad_coverage():
    segments = [
        {
            "start": 120 * index,
            "end": 120 * (index + 1),
            "text": f"Drum exercise {index + 1}.",
        }
        for index in range(30)
    ]
    llm = FakeLLM(_draft(*(_section(line, line) for line in range(1, 31))))
    result = _build(segments, llm)

    assert [(row["start_line"], row["end_line"]) for row in result["sections"]] == [
        (line, line) for line in range(1, 31)
    ]
    assert result["quality"]["section_coverage"] == 1.0
    system = llm.calls[0]["system_prompt"]
    assert SECTION_RULE in system
    assert NO_SECTION_TARGET in system
    assert "Give every line to one section in chronological\norder." in system
    assert "Fold ad reads into the preceding section." in system
    assert "Include opening ad reads in the first section." in system
    assert "Leave ad reads out" not in system
    assert "at most" not in system
    assert key_areas.WINDOW_EDGE_RULE not in system + llm.calls[0]["user_message"]
    assert key_areas.MERGE_EDGE_RULE not in system + llm.calls[0]["user_message"]


def test_window_edge_flags_reach_the_merge_call(one_worker):
    segments = _segments(["La " * 1000 for _ in range(6)])
    tail = {**_section(1, 2), "continues_after": True}
    head = {**_section(3, 4), "continues_before": True}
    llm = FakeLLM(
        _draft(tail),
        _draft(head),
        _draft(_section(5, 6)),
        _draft(_section(1, 6, _point([2]))),
    )
    result = _build(segments, llm)
    merge = llm.calls[-1]["user_message"]
    assert '"continues_after": true' in merge
    assert '"continues_before": true' in merge
    assert [(row["start_line"], row["end_line"]) for row in result["sections"]] == [(1, 6)]


def test_windowing_keeps_global_ids_and_uses_one_merge_call(one_worker):
    segments = _segments(["La " * 1000 for _ in range(6)])
    llm = FakeLLM(
        _draft(_section(1, 2)),
        _draft(_section(3, 4, _point([3]))),
        _draft(_section(5, 6, _point([5, 6]))),
        _draft(_section(1, 3), _section(4, 6)),
    )
    result = _build(segments, llm)
    assert len(llm.calls) == 4
    for call in llm.calls:
        assert SECTION_RULE in call["system_prompt"]
        assert NO_SECTION_TARGET in call["system_prompt"]
        assert "Fold ad reads into the preceding section." in call["system_prompt"]
        assert "at most" not in call["system_prompt"] + call["user_message"]
    for call in llm.calls[:3]:
        assert key_areas.WINDOW_EDGE_RULE in call["user_message"]
        assert key_areas.MERGE_EDGE_RULE not in call["user_message"]
    assert key_areas.MERGE_EDGE_RULE in llm.calls[3]["user_message"]
    assert key_areas.WINDOW_EDGE_RULE not in llm.calls[3]["user_message"]
    for index, call in enumerate(llm.calls[:3]):
        window = (
            call["user_message"]
            .split("BEGIN TRANSCRIPT\n")[1]
            .split("\nEND TRANSCRIPT")[0]
        )
        assert len(window) <= 7000
        assert re.findall(r"^\[(\d+)\]", window, re.M) == [
            f"{index * 2 + 1:04d}",
            f"{index * 2 + 2:04d}",
        ]
        assert "Keep partial blocks at window edges" in call["user_message"]
    merge = llm.calls[-1]["user_message"]
    assert (
        "keep a boundary wherever the show changes blocks, including across windows"
        in merge
    )
    assert "Use leading ad ranges noted in the drafts" in merge
    assert "BEGIN WINDOW DRAFTS" in merge
    assert '"start_line": 5' in merge
    assert "BEGIN TRANSCRIPT" not in merge
    assert result["generation_details"] == {
        "cache_hit": False,
        "windows": 3,
        "retries": 0,
    }
    assert [
        point["evidence_lines"]
        for section in result["sections"]
        for point in section["key_points"]
    ] == [[3], [5, 6]]


def test_parse_retry_budget_and_strict_json():
    segments = _segments(["A blue block steadied the drum."])
    response = _draft(_section(1, 1, _point([1])))
    llm = FakeLLM("not JSON", '["wrong shape"]', response)
    assert _build(segments, llm)["generation_details"]["retries"] == 2
    assert len(llm.calls) == 3
    llm = FakeLLM("not JSON", '["wrong shape"]', "NaN")
    with pytest.raises(KeyAreasGenerationError, match="invalid key-area JSON"):
        _build(segments, llm)
    assert len(llm.calls) == 3


def test_windowing_preserves_all_text_from_an_oversized_line(one_worker):
    segments = _segments(["Tap " * 4300 + "Finish with a soft drum."])
    draft = _draft(_section(1, 1, _point([1])))
    llm = FakeLLM(draft, draft, draft, draft)
    result = _build(segments, llm)
    windows = [
        call["user_message"].split("BEGIN TRANSCRIPT\n")[1].split("\nEND TRANSCRIPT")[0]
        for call in llm.calls[:-1]
    ]
    assert len(windows) == 3
    assert all(
        window.startswith("[0001] 0:03 ") and len(window) <= 7000 for window in windows
    )
    assert "".join(window.split(" ", 2)[2] for window in windows) == segments[0]["text"]
    assert result["sections"][0]["key_points"][0]["evidence_lines"] == [1]


def test_speaker_attribution_is_limited_to_the_cited_line_or_its_turn():
    segments = _segments(
        [
            "Mira Bell: Try the drum.",
            "The front row heard a soft echo.",
            ">> Ivo Reed Fox moved the chair.",
            "The front row has space.",
            "Mira Bells checked the clock.",
        ]
    )
    llm = FakeLLM(
        _draft(
            _section(
                1,
                5,
                _point([2], ["mira bell", "Mira Bell", "Ivo Reed Fox"]),
                _point([3], ["Ivo Reed Fox"]),
                _point([4, 5], ["Ivo Reed Fox", "Mira Bell"]),
            )
        )
    )
    result = _build(segments, llm)
    points = result["sections"][0]["key_points"]
    assert [point["speakers"] for point in points] == [
        ["mira bell"],
        ["Ivo Reed Fox"],
        [],
    ]


@pytest.fixture
def service(tmp_path):
    service = _make_service(data_dir=tmp_path)
    segments = _segments(
        [
            "（青木はな）小さい太鼓を使います。",
            "次は少し休みましょう。",
            "＞＞ 道具を片づけます。",
            "最後に椅子を戻します。",
        ]
    )
    source = {
        "title": "練習会 出演：青木はな、森川れん",
        "full_transcript": {"segments": segments},
    }
    service.engine = SimpleNamespace(
        library=SimpleNamespace(videos={SOURCE_ID: source})
    )
    service._resolve_llm_model = lambda provider, model: model or "fixture-model"
    return service, source


def test_ja_cast_requires_transcript_evidence_and_cache_is_fingerprinted(service):
    service, source = service
    proposal = _draft(
        _section(
            1,
            4,
            _point([2], ["青木はな", "森川れん"]),
            _point([3, 4], ["青木はな", "森川れん"]),
        )
    )
    llm = FakeLLM(proposal, proposal, proposal, proposal, proposal)
    service._llm_text_response = llm
    args = (SOURCE_ID, "ja", "codex_cli", None)
    first = service.generate_key_areas(*args)
    assert "森川れん" in llm.calls[0]["user_message"].split("BEGIN TRANSCRIPT")[0]
    assert [point["speakers"] for point in first["sections"][0]["key_points"]] == [
        ["青木はな"],
        [],
    ]
    assert first["generation_details"]["cache_hit"] is False
    assert first["source_fingerprint"] == fingerprint_lines(
        numbered_lines(source["full_transcript"]["segments"])
    )

    cached = service.generate_key_areas(*args)
    assert cached["cached"] is cached["generation_details"]["cache_hit"] is True
    assert cached["sections"] == first["sections"]
    assert first["cached"] is False
    assert len(llm.calls) == 1

    path = service.paths.key_areas_cache_dir / f"{SOURCE_ID}.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert (
        service.generate_key_areas(SOURCE_ID, "en", "codex_cli", None)["cached"]
        is False
    )
    assert (
        service.generate_key_areas(SOURCE_ID, "ja", "claude_cli", None)["cached"]
        is False
    )
    assert (
        service.generate_key_areas(SOURCE_ID, "ja", "codex_cli", "other")["cached"]
        is False
    )
    assert service.generate_key_areas(*args)["cached"] is True

    source["full_transcript"]["segments"][0]["text"] += " よく聞こえます。"
    assert service.generate_key_areas(*args)["cached"] is False
    assert len(llm.calls) == 5


def test_version_one_cache_is_regenerated(monkeypatch, service):
    service, _ = service
    llm = FakeLLM(_draft(_section(1, 4)), _draft(_section(1, 4, _point([2]))))
    service._llm_text_response = llm
    with monkeypatch.context() as patch:
        patch.setattr(key_areas, "KEY_AREAS_VERSION", 1)
        old = service.generate_key_areas(SOURCE_ID)
        assert old["version"] == 1
        assert service.generate_key_areas(SOURCE_ID)["cached"] is True

    new = service.generate_key_areas(SOURCE_ID)
    assert new["version"] == key_areas.KEY_AREAS_VERSION > old["version"]
    assert new["cached"] is False
    assert new["sections"][0]["key_points"][0]["evidence_lines"] == [2]
    assert service.generate_key_areas(SOURCE_ID)["cached"] is True
    assert len(llm.calls) == 2


def test_key_areas_http_aliases_errors_and_csrf(monkeypatch, service):
    service, source = service
    service._llm_text_response = FakeLLM(_draft(_section(1, 4)), *["invalid"] * 3)
    monkeypatch.setattr(local_api, "SERVICE", service)
    for alias in ("source_id", "video_id"):
        status, _, body = _request("POST", ROUTE, {alias: SOURCE_ID, "language": "ja"})
        payload = json.loads(body)
        assert status == 200 and payload["ok"] and payload["source_id"] == SOURCE_ID
        assert payload["cached"] is (alias == "video_id")
    assert _request("POST", ROUTE, {"source_id": "missing"})[0] == 404
    assert _request("POST", ROUTE, {"source_id": SOURCE_ID, "language": "fr"})[0] == 400
    status, _, body = _request(
        "POST", ROUTE, {"source_id": SOURCE_ID, "language": "en"}
    )
    assert (
        status == 502
        and json.loads(body)["error"]["code"] == "KEY_AREAS_GENERATION_FAILED"
    )
    source["full_transcript"] = {"text": "The room was quiet."}
    for _ in range(2):
        assert _request("POST", ROUTE, {"source_id": SOURCE_ID})[0] == 400

    client, server = socket.socketpair()
    with client, server:
        client.sendall(
            (
                f"POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n"
                "Origin: http://127.0.0.1:8000\r\nContent-Type: application/json\r\n"
                "Content-Length: 2\r\n\r\n{}"
            ).encode("ascii")
        )
        client.shutdown(socket.SHUT_WR)
        local_api.Handler(
            server,
            ("127.0.0.1", 50000),
            SimpleNamespace(server_address=("127.0.0.1", 8000)),
        )
        assert client.recv(4096).startswith(b"HTTP/1.0 403")


def test_legacy_backfill_requires_actual_chunk_timestamps(service):
    service, source = service
    source["full_transcript"] = {"text": "Untimed notes."}
    source["chunks"] = [
        {"raw_text": "A wooden stand.", "start": "unknown", "end": 5},
        {
            "raw_text": "A felt pad protected the stand.",
            "start": 5.25,
            "timestamp_end": 12,
        },
    ]
    service._llm_text_response = FakeLLM(_draft(_section(1, 1, _point([1]))))
    result = service.generate_key_areas(SOURCE_ID)
    section = result["sections"][0]
    assert (section["start"], section["end"]) == (5.25, 12)
    assert section["key_points"][0]["evidence"] == [{"start": 5.25, "end": 12}]


def test_concurrent_cache_writes_preserve_distinct_keys_and_the_first_result(service):
    service, _ = service
    barrier = threading.Barrier(3)

    def llm(**kwargs):
        draft = _draft(_section(1, 4))
        draft["overview"]["tldr"] = threading.current_thread().name
        barrier.wait(timeout=5)
        return {"text": json.dumps(draft)}

    service._llm_text_response = llm
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(service.generate_key_areas, SOURCE_ID, language)
            for language in ("ja", "ja", "en")
        ]
        first, second, english = [future.result(timeout=10) for future in futures]
    assert first["overview"] == second["overview"]
    assert {first["cached"], second["cached"]} == {True, False}
    for result in (first, english):
        hit = service.generate_key_areas(SOURCE_ID, result["language"])
        assert hit["overview"] == result["overview"] and hit["cached"]


def test_merge_attaches_draft_points_by_evidence_and_drops_duplicates():
    drafts = {
        1: _draft(
            _section(
                1,
                2,
                _named_point("Tune first.", [1]),
                _named_point("Rest between takes.", [2]),
                _named_point("Cites another window.", [2, 5]),
            )
        ),
        3: _draft(
            _section(
                3,
                4,
                _named_point("Tune before playing.", [3]),
                _named_point("rest  between takes.", [3]),
                _named_point("Mostly later.", [3, 4, 4]),
                _named_point("Not in this window.", [1, 6]),
                "not a point",
            )
        ),
        5: _draft(_section(5, 6, _named_point("Tune again.", [5]))),
    }
    merge = {
        **_draft(_section(1, 3, _named_point("Rewritten.", [1])), _section(4, 6)),
        "duplicate_points": [[1, 4, 7], [99, 0, True, "2", None], "x", [2]],
    }
    llm = WindowLLM(drafts.get, merge)
    result = _build(_long_segments(3), llm)

    # The evenly split point goes to the earlier section. The last point is in
    # another section than its duplicates, so it stays.
    assert _texts(result) == [
        ["Tune first.", "Rest between takes.", "Cites another window.", "Mostly later."],
        ["Tune again."],
    ]
    assert [p["evidence_lines"] for p in result["sections"][0]["key_points"]] == [
        [1], [2], [2], [3],
    ]
    assert result["quality"]["dropped_key_points"] == 4
    assert result["quality"]["citation_validity"] == 5 / 10
    sent = llm.merges[0]
    assert '"id": 4, "line": 3, "text": "Tune before playing."' in sent["user_message"]
    assert "evidence_lines" not in sent["system_prompt"] + sent["user_message"]
    assert SECTION_RULE in sent["system_prompt"]


def test_point_crossing_a_boundary_follows_most_of_its_evidence():
    segments = _segments(["La " * 600 for _ in range(12)])
    llm = WindowLLM(
        lambda first: _draft(
            _section(first, first + 2, _named_point(f"P{first}", [first, first + 1, first + 2]))
        ),
        _draft(_section(1, 4), _section(5, 12)),
    )
    result = _build(segments, llm)
    assert _texts(result) == [["P1"], ["P4", "P7", "P10"]]
    assert result["sections"][1]["key_points"][0]["evidence_lines"] == [5, 6]


@pytest.mark.parametrize(
    "groups", [None, "none", {}, [], [[1, 2, 3, 4, 5, 6]], [[-1, 1.0, 1000]]]
)
def test_missing_or_misread_duplicate_ids_keep_every_point(groups):
    llm = WindowLLM(
        lambda first: _draft(
            _section(
                first, first + 1,
                _named_point(f"P{first}", [first]),
                _named_point(f"P{first + 1}", [first + 1]),
            )
        ),
        {**_draft(_section(1, 6)), "duplicate_points": groups},
    )
    result = _build(_long_segments(3), llm)
    assert _texts(result) == [[f"P{line}" for line in range(1, 7)]]
    assert result["quality"]["dropped_key_points"] == 0


def test_a_long_episode_keeps_every_point_with_a_small_merge_response():
    sections = [
        {
            "title": "A block title of about eight short words",
            "summary": " ".join(["rehearsal"] * 30),
            "start_line": first,
            "end_line": first + 1,
        }
        for first in range(1, 75, 2)
    ]
    merge = {"overview": {"tldr": "Drums."}, "sections": sections, "duplicate_points": []}
    llm = WindowLLM(
        lambda first: _draft(
            _section(first, first + 1, *(_named_point(f"P{first}-{n}", [first]) for n in range(8)))
        ),
        merge,
    )
    result = _build(_long_segments(37), llm, min_section_seconds=0)
    assert result["generation_details"]["windows"] == 37
    assert _texts(result) == [
        [f"P{first}-{n}" for n in range(8)] for first in range(1, 75, 2)
    ]
    # About four characters per token leaves the 6,000-token budget half unused.
    assert len(json.dumps(merge)) / 4 < 4500
    assert llm.merges[0]["max_tokens"] == 6000


def test_windows_run_four_at_a_time_in_the_callers_context():
    barrier = threading.Barrier(4)
    lock = threading.Lock()
    active = peak = 0

    def draft(first):
        nonlocal active, peak
        begin_provider_call()
        with lock:
            active += 1
            peak = max(peak, active)
        barrier.wait(timeout=5)
        with lock:
            active -= 1
        return _draft(_section(first, first + 1, _named_point(f"P{first}", [first])))

    progress = []
    llm = WindowLLM(draft, _draft(_section(1, 16)))
    with AskTelemetry() as telemetry:
        result = _build(
            _long_segments(8), llm, on_progress=lambda *step: progress.append(step)
        )
    assert peak == 4
    assert len(telemetry.calls) == 8
    assert _texts(result) == [[f"P{line}" for line in range(1, 17, 2)]]
    assert progress == [
        *(("windows", done, 8) for done in range(9)), ("merge", 8, 8),
    ]


def test_each_call_has_its_own_retry_budget():
    attempts = {}

    def draft(first):
        attempts[first] = attempts.get(first, 0) + 1
        return "not JSON" if attempts[first] < 3 else _draft(_section(first, first + 1))

    result = _build(_long_segments(3), WindowLLM(draft, _draft(_section(1, 6))))
    assert result["generation_details"]["retries"] == 6


def _cached(cache_dir, segments, llm, **kwargs):
    return key_areas.cached_key_areas(
        segments,
        **{
            "cache_dir": cache_dir,
            "source_meta": {"source_id": SOURCE_ID},
            "language": "en",
            "provider": "codex_cli",
            "model": "fixture-model",
            "participants": [],
            "llm": llm,
            **kwargs,
        },
    )


def test_failure_stops_new_windows_and_a_retry_reuses_finished_ones(tmp_path):
    segments = _long_segments(12)
    others_running = threading.Barrier(4)
    failed = threading.Event()

    def failing(first):
        if first <= 7:
            others_running.wait(timeout=5)
        if first == 3:
            failed.set()
            raise ValueError("response was truncated")
        failed.wait(timeout=5)
        time.sleep(0.1)
        return _draft(_section(first, first + 1, _named_point(f"P{first}", [first])))

    llm = WindowLLM(failing, None)
    with pytest.raises(ValueError, match="truncated"):
        _cached(tmp_path, segments, llm)
    assert sorted(llm.windows) == [1, 3, 5, 7] and llm.merges == []
    saved = sorted((tmp_path / "windows").iterdir())
    assert len(saved) == 3
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in saved)
    saved[0].write_text("{", encoding="utf-8")

    def draft(first):
        return _draft(_section(first, first + 1, _named_point(f"P{first}", [first])))

    progress = []
    llm = WindowLLM(draft, _draft(_section(1, 24)))
    result = _cached(
        tmp_path, segments, llm, on_progress=lambda *step: progress.append(step)
    )
    assert len(llm.windows) == 10
    assert progress[0] == ("windows", 2, 12) and progress[-1] == ("merge", 12, 12)
    assert _texts(result) == [[f"P{line}" for line in range(1, 25, 2)]]
    assert list((tmp_path / "windows").iterdir()) == []
    assert _cached(tmp_path, segments, None)["cached"] is True


def test_checkpoints_survive_a_failed_merge_and_match_only_the_same_request(tmp_path):
    segments = _long_segments(3)

    def draft(first):
        return _draft(_section(first, first + 1))

    def run(segments=segments, **kwargs):
        llm = WindowLLM(draft, "not JSON")
        with pytest.raises(KeyAreasGenerationError):
            _cached(tmp_path, segments, llm, **kwargs)
        return len(llm.windows)

    assert run() == 3
    assert run() == 0
    assert run(language="ja") == 3
    assert run(provider="claude_cli") == 3
    assert run(model="other") == 3
    assert run(participants=["Mira Bell"]) == 3
    changed = [*segments[:-1], {**segments[-1], "text": "La " * 1000 + "end."}]
    assert run(segments=changed) == 3
    assert run() == 0


def test_english_request_answered_in_japanese_is_asked_again():
    japanese = {
        "overview": {"tldr": "司会が太鼓の練習を振り返る。"},
        "sections": [{**_section(1, 2, _point([1])), "title": "練習", "summary": "太鼓を練習した。"}],
    }
    # Japanese names and quoted words in English prose are fine.
    english = _draft({**_section(1, 2, _point([1])), "summary": "The hosts explain the word キバ."})
    llm = FakeLLM(japanese, english)
    result = _build(_segments(["太鼓を叩く。", "もう一度。"]), llm)
    assert result["overview"]["tldr"] == "The team rehearsed."
    assert result["generation_details"]["retries"] == 1
    assert "in English" in llm.calls[1]["user_message"].splitlines()[-1]


def test_later_windows_and_the_merge_see_the_introduction(one_worker):
    segments = _long_segments(3)
    segments[0]["text"] = "Welcome Mira Bell to the show. " + segments[0]["text"]
    llm = FakeLLM(*[_draft(_section(1, 6, _point([1])))] * 3, _draft(_section(1, 6)))
    _build(segments, llm, source_meta={
        "source_id": SOURCE_ID, "title": "Mira", "source": {"channel": {"name": "Drum Hour"}},
    })
    first, *later = [call["user_message"] for call in llm.calls]
    assert "never cite it" not in first
    assert len(later) == 3
    for message in later:
        assert message.index("Welcome Mira Bell") < message.index("BEGIN ")
        assert '"show": "Drum Hour"' in message


def test_line_labels_reach_the_prompts_only_when_given(one_worker):
    segments = _long_segments(3)
    segments[0]["text"] = "Welcome Mira Bell. " + segments[0]["text"]
    labels = [
        LineLabel(f"Mira Bell: {segment['text'].strip()}", ("Mira Bell",)) for segment in segments
    ]
    replies = [*[_draft(_section(1, 6, _point([1])))] * 3, _draft(_section(1, 6))]
    plain, labelled = FakeLLM(*replies), FakeLLM(*replies)
    without = _build(segments, plain)
    result = _build(segments, labelled, line_labels=labels)

    assert all("Voice N" not in call["system_prompt"] for call in plain.calls)
    assert all("Mira Bell: " not in call["user_message"] for call in plain.calls)
    assert all("Voice N" in call["system_prompt"] for call in labelled.calls)
    first, *later = [call["user_message"] for call in labelled.calls]
    assert re.search(r"BEGIN TRANSCRIPT\n\[0*1\] \S+ Mira Bell: Welcome", first)
    for message in later:
        assert "Mira Bell: Welcome" in message.split("BEGIN ")[0]
    assert all(re.search(r"\n\[\d+\] \S+ Mira Bell: La", message) for message in later[:-1])
    # Labels count toward the window limit, also when one line spans windows.
    assert all(
        len(message.split("BEGIN TRANSCRIPT\n")[1].split("\nEND")[0]) <= key_areas.WINDOW_MAX_CHARS
        for message in [first, *later[:-1]]
    )
    # Sections, times and citations come from the plain transcript either way.
    assert result["sections"] == without["sections"]
