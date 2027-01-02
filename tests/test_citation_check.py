from types import SimpleNamespace

import faiss
import numpy as np
import pytest

from local_preview.citation_check import doubtful_markers
from local_preview.services.search import tokenize_for_lexical
from multilingual.video_library import VideoLibrary

ROWS = [
    {"video_id": "nba", "chunk_index": 0, "language": "en", "text": "Chet blocked every shot."},
    {"video_id": "mlb", "chunk_index": 0, "language": "en", "text": "I was trying to be earlier in the cage."},
]


class Library:
    """The sentence points at the second passage."""

    processor = SimpleNamespace(
        encode_query=lambda text, language=None: np.array([[0.2, 0.9]], dtype="float32")
    )

    def __init__(self, vectors=np.eye(2, dtype="float32")):
        self.vectors = vectors

    def chunk_vectors(self, keys):
        return self.vectors


def check(answer, rows=ROWS, library=None):
    return doubtful_markers(
        answer, rows, library=library or Library(), tokenize=tokenize_for_lexical
    )


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("He tried to be earlier. [1]", [0]),
        ("He tried to be earlier. [2]", []),
        ("He tried to be earlier. [1][2]", []),
        ("He tried to be earlier. [2] He swung sooner. [1]", [1]),
        ("He tried to be earlier. [2]\nHe swung sooner. [1][1]", [1, 2]),
        ("The excerpts do not say why. [1]", []),
        ("He tried to be earlier. [9]", []),
        ("He tried to be earlier.", []),
    ],
)
def test_points_out_sentences_closer_to_another_passage(answer, expected):
    assert check(answer) == expected


def test_shared_words_clear_a_citation():
    rows = [{**ROWS[1], "text": "Yelich moved his timing earlier."}, ROWS[1]]
    assert check("Yelich moved his timing earlier. [1]", rows) == []


def test_a_closer_passage_in_another_language_is_no_reason_for_doubt():
    rows = [{**ROWS[0], "language": "ja"}, ROWS[1]]
    assert check("He tried to be earlier. [1]", rows) == []


def test_one_fitting_citation_clears_a_sentence_in_any_language():
    japanese = {**ROWS[1], "video_id": "ja", "language": "ja"}
    library = Library(np.array([[1, 0], [0, 1], [0, 0.9]], dtype="float32"))
    # [1] has a closer English rival in [2]; [3] is the only Japanese passage.
    assert check("He swung sooner. [1]", [*ROWS, japanese], library) == [0]
    assert check("He swung sooner. [1][3]", [*ROWS, japanese], library) == []


def test_without_stored_vectors_nothing_is_pointed_out():
    library = Library(vectors=None)
    assert check("He tried to be earlier. [1]", library=library) == []


def test_chunk_vectors_follow_the_requested_order():
    library = VideoLibrary.__new__(VideoLibrary)
    library.index = faiss.IndexFlatIP(2)
    library.index.add(np.array([[1, 0], [0, 1]], dtype="float32"))
    library.chunk_map = [("a", 0), ("b", 3)]
    assert library.chunk_vectors([("b", 3), ("a", 0)]).tolist() == [[0, 1], [1, 0]]
    assert library.chunk_vectors([("a", 0), ("c", 0)]) is None
    library.chunk_map.append(("c", 0))
    assert library.chunk_vectors([("a", 0)]) is None
    library.index = None
    assert library.chunk_vectors([("a", 0)]) is None
