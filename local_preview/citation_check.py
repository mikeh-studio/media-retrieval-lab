"""Point out citations that may not support their sentence."""

import re

from local_preview.grounded_answer import (
    INLINE_CITATION_RE,
    MISSING_EVIDENCE_RE,
    split_sentences,
)

# A sentence is pointed out when another selected passage in the cited passage's
# language is this much closer to it, and it shares at most this many words with
# what it cites. Languages are not compared with each other: a passage in the
# sentence's own language scores higher whether or not it is the right one.
# On saved dev answers these limits flagged 1 of 459 supported claims and 32% of
# citations swapped for another episode's passage.
SIMILARITY_GAP = 0.03
MAX_SHARED_WORDS = 2
JAPANESE_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
STOP_WORDS = frozenset(
    "the a an and or of to in on for with that this is was were are be been it its as "
    "at by from he she they his her their says said speaker not but how what why who "
    "which when than then there about into also more most have has had do does did can "
    "could would will if so because while one two excerpts excerpt does cover hosts "
    "show episode podcast".split()
)


def _words(tokenize, text, language):
    shortest = 2 if language == "ja" else 3
    return {
        token.lower() for token in tokenize(text, language) if len(token) >= shortest
    } - STOP_WORDS


def _by_language(cited, rows):
    groups = {}
    for i in cited:
        groups.setdefault(rows[i].get("language"), []).append(i)
    return groups


def _fits(cited, rows, scores, words, tokenize):
    """Whether any of these same-language passages is a fair match."""
    language = rows[cited[0]].get("language")
    rivals = [i for i, row in enumerate(rows) if row.get("language") == language]
    if scores[rivals].max() - scores[cited].max() <= SIMILARITY_GAP:
        return True
    return any(
        len(words & _words(tokenize, rows[i]["text"], language)) > MAX_SHARED_WORDS
        for i in cited
    )


def doubtful_markers(answer, rows, *, library, tokenize):
    """Return the positions of ``[n]`` markers worth a second look.

    Positions count every marker in ``answer`` from 0; ``[n]`` cites
    ``rows[n - 1]``. Passage vectors are stored; each cited sentence is embedded
    with the local embedding model. No LLM is called. Without stored vectors
    nothing is pointed out.
    """
    vectors = library.chunk_vectors([(row["video_id"], row["chunk_index"]) for row in rows])
    if vectors is None:
        return []
    doubtful = []
    position = 0
    for line in answer.split("\n"):
        for _end, text in split_sentences(line):
            markers = [int(number) for number in INLINE_CITATION_RE.findall(text)]
            first, position = position, position + len(markers)
            cited = [number - 1 for number in markers if 1 <= number <= len(rows)]
            sentence = INLINE_CITATION_RE.sub("", text).strip()
            if not cited or not sentence or MISSING_EVIDENCE_RE.search(sentence):
                continue
            language = "ja" if JAPANESE_RE.search(sentence) else "en"
            scores = vectors @ library.processor.encode_query(sentence, language=language)[0]
            words = _words(tokenize, sentence, language)
            if not any(
                _fits(group, rows, scores, words, tokenize)
                for group in _by_language(cited, rows).values()
            ):
                doubtful.extend(range(first, position))
    return doubtful
