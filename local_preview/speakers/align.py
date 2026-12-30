"""Attach speaker spans to words, then to transcript segments.

A label of None means "not sure". Two people talking over each other, or no
detected speech nearby, stays None instead of becoming a guess.
"""

import re
from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate, groupby

# A second voice covering half as much of a word as the first makes it unclear.
RIVAL_SHARE = 0.5
# Word and speaker boundaries come from different models, so allow a small gap.
MAX_GAP_SECONDS = 0.5
MIN_WINDOW_SECONDS = 0.1
# Transcribers can store "y'all" as "y" and "'all". Japanese words have no spaces
# between them, so only these letters show that two pieces are one word.
_WORD_END = re.compile(r"[A-Za-z0-9\u00c0-\u024f'’]$")
_LETTER = re.compile(r"\w")
_WORD_START = re.compile(r"^[A-Za-z0-9\u00c0-\u024f'’]")


class SpeakerTimeline:
    """Answer "who is talking between start and end?" for one episode."""

    def __init__(self, spans):
        self.spans = sorted(spans, key=lambda span: (span.start, span.end))
        self.starts = [span.start for span in self.spans]
        self.latest_end = list(accumulate((span.end for span in self.spans), max))

    def _near(self, start, end):
        """Yield spans touching the window, using the running latest end to stop early."""
        index = bisect_left(self.starts, end) - 1
        while index >= 0 and self.latest_end[index] > start:
            if self.spans[index].end > start:
                yield self.spans[index]
            index -= 1

    def overlaps(self, start, end):
        """Return seconds of speech per speaker inside the window."""
        totals = defaultdict(float)
        for span in self._near(start, end):
            totals[span.speaker] += min(end, span.end) - max(start, span.start)
        return dict(totals)

    def covered(self, start, end):
        """Return seconds of the window with any speech, counting crosstalk once."""
        total, reached = 0.0, start
        for span in sorted(self._near(start, end), key=lambda span: span.start):
            total += max(0.0, min(end, span.end) - max(reached, span.start))
            reached = max(reached, min(end, span.end))
        return total

    def label(self, start, end):
        """Return the speaker holding the window, or None when that is unclear."""
        if end - start < MIN_WINDOW_SECONDS:
            middle = (start + end) / 2
            start, end = middle - MIN_WINDOW_SECONDS / 2, middle + MIN_WINDOW_SECONDS / 2
        ranked = sorted(self.overlaps(start, end).items(), key=lambda row: -row[1])
        if ranked:
            if len(ranked) > 1 and ranked[1][1] >= RIVAL_SHARE * ranked[0][1]:
                return None
            return ranked[0][0]
        near = [
            (max(span.start - end, start - span.end), span.speaker)
            for span in self._near(start - MAX_GAP_SECONDS, end + MAX_GAP_SECONDS)
        ]
        return min(near)[1] if near else None


def _piece_texts(text, runs):
    """Cut the original text where each run begins, or return None if its words differ."""
    cuts, position = [], 0
    for run in runs:
        for index, word in enumerate(run):
            token = word["word"].strip()
            found = text.find(token, position)
            gap = text[position:found]
            if found < 0 or _LETTER.search(gap):
                return None
            if index == 0:
                # Keep an opening mark, such as the $ of "$100", with its own word.
                marks = re.search(r"\s(\S*)$", gap)
                cuts.append(found - len(marks.group(1)) if marks else found)
            position = found + len(token)
    if _LETTER.search(text[position:]):
        return None
    cuts[0] = 0
    return [text[start:end].strip() for start, end in zip(cuts, [*cuts[1:], len(text)])]


def _word_labels(text, words, timeline):
    """Label each word, keeping pieces of one word with the voice that began it."""
    labels, position = [], 0
    for word in words:
        token = word["word"].strip()
        found = text.find(token, position)
        if (
            labels and found == position
            and _WORD_START.search(token) and _WORD_END.search(text[:position])
        ):
            labels.append(labels[-1])
        else:
            labels.append(timeline.label(word["start"], word["end"]))
        position = found + len(token) if found >= 0 else position
    return labels


def _split(segment, words, timeline):
    """Split one segment wherever the word labels change."""
    words = [word for word in words if word["word"].strip()]
    if not words:
        return [{**segment, "speaker": timeline.label(segment["start"], segment["end"])}]
    labelled = list(zip(_word_labels(segment["text"], words, timeline), words))
    runs = [
        (speaker, [word for _, word in rows])
        for speaker, rows in groupby(labelled, key=lambda row: row[0])
    ]
    if len(runs) == 1:
        return [{**segment, "speaker": runs[0][0]}]
    texts = _piece_texts(segment["text"], [run for _, run in runs])
    if texts is None:
        # Leave the line unclear rather than show words the transcript does not have.
        return [{**segment, "speaker": None}]
    # Pieces meet where the next one starts, so they cover the segment without gaps.
    cuts = [segment["start"]]
    for _, run in runs[1:]:
        cuts.append(min(max(run[0]["start"], cuts[-1]), segment["end"]))
    cuts.append(segment["end"])
    return [
        {
            **segment,
            "start": cuts[index],
            "end": cuts[index + 1],
            "text": texts[index],
            "speaker": speaker,
        }
        for index, (speaker, _) in enumerate(runs)
    ]


def label_segments(segments, spans, word_segments=None):
    """Return transcript segments with a `speaker`, split at speaker changes.

    `word_segments` is the `segments` list of `stt_words.json`, which matches the
    transcript one to one. Without it, each segment gets one label.
    """
    if word_segments is None:
        word_segments = [{"words": []} for _ in segments]
    if len(word_segments) != len(segments):
        raise ValueError("Word timings do not match the transcript segments.")
    timeline = SpeakerTimeline(spans)
    return [
        row
        for segment, timed in zip(segments, word_segments)
        for row in _split(segment, timed["words"], timeline)
    ]
