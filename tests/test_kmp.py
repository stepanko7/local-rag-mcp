"""Unit tests for the KMP overlap helpers used to stitch adjacent chunks."""

import random

import pytest

from server import find_overlap_kmp, stitch_overlapping_chunks


def brute_force_overlap(merged: str, nxt: str, min_overlap: int) -> int:
    """Reference implementation using direct suffix/prefix comparisons."""
    max_overlap = min(len(merged), len(nxt))
    for length in range(max_overlap, 0, -1):
        if length < min_overlap:
            break
        if merged.endswith(nxt[:length]):
            return length
    return 0


class TestFindOverlapKmp:
    @pytest.mark.parametrize(
        ("merged", "nxt"),
        [
            ("", "some text"),
            ("some text", ""),
            ("", ""),
        ],
    )
    def test_empty_input_returns_zero(self, merged: str, nxt: str) -> None:
        assert find_overlap_kmp(merged, nxt) == 0

    def test_finds_typical_overlap(self) -> None:
        merged = "alpha beta gamma delta epsilon"
        nxt = "delta epsilon zeta eta"
        assert find_overlap_kmp(merged, nxt, min_overlap=5) == len("delta epsilon")

    def test_returns_longest_matching_overlap(self) -> None:
        # Both "abc", "abcabc" and "abcabcabc" match, so the longest must win.
        merged = "prefix abcabcabc"
        nxt = "abcabcabc suffix"
        assert find_overlap_kmp(merged, nxt, min_overlap=3) == len("abcabcabc")

    def test_entire_next_chunk_overlaps(self) -> None:
        merged = "foo bar baz"
        nxt = "bar baz"
        assert find_overlap_kmp(merged, nxt, min_overlap=3) == len(nxt)

    def test_exact_duplicate_returns_full_length(self) -> None:
        text = "repeated sentence"
        assert find_overlap_kmp(text, text, min_overlap=5) == len(text)

    @pytest.mark.parametrize(
        ("merged", "nxt", "min_overlap", "expected"),
        [
            ("hello world", "world peace", 6, 0),
            ("hello world", "world peace", 5, 5),
            ("aaaa", "aaab", 3, 3),
            ("abc", "abcde", 3, 3),
            ("short", "short", 5, 5),
            ("prefix overlap", "overlap", 8, 0),
        ],
    )
    def test_min_overlap_threshold(
        self,
        merged: str,
        nxt: str,
        min_overlap: int,
        expected: int,
    ) -> None:
        assert find_overlap_kmp(merged, nxt, min_overlap) == expected

    def test_no_overlap_returns_zero(self) -> None:
        assert find_overlap_kmp("hello world", "goodbye moon", min_overlap=2) == 0

    def test_matches_only_at_end_of_merged(self) -> None:
        # "overlap" occurs early in merged, but not at the very end.
        merged = "overlap appears here then something else"
        nxt = "overlap and more"
        assert find_overlap_kmp(merged, nxt, min_overlap=5) == 0

    def test_matches_brute_force_on_random_inputs(self) -> None:
        rng = random.Random(20261230)
        alphabet = "ab \n"

        for _ in range(500):
            merged = "".join(
                rng.choice(alphabet) for _ in range(rng.randint(0, 80))
            )
            nxt = "".join(
                rng.choice(alphabet) for _ in range(rng.randint(0, 80))
            )
            min_overlap = rng.randint(0, 20)

            assert find_overlap_kmp(merged, nxt, min_overlap) == brute_force_overlap(
                merged, nxt, min_overlap
            ), f"merged={merged!r} nxt={nxt!r} min_overlap={min_overlap}"


class TestStitchOverlappingChunks:
    def test_empty_list_returns_empty_string(self) -> None:
        assert stitch_overlapping_chunks([]) == ""

    def test_single_chunk_is_returned_unchanged(self) -> None:
        assert stitch_overlapping_chunks(["only chunk"]) == "only chunk"

    def test_two_overlapping_chunks_are_stitched(self) -> None:
        chunks = ["the quick brown fox jumps", "fox jumps over the lazy dog"]
        assert stitch_overlapping_chunks(chunks, min_overlap=5) == (
            "the quick brown fox jumps over the lazy dog"
        )

    def test_multiple_overlapping_chunks_are_stitched(self) -> None:
        chunks = [
            "Retrieval augmented generation improves answers",
            "generation improves answers by grounding",
            "by grounding responses in retrieved documents",
        ]
        assert stitch_overlapping_chunks(chunks, min_overlap=10) == (
            "Retrieval augmented generation improves answers by grounding "
            "responses in retrieved documents"
        )

    def test_non_overlapping_chunks_are_separated_by_blank_line(self) -> None:
        chunks = ["first chunk", "second chunk"]
        assert (
            stitch_overlapping_chunks(chunks, min_overlap=3)
            == "first chunk\n\nsecond chunk"
        )

    def test_mixed_overlapping_and_non_overlapping_chunks(self) -> None:
        chunks = [
            "alpha beta gamma",
            "gamma delta epsilon",
            "zeta eta theta",
        ]
        assert stitch_overlapping_chunks(chunks, min_overlap=3) == (
            "alpha beta gamma delta epsilon\n\nzeta eta theta"
        )

    def test_overlap_below_min_overlap_is_not_removed(self) -> None:
        chunks = ["hello world", "world peace"]
        assert stitch_overlapping_chunks(chunks, min_overlap=6) == (
            "hello world\n\nworld peace"
        )

    def test_exact_duplicate_chunk_is_not_repeated(self) -> None:
        text = "repeat this text"
        assert stitch_overlapping_chunks([text, text], min_overlap=5) == text

    def test_default_min_overlap_accepts_twenty_char_overlap(self) -> None:
        shared = "0123456789abcdefghij"  # 20 characters
        chunks = [f"start {shared}", f"{shared} end"]
        assert stitch_overlapping_chunks(chunks) == f"start {shared} end"

    def test_default_min_overlap_rejects_short_overlap(self) -> None:
        chunks = ["prefix short", "short suffix"]
        # "short" is only 5 chars, below the default 20-char minimum.
        assert stitch_overlapping_chunks(chunks) == "prefix short\n\nshort suffix"
