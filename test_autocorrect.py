"""
Comprehensive tests for the autocorrect engine.
"""

import pytest
from main import (
    correct_word,
    correct_sentence,
    load_lexicon,
    build_bk_tree,
    build_phonetic_index,
    metaphone_key,
    generate_candidates,
    get_autocorrect_objects,
)


@pytest.fixture(scope="module")
def autocorrect_setup():
    """Fixture to set up autocorrect objects once for all tests."""
    tree, lexicon, phonetic_index = get_autocorrect_objects()
    return tree, lexicon, phonetic_index


class TestCorpusLoading:
    """Test corpus loading functionality."""

    def test_load_lexicon_basic(self):
        """Test basic lexicon loading."""
        lex = load_lexicon(limit=1000)  # Small subset for testing
        assert len(lex) == 1000
        assert "the" in lex
        assert "and" in lex

    def test_lexicon_frequencies(self):
        """Test that frequencies are properly loaded."""
        lex = load_lexicon(limit=100)
        assert all(isinstance(freq, float) for freq in lex.values())
        assert lex["the"] > lex.get("zebra", 0)  # "the" should be more frequent


class TestPhoneticMatching:
    """Test phonetic matching functionality."""

    def test_metaphone_key_basic(self):
        """Test basic metaphone key generation."""
        assert metaphone_key("test") == "TST"
        assert metaphone_key("phone") == "FN"

    def test_phonetic_index_structure(self):
        """Test phonetic index structure."""
        lexicon = {"test": 1.0, "tests": 0.8, "phone": 0.5}
        index = build_phonetic_index(lexicon)
        assert isinstance(index, dict)
        assert "TST" in index
        assert "test" in index["TST"]


class TestWordCorrection:
    """Test individual word correction."""

    def test_correct_word_basic(self, autocorrect_setup):
        """Test basic word correction."""
        tree, lexicon, phonetic_index = autocorrect_setup

        # Test that misspellings get corrected to something reasonable
        result1 = correct_word("spellling", tree, lexicon, phonetic_index)  # Extra 'l'
        assert result1 in ["spelling", "selling"]  # Both are reasonable corrections

        # Test that the correction system works (word gets corrected or stays the same if valid)
        result2 = correct_word("testting", tree, lexicon, phonetic_index)  # Double 't'
        assert result2 == "testing"

    def test_correct_word_already_correct(self, autocorrect_setup):
        """Test that correct words are unchanged."""
        tree, lexicon, phonetic_index = autocorrect_setup

        assert correct_word("the", tree, lexicon, phonetic_index) == "the"
        assert correct_word("test", tree, lexicon, phonetic_index) == "test"

    def test_correct_word_unknown(self, autocorrect_setup):
        """Test handling of unknown words without phonetic matches."""
        tree, lexicon, phonetic_index = autocorrect_setup

        # Words that are too far from any known word
        unknown_word = "xyzqwerty123"
        result = correct_word(unknown_word, tree, lexicon, phonetic_index)
        assert result == unknown_word  # Should return unchanged


class TestSentenceCorrection:
    """Test sentence-level correction."""

    def test_sentence_correction_basic(self, autocorrect_setup):
        """Test basic sentence correction."""
        tree, lexicon, phonetic_index = autocorrect_setup

        result = correct_sentence(
            "I have spellling errors", tree, lexicon, phonetic_index
        )
        # Check that the misspelling was corrected
        assert "spelling" in result or "selling" in result
        assert "spellling" not in result

    def test_sentence_with_punctuation(self, autocorrect_setup):
        """Test sentence correction preserving punctuation."""
        tree, lexicon, phonetic_index = autocorrect_setup

        result = correct_sentence("This is spellling.", tree, lexicon, phonetic_index)
        assert result.endswith(".")
        assert "spelling" in result or "selling" in result

    def test_sentence_with_numbers(self, autocorrect_setup):
        """Test sentence correction preserving numbers."""
        tree, lexicon, phonetic_index = autocorrect_setup

        result = correct_sentence(
            "I have 123 spellling mistakes", tree, lexicon, phonetic_index
        )
        assert "123" in result  # Number should be preserved
        assert "spelling" in result or "selling" in result  # Word should be corrected


class TestCandidateGeneration:
    """Test candidate generation and scoring."""

    def test_generate_candidates_structure(self, autocorrect_setup):
        """Test candidate generation returns proper structure."""
        tree, lexicon, phonetic_index = autocorrect_setup

        candidates = generate_candidates("teh", tree, lexicon)
        assert isinstance(candidates, list)

        if candidates:  # If there are candidates
            assert isinstance(candidates[0], tuple)
            assert len(candidates[0]) == 2
            assert isinstance(candidates[0][0], int)  # distance
            assert isinstance(candidates[0][1], str)  # word


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_string(self, autocorrect_setup):
        """Test handling of empty strings."""
        tree, lexicon, phonetic_index = autocorrect_setup

        assert correct_sentence("", tree, lexicon, phonetic_index) == ""
        assert correct_word("", tree, lexicon, phonetic_index) == ""

    def test_whitespace_only(self, autocorrect_setup):
        """Test handling of whitespace-only strings."""
        tree, lexicon, phonetic_index = autocorrect_setup

        result = correct_sentence("   ", tree, lexicon, phonetic_index)
        assert result == "   "

    def test_special_characters(self, autocorrect_setup):
        """Test handling of special characters."""
        tree, lexicon, phonetic_index = autocorrect_setup

        result = correct_sentence(
            "spellling @#$ errors!", tree, lexicon, phonetic_index
        )
        assert "@#$" in result
        assert "!" in result
        assert "spelling" in result or "selling" in result


class TestPerformance:
    """Test performance characteristics."""

    def test_large_text_processing(self, autocorrect_setup):
        """Test processing of large text."""
        tree, lexicon, phonetic_index = autocorrect_setup

        # Create a large text with repeated misspellings
        large_text = "teh bannana " * 100

        result = correct_sentence(large_text, tree, lexicon, phonetic_index)
        assert len(result) > 0
        # Should complete in reasonable time (pytest will timeout if too slow)
