"""
High-performance, lexicon-based autocorrect system using Levenshtein distance,
frequency-weighted ranking, and phonetic filtering.
"""

import re
from typing import Dict, List, Set, Tuple
from wordfreq import top_n_list, zipf_frequency
from pybktree import BKTree
from rapidfuzz.distance import Levenshtein
from metaphone import doublemetaphone

# Constants
ALPHA = 5.0
MAX_EDIT_DIST = 2
TOKENIZER = re.compile(r"[A-Za-z']+|\d+|\S")


def load_lexicon(limit: int = 500_000) -> Dict[str, float]:
    """Load frequency-ranked English corpus using wordfreq."""
    words = top_n_list("en", limit)
    lexicon = {word: zipf_frequency(word, "en") for word in words}

    # Validation assertion
    assert "the" in lexicon, "Corpus validation failed: 'the' not found"

    return lexicon


def build_bk_tree(words: List[str]) -> BKTree:
    """Build BK-tree for efficient fuzzy string matching."""
    return BKTree(Levenshtein.distance, words)


def metaphone_key(word: str) -> str:
    """Generate metaphone key for phonetic matching."""
    return doublemetaphone(word)[0] or ""


def build_phonetic_index(lexicon: Dict[str, float]) -> Dict[str, Set[str]]:
    """Build phonetic index for noise reduction."""
    index = {}
    for word in lexicon:
        key = metaphone_key(word)
        index.setdefault(key, set()).add(word)
    return index


def generate_candidates(
    token: str, tree: BKTree, lexicon: Dict[str, float]
) -> List[Tuple[int, str]]:
    """Generate and score correction candidates."""
    matches = tree.find(token.lower(), MAX_EDIT_DIST)  # [(distance, word)]
    return sorted(
        matches,
        key=lambda pair: -pair[0] + ALPHA * lexicon.get(pair[1], 0.0),
        reverse=True,
    )


def correct_word(
    token: str,
    tree: BKTree,
    lexicon: Dict[str, float],
    phonetic_index: Dict[str, Set[str]],
) -> str:
    """Correct a single word using phonetic filtering and frequency ranking."""
    # Handle empty strings
    if not token:
        return token

    # Return if already correct
    if token.lower() in lexicon:
        return token

    # Try phonetic filtering first
    meta_key = metaphone_key(token)
    if meta_key and meta_key in phonetic_index:
        phonetic_candidates = list(phonetic_index[meta_key])
        if phonetic_candidates:
            filtered_tree = build_bk_tree(phonetic_candidates)
            candidates = generate_candidates(token, filtered_tree, lexicon)
            if candidates:
                return candidates[0][1]

    # Fallback to full tree search if phonetic filtering fails
    candidates = generate_candidates(token, tree, lexicon)
    return candidates[0][1] if candidates else token


def correct_sentence(
    text: str,
    tree: BKTree,
    lexicon: Dict[str, float],
    phonetic_index: Dict[str, Set[str]],
) -> str:
    """Correct an entire sentence token by token."""
    if not text:
        return text

    # Better tokenization that handles punctuation
    import re

    # Split on word boundaries but keep all parts
    tokens = re.findall(r"[A-Za-z']+|[^A-Za-z'\s]|\s+", text)
    corrected_parts = []

    for token in tokens:
        if token.isspace():
            # Preserve whitespace as-is
            corrected_parts.append(token)
        elif re.match(r"[A-Za-z']+$", token):
            # Correct pure alphabetic words
            corrected = correct_word(token, tree, lexicon, phonetic_index)
            corrected_parts.append(corrected)
        else:
            # Preserve punctuation and numbers as-is
            corrected_parts.append(token)

    return "".join(corrected_parts)


# Initialize global objects for reuse
_lexicon = None
_tree = None
_phonetic_index = None


def get_autocorrect_objects():
    """Lazy initialization of autocorrect objects."""
    global _lexicon, _tree, _phonetic_index

    if _lexicon is None:
        print("Loading lexicon...")
        _lexicon = load_lexicon()
        print(f"Loaded {len(_lexicon)} words")

        print("Building BK-tree...")
        _tree = build_bk_tree(list(_lexicon.keys()))

        print("Building phonetic index...")
        _phonetic_index = build_phonetic_index(_lexicon)
        print("Initialization complete!")

    return _tree, _lexicon, _phonetic_index


if __name__ == "__main__":
    # Quick test
    tree, lexicon, phonetic_index = get_autocorrect_objects()

    test_cases = ["helo", "wrold", "I hav a speling eror", "This sentance has mistaks"]

    for test in test_cases:
        if len(test.split()) == 1:
            result = correct_word(test, tree, lexicon, phonetic_index)
        else:
            result = correct_sentence(test, tree, lexicon, phonetic_index)
        print(f"'{test}' -> '{result}'")
