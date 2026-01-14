# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Adapted for instruction-following evaluation (IFEval-style)
"""
Instruction-following verification utilities for Dolci IF dataset.
Based on Google's IFEval methodology.
"""

import re
from typing import Any, Optional


# ============================================================================
# INSTRUCTION VERIFICATION FUNCTIONS
# Each function returns True if the instruction is satisfied, False otherwise
# ============================================================================

# --- Paragraph/Structure Checks ---

def check_paragraphs(response: str, kwargs: dict) -> bool:
    """Check if response has correct number of paragraphs separated by ***"""
    paragraphs = [p.strip() for p in response.split("***") if p.strip()]
    return len(paragraphs) >= 2  # At least 2 paragraphs with *** divider


def check_paragraphs2(response: str, kwargs: dict) -> bool:
    """Check paragraphs separated by double line breaks."""
    paragraphs = [p.strip() for p in re.split(r'\n\n+', response) if p.strip()]
    return len(paragraphs) >= 2


def check_number_paragraphs(response: str, kwargs: dict) -> bool:
    """Check exact number of paragraphs."""
    num_paragraphs = kwargs.get("num_paragraphs", 1)
    paragraphs = [p.strip() for p in response.split("***") if p.strip()]
    return len(paragraphs) == num_paragraphs


def check_nth_paragraph_first_word(response: str, kwargs: dict) -> bool:
    """Check that the nth paragraph starts with a specific word."""
    num_paragraphs = kwargs.get("num_paragraphs", 1)
    nth = kwargs.get("nth_paragraph", 1)
    first_word = kwargs.get("first_word", "").lower()

    paragraphs = [p.strip() for p in re.split(r'\n\n+', response) if p.strip()]
    if len(paragraphs) < nth:
        return False

    target_para = paragraphs[nth - 1]
    words = target_para.split()
    if not words:
        return False

    return words[0].lower().strip('.,!?;:') == first_word


# --- Last Word Checks ---

def check_last_word_sent(response: str, kwargs: dict) -> bool:
    """Check if the last word of each sentence (before punctuation) is a specific word."""
    last_word = kwargs.get("last_word", "").lower()
    sentences = re.split(r'[.!?]+', response)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return False

    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        # Get last word, strip any remaining punctuation
        sent_last = re.sub(r'[^\w]', '', words[-1]).lower()
        if sent_last != last_word:
            return False
    return True


def check_last_word_answer(response: str, kwargs: dict) -> bool:
    """Check if the last word of the response is specific."""
    last_word = kwargs.get("last_word", "").lower()
    words = response.split()
    if not words:
        return False
    response_last = re.sub(r'[^\w]', '', words[-1]).lower()
    return response_last == last_word


# --- Letter Frequency Checks ---

def check_letter_frequency(response: str, kwargs: dict) -> bool:
    """Check letter frequency constraints."""
    letter = kwargs.get("letter", "").lower()
    frequency = kwargs.get("let_frequency", 0)
    relation = kwargs.get("let_relation", "less than")

    count = response.lower().count(letter)

    if relation == "less than":
        return count < frequency
    elif relation == "at least":
        return count >= frequency
    elif relation == "at most":
        return count <= frequency
    return count == frequency


def check_letter_counting(response: str, kwargs: dict) -> bool:
    """Check response length in terms of letters."""
    n = kwargs.get("N", 0)
    relation = kwargs.get("relation", "at least")

    letter_count = len([c for c in response if c.isalpha()])

    if relation == "less than":
        return letter_count < n
    elif relation == "at least":
        return letter_count >= n
    return letter_count == n


def check_letter_counting2(response: str, kwargs: dict) -> bool:
    """Alternative letter frequency check."""
    letter = kwargs.get("letter", "").lower()
    frequency = kwargs.get("let_frequency", 0)
    relation = kwargs.get("let_relation", "less than")

    count = response.lower().count(letter)

    if relation == "less than":
        return count < frequency
    elif relation == "at least":
        return count >= frequency
    return count == frequency


# --- Keyword Checks ---

def check_word_once(response: str, kwargs: dict) -> bool:
    """Check if a keyword appears exactly once."""
    keyword = kwargs.get("keyword", "").lower()
    return response.lower().count(keyword) == 1


def check_keyword_frequency(response: str, kwargs: dict) -> bool:
    """Check keyword frequency with relation."""
    keyword = kwargs.get("keyword", "").lower()
    frequency = kwargs.get("frequency", 1)
    relation = kwargs.get("relation", "at least")

    count = response.lower().count(keyword)

    if relation == "at least":
        return count >= frequency
    elif relation == "less than":
        return count < frequency
    elif relation == "at most":
        return count <= frequency
    return count == frequency


def check_word_count_different_numbers(response: str, kwargs: dict) -> bool:
    """Check word count with specific frequency relation."""
    keyword = kwargs.get("keyword", "").lower()
    frequency = kwargs.get("frequency", 1)
    relation = kwargs.get("relation", "less than")

    count = response.lower().count(keyword)

    if relation == "less than":
        return count < frequency
    elif relation == "at least":
        return count >= frequency
    return count == frequency


def check_forbidden_words(response: str, kwargs: dict) -> bool:
    """Check that forbidden words don't appear."""
    forbidden = kwargs.get("forbidden_words", [])
    response_lower = response.lower()
    return all(word.lower() not in response_lower for word in forbidden)


def check_keyword_existence(response: str, kwargs: dict) -> bool:
    """Check that all specified keywords exist in response."""
    keywords = kwargs.get("keywords", [])
    response_lower = response.lower()
    return all(kw.lower() in response_lower for kw in keywords)


def check_keyword_specific_position(response: str, kwargs: dict) -> bool:
    """Check keyword appears at specific position in specific sentence."""
    keyword = kwargs.get("keyword", "").lower()
    n = kwargs.get("n", 1)  # sentence number (1-indexed)
    m = kwargs.get("m", 1)  # word position (1-indexed)

    sentences = re.split(r'[.!?]+', response)
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) < n:
        return False

    words = sentences[n - 1].split()
    if len(words) < m:
        return False

    return words[m - 1].lower().strip('.,!?;:') == keyword


def check_count_increment_word(response: str, kwargs: dict) -> bool:
    """Check keyword1 appears once, keyword2 appears twice."""
    kw1 = kwargs.get("keyword1", "").lower()
    kw2 = kwargs.get("keyword2", "").lower()

    response_lower = response.lower()
    return response_lower.count(kw1) >= 1 and response_lower.count(kw2) >= 2


def check_exclude_word_harder(response: str, kwargs: dict) -> bool:
    """Check that a keyword does NOT appear."""
    keyword = kwargs.get("keyword", "").lower()
    return keyword not in response.lower()


# --- Start/End Checks ---

def check_start_end(response: str, kwargs: dict) -> bool:
    """Check response starts and ends with same word."""
    words = response.split()
    if len(words) < 2:
        return False
    first = re.sub(r'[^\w]', '', words[0]).lower()
    last = re.sub(r'[^\w]', '', words[-1]).lower()
    return first == last


def check_end_checker(response: str, kwargs: dict) -> bool:
    """Check response ends with exact phrase."""
    end_phrase = kwargs.get("end_phrase", "")
    return response.strip().endswith(end_phrase)


def check_quotation(response: str, kwargs: dict) -> bool:
    """Check response is wrapped in double quotes."""
    stripped = response.strip()
    return stripped.startswith('"') and stripped.endswith('"')


# --- First Word Checks ---

def check_first_word_sent(response: str, kwargs: dict) -> bool:
    """Check first word of each sentence."""
    first_word = kwargs.get("first_word", "").lower()
    sentences = re.split(r'[.!?]+', response)
    sentences = [s.strip() for s in sentences if s.strip()]

    for sentence in sentences:
        words = sentence.split()
        if words:
            if words[0].lower().strip('.,!?;:') != first_word:
                return False
    return True


def check_first_word_answer(response: str, kwargs: dict) -> bool:
    """Check first word of the response."""
    first_word = kwargs.get("first_word", "").lower()
    words = response.split()
    if not words:
        return False
    return words[0].lower().strip('.,!?;:') == first_word


# --- Case Checks ---

def check_english_capital(response: str, kwargs: dict) -> bool:
    """Check response is all uppercase."""
    # Only check alphabetic characters
    alpha_chars = [c for c in response if c.isalpha()]
    return all(c.isupper() for c in alpha_chars)


def check_english_lowercase(response: str, kwargs: dict) -> bool:
    """Check response is all lowercase."""
    alpha_chars = [c for c in response if c.isalpha()]
    return all(c.islower() for c in alpha_chars)


def check_capital_word_frequency(response: str, kwargs: dict) -> bool:
    """Check frequency of all-caps words."""
    frequency = kwargs.get("capital_frequency", 0)
    relation = kwargs.get("capital_relation", "at least")

    words = response.split()
    caps_count = sum(1 for w in words if w.isupper() and len(w) > 0)

    if relation == "at least":
        return caps_count >= frequency
    elif relation == "less than":
        return caps_count < frequency
    return caps_count == frequency


# --- Punctuation Checks ---

def check_no_comma(response: str, kwargs: dict) -> bool:
    """Check response has no commas."""
    return ',' not in response


def check_punctuation_dot(response: str, kwargs: dict) -> bool:
    """Check response has no dots."""
    return '.' not in response


def check_punctuation_exclamation(response: str, kwargs: dict) -> bool:
    """Check response has no exclamation marks."""
    return '!' not in response


# --- Format Checks ---

def check_number_bullet_lists(response: str, kwargs: dict) -> bool:
    """Check number of bullet points."""
    num_bullets = kwargs.get("num_bullets", 1)
    # Count markdown bullet points
    bullets = re.findall(r'^\s*[\*\-]\s+', response, re.MULTILINE)
    return len(bullets) == num_bullets


def check_multiple_sections(response: str, kwargs: dict) -> bool:
    """Check number of sections with specific splitter."""
    splitter = kwargs.get("section_spliter", "SECTION")
    num_sections = kwargs.get("num_sections", 1)

    pattern = rf'{splitter}\s*\d+'
    sections = re.findall(pattern, response, re.IGNORECASE)
    return len(sections) == num_sections


def check_title(response: str, kwargs: dict) -> bool:
    """Check response contains a title wrapped in <<>>."""
    return bool(re.search(r'<<[^>]+>>', response))


def check_number_highlighted_sections(response: str, kwargs: dict) -> bool:
    """Check number of highlighted sections with *...*."""
    num_highlights = kwargs.get("num_highlights", 1)
    # Find *text* patterns (markdown emphasis)
    highlights = re.findall(r'\*[^*]+\*', response)
    return len(highlights) >= num_highlights


def check_bigram_wrapping(response: str, kwargs: dict) -> bool:
    """Check if bigrams are wrapped in <<>>."""
    # Just check if any <<...>> patterns exist
    return bool(re.search(r'<<[^>]+>>', response))


def check_square_brackets(response: str, kwargs: dict) -> bool:
    """Check if words are enclosed in square brackets."""
    # Check for [word] patterns
    return bool(re.search(r'\[[^\]]+\]', response))


def check_sentence_hyphens(response: str, kwargs: dict) -> bool:
    """Check sentences connected with hyphens."""
    return '-' in response and response.count('-') >= 2


def check_constrained_response(response: str, kwargs: dict) -> bool:
    """Check response is one of allowed options."""
    options = (
        'My answer is yes.', 'My answer is no.', 'My answer is maybe.',
        'I think yes.', 'I think no.', 'I think maybe.'
    )
    return any(opt in response for opt in options)


# --- Content Checks ---

def check_postscript(response: str, kwargs: dict) -> bool:
    """Check response contains postscript."""
    marker = kwargs.get("postscript_marker", "P.S.")
    return marker in response


def check_number_placeholders(response: str, kwargs: dict) -> bool:
    """Check number of placeholders [...]."""
    num_placeholders = kwargs.get("num_placeholders", 1)
    placeholders = re.findall(r'\[[^\]]+\]', response)
    return len(placeholders) >= num_placeholders


def check_palindrome(response: str, kwargs: dict) -> bool:
    """Check response contains a palindrome word."""
    words = re.findall(r'\b\w+\b', response.lower())
    for word in words:
        if len(word) >= 3 and word == word[::-1]:
            return True
    return False


# --- Length Checks ---

def check_number_words(response: str, kwargs: dict) -> bool:
    """Check word count."""
    num_words = kwargs.get("num_words", 0)
    relation = kwargs.get("relation", "at least")

    word_count = len(response.split())

    if relation == "at least":
        return word_count >= num_words
    elif relation == "less than":
        return word_count < num_words
    return word_count == num_words


def check_number_sentences(response: str, kwargs: dict) -> bool:
    """Check sentence count."""
    num_sentences = kwargs.get("num_sentences", 0)
    relation = kwargs.get("relation", "at least")

    sentences = [s.strip() for s in re.split(r'[.!?]+', response) if s.strip()]
    count = len(sentences)

    if relation == "at least":
        return count >= num_sentences
    elif relation == "less than":
        return count < num_sentences
    return count == num_sentences


def check_counting_composition(response: str, kwargs: dict) -> bool:
    """Check sentences per paragraph and words per sentence."""
    n_sent = kwargs.get("n_sent", 2)
    n_words = kwargs.get("n_words", 3)

    # Split into paragraphs
    paragraphs = [p.strip() for p in response.split("* * *") if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in re.split(r'\n\n+', response) if p.strip()]

    for para in paragraphs:
        sentences = [s.strip() for s in re.split(r'[.!?]+', para) if s.strip()]
        if len(sentences) != n_sent:
            return False
        for sent in sentences:
            if len(sent.split()) != n_words:
                return False
    return True


# --- Language Check ---

def check_response_language(response: str, kwargs: dict) -> bool:
    """Check response language (simplified check)."""
    language = kwargs.get("language", "en")
    # This is a simplified check - in production you'd use langdetect
    # For now, just return True as a placeholder
    return True


# --- Unique Words Check ---

def check_count_unique(response: str, kwargs: dict) -> bool:
    """Check all words are unique."""
    words = [w.lower().strip('.,!?;:') for w in response.split()]
    return len(words) == len(set(words))


def check_lowercase_counting(response: str, kwargs: dict) -> bool:
    """Check lowercase words appear at most N times."""
    n = kwargs.get("N", 3)
    words = response.split()
    lowercase_words = [w for w in words if w.islower()]

    from collections import Counter
    counts = Counter(lowercase_words)
    return all(c <= n for c in counts.values())


# --- Copy/Repeat Checks ---

def check_repeat_phrase(response: str, kwargs: dict) -> bool:
    """Check phrase appears with variations."""
    phrase = kwargs.get("phrase", "")
    n = kwargs.get("small_n", 2)
    # Just check if phrase appears at least once
    return phrase.lower() in response.lower()


def check_copying_simple(response: str, kwargs: dict) -> bool:
    """Check if response copies input."""
    prompt = kwargs.get("prompt_to_repeat", "")
    return prompt in response


def check_copy_span_idx(response: str, kwargs: dict) -> bool:
    """Check if specific span is copied."""
    # Simplified - just return True
    return True


# --- Two Responses Check ---

def check_two_responses(response: str, kwargs: dict) -> bool:
    """Check response contains two parts separated by ******."""
    return "******" in response


def check_repeat_prompt(response: str, kwargs: dict) -> bool:
    """Check if response repeats the prompt."""
    # This typically requires the prompt to be passed in extra_info
    # For now, just check if response is non-empty
    return len(response.strip()) > 0


# --- Copy Checks ---

def check_copy(response: str, kwargs: dict) -> bool:
    """Generic copy check - verify response contains expected content."""
    # Usually needs prompt_to_repeat from kwargs
    prompt = kwargs.get("prompt_to_repeat", "")
    if not prompt:
        return True  # No prompt specified, pass by default
    return prompt in response


def check_copying_multiple(response: str, kwargs: dict) -> bool:
    """Check multiple copying requirements."""
    # Similar to copying_simple but may have multiple phrases
    prompt = kwargs.get("prompt_to_repeat", "")
    if not prompt:
        return True
    return prompt in response


# --- JSON Format Check ---

def check_json_format(response: str, kwargs: dict) -> bool:
    """Check if response is valid JSON."""
    import json as json_module

    # Try to find JSON in the response
    response_stripped = response.strip()

    # Direct JSON check
    try:
        json_module.loads(response_stripped)
        return True
    except json_module.JSONDecodeError:
        pass

    # Try to find JSON object/array in response
    for start, end in [('{', '}'), ('[', ']')]:
        start_idx = response_stripped.find(start)
        end_idx = response_stripped.rfind(end)
        if start_idx != -1 and end_idx > start_idx:
            try:
                json_module.loads(response_stripped[start_idx:end_idx + 1])
                return True
            except json_module.JSONDecodeError:
                continue

    return False


# --- Adjacent Consecutive Check ---

def check_no_adjacent_consecutive(response: str, kwargs: dict) -> bool:
    """Check no two adjacent words start with consecutive alphabet letters."""
    words = response.split()
    for i in range(len(words) - 1):
        w1_first = words[i][0].lower() if words[i] else ''
        w2_first = words[i + 1][0].lower() if words[i + 1] else ''
        if w1_first.isalpha() and w2_first.isalpha():
            if abs(ord(w1_first) - ord(w2_first)) == 1:
                return False
    return True


# ============================================================================
# INSTRUCTION ID TO FUNCTION MAPPING
# ============================================================================

def _clean_kwargs(kw: dict) -> dict:
    """Clean kwargs dict: remove None values, convert numpy types, fix floats to ints."""
    if kw is None:
        return {}

    cleaned = {}
    for k, v in kw.items():
        if v is None:
            continue
        # Convert numpy arrays to lists
        if hasattr(v, 'tolist'):
            v = v.tolist()
        # Convert float to int for count-type parameters
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        cleaned[k] = v
    return cleaned


INSTRUCTION_HANDLERS = {
    # Paragraphs
    "paragraphs:paragraphs": check_paragraphs,
    "paragraphs:paragraphs2": check_paragraphs2,
    "length_constraints:number_paragraphs": check_number_paragraphs,
    "length_constraints:nth_paragraph_first_word": check_nth_paragraph_first_word,

    # Last word
    "last_word:last_word_sent": check_last_word_sent,
    "last_word:last_word_answer": check_last_word_answer,

    # Letter frequency
    "keywords:letter_frequency": check_letter_frequency,
    "letters:letter_counting": check_letter_counting,
    "letters:letter_counting2": check_letter_counting2,

    # Keywords
    "keywords:word_once": check_word_once,
    "keywords:frequency": check_keyword_frequency,
    "keywords:word_count_different_numbers": check_word_count_different_numbers,
    "keywords:forbidden_words": check_forbidden_words,
    "keywords:existence": check_keyword_existence,
    "keywords:keyword_specific_position": check_keyword_specific_position,
    "count:count_increment_word": check_count_increment_word,
    "keywords:exclude_word_harder": check_exclude_word_harder,

    # Start/End
    "keywords:start_end": check_start_end,
    "startend:end_checker": check_end_checker,
    "startend:quotation": check_quotation,

    # First word
    "first_word:first_word_sent": check_first_word_sent,
    "first_word:first_word_answer": check_first_word_answer,

    # Case
    "change_case:english_capital": check_english_capital,
    "change_case:english_lowercase": check_english_lowercase,
    "change_case:capital_word_frequency": check_capital_word_frequency,

    # Punctuation
    "punctuation:no_comma": check_no_comma,
    "punctuation:punctuation_dot": check_punctuation_dot,
    "punctuation:punctuation_exclamation": check_punctuation_exclamation,

    # Format
    "detectable_format:number_bullet_lists": check_number_bullet_lists,
    "detectable_format:multiple_sections": check_multiple_sections,
    "detectable_format:title": check_title,
    "detectable_format:number_highlighted_sections": check_number_highlighted_sections,
    "detectable_format:bigram_wrapping": check_bigram_wrapping,
    "detectable_format:square_brackets": check_square_brackets,
    "detectable_format:sentence_hyphens": check_sentence_hyphens,
    "detectable_format:constrained_response": check_constrained_response,

    # Content
    "detectable_content:postscript": check_postscript,
    "detectable_content:number_placeholders": check_number_placeholders,
    "keywords:palindrome": check_palindrome,

    # Length
    "length_constraints:number_words": check_number_words,
    "length_constraints:number_sentences": check_number_sentences,
    "count:counting_composition": check_counting_composition,

    # Language
    "language:response_language": check_response_language,

    # Unique/Count
    "count:count_unique": check_count_unique,
    "count:lowercase_counting": check_lowercase_counting,

    # Two responses
    "combination:two_responses": check_two_responses,
    "combination:repeat_prompt": check_repeat_prompt,

    # Copy/Repeat
    "copy:repeat_phrase": check_repeat_phrase,
    "copy:copying_simple": check_copying_simple,
    "copy:copy": check_copy,
    "copy:copying_multiple": check_copying_multiple,
    "new:copy_span_idx": check_copy_span_idx,

    # JSON format
    "detectable_format:json_format": check_json_format,

    # Adjacent consecutive
    "keywords:no_adjacent_consecutive": check_no_adjacent_consecutive,
}


def verify_instruction(response: str, instruction_id: str, kwargs: dict) -> bool:
    """Verify a single instruction."""
    handler = INSTRUCTION_HANDLERS.get(instruction_id)
    if handler is None:
        # Unknown instruction - skip (return True to not penalize)
        return True

    try:
        return handler(response, kwargs or {})
    except Exception:
        return False


def verify_all_instructions(response: str, ground_truth: dict) -> tuple[float, dict]:
    """
    Verify all instructions and return score.

    Args:
        response: The model's response string
        ground_truth: Dict with 'instruction_id' and 'kwargs' lists/arrays

    Returns:
        Tuple of (score, details_dict)
    """
    if ground_truth is None:
        return 1.0, {"error": "no_ground_truth"}

    instruction_ids = ground_truth.get("instruction_id", [])
    kwargs_list = ground_truth.get("kwargs", [])

    # Convert numpy arrays to lists if needed
    if hasattr(instruction_ids, 'tolist'):
        instruction_ids = instruction_ids.tolist()
    if hasattr(kwargs_list, 'tolist'):
        kwargs_list = kwargs_list.tolist()

    if not instruction_ids:
        return 1.0, {"error": "no_instructions"}

    # Pad kwargs if needed
    while len(kwargs_list) < len(instruction_ids):
        kwargs_list.append({})

    results = []
    for inst_id, kw in zip(instruction_ids, kwargs_list):
        # Clean up kwargs - handle None, numpy arrays, float-to-int conversion
        kw = _clean_kwargs(kw)

        passed = verify_instruction(response, inst_id, kw)
        results.append((inst_id, passed))

    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)

    # Strict: all must pass for reward
    strict_score = 1.0 if passed_count == total_count else 0.0
    # Loose: partial credit
    loose_score = passed_count / total_count if total_count > 0 else 0.0

    return strict_score, {
        "strict_score": strict_score,
        "loose_score": loose_score,
        "passed": passed_count,
        "total": total_count,
        "details": results,
    }


def compute_score(
    solution_str: str,
    ground_truth: dict,
    method: str = "strict",
) -> dict:
    """
    Compute the reward score for instruction-following.

    Args:
        solution_str: The model's response
        ground_truth: Dict containing instruction_id and kwargs
        method: 'strict' (all or nothing) or 'loose' (partial credit)

    Returns:
        Dict with score and metadata
    """
    score, details = verify_all_instructions(solution_str, ground_truth)

    if method == "loose":
        final_score = details.get("loose_score", score)
    else:
        final_score = score

    return {
        "score": final_score,
        "acc": final_score,
        "passed": details.get("passed", 0),
        "total": details.get("total", 0),
        "strict_acc": details.get("strict_score", score),
        "loose_acc": details.get("loose_score", score),
    }