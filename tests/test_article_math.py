"""Regression tests for article mathematical formatting."""

from cardionexus.agent import (
    finalize_routed_answer,
    normalize_article_math,
)


def test_double_escaped_display_math():
    """Repair doubled backslashes in display equations."""

    answer = (
        r"$$F1,\\text{macro} = \\frac{1}{4} "
        r"\\sum_{c \\in \\{N,S,V,F\\}} F1_c$$"
    )

    expected = (
        r"$$F1,\text{macro} = \frac{1}{4} "
        r"\sum_{c \in \{N,S,V,F\}} F1_c$$"
    )

    assert normalize_article_math(answer) == expected


def test_double_escaped_inline_math():
    """Repair inline mathematical commands."""

    answer = r"The result is $\\frac{1}{4}$."

    expected = r"The result is $\frac{1}{4}$."

    assert normalize_article_math(answer) == expected


def test_valid_math_unchanged():
    """Preserve correctly formatted LaTeX."""

    answer = r"$$F_1 = \frac{2TP}{2TP+FP+FN}$$"

    assert normalize_article_math(answer) == answer


def test_matrix_row_separators_preserved():
    """Preserve legitimate LaTeX row separators."""

    answer = r"$$\begin{matrix}a & b\\c & d\end{matrix}$$"

    assert normalize_article_math(answer) == answer


def test_inline_code_unchanged():
    """Do not modify LaTeX examples inside inline code."""

    answer = r"`$$\\frac{1}{4}$$`"

    assert normalize_article_math(answer) == answer


def test_fenced_code_unchanged():
    """Do not modify fenced code blocks."""

    answer = (
        "```latex\n"
        + r"$$\\frac{1}{4}$$"
        + "\n```"
    )

    assert normalize_article_math(answer) == answer


def test_article_answer_math_normalization():
    """Verify normalization during article answer finalization."""

    evidence = [
        {
            "tool": "search_research_article",
            "arguments": {},
            "result": {
                "source": "research_article",
                "collection": "knowledge",
                "result_count": 1,
                "passages": [
                    {
                        "id": "knowledge-6-1",
                        "document": "cardionexus_article.pdf",
                        "version": "test-version",
                        "section": "Evaluation methodology",
                        "page_start": 6,
                        "page_end": 6,
                        "text": "Macro F1 averages class F1 scores.",
                    }
                ],
            },
        }
    ]

    result = finalize_routed_answer(
        "article",
        r"$$\\frac{1}{4}$$",
        evidence,
    )

    assert r"$$\frac{1}{4}$$" in result
    assert r"$$\\frac{1}{4}$$" not in result
    assert "Retrieved article sources" in result
    assert "cardionexus_article.pdf" in result