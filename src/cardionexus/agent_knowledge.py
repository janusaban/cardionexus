"""Verified methodology questions and grounded answers."""

from cardionexus.agent_followup import normalize_question

FAQ_TOOL = "get_verified_article_faq"

MACRO_F1_QUESTIONS = {
    "why did our study choose macro f1",
    "why did our study use macro f1",
    "why did we choose macro f1 for our study",
    "why was macro f1 chosen as the primary metric",
    "why was macro f1 the primary outcome",
}

FAQ_EVIDENCE = {
    "macro_f1_rationale": {
        "knowledge-6-15": (
            "the primary outcome was ds2 macro f1",
            "the unweighted mean of the four class f1 scores",
        ),
        "knowledge-5-9": (
            "one configuration per stage was selected by mean validation macro f1",
            "with mean balanced accuracy as a secondary criterion",
            "validation macro f1, with balanced accuracy as a tie-breaker",
        ),
    },
}


def resolve_article_faq(question: str) -> str | None:
    """Recognize reviewed standalone methodology questions."""

    if normalize_question(question) in MACRO_F1_QUESTIONS:
        return "macro_f1_rationale"

    return None


def select_verified_faq_passages(
    topic: str,
    records: list[dict],
) -> list[dict]:
    """Require the expected reviewed source passages."""

    if topic not in FAQ_EVIDENCE:
        raise ValueError("Unknown verified methodology topic.")

    by_id = {
        record["id"]: record
        for record in records
    }

    selected = []

    for record_id, phrases in FAQ_EVIDENCE[topic].items():

        record = by_id.get(record_id)

        if record is None:
            raise ValueError(
                f"Required article evidence unavailable: {record_id}"
            )

        content = " ".join(
            record["text"].casefold().split()
        )

        if not all(phrase in content for phrase in phrases):
            raise ValueError(
                f"Article evidence has changed: {record_id}"
            )

        selected.append(record)

    return selected


def render_verified_faq_answer(
    topic: str,
    passages: list[dict],
) -> str:
    """Render a reviewed explanation supported by current evidence."""

    select_verified_faq_passages(topic, passages)

    if topic == "macro_f1_rationale":
        return (
            "The original study selected **DS2 macro F1** "
            "as its primary evaluation outcome.\n\n"
            "- **Equal class weighting:** Macro F1 is the "
            "unweighted mean of the F1 scores for the four "
            "heartbeat classes, N, S, V, and F.\n"
            "- **Class imbalance:** Equal weighting helps prevent "
            "performance on frequent heartbeat classes from "
            "dominating the evaluation.\n"
            "- **Precision and recall:** F1 reflects both measures, "
            "rather than considering accuracy alone.\n"
            "- **Consistent model selection:** Validation macro F1 "
            "was used during DS1 development, with balanced "
            "accuracy as a secondary criterion or tie-breaker.\n\n"
            "These properties make macro F1 appropriate for "
            "comparing classification performance across "
            "imbalanced heartbeat classes."
        )

    raise ValueError("Unknown verified methodology topic.")
