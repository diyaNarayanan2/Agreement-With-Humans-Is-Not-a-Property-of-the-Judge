"""SummEval judge prompts. G-Eval-style rubrics, one per dimension."""

RUBRICS = {
    "coherence": (
        "Coherence (1-5) - the collective quality of all sentences. The summary should be "
        "well-structured and well-organized: not merely a heap of related information, but "
        "building from sentence to sentence into a coherent body of information about a topic."),
    "consistency": (
        "Consistency (1-5) - the factual alignment between the summary and the summarized "
        "source. A factually consistent summary contains only statements that are entailed by "
        "the source document. Penalize summaries that contain hallucinated facts."),
    "fluency": (
        "Fluency (1-5) - the quality of individual sentences. Sentences should have no "
        "formatting problems, capitalization errors or obviously ungrammatical constructions "
        "that make the text difficult to read."),
    "relevance": (
        "Relevance (1-5) - selection of important content from the source. The summary should "
        "include only important information from the source document. Penalize summaries that "
        "contain redundancies and excess information."),
}

SYSTEM = ("You are an expert evaluator of text summaries. You rate summaries on a 1-5 scale "
          "and reply with a single digit and nothing else.")

TEMPLATE = """You will be given one summary written for a news article.

Your task is to rate the summary on one metric.

Evaluation Criteria:
{rubric}

Source Article:
{article}

Summary:
{summary}

Give your rating as a single digit from 1 to 5. Respond with the digit only."""


def build_chat(dimension, article, summary, max_article_chars=6000):
    """Returns a messages list for the chat template."""
    if dimension not in RUBRICS:
        raise ValueError(f"unknown dimension {dimension!r}")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TEMPLATE.format(
            rubric=RUBRICS[dimension],
            article=article[:max_article_chars],
            summary=summary)},
    ]
