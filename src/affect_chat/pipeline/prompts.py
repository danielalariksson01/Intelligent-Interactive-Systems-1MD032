"""Prompt-context assembly helpers."""

from affect_chat.api.schemas import AffectEstimate


def format_user_context(transcript: str, affect: AffectEstimate | None) -> str:
    """Combine the transcript and optional affect signal for an LLM request.

    Keep affect explicitly framed as an uncertain model estimate. The caller
    should provide the system prompt separately and follow the project's
    consent and privacy requirements.
    """
    if affect is None:
        return transcript

    affect_context = (
        f"Affect estimate (uncertain): {affect.label} "
        f"(confidence {affect.confidence:.2f})"
    )
    if affect.valence is not None:
        affect_context += f", valence {affect.valence:.2f}"
    if affect.arousal is not None:
        affect_context += f", arousal {affect.arousal:.2f}"

    return f"{transcript}\n\n[{affect_context}]"
