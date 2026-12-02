from affect_chat.api.schemas import AffectEstimate
from affect_chat.pipeline.prompts import format_user_context


def test_context_without_affect_is_transcript() -> None:
    assert format_user_context("Hello", None) == "Hello"


def test_context_labels_affect_as_uncertain() -> None:
    affect = AffectEstimate(label="happy", confidence=0.8)

    context = format_user_context("Hello", affect)

    assert context.startswith("Hello")
    assert "Affect estimate (uncertain): happy" in context
    assert "confidence 0.80" in context
