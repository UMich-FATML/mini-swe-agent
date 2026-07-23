import litellm
import pytest

from minisweagent.exceptions import FormatError
from minisweagent.models.litellm_text_completion_model import LitellmTextCompletionModel


def make_response(text: str, finish_reason: str = "stop") -> litellm.TextCompletionResponse:
    return litellm.TextCompletionResponse(
        id="response",
        object="text_completion",
        created=0,
        model="test-model",
        choices=[{"index": 0, "text": text, "finish_reason": finish_reason}],
        usage=None,
    )


class DeterministicTextCompletionModel(LitellmTextCompletionModel):
    def __init__(self, response):
        super().__init__(model_name="test-model")
        self.response = response
        self.prompt = ""

    def _query(self, prompt: str, **kwargs):
        self.prompt = prompt
        return self.response

    def _calculate_cost(self, response) -> dict[str, float]:
        return {"cost": 0.25}


def test_text_completion_query_converts_response_and_parses_action(reset_global_stats):
    response = make_response("reasoning\n```mswea_bash_command\necho hello\n```")
    model = DeterministicTextCompletionModel(response)

    message = model.query("rendered prompt")

    assert model.prompt == "rendered prompt"
    assert message["role"] == "assistant"
    assert message["content"] == response.choices[0].text
    assert message["extra"]["actions"] == [{"command": "echo hello"}]
    assert message["extra"]["response"] == response.model_dump()
    assert message["extra"]["cost"] == 0.25


def test_text_completion_format_error_persists_response_and_finish_reason(reset_global_stats):
    response = make_response("no action", finish_reason="length")
    model = DeterministicTextCompletionModel(response)
    model.config.format_error_template = "{{ finish_reason }}"

    with pytest.raises(FormatError) as exc:
        model.query("rendered prompt")

    assert exc.value.messages[0]["content"] == "length"
    assert exc.value.messages[0]["extra"]["response"] == response.model_dump(mode="json")
    assert exc.value.messages[0]["extra"]["cost"] == 0.25
