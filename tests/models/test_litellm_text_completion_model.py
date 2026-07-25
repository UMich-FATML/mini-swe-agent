import litellm
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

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
    def __init__(self, response, tokenizer_path):
        super().__init__(model_name=f"hosted_vllm/{tokenizer_path}")
        self.response = response
        self.prompt = ""

    def _query(self, prompt: str, **kwargs):
        self.prompt = prompt
        return self.response

    def _calculate_cost(self, response) -> dict[str, float]:
        return {"cost": 0.25}


def save_tokenizer(path):
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
        chat_template=(
            "{% for message in messages %}"
            "{{ message.role }}:{{ message.content }}:{{ message.get('extra', {}).get('marker', '') }}\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}"
        ),
    ).save_pretrained(path)


def test_text_completion_renders_messages_converts_response_and_parses_action(tmp_path, reset_global_stats):
    save_tokenizer(tmp_path)
    response = make_response("reasoning\n```mswea_bash_command\necho hello\n```")
    model = DeterministicTextCompletionModel(response, tmp_path)
    messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "task", "extra": {"marker": "kept"}},
    ]

    message = model.query(messages, add_generation_prompt=False)

    assert model.prompt == "system:instructions:\nuser:task:kept\n"
    assert message["role"] == "assistant"
    assert message["content"] == response.choices[0].text
    assert message["extra"]["actions"] == [{"command": "echo hello"}]
    assert message["extra"]["response"] == response.model_dump()
    assert message["extra"]["cost"] == 0.25
    model.query(messages)
    assert model.prompt == "system:instructions:\nuser:task:kept\nassistant:"


def test_text_completion_format_error_persists_response_and_finish_reason(tmp_path, reset_global_stats):
    save_tokenizer(tmp_path)
    response = make_response("no action", finish_reason="length")
    model = DeterministicTextCompletionModel(response, tmp_path)
    model.config.format_error_template = "{{ finish_reason }}"

    with pytest.raises(FormatError) as exc:
        model.query([{"role": "user", "content": "task"}])

    assert exc.value.messages[0]["content"] == "length"
    assert exc.value.messages[0]["extra"]["response"] == response.model_dump(mode="json")
    assert exc.value.messages[0]["extra"]["cost"] == 0.25
