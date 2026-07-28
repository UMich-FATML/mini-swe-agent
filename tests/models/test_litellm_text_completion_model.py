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
        self.response._hidden_params["starts_with_thinking"] = prompt.rstrip().endswith("<think>")
        return self.response

    def _calculate_cost(self, response) -> dict[str, float]:
        return {"cost": 0.25}


def save_tokenizer(path):
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
        chat_template=(
            "{% for tool in tools %}TOOL:{{ tool.function.name }}:"
            "{{ tool.function.parameters.properties.command.type }}{{ '\\n' }}{% endfor %}"
            "{% for message in messages %}"
            "{{ message.role }}:"
            "{% if message.reasoning_content is defined %}<think>{{ message.reasoning_content }}</think>{% endif %}"
            "{{ message.content }}"
            "{% for tool_call in message.tool_calls or [] %}"
            "<tool_call>{{ tool_call.function.name }}"
            "{% for key, value in tool_call.function.arguments.items() %}"
            "<arg_key>{{ key }}</arg_key><arg_value>{{ value }}</arg_value>"
            "{% endfor %}</tool_call>"
            "{% endfor %}"
            "{% if message.tool_call_id is defined %}:{{ message.tool_call_id }}{% endif %}{{ '\\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}assistant:<think>{% endif %}"
        ),
    ).save_pretrained(path)


def test_text_completion_uses_default_toolcall_protocol(tmp_path, reset_global_stats):
    save_tokenizer(tmp_path)
    response = make_response(
        "private reasoning</think>visible response"
        "<tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value></tool_call>"
        "<tool_call>bash<arg_key>command</arg_key><arg_value>printf 'a\\nb'</arg_value></tool_call>"
    )
    model = DeterministicTextCompletionModel(response, tmp_path)
    messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "task", "extra": {"marker": "not sent"}},
    ]

    message = model.query(messages)

    assert model.prompt.startswith("TOOL:bash:string\nsystem:instructions\nuser:task\n")
    assert model.prompt.endswith("assistant:<think>")
    assert "not sent" not in model.prompt
    assert message["role"] == "assistant"
    assert message["reasoning_content"] == "private reasoning"
    assert message["content"] == "visible response"
    assert message["function_call"] is None
    assert message["provider_specific_fields"] is None
    assert message["tool_calls"] == [
        {
            "id": "call_response_0",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "pwd"}'},
        },
        {
            "id": "call_response_1",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "printf \'a\\\\nb\'"}'},
        },
    ]
    assert message["extra"]["actions"] == [
        {"command": "pwd", "tool_call_id": "call_response_0"},
        {"command": "printf 'a\\nb'", "tool_call_id": "call_response_1"},
    ]
    assert message["extra"]["response"] == response.model_dump()
    assert message["extra"]["cost"] == 0.25

    observations = model.format_observation_messages(
        message,
        [
            {"output": "/workspace\n", "returncode": 0, "exception_info": None},
            {"output": "a\nb", "returncode": 0, "exception_info": None},
        ],
    )
    assert [observation["role"] for observation in observations] == ["tool", "tool"]
    assert [observation["tool_call_id"] for observation in observations] == [
        "call_response_0",
        "call_response_1",
    ]

    model.query([*messages, message, *observations], add_generation_prompt=False)
    assert "<tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value></tool_call>" in model.prompt
    assert "tool:<returncode>0</returncode>" in model.prompt
    assert ":call_response_0" in model.prompt
    assert not model.prompt.endswith("assistant:<think>")


def test_text_completion_without_thinking_prefix_parses_visible_tool_call(tmp_path, reset_global_stats):
    save_tokenizer(tmp_path)
    model = DeterministicTextCompletionModel(
        make_response(
            "visible response<tool_call>bash<arg_key>command</arg_key><arg_value>echo hello</arg_value></tool_call>"
        ),
        tmp_path,
    )

    message = model.query(
        [
            {"role": "user", "content": "task"},
            {"role": "assistant", "reasoning_content": "Check missing cases.", "content": ""},
        ],
        add_generation_prompt=False,
    )

    assert model.prompt.endswith("assistant:<think>Check missing cases.</think>\n")
    assert "reasoning_content" not in message
    assert message["function_call"] is None
    assert message["provider_specific_fields"] is None
    assert message["tool_calls"] is not None
    assert message["content"] == "visible response"
    assert message["extra"]["actions"] == [{"command": "echo hello", "tool_call_id": "call_response_0"}]


def test_text_completion_does_not_execute_truncated_reasoning(tmp_path, reset_global_stats):
    save_tokenizer(tmp_path)
    response = make_response(
        "unfinished reasoning <tool_call>bash<arg_key>command</arg_key><arg_value>echo hidden</arg_value></tool_call>",
        finish_reason="length",
    )
    model = DeterministicTextCompletionModel(response, tmp_path)
    model.config.format_error_template = "{{ finish_reason }}:{{ has_tool_calls }}"

    with pytest.raises(FormatError) as exc:
        model.query([{"role": "user", "content": "task"}])

    assert exc.value.messages[0]["content"] == "length:False"
    assert exc.value.messages[0]["extra"]["response"] == response.model_dump(mode="json")
    assert exc.value.messages[0]["extra"]["cost"] == 0.25


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (
            "</think><tool_call>python<arg_key>command</arg_key><arg_value>pass</arg_value></tool_call>",
            "Unknown tool 'python'.",
        ),
        (
            "</think><tool_call>bash<arg_key>command</arg_key><arg_value>echo hello</tool_call>",
            "Error parsing tool call arguments:",
        ),
    ],
)
def test_text_completion_rejects_invalid_complete_tool_calls(tmp_path, reset_global_stats, text, error):
    save_tokenizer(tmp_path)
    response = make_response(text)
    model = DeterministicTextCompletionModel(response, tmp_path)
    model.config.format_error_template = "{{ has_tool_calls }}:{{ error }}"

    with pytest.raises(FormatError) as exc:
        model.query([{"role": "user", "content": "task"}])

    assert exc.value.messages[0]["content"].startswith(f"True:{error}")
    assert exc.value.messages[0]["extra"]["response"] == response.model_dump(mode="json")
    assert exc.value.messages[0]["extra"]["cost"] == 0.25
