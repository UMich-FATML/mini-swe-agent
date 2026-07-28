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
    def __init__(self, response, tokenizer_path, parser="glm47_moe"):
        super().__init__(
            model_name="hosted_vllm/test-model",
            tokenizer_name=str(tokenizer_path),
            reasoning_parser=parser,
            tool_call_parser=parser,
        )
        self.response = response
        self.prompt = ""

    def _query(self, prompt: str, *, starts_with_thinking=None, **kwargs):
        self.prompt = prompt
        if starts_with_thinking is None:
            starts_with_thinking = prompt.rstrip().endswith(
                "<think>" if self.config.reasoning_parser == "glm47_moe" else "<|open|>think<|sep|>"
            )
        self.response._hidden_params["starts_with_thinking"] = starts_with_thinking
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


def save_kimi_tokenizer(path):
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
        chat_template=(
            "{% for message in messages %}"
            "{% if message.role == 'assistant' %}"
            '<|open|>message role="assistant"<|sep|><|open|>think<|sep|>'
            "{{ message.reasoning_content }}"
            "<|close|>think<|sep|><|open|>response<|sep|>{{ message.content }}"
            "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
            "{% else %}"
            '<|open|>message role="{{ message.role }}"<|sep|>{{ message.content }}'
            "<|close|>message<|sep|><|end_of_msg|>"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            '<|open|>message role="assistant"<|sep|><|open|>think<|sep|>'
            "{% endif %}"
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


def test_kimi_k3_parses_reasoning_response_and_typed_tool_calls(tmp_path, reset_global_stats):
    save_kimi_tokenizer(tmp_path)
    model = DeterministicTextCompletionModel(
        make_response(
            "private reasoning"
            "<|close|>think<|sep|>"
            "<|open|> response <|sep|>visible response<|close|> response <|sep|>"
            "<|open|> tools <|sep|>"
            '<|open|> call tool="bash" index="1" <|sep|>'
            '<|open|> argument key="command" type="string" <|sep|>printf \'a\\nb\''
            "<|close|> argument <|sep|>"
            '<|open|> argument key="timeout" type="number" <|sep|>2'
            "<|close|> argument <|sep|>"
            "<|close|> call <|sep|>"
            '<|open|>call tool="bash" index="2"<|sep|>'
            '<|open|>json type="object"<|sep|>{"command":"pwd"}<|close|>json<|sep|>'
            "<|close|>call<|sep|>"
            "<|close|> tools <|sep|>"
            "<|close|> message <|sep|><|end_of_msg|>"
        ),
        tmp_path,
        "kimi_k3",
    )

    message = model.query([{"role": "user", "content": "task"}])

    assert model.prompt.endswith('<|open|>message role="assistant"<|sep|><|open|>think<|sep|>')
    assert message["reasoning_content"] == "private reasoning"
    assert message["content"] == "visible response"
    assert [call["function"] for call in message["tool_calls"]] == [
        {"name": "bash", "arguments": '{"command": "printf \'a\\\\nb\'", "timeout": 2}'},
        {"name": "bash", "arguments": '{"command": "pwd"}'},
    ]
    assert message["extra"]["actions"] == [
        {"command": "printf 'a\\nb'", "tool_call_id": "call_response_0"},
        {"command": "pwd", "tool_call_id": "call_response_1"},
    ]


def test_kimi_k3_continues_partial_advisor_reasoning(tmp_path, reset_global_stats):
    save_kimi_tokenizer(tmp_path)
    model = DeterministicTextCompletionModel(
        make_response(
            " and inspect the result"
            "<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>"
            "<|open|>tools<|sep|>"
            '<|open|>call tool="bash" index="1"<|sep|>'
            '<|open|>argument key="command" type="string"<|sep|>git status --short'
            "<|close|>argument<|sep|><|close|>call<|sep|>"
            "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"
        ),
        tmp_path,
        "kimi_k3",
    )

    message = model.query(
        [
            {"role": "user", "content": "task"},
            {"role": "assistant", "reasoning_content": "Check the tests", "content": ""},
        ],
        add_generation_prompt=False,
    )

    assert model.prompt.endswith("<|open|>think<|sep|>Check the tests")
    assert "<|open|>response<|sep|>" not in model.prompt
    assert message["reasoning_content"] == " and inspect the result"
    assert message["extra"]["actions"] == [{"command": "git status --short", "tool_call_id": "call_response_0"}]


@pytest.mark.parametrize(
    ("text", "has_tool_calls", "error"),
    [
        (
            "unfinished reasoning"
            '<|open|>tools<|sep|><|open|>call tool="bash" index="1"<|sep|>'
            '<|open|>argument key="command" type="string"<|sep|>echo hidden'
            "<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
            False,
            "No tool calls found",
        ),
        (
            "<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>"
            "<|open|>tools<|sep|>"
            '<|open|>call tool="bash" index="1"<|sep|>'
            '<|open|>argument key="command" type="string"<|sep|>echo safe'
            "<|close|>argument<|sep|><|close|>call<|sep|>"
            '<|open|>call tool="bash" index="2"<|sep|>',
            True,
            "Error parsing tool call arguments",
        ),
        (
            "<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>"
            '<|open|>tools<|sep|><|open|>call tool="bash" index="1"<|sep|>'
            '<|open|>argument key="command" type="boolean"<|sep|>true'
            "<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
            True,
            "must be a string",
        ),
    ],
)
def test_kimi_k3_rejects_truncated_or_invalid_calls(
    tmp_path,
    reset_global_stats,
    text,
    has_tool_calls,
    error,
):
    save_kimi_tokenizer(tmp_path)
    model = DeterministicTextCompletionModel(make_response(text, "length"), tmp_path, "kimi_k3")
    model.config.format_error_template = "{{ has_tool_calls }}:{{ error }}"

    with pytest.raises(FormatError) as exc:
        model.query([{"role": "user", "content": "task"}])

    assert exc.value.messages[0]["content"].startswith(f"{has_tool_calls}:")
    assert error in exc.value.messages[0]["content"]
    assert exc.value.messages[0]["extra"]["response"] == model.response.model_dump(mode="json")
