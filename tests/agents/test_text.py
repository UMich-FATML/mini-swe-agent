import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from minisweagent.agents.text import TextAgent, TextAgentConfig
from minisweagent.environments.local import LocalEnvironment


class PromptModel:
    def __init__(self):
        self.prompt = ""

    def query(self, prompt: str, **kwargs) -> dict:
        self.prompt = prompt
        return {
            "role": "assistant",
            "content": "done",
            "extra": {"actions": [], "cost": 0.25},
        }


def save_tokenizer(path):
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
    ).save_pretrained(path)


@pytest.mark.parametrize(
    ("config", "missing_field"),
    [
        ({"prompt_template": "{{ messages }}"}, "tokenizer_name"),
        ({"tokenizer_name": "tokenizer"}, "prompt_template"),
    ],
)
def test_text_agent_config_requires_tokenizer_and_template(config, missing_field):
    with pytest.raises(ValueError, match=missing_field):
        TextAgentConfig(system_template="system", instance_template="instance", **config)


def test_text_agent_renders_full_messages_with_optional_generation_prompt(tmp_path):
    save_tokenizer(tmp_path)
    model = PromptModel()
    agent = TextAgent(
        model,
        LocalEnvironment(),
        system_template="system",
        instance_template="instance",
        tokenizer_name=str(tmp_path),
        prompt_template=(
            "{% for message in messages %}"
            "{{ message.role }}:{{ message.content }}:{{ message.get('extra', {}).get('marker', '') }}\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}"
        ),
    )
    agent.messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "task", "extra": {"marker": "kept"}},
    ]

    assert agent._query_model(add_generation_prompt=False)["content"] == "done"
    assert model.prompt == "system:instructions:\nuser:task:kept\n"
    assert agent.query()["content"] == "done"
    assert model.prompt == "system:instructions:\nuser:task:kept\nassistant:"
    assert agent.messages[-1]["role"] == "assistant"
    assert agent.cost == 0.25
    assert agent.n_calls == 1
