from minisweagent.agents.default_text_completions import DefaultTextCompletionsAgent
from minisweagent.environments.local import LocalEnvironment


class PromptModel:
    def __init__(self):
        self.messages = []
        self.add_generation_prompt = None

    def query(self, messages: list[dict], *, add_generation_prompt: bool = True, **kwargs) -> dict:
        self.messages = list(messages)
        self.add_generation_prompt = add_generation_prompt
        return {
            "role": "assistant",
            "content": "done",
            "extra": {"actions": [], "cost": 0.25},
        }


def test_default_text_completions_agent_forwards_messages_with_optional_generation_prompt():
    model = PromptModel()
    agent = DefaultTextCompletionsAgent(
        model,
        LocalEnvironment(),
        system_template="system",
        instance_template="instance",
    )
    agent.messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "task", "extra": {"marker": "kept"}},
    ]

    assert agent._query_model(add_generation_prompt=False)["content"] == "done"
    assert model.messages == agent.messages
    assert model.add_generation_prompt is False
    assert agent.query()["content"] == "done"
    assert model.messages == agent.messages[:-1]
    assert model.add_generation_prompt is True
    assert agent.messages[-1]["role"] == "assistant"
    assert agent.cost == 0.25
    assert agent.n_calls == 1
