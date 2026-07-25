import inspect

from minisweagent.agents.default import AgentConfig as DefaultAgentConfig
from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.default_text_completions import AgentConfig, DefaultTextCompletionsAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel


class PromptModel:
    def __init__(self):
        self.messages = []
        self.kwargs = {}

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.messages = list(messages)
        self.kwargs = kwargs
        return {
            "role": "assistant",
            "content": "done",
            "extra": {"actions": [], "cost": 0.25},
        }


def test_default_text_completions_agent_matches_default_agent_interface():
    assert {name for name, value in DefaultTextCompletionsAgent.__dict__.items() if callable(value)} == {
        name for name, value in DefaultAgent.__dict__.items() if callable(value)
    }
    assert {name: (field.annotation, field.default) for name, field in AgentConfig.model_fields.items()} == {
        name: (field.annotation, field.default) for name, field in DefaultAgentConfig.model_fields.items()
    }
    for name, value in DefaultAgent.__dict__.items():
        if callable(value) and name != "__init__":
            assert inspect.signature(DefaultTextCompletionsAgent.__dict__[name]) == inspect.signature(value)
    assert list(inspect.signature(DefaultTextCompletionsAgent).parameters) == list(
        inspect.signature(DefaultAgent).parameters
    )
    assert inspect.signature(DefaultTextCompletionsAgent).parameters["config_class"].default is AgentConfig


def test_default_text_completions_agent_accepts_any_model_and_uses_default_query():
    assert isinstance(
        DefaultTextCompletionsAgent(
            DeterministicModel(outputs=[]),
            LocalEnvironment(),
            system_template="system",
            instance_template="instance",
        ).model,
        DeterministicModel,
    )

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

    assert agent.query()["content"] == "done"
    assert model.messages == agent.messages[:-1]
    assert model.kwargs == {}
    assert agent.messages[-1]["role"] == "assistant"
    assert agent.cost == 0.25
    assert agent.n_calls == 1
