import pytest

from minisweagent.agents import get_agent, get_agent_class, get_required_model_class
from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.default_text_completions import DefaultTextCompletionsAgent
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel


class TestGetAgentClass:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("minisweagent.agents.default.DefaultAgent", DefaultAgent),
            (
                "minisweagent.agents.default_text_completions.DefaultTextCompletionsAgent",
                DefaultTextCompletionsAgent,
            ),
            ("minisweagent.agents.interactive.InteractiveAgent", InteractiveAgent),
        ],
    )
    def test_full_path(self, spec, expected):
        assert get_agent_class(spec) is expected

    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("default", DefaultAgent),
            ("default_text_completions", DefaultTextCompletionsAgent),
            ("interactive", InteractiveAgent),
        ],
    )
    def test_shorthand(self, spec, expected):
        assert get_agent_class(spec) is expected

    def test_invalid_spec(self):
        with pytest.raises(ValueError, match="Unknown agent type"):
            get_agent_class("invalid_agent")

    def test_invalid_module(self):
        with pytest.raises(ValueError, match="Unknown agent type"):
            get_agent_class("nonexistent.module.Class")

    def test_required_model_class(self):
        assert get_required_model_class({"agent_class": "default_text_completions"}) == "litellm_text_completion"
        assert get_required_model_class({}, default_type="default") == ""


class TestGetAgent:
    @pytest.fixture
    def model(self):
        return DeterministicModel(outputs=[])

    @pytest.fixture
    def env(self):
        return LocalEnvironment()

    @pytest.fixture
    def base_config(self):
        return {"system_template": "test", "instance_template": "test"}

    def test_default_type(self, model, env, base_config):
        agent = get_agent(model, env, base_config, default_type="default")
        assert isinstance(agent, DefaultAgent)

    def test_agent_class_in_config(self, model, env, base_config):
        agent = get_agent(model, env, {**base_config, "agent_class": "interactive"}, default_type="default")
        assert isinstance(agent, InteractiveAgent)

    def test_config_passed_to_agent(self, model, env, base_config):
        agent = get_agent(model, env, {**base_config, "step_limit": 42}, default_type="default")
        assert agent.config.step_limit == 42
