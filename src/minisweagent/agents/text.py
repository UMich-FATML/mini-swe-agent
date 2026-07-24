from transformers import AutoTokenizer

from minisweagent import Environment, Model
from minisweagent.agents.default import AgentConfig, DefaultAgent


class TextAgentConfig(AgentConfig):
    tokenizer_name: str
    prompt_template: str


class TextAgent(DefaultAgent):
    required_model_class = "litellm_text_completion"

    def __init__(self, model: Model, env: Environment, *, config_class: type = TextAgentConfig, **kwargs):
        super().__init__(model, env, config_class=config_class, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_name)

    def _query_model(self, add_generation_prompt: bool = True) -> dict:
        return self.model.query(
            self.tokenizer.apply_chat_template(
                self.messages,
                chat_template=self.config.prompt_template,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )
