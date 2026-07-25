from minisweagent.agents.default import DefaultAgent


class DefaultTextCompletionsAgent(DefaultAgent):
    required_model_class = "litellm_text_completion"

    def _query_model(self, add_generation_prompt: bool = True) -> dict:
        return self.model.query(self.messages, add_generation_prompt=add_generation_prompt)
