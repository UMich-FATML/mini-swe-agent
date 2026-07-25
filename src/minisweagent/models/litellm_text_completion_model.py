import litellm
from transformers import AutoTokenizer

from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from minisweagent.models.utils.actions_text import parse_regex_actions


class LitellmTextCompletionModel(LitellmTextbasedModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(litellm.get_llm_provider(self.config.model_name)[0])

    def _query(self, prompt: str, **kwargs):
        try:
            return litellm.text_completion(
                model=self.config.model_name,
                prompt=prompt,
                **(self.config.model_kwargs | kwargs),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise e

    def _prepare_messages_for_api(self, prompt: str) -> str:
        return prompt

    def query(self, messages: list[dict], *, add_generation_prompt: bool = True, **kwargs) -> dict:
        return super().query(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            ),
            **kwargs,
        )

    def _parse_actions(self, response: dict) -> list[dict]:
        return parse_regex_actions(
            response.choices[0].text or "",
            action_regex=self.config.action_regex,
            format_error_template=self.config.format_error_template,
            template_kwargs={"finish_reason": response.choices[0].finish_reason},
        )

    def _response_to_message(self, response) -> dict:
        return {"role": "assistant", "content": response.choices[0].text}
