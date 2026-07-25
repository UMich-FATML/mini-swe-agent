import copy
import json
import re

import litellm
from transformers import AutoTokenizer

from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_ARGUMENT_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


class LitellmTextCompletionModel(LitellmModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(litellm.get_llm_provider(self.config.model_name)[0])

    def _query(self, prompt: str, **kwargs):
        try:
            response = litellm.text_completion(
                model=self.config.model_name,
                prompt=prompt,
                **(self.config.model_kwargs | kwargs),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise e
        response._hidden_params["starts_with_thinking"] = prompt.rstrip().endswith("<think>")
        return response

    def _prepare_messages_for_api(self, prompt: str) -> str:
        return prompt

    def query(self, messages: list[dict], *, add_generation_prompt: bool = True, **kwargs) -> dict:
        messages = copy.deepcopy(LitellmModel._prepare_messages_for_api(self, messages))
        for message in messages:
            for tool_call in message.get("tool_calls") or []:
                arguments = tool_call["function"]["arguments"]
                if isinstance(arguments, str):
                    tool_call["function"]["arguments"] = json.loads(arguments)
        return super().query(
            self.tokenizer.apply_chat_template(
                messages,
                tools=[BASH_TOOL],
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            ),
            **kwargs,
        )

    def _parse_completion(self, response) -> tuple[str | None, str, list]:
        text = response.choices[0].text or ""
        starts_with_thinking = getattr(response._hidden_params, "starts_with_thinking", False)
        if "</think>" in text:
            reasoning, content = text.split("</think>", 1)
            reasoning = reasoning.removeprefix("<think>")
        elif starts_with_thinking:
            reasoning, content = text, ""
        else:
            reasoning, content = None, text

        tool_calls = []
        for index, match in enumerate(_TOOL_CALL_RE.finditer(content)):
            body = match.group(1)
            name, separator, argument_text = body.partition("<arg_key>")
            argument_text = f"<arg_key>{argument_text}" if separator else ""
            arguments = _ARGUMENT_RE.findall(argument_text)
            tool_calls.append(
                litellm.ChatCompletionMessageToolCall(
                    function={
                        "name": name.strip(),
                        "arguments": (
                            json.dumps({key.strip(): value for key, value in arguments})
                            if not _ARGUMENT_RE.sub("", argument_text).strip()
                            else "{"
                        ),
                    },
                    id=f"call_{response.id}_{index}",
                    type="function",
                )
            )
        return reasoning, _TOOL_CALL_RE.sub("", content).strip(), tool_calls

    def _parse_actions(self, response) -> list[dict]:
        return parse_toolcall_actions(
            self._parse_completion(response)[2],
            format_error_template=self.config.format_error_template,
            template_kwargs={"finish_reason": response.choices[0].finish_reason},
        )

    def _response_to_message(self, response) -> dict:
        reasoning, content, tool_calls = self._parse_completion(response)
        return litellm.Message(
            role="assistant",
            content=content,
            tool_calls=tool_calls or None,
            reasoning_content=reasoning,
        ).model_dump()
