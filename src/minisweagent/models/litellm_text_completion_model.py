import copy
import html
import json
import re
from collections.abc import Callable
from typing import Any, Literal

import litellm
from transformers import AutoTokenizer

from minisweagent.models.litellm_model import LitellmModel, LitellmModelConfig
from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions

ReasoningParser = Callable[[str, bool], tuple[str | None, str]]
ToolCallParser = Callable[[str], tuple[str, list[tuple[str, str]]]]

_GLM_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_GLM_ARGUMENT_RE = re.compile(
    r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
    re.DOTALL,
)
_GLM_MARKERS = ("<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")

_XTML_OPEN = r"<\|open\|>"
_XTML_CLOSE = r"<\|close\|>"
_XTML_SEPARATOR = r"<\|sep\|>"
_XTML_ATTRS = r"(?:(?!" + _XTML_SEPARATOR + r").)*?"
_KIMI_THINK_OPEN_RE = re.compile(_XTML_OPEN + r"\s*think\s*" + _XTML_SEPARATOR)
_KIMI_THINK_CLOSE_RE = re.compile(_XTML_CLOSE + r"\s*think\s*" + _XTML_SEPARATOR)
_KIMI_RESPONSE_OPEN_RE = re.compile(_XTML_OPEN + r"\s*response\s*" + _XTML_SEPARATOR)
_KIMI_RESPONSE_CLOSE_RE = re.compile(_XTML_CLOSE + r"\s*response\s*" + _XTML_SEPARATOR)
_KIMI_TOOLS_OPEN_RE = re.compile(_XTML_OPEN + r"\s*tools\s*" + _XTML_SEPARATOR)
_KIMI_TOOLS_CLOSE_RE = re.compile(_XTML_CLOSE + r"\s*tools\s*" + _XTML_SEPARATOR)
_KIMI_MESSAGE_CLOSE_RE = re.compile(_XTML_CLOSE + r"\s*message\s*" + _XTML_SEPARATOR)
_KIMI_END_OF_MESSAGE_RE = re.compile(r"<\|end_of_msg\|>")
_KIMI_CALL_RE = re.compile(
    _XTML_OPEN
    + r"\s*call(?P<attrs>"
    + _XTML_ATTRS
    + r")"
    + _XTML_SEPARATOR
    + r"(?P<body>.*?)"
    + _XTML_CLOSE
    + r"\s*call\s*"
    + _XTML_SEPARATOR,
    re.DOTALL,
)
_KIMI_ARGUMENT_RE = re.compile(
    _XTML_OPEN
    + r"\s*argument(?P<attrs>"
    + _XTML_ATTRS
    + r")"
    + _XTML_SEPARATOR
    + r"(?P<value>.*?)"
    + _XTML_CLOSE
    + r"\s*argument\s*"
    + _XTML_SEPARATOR,
    re.DOTALL,
)
_KIMI_JSON_RE = re.compile(
    _XTML_OPEN
    + r"\s*json(?P<attrs>"
    + _XTML_ATTRS
    + r")"
    + _XTML_SEPARATOR
    + r"(?P<value>.*?)"
    + _XTML_CLOSE
    + r"\s*json\s*"
    + _XTML_SEPARATOR,
    re.DOTALL,
)
_KIMI_ATTR_RE = re.compile(r'(?P<key>[\w-]+)\s*=\s*"(?P<value>[^"]*)"')
_KIMI_PARTIAL_REASONING_SUFFIX = (
    "<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
)


def _parse_glm_reasoning(text: str, starts_with_reasoning: bool) -> tuple[str | None, str]:
    if "</think>" in text:
        reasoning, content = text.split("</think>", 1)
        return reasoning.removeprefix("<think>") or None, content
    if starts_with_reasoning or text.startswith("<think>"):
        return text.removeprefix("<think>") or None, ""
    return None, text


def _parse_kimi_reasoning(text: str, starts_with_reasoning: bool) -> tuple[str | None, str]:
    opening = _KIMI_THINK_OPEN_RE.search(text)
    start = opening.end() if opening else 0
    closing = _KIMI_THINK_CLOSE_RE.search(text, start)
    if closing:
        return text[start : closing.start()] or None, text[closing.end() :]
    if opening or starts_with_reasoning:
        return text[start:] or None, ""
    return None, text


def _parse_glm_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
    tool_calls = []
    for match in _GLM_TOOL_CALL_RE.finditer(text):
        name, separator, argument_text = match.group(1).partition("<arg_key>")
        argument_text = f"<arg_key>{argument_text}" if separator else ""
        arguments = _GLM_ARGUMENT_RE.findall(argument_text)
        tool_calls.append(
            (
                name.strip(),
                (
                    json.dumps({key.strip(): value for key, value in arguments}, ensure_ascii=False)
                    if not _GLM_ARGUMENT_RE.sub("", argument_text).strip()
                    else "{"
                ),
            )
        )
    content = _GLM_TOOL_CALL_RE.sub("", text)
    if any(marker in content for marker in _GLM_MARKERS):
        tool_calls.append(("", "{"))
    return content.strip(), tool_calls


def _kimi_attrs(text: str) -> dict[str, str]:
    return {match["key"]: html.unescape(match["value"]) for match in _KIMI_ATTR_RE.finditer(text)}


def _parse_kimi_call(match: re.Match) -> tuple[str, str]:
    name = _kimi_attrs(match["attrs"]).get("tool", "")
    body = match["body"]
    argument_matches = list(_KIMI_ARGUMENT_RE.finditer(body))
    json_matches = list(_KIMI_JSON_RE.finditer(body))
    if _KIMI_JSON_RE.sub("", _KIMI_ARGUMENT_RE.sub("", body)).strip() or len(json_matches) > 1:
        return name, "{"
    if json_matches:
        if argument_matches:
            return name, "{"
        try:
            arguments = json.loads(json_matches[0]["value"])
        except json.JSONDecodeError:
            return name, "{"
        return (name, json.dumps(arguments, ensure_ascii=False)) if isinstance(arguments, dict) else (name, "{")

    arguments: dict[str, Any] = {}
    for argument in argument_matches:
        attrs = _kimi_attrs(argument["attrs"])
        key = attrs.get("key", "")
        if not key:
            return name, "{"
        if attrs.get("type", "string") == "string":
            arguments[key] = argument["value"]
            continue
        try:
            arguments[key] = json.loads(argument["value"])
        except json.JSONDecodeError:
            return name, "{"
    return name, json.dumps(arguments, ensure_ascii=False)


def _strip_kimi_content(text: str) -> str:
    opening = _KIMI_RESPONSE_OPEN_RE.search(text)
    if opening:
        closing = _KIMI_RESPONSE_CLOSE_RE.search(text, opening.end())
        text = text[opening.end() : closing.start()] if closing else text[opening.end() :]
    else:
        text = _KIMI_RESPONSE_CLOSE_RE.sub("", text)
    return _KIMI_END_OF_MESSAGE_RE.sub("", _KIMI_MESSAGE_CLOSE_RE.sub("", text)).strip()


def _parse_kimi_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
    opening = _KIMI_TOOLS_OPEN_RE.search(text)
    if not opening:
        malformed = _KIMI_TOOLS_CLOSE_RE.search(text) or _KIMI_CALL_RE.search(text)
        return _strip_kimi_content(text), ([("", "{")] if malformed else [])

    before = text[: opening.start()]
    closing = _KIMI_TOOLS_CLOSE_RE.search(text, opening.end())
    section = text[opening.end() : closing.start()] if closing else text[opening.end() :]
    matches = list(_KIMI_CALL_RE.finditer(section))
    tool_calls = [_parse_kimi_call(match) for match in matches]
    trailing = text[closing.end() :] if closing else ""
    malformed = (
        closing is None
        or not matches
        or bool(_KIMI_CALL_RE.sub("", section).strip())
        or bool(
            _KIMI_END_OF_MESSAGE_RE.sub(
                "",
                _KIMI_MESSAGE_CLOSE_RE.sub("", trailing),
            ).strip()
        )
        or (_KIMI_RESPONSE_OPEN_RE.search(before) is not None and _KIMI_RESPONSE_CLOSE_RE.search(before) is None)
    )
    if malformed:
        tool_calls.append(("", "{"))
    return _strip_kimi_content(before), tool_calls


_REASONING_PARSERS: dict[str, ReasoningParser] = {
    "glm47_moe": _parse_glm_reasoning,
    "kimi_k3": _parse_kimi_reasoning,
}
_TOOL_CALL_PARSERS: dict[str, ToolCallParser] = {
    "glm47_moe": _parse_glm_tool_calls,
    "kimi_k3": _parse_kimi_tool_calls,
}


class LitellmTextCompletionModelConfig(LitellmModelConfig):
    tokenizer_name: str | None = None
    """Tokenizer to use instead of the provider-stripped model name."""
    tokenizer_kwargs: dict[str, Any] = {}
    """Additional arguments passed to AutoTokenizer.from_pretrained."""
    reasoning_parser: Literal["glm47_moe", "kimi_k3"]
    """Parser for separating private reasoning from the generated response."""
    tool_call_parser: Literal["glm47_moe", "kimi_k3"]
    """Parser for converting model-native tool calls to OpenAI tool calls."""


class LitellmTextCompletionModel(LitellmModel):
    def __init__(self, **kwargs: Any):
        super().__init__(config_class=LitellmTextCompletionModelConfig, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.tokenizer_name or litellm.get_llm_provider(self.config.model_name)[0],
            **self.config.tokenizer_kwargs,
        )

    def _query(self, prompt: str, *, starts_with_thinking: bool | None = None, **kwargs: Any):
        try:
            response = litellm.text_completion(
                model=self.config.model_name,
                prompt=prompt,
                **(self.config.model_kwargs | kwargs),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise e
        if starts_with_thinking is None:
            starts_with_thinking = prompt.rstrip().endswith(
                "<think>" if self.config.reasoning_parser == "glm47_moe" else "<|open|>think<|sep|>"
            )
        response._hidden_params["starts_with_thinking"] = starts_with_thinking
        return response

    def _prepare_messages_for_api(self, prompt: str) -> str:
        return prompt

    def query(self, messages: list[dict], *, add_generation_prompt: bool = True, **kwargs: Any) -> dict:
        messages = copy.deepcopy(LitellmModel._prepare_messages_for_api(self, messages))
        for message in messages:
            for tool_call in message.get("tool_calls") or []:
                arguments = tool_call["function"]["arguments"]
                if isinstance(arguments, str):
                    tool_call["function"]["arguments"] = json.loads(arguments)
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=[BASH_TOOL],
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        starts_with_thinking = None
        if (
            not add_generation_prompt
            and self.config.reasoning_parser == "kimi_k3"
            and messages
            and messages[-1].get("role") == "assistant"
            and messages[-1].get("reasoning_content")
            and not messages[-1].get("content")
            and not messages[-1].get("tool_calls")
        ):
            if not prompt.endswith(_KIMI_PARTIAL_REASONING_SUFFIX):
                raise ValueError("Kimi K3 tokenizer did not render the expected partial reasoning suffix")
            prompt = prompt.removesuffix(_KIMI_PARTIAL_REASONING_SUFFIX)
            starts_with_thinking = True
        return super().query(prompt, starts_with_thinking=starts_with_thinking, **kwargs)

    def _parse_completion(self, response) -> tuple[str | None, str, list]:
        reasoning, text = _REASONING_PARSERS[self.config.reasoning_parser](
            response.choices[0].text or "",
            getattr(response._hidden_params, "starts_with_thinking", False),
        )
        content, parsed_tool_calls = _TOOL_CALL_PARSERS[self.config.tool_call_parser](text)
        return (
            reasoning,
            content,
            [
                litellm.ChatCompletionMessageToolCall(
                    function={"name": name, "arguments": arguments},
                    id=f"call_{response.id}_{index}",
                    type="function",
                )
                for index, (name, arguments) in enumerate(parsed_tool_calls)
            ],
        )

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
