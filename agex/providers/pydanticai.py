"""A provider over ``pydantic_ai.direct``, and the mapping between
agex's messages and pydantic-ai's.

pydantic-ai is the transport only: a request is built from agex's
messages with :func:`to_messages`, streamed
through ``model_request_stream``, and the reply read back with
:func:`from_response`. Its ``Agent`` is not used.

The mapping keeps what a later request needs: tool-call ids (so a
result reaches its call), reasoning with its signature, provider and
details (so it can be sent back), and usage with its cache tokens.
"""

from __future__ import annotations

import base64
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from typing import Any

from nontainer.turns import TextDelta, ThinkingDelta
from pydantic import TypeAdapter, ValidationError
from pydantic_ai import messages as pai
from pydantic_ai.direct import model_request_stream
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models import Model, ModelRequestParameters, infer_model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage

from ..record import (
    Image,
    Message,
    Part,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    Usage,
    new_id,
)
from . import ProviderEvent, Reply, Settings, ToolSpec

__all__ = ["PydanticAIProvider", "from_messages", "from_response", "to_messages"]

_logger = logging.getLogger(__name__)

#: HTTP statuses below 500 that a later attempt may get past.
TRANSIENT_STATUS = frozenset({408, 409, 425, 429})

#: What the provider SDKs name a provider they could not reach.
_UNREACHABLE_NAMES = frozenset({"APIConnectionError", "APITimeoutError"})


RELAYED = "Provider returned error"
"""How OpenRouter words an error it passes on from the upstream provider."""


def _relayed(error: ModelHTTPError) -> bool:
    """Whether OpenRouter relayed this error from the upstream provider
    rather than refusing the request itself.

    pydantic-ai raises it in two shapes. Before the stream opens, the body
    is OpenRouter's error object, with the upstream named in its
    ``metadata``. From a response or mid-stream, the body is just the
    error's message, and the object (when there is one) is on the SDK
    error that caused it.
    """
    if _relayed_body(error.body):
        return True
    cause = error.__cause__
    return cause is not None and _relayed_body(getattr(cause, "body", None))


def _relayed_body(body: Any) -> bool:
    if isinstance(body, str):
        return body.strip() == RELAYED
    if not isinstance(body, dict):
        return False
    if isinstance(body.get("error"), dict):  # an SDK error's body, wrapped
        body = body["error"]
    metadata = body.get("metadata")
    return body.get("message") == RELAYED or (
        isinstance(metadata, dict) and "provider_name" in metadata
    )


def _is_httpx_transport(error: BaseException) -> bool:
    # by name: httpx comes with a provider's SDK, not with agex
    return any(
        cls.__name__ == "TransportError" and cls.__module__.startswith("httpx")
        for cls in type(error).__mro__
    )


def _unreachable(error: BaseException) -> bool:
    """Whether ``error`` (or what caused it) says the provider could not
    be reached: the SDKs' connection and timeout errors, httpx's
    transport errors, or the builtin connection and timeout errors."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ConnectionError, TimeoutError)):
            return True
        if type(current).__name__ in _UNREACHABLE_NAMES or _is_httpx_transport(current):
            return True
        current = current.__cause__ or current.__context__
    return False


# -- agex messages to pydantic-ai ---------------------------------------------------


def _binary(image: Image) -> pai.BinaryContent:
    return pai.BinaryContent(
        data=base64.b64decode(image.data), media_type=image.media_type
    )


def _request_parts(message: Message) -> list[pai.ModelRequestPart]:
    if message.role == "system":
        return [
            pai.SystemPromptPart(content=p.text)
            for p in message.parts
            if isinstance(p, Text)
        ]
    if message.role == "user":
        content: list[str | pai.BinaryContent] = [
            p.text if isinstance(p, Text) else _binary(p)
            for p in message.parts
            if isinstance(p, (Text, Image))
        ]
        if len(content) == 1 and isinstance(content[0], str):
            return [pai.UserPromptPart(content=content[0])]
        return [pai.UserPromptPart(content=content)]
    return [
        pai.ToolReturnPart(
            tool_name=p.name,
            # the images go with the text, and each provider sends them
            # where it takes them: in the tool result, or after it
            content=[p.content, *(_binary(i) for i in p.images)]
            if p.images
            else p.content,
            tool_call_id=p.call_id,
            outcome="failed" if p.is_error else "success",
        )
        for p in message.parts
        if isinstance(p, ToolResult)
    ]


def _anthropic_tool_images(request: pai.ModelRequest) -> None:
    """Anthropic only accepts text inside a failed tool_result.

    Keep the screenshots in the same turn, after *all* parallel results and
    before any follow-up prompt. Only edit the freshly mapped wire request.
    """
    parts = list(request.parts)
    attachments: list[pai.UserPromptPart] = []
    after_tools = 0
    for index, part in enumerate(parts):
        if not isinstance(part, pai.ToolReturnPart):
            continue
        after_tools = index + 1
        if part.outcome == "failed" and isinstance(part.content, list):
            # _request_parts packs exactly [text, *images] for a tool.
            text, *images = part.content
            parts[index] = replace(part, content=text or "Tool failed")
            attachments.append(
                pai.UserPromptPart(
                    content=[
                        f"Images from failed tool call {part.tool_call_id}",
                        *images,
                    ]
                )
            )
    if attachments:
        parts[after_tools:after_tools] = attachments
        request.parts = parts


def _response_part(part: Part) -> pai.ModelResponsePart | None:
    if isinstance(part, Text):
        return pai.TextPart(
            content=part.text,
            id=part.id,
            provider_name=part.provider,
            provider_details=part.details,
        )
    if isinstance(part, Thinking):
        return pai.ThinkingPart(
            content=part.text,
            signature=part.signature,
            id=part.id,
            provider_name=part.provider,
            provider_details=part.details,
        )
    if isinstance(part, ToolCall):
        return pai.ToolCallPart(
            tool_name=part.name,
            args=dict(part.args),
            tool_call_id=part.call_id,
            id=part.id,
            provider_name=part.provider,
            provider_details=part.details,
        )
    return None


def _details(details: Any) -> dict[str, Any] | None:
    return dict(details) if details else None


def to_messages(messages: Sequence[Message]) -> list[pai.ModelMessage]:
    """agex messages as pydantic-ai's: each assistant message one
    ``ModelResponse``, and the system, user and tool messages between
    them gathered into one ``ModelRequest``."""
    out: list[pai.ModelMessage] = []
    pending: list[pai.ModelRequestPart] = []
    for message in messages:
        if message.role != "assistant":
            pending.extend(_request_parts(message))
            continue
        if pending:
            out.append(pai.ModelRequest(parts=pending))
            pending = []
        parts = [p for p in map(_response_part, message.parts) if p is not None]
        usage = message.usage or Usage()
        out.append(
            pai.ModelResponse(
                parts=parts,
                usage=RequestUsage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                    cache_write_tokens=usage.cache_write_tokens,
                ),
                model_name=message.model,
                provider_name=message.provider,
            )
        )
    if pending:
        out.append(pai.ModelRequest(parts=pending))
    return out


# -- pydantic-ai to agex messages ---------------------------------------------------


_ARGUMENTS = TypeAdapter(dict[str, Any])


def _tool_arguments(
    part: pai.ToolCallPart, *, limited: bool
) -> tuple[dict[str, Any], str | None]:
    # args_as_dict() can wrap broken JSON in a dict with an INVALID_JSON
    # key. Such a dict is safe to serialize but unsafe to execute, even
    # for a tool that accepts arbitrary keywords. Check the original input.
    raw = part.args
    if isinstance(raw, dict):
        return raw, None
    if raw:
        try:
            return _ARGUMENTS.validate_json(raw), None
        except ValidationError:
            pass
    elif not limited:
        return {}, None

    if limited:
        message = (
            "Tool did not run. The response reached its output token limit "
            "before the arguments were complete. Retry with smaller arguments "
            "in separate replies."
        )
        if part.tool_name == "file_write":
            message += (
                " Write a smaller file first, then use incremental edits "
                "or split the content across files."
            )
        return {}, message
    return {}, "Tool did not run. Retry with a valid JSON object for the arguments."


def from_response(response: pai.ModelResponse, *, id: str | None = None) -> Message:
    """A model reply as an assistant message. Parts agex does not keep
    (native tool calls, files) are left out, and logged."""
    parts: list[Part] = []
    for part in response.parts:
        if isinstance(part, pai.TextPart):
            parts.append(
                Text(
                    text=part.content,
                    id=part.id,
                    provider=part.provider_name,
                    details=_details(part.provider_details),
                )
            )
        elif isinstance(part, pai.ThinkingPart):
            parts.append(
                Thinking(
                    text=part.content,
                    signature=part.signature,
                    id=part.id,
                    provider=part.provider_name,
                    details=_details(part.provider_details),
                )
            )
        elif isinstance(part, pai.ToolCallPart):
            args, argument_error = _tool_arguments(
                part,
                limited=response.finish_reason == "length"
                and part is response.parts[-1],
            )
            parts.append(
                ToolCall(
                    call_id=part.tool_call_id,
                    name=part.tool_name,
                    args=args,
                    argument_error=argument_error,
                    id=part.id,
                    provider=part.provider_name,
                    details=_details(part.provider_details),
                )
            )
        else:
            _logger.warning("left out a %s part of a model reply", part.part_kind)
    usage = response.usage
    return Message(
        id=id or new_id(),
        role="assistant",
        parts=tuple(parts),
        model=response.model_name,
        provider=response.provider_name,
        usage=Usage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
        ),
    )


def _tool_result(part: pai.ToolReturnPart) -> ToolResult:
    """A tool return as agex's: its text, and the images among its
    content."""
    content, images = part.content, ()
    if isinstance(content, pai.BinaryContent):
        content = [content]  # a tool may return one image, as itself
    if isinstance(content, list) and any(
        isinstance(c, pai.BinaryContent) and c.is_image for c in content
    ):
        images = tuple(
            Image(
                data=base64.b64encode(c.data).decode("ascii"), media_type=c.media_type
            )
            for c in content
            if isinstance(c, pai.BinaryContent) and c.is_image
        )
        content = "\n".join(c for c in content if isinstance(c, str))
    return ToolResult(
        call_id=part.tool_call_id,
        name=part.tool_name,
        content=content if isinstance(content, str) else part.model_response_str(),
        is_error=part.outcome == "failed",
        images=images,
    )


def from_messages(messages: Sequence[pai.ModelMessage]) -> list[Message]:
    """pydantic-ai messages as agex's, each with a fresh id, in order: a
    system prompt and a user prompt each become one message, a run of
    consecutive tool results one tool message, and each response one
    assistant message."""
    out: list[Message] = []
    results: list[Part] = []

    def flush() -> None:
        if results:
            out.append(Message(id=new_id(), role="tool", parts=tuple(results)))
            results.clear()

    for message in messages:
        if isinstance(message, pai.ModelResponse):
            flush()
            out.append(from_response(message))
            continue
        for part in message.parts:
            if isinstance(part, pai.ToolReturnPart):
                results.append(_tool_result(part))
                continue
            if isinstance(part, pai.RetryPromptPart) and part.tool_name:
                results.append(
                    ToolResult(
                        call_id=part.tool_call_id,
                        name=part.tool_name,
                        content=part.model_response(),
                        is_error=True,
                    )
                )
                continue
            # anything else follows the results before it
            flush()
            if isinstance(part, pai.SystemPromptPart):
                out.append(
                    Message(
                        id=new_id(), role="system", parts=(Text(text=part.content),)
                    )
                )
            elif isinstance(part, pai.UserPromptPart):
                content = part.content
                items = [content] if isinstance(content, str) else list(content)
                out.append(
                    Message(
                        id=new_id(),
                        role="user",
                        parts=tuple(
                            Text(text=c)
                            if isinstance(c, str)
                            else Image(
                                data=base64.b64encode(c.data).decode("ascii"),
                                media_type=c.media_type,
                            )
                            for c in items
                            if isinstance(c, str)
                            or (
                                isinstance(c, pai.BinaryContent)
                                and c.media_type.startswith("image/")
                            )
                        ),
                    )
                )
            elif isinstance(part, pai.RetryPromptPart):
                out.append(
                    Message(
                        id=new_id(),
                        role="user",
                        parts=(Text(text=part.model_response()),),
                    )
                )
        flush()
    return out


# -- the provider -------------------------------------------------------------------


def _deltas(event: pai.ModelResponseStreamEvent) -> list[ProviderEvent]:
    """The text and reasoning a stream event adds. A part's first chunk
    arrives with its start event, the rest as deltas; tool-call
    arguments are not streamed out (the loop reports the call when it
    runs it)."""
    if isinstance(event, pai.PartStartEvent):
        part = event.part
        if isinstance(part, pai.TextPart) and part.content:
            return [TextDelta(text=part.content)]
        if isinstance(part, pai.ThinkingPart) and part.content:
            return [ThinkingDelta(text=part.content)]
    elif isinstance(event, pai.PartDeltaEvent):
        delta = event.delta
        if isinstance(delta, pai.TextPartDelta) and delta.content_delta:
            return [TextDelta(text=delta.content_delta)]
        if isinstance(delta, pai.ThinkingPartDelta) and delta.content_delta:
            return [ThinkingDelta(text=delta.content_delta)]
    return []


def _model_settings(settings: Settings) -> ModelSettings | None:
    merged: dict[str, Any] = dict(settings.extra)
    if settings.max_tokens is not None:
        merged["max_tokens"] = settings.max_tokens
    if settings.temperature is not None:
        merged["temperature"] = settings.temperature
    if settings.thinking is not None:
        merged["thinking"] = settings.thinking
    return ModelSettings(**merged) if merged else None


class PydanticAIProvider:
    """A :class:`~agex.providers.Provider` over ``pydantic_ai.direct``.

    ``model`` is a pydantic-ai ``Model`` or a model name pydantic-ai
    knows (``"anthropic:claude-sonnet-5-5"``, ``"openai:gpt-5"``), whose
    provider's extra must be installed (``agex[anthropic]``).
    """

    def __init__(self, model: Model | str) -> None:
        self.model: Model = infer_model(model) if isinstance(model, str) else model

    @property
    def name(self) -> str:
        return f"{self.model.system}:{self.model.model_name}"

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"

    def transient(self, error: BaseException) -> bool:
        """An error the provider may get past: an HTTP timeout (408), a
        conflict or too-early (409, 425), a rate limit (429) or any
        server-side error (5xx, 529 included), or a provider that could
        not be reached at all (a connection refused, dropped or timed
        out). Anything else, a refused request or a content filter, is
        not.

        Through OpenRouter, an error OpenRouter relays from the upstream
        provider it routed to ("Provider returned error") is transient
        whatever its status: a backend failing (a 404 for a model it
        serves, say) is often past on the next request, which may route
        elsewhere. OpenRouter's own refusals (an unknown model, no
        credits) are not relayed, and keep their status's verdict."""
        if isinstance(error, ModelHTTPError):
            if self.model.system == "openrouter" and _relayed(error):
                return True
            code = error.status_code
            return code in TRANSIENT_STATUS or code >= 500
        return _unreachable(error)

    def describe(self, error: BaseException) -> str | None:
        """An HTTP error in words a person reads, as the studio's agno
        loop puts it: refused or failed, its status, and the provider's
        own message (OpenRouter's, say, that a model id is unknown)
        rather than the SDK's dump of the response. ``None`` for any
        other error."""
        if not isinstance(error, ModelHTTPError):
            return None
        body = error.body
        detail = body.get("message") if isinstance(body, dict) else body
        detail = str(detail or error.message)
        verdict = "failed" if self.transient(error) else "refused the request"
        return f"the model provider {verdict} ({error.status_code}): {detail}"

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        settings: Settings = Settings(),
    ) -> AsyncIterator[ProviderEvent]:
        parameters = ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name=t.name,
                    description=t.description,
                    parameters_json_schema=t.parameters,
                )
                for t in tools
            ],
            allow_text_output=True,
        )
        mapped = to_messages(messages)
        if self.model.system == "anthropic":
            for message in mapped:
                if isinstance(message, pai.ModelRequest):
                    _anthropic_tool_images(message)
        async with model_request_stream(
            self.model,
            mapped,
            model_settings=_model_settings(settings),
            model_request_parameters=parameters,
        ) as response:
            async for event in response:
                for delta in _deltas(event):
                    yield delta
            reply = response.get()
        yield Reply(message=from_response(reply))
