from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import (
    BaseModel,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from applerum.schemas.common import ModelName

if TYPE_CHECKING:
    from applerum.utils.timing import TimingStats


# --- Chat Completions ---

# Roles chat_templating.py / the model chat templates actually render. Any other
# role (e.g. the deprecated "function") renders to nothing, silently dropping
# the turn, so reject it up front (#710, mirrors chat.py #696).
_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
# Newer OpenAI clients send "developer" where older ones sent "system" (same
# semantics). No chat template renders "developer", so normalize it.
_ROLE_ALIASES = {"developer": "system"}


def normalize_message_role(v: str) -> str:
    """Map ``developer`` to ``system`` and reject roles no template renders.

    Shared by ``/v1/chat/completions`` and ``/v1/responses`` (#739).
    """
    if not isinstance(v, str):
        raise ValueError(f"role must be a string, got {type(v).__name__}")
    v = _ROLE_ALIASES.get(v, v)
    if v not in _VALID_ROLES:
        accepted = sorted(_VALID_ROLES | _ROLE_ALIASES.keys())
        raise ValueError(f"role must be one of {accepted}, got {v!r}")
    return v


class OpenAIChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        return normalize_message_role(v)

    @model_validator(mode="after")
    def _content_required(self) -> "OpenAIChatMessage":
        if self.role in ("user", "tool") and self.content is None:
            raise ValueError(f"content is required for {self.role} messages")
        return self


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"] = "text"
    # json_schema.schema and json_schema.strict are accepted but not enforced.
    json_schema: dict | None = None

    @model_validator(mode="after")
    def _json_schema_required(self) -> "ResponseFormat":
        if self.type == "json_schema":
            if self.json_schema is None:
                raise ValueError("json_schema is required when type is 'json_schema'")
            if not self.json_schema.get("name"):
                raise ValueError("json_schema.name is required and must be non-empty")
            if "schema" not in self.json_schema:
                raise ValueError("json_schema.schema is required")
        return self


class StreamOptions(BaseModel):
    """OpenAI ``stream_options`` object. Only ``include_usage`` is honored."""

    include_usage: bool = False


class OpenAIChatRequest(BaseModel):
    model: ModelName
    messages: list[OpenAIChatMessage]
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, ge=0, le=1)
    n: int = Field(1, ge=1, le=1, description="Only n=1 is supported.")
    stream: bool = False
    stream_options: StreamOptions | None = None
    # Declared so the router can reject them explicitly (issue #595): applerum does
    # not compute per-token logprobs, so silently dropping these advertised a
    # capability that doesn't exist. See the 400 raised in ``openai_chat``.
    logprobs: bool | None = None
    top_logprobs: int | None = Field(None, ge=0, le=20)
    stop: str | list[str] | None = None
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    presence_penalty: float | None = Field(None, ge=-2, le=2)
    frequency_penalty: float | None = Field(None, ge=-2, le=2)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    seed: int | None = None
    response_format: ResponseFormat | None = None
    reasoning_effort: str | None = None
    chat_template_kwargs: dict[str, Any] | None = Field(
        None,
        description=(
            "Only the 'enable_thinking' key is honored (the thinking on/off "
            "switch); other keys are not forwarded to the chat template."
        ),
    )

    @field_validator("max_tokens", "max_completion_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int | None, info: ValidationInfo) -> int | None:
        if v is None:
            return v
        from applerum.schemas.common import validate_token_limit

        return validate_token_limit(v, info.field_name or "max_tokens")

    @field_validator("messages")
    @classmethod
    def validate_messages_non_empty(
        cls, v: list[OpenAIChatMessage]
    ) -> list[OpenAIChatMessage]:
        if not v:
            raise ValueError("messages cannot be empty")
        return v


class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_stats(cls, stats: TimingStats | None) -> OpenAIUsage:
        """Build usage from a TimingStats (or None)."""
        if stats is None:
            return cls()
        prompt = stats.prompt_eval_count
        completion = stats.eval_count
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        )


class OpenAIChoice(BaseModel):
    index: int = 0
    message: OpenAIChatMessage | None = None
    delta: OpenAIChatMessage | None = None
    finish_reason: str | None = None


class OpenAIChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[OpenAIChoice]
    usage: OpenAIUsage | None = None


# --- Completions ---


class OpenAICompletionRequest(BaseModel):
    model: ModelName
    prompt: str | list[str]
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, ge=0, le=1)
    n: int = Field(1, ge=1, le=1, description="Only n=1 is supported.")
    stream: bool = False
    stream_options: StreamOptions | None = None
    # Declared so the router can reject them explicitly (issue #595) rather than
    # silently dropping them: applerum computes neither logprobs nor echo.
    logprobs: int | None = Field(None, ge=0, le=5)
    echo: bool | None = None
    stop: str | list[str] | None = None
    max_tokens: int | None = Field(None, ge=1)
    presence_penalty: float | None = Field(None, ge=-2, le=2)
    frequency_penalty: float | None = Field(None, ge=-2, le=2)
    seed: int | None = None

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int | None) -> int | None:
        if v is None:
            return v
        from applerum.schemas.common import validate_token_limit

        return validate_token_limit(v, "max_tokens")

    @field_validator("prompt")
    @classmethod
    def validate_prompt_non_empty(cls, v: str | list[str]) -> str | list[str]:
        from applerum.schemas.common import validate_non_empty_text_input

        return validate_non_empty_text_input(v, "prompt")


class OpenAICompletionChoice(BaseModel):
    index: int = 0
    text: str = ""
    finish_reason: str | None = None


class OpenAICompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str
    choices: list[OpenAICompletionChoice]
    usage: OpenAIUsage | None = None


# --- Models ---


class OpenAIModel(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "applerum"


class OpenAIModelList(BaseModel):
    object: str = "list"
    data: list[OpenAIModel]


# --- Embeddings ---


class OpenAIEmbeddingRequest(BaseModel):
    model: ModelName
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"
    # OpenAI semantics: keep the first N components, re-normalized to unit
    # length. This applies whenever it is set, even at the native width, so the
    # output scale doesn't depend on the model. The upper bound (the model's native width) is only known after
    # the forward pass, so the router enforces it (#712).
    dimensions: int | None = Field(default=None, gt=0)

    @field_validator("input")
    @classmethod
    def validate_input_non_empty(cls, v: str | list[str]) -> str | list[str]:
        from applerum.schemas.common import validate_non_empty_text_input

        return validate_non_empty_text_input(v, "input")


class OpenAIEmbeddingData(BaseModel):
    object: str = "embedding"
    index: int = 0
    # ``list[float]`` for ``encoding_format="float"`` (default); a base64
    # string of the little-endian float32 bytes for ``encoding_format="base64"``.
    embedding: list[float] | str


class OpenAIEmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[OpenAIEmbeddingData]
    model: str
    usage: OpenAIUsage = OpenAIUsage()
