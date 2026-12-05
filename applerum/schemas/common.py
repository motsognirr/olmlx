from typing import Annotated, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

ModelName = Annotated[str, Field(min_length=1, max_length=256)]


def validate_token_limit(v: int, field_name: str) -> int:
    from applerum.config import settings

    if v > settings.max_tokens_limit:
        raise ValueError(
            f"{field_name} {v} exceeds configured limit {settings.max_tokens_limit} "
            f"(set APPLERUM_MAX_TOKENS_LIMIT to increase)"
        )
    return v


@overload
def validate_non_empty_text_input(v: str, field_name: str) -> str: ...
@overload
def validate_non_empty_text_input(v: list[str], field_name: str) -> list[str]: ...
def validate_non_empty_text_input(
    v: str | list[str], field_name: str
) -> str | list[str]:
    """Reject empty string, empty list, or list containing an empty string."""
    if isinstance(v, str):
        if not v:
            raise ValueError(f"{field_name} cannot be empty")
    else:
        if not v:
            raise ValueError(f"{field_name} cannot be an empty list")
        if any(not s for s in v):
            raise ValueError(f"{field_name} cannot contain empty strings")
    return v


#: ``ModelOptions`` validation-context key that skips the ``max_tokens_limit``
#: cap — set by the registry for operator-configured per-model options.
SKIP_TOKEN_LIMIT = "skip_token_limit"


class ModelOptions(BaseModel):
    """Ollama model options / parameters."""

    model_config = ConfigDict(extra="allow")

    num_keep: int | None = None
    seed: int | None = None
    num_predict: int | None = Field(None, ge=-2)  # -1=infinite, -2=fill context

    @field_validator("num_predict")
    @classmethod
    def validate_num_predict(cls, v: int | None, info: ValidationInfo) -> int | None:
        if v is None or v < 0:
            return v  # special values -1 (infinite) and -2 (fill context)
        if v == 0:
            # mlx-lm's decode loop never runs with max_tokens=0 and crashes
            # with an UnboundLocalError (#709) — reject like OpenAI's ge=1.
            raise ValueError(
                "num_predict must be >= 1, or -1 (infinite) / -2 (fill context)"
            )
        if info.context and info.context.get(SKIP_TOKEN_LIMIT):
            # Operator-set per-model defaults (models.json) are not capped;
            # max_tokens_limit bounds client-supplied lengths only.
            return v
        return validate_token_limit(v, "num_predict")

    top_k: int | None = Field(None, ge=0)
    top_p: float | None = Field(None, ge=0, le=1)
    min_p: float | None = Field(None, ge=0, le=1)
    tfs_z: float | None = None
    typical_p: float | None = None
    repeat_last_n: int | None = Field(None, ge=-1)
    temperature: float | None = Field(None, ge=0)  # no upper bound (Ollama compat)
    repeat_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    mirostat: int | None = None
    mirostat_tau: float | None = None
    mirostat_eta: float | None = None
    penalize_newline: bool | None = None
    stop: list[str] | None = None
    numa: bool | None = None
    num_ctx: int | None = Field(None, ge=1)
    num_batch: int | None = None
    num_gpu: int | None = None
    main_gpu: int | None = None
    low_vram: bool | None = None
    vocab_only: bool | None = None
    use_mmap: bool | None = None
    use_mlock: bool | None = None
    num_thread: int | None = None
