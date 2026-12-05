"""Tests for all schema models."""

import pytest
from pydantic import ValidationError

from applerum.schemas.anthropic import (
    AnthropicContentBlock,
    AnthropicCountTokensRequest,
    AnthropicMessage,
    AnthropicMessagesRequest,
    AnthropicMessagesResponse,
    AnthropicTool,
    AnthropicToolInputSchema,
    AnthropicUsage,
)
from applerum.schemas.chat import (
    ChatRequest,
    ChatResponse,
    Message,
    ToolCall,
    ToolCallFunction,
)
from applerum.schemas.common import ModelOptions
from applerum.schemas.embed import (
    EmbedRequest,
    EmbeddingsRequest,
)
from applerum.schemas.generate import GenerateRequest, GenerateResponse
from applerum.schemas.manage import (
    AbortRequest,
    CopyRequest,
    CreateRequest,
    DeleteRequest,
    UnloadRequest,
    WarmupRequest,
)
from applerum.schemas.models import (
    ModelDetails,
    ModelInfo,
    ShowRequest,
    TagsResponse,
)
from applerum.schemas.openai import (
    OpenAIChatMessage,
    OpenAIChatRequest,
    OpenAIChatResponse,
    OpenAIChoice,
    OpenAICompletionChoice,
    OpenAICompletionRequest,
    OpenAICompletionResponse,
    OpenAIEmbeddingData,
    OpenAIEmbeddingRequest,
    OpenAIEmbeddingResponse,
    OpenAIModel,
    OpenAIModelList,
    OpenAIUsage,
)
from applerum.schemas.pull import PullRequest, PullResponse
from applerum.schemas.status import PsResponse, RunningModel, VersionResponse


class TestCommonSchemas:
    def test_model_options_defaults(self):
        opts = ModelOptions()
        assert opts.temperature is None
        assert opts.top_p is None
        assert opts.seed is None

    def test_model_options_extra_allowed(self):
        opts = ModelOptions(custom_param=42)
        assert opts.custom_param == 42

    def test_model_options_temperature_rejects_negative(self):
        with pytest.raises(ValidationError, match="temperature"):
            ModelOptions(temperature=-0.1)

    def test_model_options_temperature_allows_high_values(self):
        opts = ModelOptions(temperature=100.0)
        assert opts.temperature == 100.0

    def test_model_options_top_p_rejects_above_one(self):
        with pytest.raises(ValidationError, match="top_p"):
            ModelOptions(top_p=1.1)

    def test_model_options_top_p_rejects_negative(self):
        with pytest.raises(ValidationError, match="top_p"):
            ModelOptions(top_p=-0.1)

    def test_model_options_top_k_allows_zero(self):
        opts = ModelOptions(top_k=0)
        assert opts.top_k == 0

    def test_model_options_top_k_rejects_negative(self):
        with pytest.raises(ValidationError, match="top_k"):
            ModelOptions(top_k=-1)

    def test_model_options_min_p_rejects_above_one(self):
        with pytest.raises(ValidationError, match="min_p"):
            ModelOptions(min_p=1.1)

    def test_model_options_repeat_last_n_allows_negative_one(self):
        opts = ModelOptions(repeat_last_n=-1)
        assert opts.repeat_last_n == -1

    def test_model_options_repeat_last_n_rejects_below_negative_one(self):
        with pytest.raises(ValidationError, match="repeat_last_n"):
            ModelOptions(repeat_last_n=-2)

    def test_model_options_num_predict_allows_negative_one(self):
        opts = ModelOptions(num_predict=-1)
        assert opts.num_predict == -1

    def test_model_options_num_predict_allows_negative_two(self):
        opts = ModelOptions(num_predict=-2)
        assert opts.num_predict == -2

    def test_model_options_num_predict_rejects_below_negative_two(self):
        with pytest.raises(ValidationError, match="num_predict"):
            ModelOptions(num_predict=-3)

    def test_model_options_num_predict_rejects_zero(self):
        """#709: 0 reached mlx-lm's decode loop with max_tokens=0 and crashed
        with an UnboundLocalError (500 / misleading streaming 200)."""
        with pytest.raises(ValidationError, match="num_predict"):
            ModelOptions(num_predict=0)

    def test_model_options_num_ctx_rejects_zero(self):
        with pytest.raises(ValidationError, match="num_ctx"):
            ModelOptions(num_ctx=0)

    def test_model_options_has_docstring(self):
        assert ModelOptions.__doc__ is not None
        assert "Ollama" in ModelOptions.__doc__


class TestGenerateSchemas:
    def test_generate_request_defaults(self):
        req = GenerateRequest(model="test", prompt="hi")
        assert req.stream is True
        assert req.raw is False

    def test_generate_request_prompt_optional(self):
        # Empty/missing prompt is Ollama's load/unload request (#760).
        assert GenerateRequest(model="test").prompt == ""
        assert GenerateRequest(model="test", prompt="").prompt == ""

    def test_generate_response(self):
        resp = GenerateResponse(
            model="test",
            created_at="now",
            response="hello",
            done=True,
        )
        assert resp.response == "hello"
        assert resp.done is True

    def test_generate_request_think_defaults_none(self):
        req = GenerateRequest(model="test", prompt="hi")
        assert req.think is None

    def test_generate_request_think_bool(self):
        assert GenerateRequest(model="test", prompt="hi", think=True).think is True
        assert GenerateRequest(model="test", prompt="hi", think=False).think is False

    def test_generate_request_think_string_level(self):
        req = GenerateRequest(model="test", prompt="hi", think="low")
        assert req.think == "low"

    def test_generate_response_thinking_field(self):
        resp = GenerateResponse(
            model="test",
            created_at="now",
            response="hello",
            done=True,
            thinking="reasoning",
        )
        assert resp.thinking == "reasoning"

    def test_generate_response_thinking_defaults_none(self):
        resp = GenerateResponse(
            model="test", created_at="now", response="hello", done=True
        )
        assert resp.thinking is None

    def test_generate_request_keep_alive_int(self):
        # Ollama accepts an integer (seconds); 0 means unload immediately.
        req = GenerateRequest(model="test", prompt="hi", keep_alive=0)
        assert req.keep_alive == 0
        assert (
            GenerateRequest(model="test", prompt="hi", keep_alive=-1).keep_alive == -1
        )

    def test_generate_request_keep_alive_string(self):
        req = GenerateRequest(model="test", prompt="hi", keep_alive="5m")
        assert req.keep_alive == "5m"


class TestChatSchemas:
    def test_message(self):
        msg = Message(role="user", content="hello")
        assert msg.role == "user"
        assert msg.images is None

    def test_tool_call(self):
        tc = ToolCall(function=ToolCallFunction(name="f", arguments={"x": 1}))
        assert tc.function.name == "f"

    def test_chat_request_defaults(self):
        req = ChatRequest(
            model="test",
            messages=[Message(role="user", content="hi")],
        )
        assert req.stream is True
        assert req.tools is None

    def test_chat_response(self):
        resp = ChatResponse(
            model="test",
            created_at="now",
            message=Message(role="assistant", content="hi"),
            done=True,
        )
        assert resp.done is True

    def test_chat_request_messages_optional(self):
        # Empty/missing messages is Ollama's load/unload request (#760).
        assert ChatRequest(model="test").messages == []
        assert ChatRequest(model="test", messages=[]).messages == []

    def test_message_rejects_unknown_role(self):
        with pytest.raises(ValidationError, match="role"):
            Message(role="bogus_role", content="x")

    def test_chat_request_think_defaults_none(self):
        req = ChatRequest(model="test", messages=[Message(role="user", content="hi")])
        assert req.think is None

    def test_chat_request_think_bool(self):
        msgs = [Message(role="user", content="hi")]
        assert ChatRequest(model="test", messages=msgs, think=True).think is True
        assert ChatRequest(model="test", messages=msgs, think=False).think is False

    def test_chat_request_think_string_level(self):
        req = ChatRequest(
            model="test",
            messages=[Message(role="user", content="hi")],
            think="high",
        )
        assert req.think == "high"

    def test_chat_request_keep_alive_int(self):
        msgs = [Message(role="user", content="hi")]
        req = ChatRequest(model="test", messages=msgs, keep_alive=0)
        assert req.keep_alive == 0
        assert ChatRequest(model="test", messages=msgs, keep_alive=-1).keep_alive == -1

    def test_chat_request_keep_alive_string(self):
        msgs = [Message(role="user", content="hi")]
        req = ChatRequest(model="test", messages=msgs, keep_alive="5m")
        assert req.keep_alive == "5m"


class TestOllamaNativeImages:
    """Ollama's ``images`` field is raw base64; wrap it into a data URI that
    mlx_vlm's load_image can decode instead of opening it as a path (#714)."""

    def test_chat_message_raw_base64_wrapped(self):
        from applerum.schemas.chat import Message

        m = Message(role="user", content="x", images=["QUJD"])
        assert m.images == ["data:image/png;base64,QUJD"]

    def test_chat_message_data_uri_not_double_wrapped(self):
        from applerum.schemas.chat import Message

        m = Message(role="user", content="x", images=["data:image/jpeg;base64,QQ=="])
        assert m.images == ["data:image/jpeg;base64,QQ=="]

    def test_chat_message_no_images(self):
        from applerum.schemas.chat import Message

        assert Message(role="user", content="x").images is None

    @pytest.mark.parametrize(
        "bad", ["", "/tmp/cat.png", "not base64!", "caf\u00e9", "A===", "QU=D"]
    )
    def test_chat_message_invalid_base64_rejected(self, bad):
        """Paths/garbage get a clear 400 at the boundary, not an opaque
        failure inside mlx_vlm."""
        from applerum.schemas.chat import Message

        with pytest.raises(ValidationError, match="base64"):
            Message(role="user", content="x", images=[bad])

    def test_chat_message_line_wrapped_base64_accepted(self):
        """MIME-style encoders wrap base64 at 76 columns; Ollama (Go's
        encoding/base64) ignores the newlines, so do we."""
        from applerum.schemas.chat import Message

        m = Message(role="user", content="x", images=["QUJD\nREVG\r\n"])
        assert m.images == ["data:image/png;base64,QUJDREVG"]

    def test_generate_request_invalid_base64_rejected(self):
        from applerum.schemas.generate import GenerateRequest

        with pytest.raises(ValidationError, match="base64"):
            GenerateRequest(model="m", prompt="x", images=["/tmp/cat.png"])

    def test_generate_request_raw_base64_wrapped(self):
        from applerum.schemas.generate import GenerateRequest

        r = GenerateRequest(model="m", prompt="x", images=["QUJD"])
        assert r.images == ["data:image/png;base64,QUJD"]


class TestModelSchemas:
    def test_model_details_defaults(self):
        d = ModelDetails()
        assert d.format == "mlx"
        assert d.family == ""

    def test_model_info(self):
        info = ModelInfo(name="test:latest")
        assert info.size == 0
        assert info.digest == ""

    def test_tags_response(self):
        resp = TagsResponse(models=[ModelInfo(name="a"), ModelInfo(name="b")])
        assert len(resp.models) == 2

    def test_show_request(self):
        req = ShowRequest(model="test")
        assert req.verbose is False


class TestPullSchemas:
    def test_pull_request_defaults(self):
        req = PullRequest(model="test")
        assert req.stream is True
        assert req.insecure is False

    def test_pull_response(self):
        resp = PullResponse(status="downloading")
        assert resp.digest is None


class TestEmbedSchemas:
    def test_embed_request_string(self):
        req = EmbedRequest(model="test", input="hello")
        assert req.input == "hello"

    def test_embed_request_list(self):
        req = EmbedRequest(model="test", input=["a", "b"])
        assert len(req.input) == 2

    def test_embeddings_request(self):
        req = EmbeddingsRequest(model="test", prompt="hello")
        assert req.prompt == "hello"

    def test_embed_request_rejects_empty_string(self):
        with pytest.raises(ValidationError, match="input"):
            EmbedRequest(model="test", input="")

    def test_embed_request_rejects_empty_list(self):
        with pytest.raises(ValidationError, match="input"):
            EmbedRequest(model="test", input=[])

    def test_embed_request_rejects_list_with_empty_string(self):
        with pytest.raises(ValidationError, match="input"):
            EmbedRequest(model="test", input=["hello", ""])

    def test_embeddings_request_rejects_empty_prompt(self):
        with pytest.raises(ValidationError, match="prompt"):
            EmbeddingsRequest(model="test", prompt="")

    def test_embed_request_keep_alive_int(self):
        req = EmbedRequest(model="test", input="hi", keep_alive=0)
        assert req.keep_alive == 0

    def test_embeddings_request_keep_alive_int(self):
        req = EmbeddingsRequest(model="test", prompt="hi", keep_alive=0)
        assert req.keep_alive == 0


class TestManageSchemas:
    def test_copy_request(self):
        req = CopyRequest(source="a", destination="b")
        assert req.source == "a"

    def test_delete_request(self):
        req = DeleteRequest(model="test")
        assert req.model == "test"

    def test_create_request_defaults(self):
        req = CreateRequest(model="test")
        assert req.modelfile is None
        assert req.stream is True

    def test_delete_request_rejects_empty_model(self):
        with pytest.raises(ValidationError, match="model"):
            DeleteRequest(model="")

    def test_create_request_rejects_empty_model(self):
        with pytest.raises(ValidationError, match="model"):
            CreateRequest(model="")

    def test_warmup_request_rejects_empty_model(self):
        with pytest.raises(ValidationError, match="model"):
            WarmupRequest(model="")

    def test_abort_request_rejects_empty_model(self):
        with pytest.raises(ValidationError, match="model"):
            AbortRequest(model="")

    def test_warmup_request_keep_alive_int(self):
        req = WarmupRequest(model="test", keep_alive=0)
        assert req.keep_alive == 0

    def test_unload_request_rejects_empty_model(self):
        with pytest.raises(ValidationError, match="model"):
            UnloadRequest(model="")

    def test_copy_request_rejects_empty_source(self):
        with pytest.raises(ValidationError, match="source"):
            CopyRequest(source="", destination="b")

    def test_copy_request_rejects_empty_destination(self):
        with pytest.raises(ValidationError, match="destination"):
            CopyRequest(source="a", destination="")


class TestStatusSchemas:
    def test_running_model(self):
        rm = RunningModel(name="test")
        assert rm.size == 0
        assert rm.size_vram == 0

    def test_ps_response(self):
        resp = PsResponse(models=[])
        assert resp.models == []

    def test_version_response(self):
        resp = VersionResponse(version="0.1.0")
        assert resp.version == "0.1.0"


class TestOpenAISchemas:
    def test_chat_message(self):
        msg = OpenAIChatMessage(role="user", content="hi")
        assert msg.tool_calls is None

    def test_chat_message_rejects_unknown_role(self):
        # #710: an unrecognized role renders to nothing in the chat template,
        # silently dropping the turn. Reject it instead.
        with pytest.raises(ValidationError, match="role"):
            OpenAIChatMessage(role="bogus_role", content="x")

    @pytest.mark.parametrize("role", ["system", "user", "assistant", "tool"])
    def test_chat_message_accepts_known_roles(self, role):
        assert OpenAIChatMessage(role=role, content="x").role == role

    def test_chat_message_maps_developer_to_system(self):
        # Newer OpenAI clients send "developer" in place of "system". No chat
        # template renders "developer", so map it rather than 400 or drop it.
        assert OpenAIChatMessage(role="developer", content="x").role == "system"

    def test_chat_message_rejects_function_role(self):
        # Deprecated "function" role has no downstream rendering.
        with pytest.raises(ValidationError, match="role"):
            OpenAIChatMessage(role="function", content="x")

    def test_chat_request_defaults(self):
        req = OpenAIChatRequest(
            model="test",
            messages=[OpenAIChatMessage(role="user", content="hi")],
        )
        assert req.stream is False
        assert req.n == 1
        assert req.frequency_penalty is None
        assert req.reasoning_effort is None
        assert req.chat_template_kwargs is None

    def test_chat_request_reasoning_effort(self):
        req = OpenAIChatRequest(
            model="test",
            messages=[OpenAIChatMessage(role="user", content="hi")],
            reasoning_effort="high",
        )
        assert req.reasoning_effort == "high"

    def test_chat_request_chat_template_kwargs(self):
        req = OpenAIChatRequest(
            model="test",
            messages=[OpenAIChatMessage(role="user", content="hi")],
            chat_template_kwargs={"enable_thinking": False},
        )
        assert req.chat_template_kwargs == {"enable_thinking": False}

    def test_chat_response(self):
        resp = OpenAIChatResponse(
            id="test",
            created=0,
            model="m",
            choices=[
                OpenAIChoice(message=OpenAIChatMessage(role="assistant", content="hi"))
            ],
        )
        assert resp.object == "chat.completion"

    def test_completion_request(self):
        req = OpenAICompletionRequest(model="test", prompt="hello")
        assert req.stream is False

    def test_completion_request_rejects_empty_prompt_string(self):
        with pytest.raises(ValidationError, match="prompt"):
            OpenAICompletionRequest(model="test", prompt="")

    def test_completion_request_rejects_empty_prompt_list(self):
        with pytest.raises(ValidationError, match="prompt"):
            OpenAICompletionRequest(model="test", prompt=[])

    def test_completion_request_rejects_list_with_empty_string(self):
        with pytest.raises(ValidationError, match="prompt"):
            OpenAICompletionRequest(model="test", prompt=["hello", ""])

    def test_completion_response(self):
        resp = OpenAICompletionResponse(
            id="test",
            created=0,
            model="m",
            choices=[OpenAICompletionChoice(text="world")],
        )
        assert resp.object == "text_completion"

    def test_model(self):
        m = OpenAIModel(id="test")
        assert m.object == "model"
        assert m.owned_by == "applerum"

    def test_model_list(self):
        ml = OpenAIModelList(data=[OpenAIModel(id="a"), OpenAIModel(id="b")])
        assert len(ml.data) == 2

    def test_embedding_request_string(self):
        req = OpenAIEmbeddingRequest(model="test", input="hello")
        assert req.encoding_format == "float"

    def test_embedding_request_rejects_empty_string(self):
        with pytest.raises(ValidationError, match="input"):
            OpenAIEmbeddingRequest(model="test", input="")

    def test_embedding_request_rejects_empty_list(self):
        with pytest.raises(ValidationError, match="input"):
            OpenAIEmbeddingRequest(model="test", input=[])

    def test_embedding_request_rejects_list_with_empty_string(self):
        with pytest.raises(ValidationError, match="input"):
            OpenAIEmbeddingRequest(model="test", input=["hello", ""])

    def test_chat_request_rejects_empty_messages(self):
        with pytest.raises(ValidationError, match="messages"):
            OpenAIChatRequest(model="test", messages=[])

    def test_embedding_response(self):
        resp = OpenAIEmbeddingResponse(
            data=[OpenAIEmbeddingData(embedding=[0.1, 0.2])],
            model="test",
        )
        assert resp.object == "list"

    def test_usage(self):
        u = OpenAIUsage()
        assert u.prompt_tokens == 0
        assert u.total_tokens == 0

    def test_max_completion_tokens(self):
        req = OpenAIChatRequest(
            model="test",
            messages=[OpenAIChatMessage(role="user", content="hi")],
            max_completion_tokens=1024,
        )
        assert req.max_completion_tokens == 1024

    def test_chat_request_temperature_valid_boundary(self):
        req = OpenAIChatRequest(
            model="test",
            messages=[OpenAIChatMessage(role="user", content="hi")],
            temperature=2.0,
        )
        assert req.temperature == 2.0

    def test_chat_request_temperature_rejects_negative(self):
        with pytest.raises(ValidationError, match="temperature"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                temperature=-0.1,
            )

    def test_chat_request_temperature_rejects_above_max(self):
        with pytest.raises(ValidationError, match="temperature"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                temperature=2.1,
            )

    def test_chat_request_top_p_rejects_above_one(self):
        with pytest.raises(ValidationError, match="top_p"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                top_p=1.1,
            )

    def test_chat_request_max_tokens_rejects_zero(self):
        with pytest.raises(ValidationError, match="max_tokens"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                max_tokens=0,
            )

    def test_chat_request_max_completion_tokens_rejects_zero(self):
        with pytest.raises(ValidationError, match="max_completion_tokens"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                max_completion_tokens=0,
            )

    def test_max_completion_tokens_limit_error_names_correct_field(self):
        # The "exceeds configured limit" validator covers both max_tokens
        # and max_completion_tokens; the error must name the field that
        # actually failed, not always "max_tokens".
        from applerum.config import settings

        over_limit = settings.max_tokens_limit + 1
        with pytest.raises(ValidationError, match="max_completion_tokens"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                max_completion_tokens=over_limit,
            )

    def test_max_tokens_limit_error_names_correct_field(self):
        from applerum.config import settings

        over_limit = settings.max_tokens_limit + 1
        with pytest.raises(ValidationError, match="max_tokens"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                max_tokens=over_limit,
            )

    def test_chat_request_n_rejects_greater_than_one(self):
        with pytest.raises(ValidationError, match="less than or equal to 1"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                n=2,
            )

    def test_chat_request_presence_penalty_rejects_out_of_range(self):
        with pytest.raises(ValidationError, match="presence_penalty"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                presence_penalty=2.1,
            )

    def test_chat_request_frequency_penalty_rejects_out_of_range(self):
        with pytest.raises(ValidationError, match="frequency_penalty"):
            OpenAIChatRequest(
                model="test",
                messages=[OpenAIChatMessage(role="user", content="hi")],
                frequency_penalty=-2.1,
            )

    def test_completion_request_temperature_rejects_negative(self):
        with pytest.raises(ValidationError, match="temperature"):
            OpenAICompletionRequest(model="test", prompt="hi", temperature=-1)

    def test_completion_request_n_rejects_greater_than_one(self):
        with pytest.raises(ValidationError, match="less than or equal to 1"):
            OpenAICompletionRequest(model="test", prompt="hi", n=2)

    def test_completion_request_max_tokens_rejects_zero(self):
        with pytest.raises(ValidationError, match="max_tokens"):
            OpenAICompletionRequest(model="test", prompt="hi", max_tokens=0)

    def test_user_null_content_rejected(self):
        with pytest.raises(ValidationError, match="content"):
            OpenAIChatMessage(role="user", content=None)

    def test_tool_null_content_rejected(self):
        with pytest.raises(ValidationError, match="content"):
            OpenAIChatMessage(role="tool", content=None)

    def test_system_null_content_allowed(self):
        msg = OpenAIChatMessage(role="system", content=None)
        assert msg.content is None

    def test_assistant_null_content_with_tool_calls_allowed(self):
        msg = OpenAIChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "foo", "arguments": "{}"},
                }
            ],
        )
        assert msg.content is None
        assert msg.tool_calls is not None


class TestAnthropicSchemas:
    def test_message_rejects_unknown_role(self):
        # #710: an unrecognized role would be silently dropped from the prompt.
        with pytest.raises(ValidationError, match="role"):
            AnthropicMessage(role="bogus_role", content="x")

    def test_message_rejects_tool_role(self):
        # Anthropic tool results are tool_result blocks in a user message,
        # never a top-level "tool" role.
        with pytest.raises(ValidationError, match="role"):
            AnthropicMessage(role="tool", content="x")

    @pytest.mark.parametrize("role", ["system", "user", "assistant"])
    def test_message_accepts_known_roles(self, role):
        # "system" is kept: the router folds inline system messages into the
        # leading system block (Claude Code sends them that way).
        assert AnthropicMessage(role=role, content="x").role == role

    def test_tool_input_schema(self):
        schema = AnthropicToolInputSchema(
            properties={"x": {"type": "string"}},
            required=["x"],
        )
        assert schema.type == "object"

    def test_tool_input_schema_extra(self):
        schema = AnthropicToolInputSchema(additionalProperties=False)
        assert schema.additionalProperties is False

    def test_tool(self):
        tool = AnthropicTool(
            name="get_weather",
            description="Get weather",
            input_schema=AnthropicToolInputSchema(),
        )
        assert tool.name == "get_weather"

    def test_content_block_text(self):
        block = AnthropicContentBlock(type="text", text="hello")
        assert block.text == "hello"

    def test_content_block_tool_use(self):
        block = AnthropicContentBlock(
            type="tool_use",
            id="toolu_123",
            name="func",
            input={"x": 1},
        )
        assert block.name == "func"

    def test_content_block_tool_result(self):
        block = AnthropicContentBlock(
            type="tool_result",
            tool_use_id="toolu_123",
            content="result",
        )
        assert block.tool_use_id == "toolu_123"

    def test_message_string_content(self):
        msg = AnthropicMessage(role="user", content="hello")
        assert msg.content == "hello"

    def test_message_blocks_content(self):
        msg = AnthropicMessage(
            role="assistant",
            content=[AnthropicContentBlock(type="text", text="hi")],
        )
        assert len(msg.content) == 1

    def test_messages_request_defaults(self):
        req = AnthropicMessagesRequest(
            model="test",
            messages=[AnthropicMessage(role="user", content="hi")],
            max_tokens=100,
        )
        assert req.stream is False
        assert req.tools is None
        assert req.system is None

    def test_messages_request_max_tokens_required(self):
        """max_tokens has no default — omitting it is a validation error."""
        with pytest.raises(ValidationError, match="max_tokens"):
            AnthropicMessagesRequest(
                model="test",
                messages=[AnthropicMessage(role="user", content="hi")],
            )

    def test_count_tokens_request_max_tokens_optional(self):
        """count_tokens accepts requests without max_tokens (real Anthropic API
        takes no such field there)."""
        req = AnthropicCountTokensRequest(
            model="test",
            messages=[AnthropicMessage(role="user", content="hi")],
        )
        assert req.max_tokens == 1

    def test_messages_request_with_system(self):
        req = AnthropicMessagesRequest(
            model="test",
            messages=[AnthropicMessage(role="user", content="hi")],
            max_tokens=100,
            system="You are helpful.",
        )
        assert req.system == "You are helpful."

    def test_messages_response(self):
        resp = AnthropicMessagesResponse(
            id="msg_123",
            content=[AnthropicContentBlock(type="text", text="hi")],
            model="test",
            usage=AnthropicUsage(input_tokens=10, output_tokens=20),
        )
        assert resp.type == "message"
        assert resp.role == "assistant"

    def test_messages_response_stop_reason_defaults_to_none(self):
        """stop_reason should default to None per Anthropic API spec (null for in-progress)."""
        resp = AnthropicMessagesResponse(
            id="msg_123",
            content=[AnthropicContentBlock(type="text", text="hi")],
            model="test",
            usage=AnthropicUsage(input_tokens=10, output_tokens=20),
        )
        assert resp.stop_reason is None

    def test_messages_response_stop_reason_explicit(self):
        """stop_reason can be explicitly set."""
        resp = AnthropicMessagesResponse(
            id="msg_123",
            content=[AnthropicContentBlock(type="text", text="hi")],
            model="test",
            usage=AnthropicUsage(input_tokens=10, output_tokens=20),
            stop_reason="end_turn",
        )
        assert resp.stop_reason == "end_turn"

    def test_messages_request_temperature_valid_boundary(self):
        req = AnthropicMessagesRequest(
            model="test",
            messages=[AnthropicMessage(role="user", content="hi")],
            max_tokens=100,
            temperature=1.0,
        )
        assert req.temperature == 1.0

    def test_messages_request_temperature_rejects_above_one(self):
        with pytest.raises(ValidationError, match="temperature"):
            AnthropicMessagesRequest(
                model="test",
                messages=[AnthropicMessage(role="user", content="hi")],
                max_tokens=100,
                temperature=1.1,
            )

    def test_messages_request_temperature_rejects_negative(self):
        with pytest.raises(ValidationError, match="temperature"):
            AnthropicMessagesRequest(
                model="test",
                messages=[AnthropicMessage(role="user", content="hi")],
                max_tokens=100,
                temperature=-0.1,
            )

    def test_messages_request_top_p_rejects_above_one(self):
        with pytest.raises(ValidationError, match="top_p"):
            AnthropicMessagesRequest(
                model="test",
                messages=[AnthropicMessage(role="user", content="hi")],
                max_tokens=100,
                top_p=1.1,
            )

    def test_messages_request_top_k_rejects_zero(self):
        with pytest.raises(ValidationError, match="top_k"):
            AnthropicMessagesRequest(
                model="test",
                messages=[AnthropicMessage(role="user", content="hi")],
                max_tokens=100,
                top_k=0,
            )

    def test_messages_request_max_tokens_rejects_zero(self):
        with pytest.raises(ValidationError, match="max_tokens"):
            AnthropicMessagesRequest(
                model="test",
                messages=[AnthropicMessage(role="user", content="hi")],
                max_tokens=0,
            )

    def test_messages_request_rejects_empty_messages(self):
        with pytest.raises(ValidationError, match="messages"):
            AnthropicMessagesRequest(model="test", messages=[], max_tokens=100)

    def test_usage(self):
        u = AnthropicUsage()
        assert u.input_tokens == 0
        assert u.cache_creation_input_tokens == 0
        assert u.cache_read_input_tokens == 0
