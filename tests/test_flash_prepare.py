"""Tests for streaming flash inference preparation."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest


# --- Fake model components that mimic mlx-lm's structure ---

HIDDEN = 32
INTER = 64
VOCAB = 100
NUM_LAYERS = 2
NUM_HEADS = 4
HEAD_DIM = HIDDEN // NUM_HEADS


class FakeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTER, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTER, bias=False)
        self.down_proj = nn.Linear(INTER, HIDDEN, bias=False)

    def __call__(self, x):
        gate = nn.silu(self.gate_proj(x))
        return self.down_proj(gate * self.up_proj(x))


class FakeAttention(nn.Module):
    """Minimal attention that just passes through (no RoPE, no cache)."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.k_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.scale = HEAD_DIM**-0.5

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, NUM_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, NUM_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, NUM_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, HIDDEN)
        return self.o_proj(out)


class FakeTransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = FakeAttention()
        self.mlp = FakeMLP()
        self.input_layernorm = nn.RMSNorm(HIDDEN)
        self.post_attention_layernorm = nn.RMSNorm(HIDDEN)

    def __call__(self, x, mask=None, cache=None):
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        return h + r


class FakeInnerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = [FakeTransformerBlock() for _ in range(NUM_LAYERS)]
        self.norm = nn.RMSNorm(HIDDEN)

    def __call__(self, inputs, cache=None):
        from applerum.engine.flash.prepare import _create_causal_mask

        h = self.embed_tokens(inputs)
        mask = _create_causal_mask(h)
        if cache is None:
            cache = [None] * len(self.layers)
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


class FakeModel(nn.Module):
    """Mimics mlx-lm's outer Model wrapper."""

    def __init__(self):
        super().__init__()
        self.model = FakeInnerModel()

    def __call__(self, inputs, cache=None):
        return self.model(inputs, cache)

    @property
    def layers(self):
        return self.model.layers


class FakeTextModel(nn.Module):
    """Mimics mlx-lm's TextModel for VL architectures (e.g. Qwen3.5).

    Structure: Model.language_model.model.embed_tokens (no .model at top level).
    """

    def __init__(self):
        super().__init__()
        self.model = FakeInnerModel()

    def __call__(self, inputs, cache=None):
        return self.model(inputs, cache)


class FakeVLModel(nn.Module):
    """Mimics mlx-lm's outer Model wrapper for VL models like Qwen3.5.

    No .model attribute — uses .language_model instead. Exposes .layers
    via property like the real Model class.
    """

    def __init__(self):
        super().__init__()
        self.language_model = FakeTextModel()

    def __call__(self, inputs, cache=None):
        return self.language_model(inputs, cache)

    @property
    def layers(self):
        return self.language_model.model.layers


class FakeTokenizer:
    def encode(self, text):
        # Return deterministic token ids based on text length
        return list(range(1, min(len(text) + 1, 20)))


class TestEmbedNormalizer:
    """Gemma-family models scale embeddings by sqrt(hidden_size) in the model
    forward (not in embed_tokens). Streaming calibration must replicate that
    scale or predictors train on hidden states ~sqrt(hidden_size)x too small
    (#624)."""

    @staticmethod
    def _model(model_type):
        class _Args:
            pass

        args = _Args()
        if model_type is not None:
            args.model_type = model_type

        class _Model:
            pass

        m = _Model()
        m.args = args
        return m

    @pytest.mark.parametrize(
        "mt", ["gemma", "gemma2", "gemma3_text", "gemma3n", "gemma4_text"]
    )
    def test_gemma_family_gets_sqrt_hidden_scale(self, mt):
        from applerum.engine.flash.prepare import _embed_normalizer

        m = self._model(mt)
        assert _embed_normalizer(m, m, 2304) == pytest.approx(2304**0.5)

    def test_non_gemma_is_identity(self):
        from applerum.engine.flash.prepare import _embed_normalizer

        m = self._model("qwen3")
        assert _embed_normalizer(m, m, 4096) == 1.0

    def test_missing_model_type_is_identity(self):
        from applerum.engine.flash.prepare import _embed_normalizer

        class _Bare:
            pass

        bare = _Bare()
        assert _embed_normalizer(bare, bare, 4096) == 1.0

    def test_inner_model_type_used_when_outer_missing(self):
        from applerum.engine.flash.prepare import _embed_normalizer

        class _Bare:
            pass

        outer = _Bare()
        inner = self._model("gemma3_text")
        assert _embed_normalizer(outer, inner, 1152) == pytest.approx(1152**0.5)


class TestNullifyModuleParams:
    def test_replaces_all_params_with_placeholders(self):
        """After nullification, all parameter arrays should be size 1."""
        from applerum.engine.flash.prepare import _nullify_module_params

        model = nn.Linear(32, 64)
        mx.eval(model.parameters())
        assert model.weight.size > 1

        _nullify_module_params(model)

        assert model.weight.size == 1

    def test_handles_nested_modules(self):
        """Nullification should work on modules with nested children."""
        from applerum.engine.flash.prepare import _nullify_module_params

        class FakeMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.Linear(32, 64, bias=False)
                self.up_proj = nn.Linear(32, 64, bias=False)
                self.down_proj = nn.Linear(64, 32, bias=False)

        mlp = FakeMLP()
        mx.eval(mlp.parameters())
        assert mlp.gate_proj.weight.size > 1

        _nullify_module_params(mlp)

        assert mlp.gate_proj.weight.size == 1
        assert mlp.up_proj.weight.size == 1
        assert mlp.down_proj.weight.size == 1


def _patch_mlx_lm(model, tokenizer):
    """Create a patch context that makes the deferred ``import mlx_lm`` return a mock."""
    mock = MagicMock()
    mock.load.return_value = (model, tokenizer)
    return patch.dict(sys.modules, {"mlx_lm": mock}), mock


class TestStreamRecordActivations:
    def _make_fake_model_and_tokenizer(self):
        model = FakeModel()
        mx.eval(model.parameters())
        tokenizer = FakeTokenizer()
        return model, tokenizer

    def test_produces_recordings_for_each_layer(self):
        from applerum.engine.flash.prepare import _stream_record_activations

        model, tokenizer = self._make_fake_model_and_tokenizer()
        ctx, _ = _patch_mlx_lm(model, tokenizer)
        with ctx:
            texts = ["Hello world", "Test input"]
            recordings, hidden_size, intermediate_size, num_layers = (
                _stream_record_activations("fake_path", texts)
            )

        assert len(recordings) == NUM_LAYERS
        for i in range(NUM_LAYERS):
            inputs_list, targets_list = recordings[i]
            assert len(inputs_list) == len(texts)
            assert len(targets_list) == len(texts)
            # Each input should be of shape (hidden_size,)
            assert inputs_list[0].shape == (HIDDEN,)
            # Each target should be of shape (intermediate_size,)
            assert targets_list[0].shape == (INTER,)

        assert hidden_size == HIDDEN
        assert intermediate_size == INTER
        assert num_layers == NUM_LAYERS

    def test_frees_layer_params_after_processing(self):
        """After streaming, all layer params should be nullified."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model, tokenizer = self._make_fake_model_and_tokenizer()
        ctx, _ = _patch_mlx_lm(model, tokenizer)
        with ctx:
            _stream_record_activations("fake_path", ["Hello"])

        # All layer weights should be tiny placeholders now
        for layer in model.model.layers:
            assert layer.mlp.gate_proj.weight.size == 1
            assert layer.self_attn.q_proj.weight.size == 1

    def test_calls_progress_callback(self):
        from applerum.engine.flash.prepare import _stream_record_activations

        model, tokenizer = self._make_fake_model_and_tokenizer()
        ctx, _ = _patch_mlx_lm(model, tokenizer)
        calls = []
        with ctx:
            _stream_record_activations(
                "fake_path",
                ["Hello"],
                progress_callback=lambda d, f: calls.append((d, f)),
            )

        assert len(calls) > 0
        # Last call should be at fraction 1.0
        assert calls[-1][1] == pytest.approx(1.0)

    def test_load_called_with_lazy(self):
        """Streaming path must request lazy loading."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model, tokenizer = self._make_fake_model_and_tokenizer()
        ctx, mock_mlx_lm = _patch_mlx_lm(model, tokenizer)
        with ctx:
            _stream_record_activations("fake_path", ["Hello"])

        mock_mlx_lm.load.assert_called_once_with("fake_path", lazy=True)

    def test_vlm_fallback_when_mlx_lm_fails(self):
        """When mlx_lm.load() raises ValueError, fall back to mlx_vlm."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model, tokenizer = self._make_fake_model_and_tokenizer()

        # Wrap model in a VLM-like structure: vlm_model.language_model = model
        vlm_model = MagicMock()
        vlm_model.language_model = model

        # Processor with .tokenizer attribute
        processor = MagicMock()
        processor.tokenizer = tokenizer

        mock_mlx_lm = MagicMock()
        mock_mlx_lm.load.side_effect = ValueError("Model type gemma4 not supported.")

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.load.return_value = (vlm_model, processor)

        with patch.dict(sys.modules, {"mlx_lm": mock_mlx_lm, "mlx_vlm": mock_mlx_vlm}):
            recordings, hidden_size, intermediate_size, num_layers = (
                _stream_record_activations("fake_path", ["Hello", "Test"])
            )

        # Should have fallen back to mlx_vlm
        mock_mlx_vlm.load.assert_called_once_with("fake_path", lazy=True)

        # Should still produce valid recordings from the language model
        assert len(recordings) == NUM_LAYERS
        assert hidden_size == HIDDEN
        assert intermediate_size == INTER
        assert num_layers == NUM_LAYERS


class TestStreamingEquivalence:
    """Verify streaming produces same recordings as full-forward pass."""

    def test_recordings_match_full_forward(self):
        """Streaming layer-by-layer should produce identical activation patterns."""
        from applerum.engine.flash.prepare import (
            _record_activations,
            _stream_record_activations,
        )

        # Create two identical models with same weights
        mx.random.seed(42)
        model_a = FakeModel()
        mx.eval(model_a.parameters())

        # Deep-copy weights to model_b using flattened weights
        from mlx.utils import tree_flatten

        model_b = FakeModel()
        weights = tree_flatten(model_a.parameters())
        model_b.load_weights(weights)
        mx.eval(model_b.parameters())

        tokenizer = FakeTokenizer()
        texts = ["Explain the concept of machine learning in simple terms."]

        # Full-forward recordings
        full_recordings = _record_activations(
            model_a, tokenizer, texts, activation_threshold=0.01
        )

        # Streaming recordings (mock mlx_lm.load to return model_b)
        ctx, _ = _patch_mlx_lm(model_b, tokenizer)
        with ctx:
            stream_recordings, _, _, _ = _stream_record_activations(
                "fake_path", texts, activation_threshold=0.01
            )

        # Compare recordings layer by layer
        for layer_idx in range(NUM_LAYERS):
            full_inputs, full_targets = full_recordings[layer_idx]
            stream_inputs, stream_targets = stream_recordings[layer_idx]

            assert len(full_inputs) == len(stream_inputs)
            for fi, si in zip(full_inputs, stream_inputs):
                assert mx.allclose(fi, si, atol=1e-5).item(), (
                    f"Layer {layer_idx} inputs differ"
                )
            for ft, st in zip(full_targets, stream_targets):
                assert mx.array_equal(ft, st).item(), (
                    f"Layer {layer_idx} targets differ"
                )


class TestPrepareModelEndToEnd:
    """End-to-end test of prepare_model_for_flash with streaming."""

    @patch("applerum.engine.flash.prepare.bundle_ffn_weights")
    def test_produces_output_files(self, mock_bundle, tmp_path):
        from applerum.engine.flash.prepare import prepare_model_for_flash

        model = FakeModel()
        mx.eval(model.parameters())
        ctx, mock_mlx_lm = _patch_mlx_lm(model, FakeTokenizer())

        with ctx:
            output_dir = tmp_path / "flash"
            result = prepare_model_for_flash(
                model_path=str(tmp_path),
                output_dir=output_dir,
                rank=8,
                num_samples=4,
                epochs=1,
            )

        assert result == output_dir
        assert (output_dir / "flash_config.json").exists()
        assert (output_dir / "predictors").exists()

        # Verify config contents
        import json

        config = json.loads((output_dir / "flash_config.json").read_text())
        assert config["hidden_size"] == HIDDEN
        assert config["intermediate_size"] == INTER
        assert config["num_layers"] == NUM_LAYERS
        assert config["predictor_rank"] == 8

        # Verify mlx_lm.load was called with lazy=True
        mock_mlx_lm.load.assert_called_once_with(str(tmp_path), lazy=True)

        # Verify bundler was called
        mock_bundle.assert_called_once()


class TestVLModelSupport:
    """Flash prepare should handle VL models whose safetensors include vision weights."""

    def _make_fake_model_and_tokenizer(self):
        model = FakeModel()
        mx.eval(model.parameters())
        tokenizer = FakeTokenizer()
        return model, tokenizer

    def test_stream_record_handles_vlm_strict_load_failure(self):
        """When mlx_lm.load() fails due to extra vision weights, should fall back
        to load_model(strict=False) + load_tokenizer()."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model, tokenizer = self._make_fake_model_and_tokenizer()

        mock_mlx_lm = MagicMock()
        mock_mlx_lm.load.side_effect = ValueError(
            "Received 333 parameters not in model: "
            "language_model.vision_tower.blocks.0.attn.proj.bias"
        )
        # Fallback path: load_model with strict=False + load_tokenizer
        mock_config = {"eos_token_id": [0]}
        mock_mlx_lm.utils.load_model.return_value = (model, mock_config)
        mock_mlx_lm.utils.load_tokenizer.return_value = tokenizer

        ctx = patch.dict(sys.modules, {"mlx_lm": mock_mlx_lm})
        with ctx:
            texts = ["Hello world", "Test input"]
            recordings, hidden_size, intermediate_size, num_layers = (
                _stream_record_activations("fake_path", texts)
            )

        # Should have fallen back to load_model with strict=False
        mock_mlx_lm.utils.load_model.assert_called_once()
        assert mock_mlx_lm.utils.load_model.call_args.kwargs["strict"] is False

        # Should still produce correct recordings
        assert len(recordings) == NUM_LAYERS
        assert hidden_size == HIDDEN
        assert intermediate_size == INTER

    def test_stream_record_handles_vlm_model_structure(self):
        """VL models like Qwen3.5 nest embed_tokens under language_model.model
        instead of model.model. Flash prepare should find it."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model = FakeVLModel()
        mx.eval(model.parameters())
        tokenizer = FakeTokenizer()

        ctx, _ = _patch_mlx_lm(model, tokenizer)
        with ctx:
            recordings, hidden_size, intermediate_size, num_layers = (
                _stream_record_activations("fake_path", ["Hello world"])
            )

        assert len(recordings) == NUM_LAYERS
        assert hidden_size == HIDDEN
        assert intermediate_size == INTER

    def test_stream_record_vlm_strict_load_failure_with_vlm_structure(self):
        """Combined scenario: mlx_lm.load() fails due to extra vision weights
        AND the strict=False retry returns a VL-structured model."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model = FakeVLModel()
        mx.eval(model.parameters())
        tokenizer = FakeTokenizer()

        mock_mlx_lm = MagicMock()
        mock_mlx_lm.load.side_effect = ValueError(
            "Received 333 parameters not in model: "
            "language_model.vision_tower.blocks.0.attn.proj.bias"
        )
        mock_config = {"eos_token_id": 151645}  # bare int, not a list
        mock_mlx_lm.utils.load_model.return_value = (model, mock_config)
        mock_mlx_lm.utils.load_tokenizer.return_value = tokenizer

        ctx = patch.dict(sys.modules, {"mlx_lm": mock_mlx_lm})
        with ctx:
            recordings, hidden_size, intermediate_size, num_layers = (
                _stream_record_activations("fake_path", ["Hello world"])
            )

        # Should have fallen back to load_model with strict=False
        mock_mlx_lm.utils.load_model.assert_called_once()
        assert mock_mlx_lm.utils.load_model.call_args.kwargs["strict"] is False

        # eos_token_id should have been wrapped in a list
        eos_arg = mock_mlx_lm.utils.load_tokenizer.call_args.kwargs.get("eos_token_ids")
        assert eos_arg == [151645]

        assert len(recordings) == NUM_LAYERS
        assert hidden_size == HIDDEN
        assert intermediate_size == INTER

    def test_stream_record_quantized_model_reports_real_hidden_size(self):
        """Quantized models pack weights — hidden_size must come from the real
        dimensions, not the packed weight shape."""
        from applerum.engine.flash.prepare import _stream_record_activations

        # Use dimensions large enough for quantization (group_size=64)
        q_hidden, q_inter = 128, 256
        q_num_heads = 4
        q_head_dim = q_hidden // q_num_heads

        class QFakeMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.QuantizedLinear(q_hidden, q_inter, bias=False)
                self.up_proj = nn.QuantizedLinear(q_hidden, q_inter, bias=False)
                self.down_proj = nn.QuantizedLinear(q_inter, q_hidden, bias=False)

            def __call__(self, x):
                return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

        class QFakeAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(q_hidden, q_hidden, bias=False)
                self.k_proj = nn.Linear(q_hidden, q_hidden, bias=False)
                self.v_proj = nn.Linear(q_hidden, q_hidden, bias=False)
                self.o_proj = nn.Linear(q_hidden, q_hidden, bias=False)
                self.scale = q_head_dim**-0.5

            def __call__(self, x, mask=None, cache=None):
                B, L, _ = x.shape
                q = (
                    self.q_proj(x)
                    .reshape(B, L, q_num_heads, q_head_dim)
                    .transpose(0, 2, 1, 3)
                )
                k = (
                    self.k_proj(x)
                    .reshape(B, L, q_num_heads, q_head_dim)
                    .transpose(0, 2, 1, 3)
                )
                v = (
                    self.v_proj(x)
                    .reshape(B, L, q_num_heads, q_head_dim)
                    .transpose(0, 2, 1, 3)
                )
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=self.scale, mask=mask
                )
                return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, q_hidden))

        class QFakeBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = QFakeAttention()
                self.mlp = QFakeMLP()
                self.input_layernorm = nn.RMSNorm(q_hidden)
                self.post_attention_layernorm = nn.RMSNorm(q_hidden)

            def __call__(self, x, mask=None, cache=None):
                r = self.self_attn(self.input_layernorm(x), mask, cache)
                h = x + r
                return h + self.mlp(self.post_attention_layernorm(h))

        class QFakeInner(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(VOCAB, q_hidden)
                self.layers = [QFakeBlock() for _ in range(2)]
                self.norm = nn.RMSNorm(q_hidden)

        class QFakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = QFakeInner()

            @property
            def layers(self):
                return self.model.layers

        model = QFakeModel()
        mx.eval(model.parameters())

        # Verify the packed shape differs from the real shape
        packed_dim = model.model.layers[0].mlp.gate_proj.weight.shape[1]
        assert packed_dim != q_hidden, (
            "Test setup: packed dim should differ from hidden"
        )

        ctx, _ = _patch_mlx_lm(model, FakeTokenizer())
        with ctx:
            recordings, hidden_size, intermediate_size, num_layers = (
                _stream_record_activations("fake_path", ["Hello world"])
            )

        # Must report real dimensions, not packed
        assert hidden_size == q_hidden
        assert intermediate_size == q_inter

    def test_stream_record_non_weight_valueerror_falls_back_to_vlm(self):
        """ValueError not about extra weights should fall back to mlx_vlm."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model = FakeVLModel()
        mx.eval(model.parameters())
        tokenizer = FakeTokenizer()

        mock_mlx_lm = MagicMock()
        mock_mlx_lm.load.side_effect = ValueError("some other error")

        mock_mlx_vlm = MagicMock()
        # mlx_vlm returns (vlm_model, processor); code extracts .language_model
        mock_vlm_model = MagicMock()
        mock_vlm_model.language_model = model
        mock_processor = MagicMock()
        mock_processor.tokenizer = tokenizer
        mock_mlx_vlm.load.return_value = (mock_vlm_model, mock_processor)

        ctx = patch.dict(sys.modules, {"mlx_lm": mock_mlx_lm, "mlx_vlm": mock_mlx_vlm})
        with ctx:
            recordings, hidden_size, intermediate_size, num_layers = (
                _stream_record_activations("fake_path", ["Hello"])
            )

        mock_mlx_vlm.load.assert_called_once()
        assert len(recordings) == NUM_LAYERS
        assert hidden_size == HIDDEN


class TestStreamingEdgeCases:
    def test_layer_without_mlp_is_skipped(self):
        """Layers without gate_proj/up_proj should produce empty recordings."""
        from applerum.engine.flash.prepare import _stream_record_activations

        model = FakeModel()
        mx.eval(model.parameters())

        # Replace layer 1's MLP with one that lacks gate_proj/up_proj
        class PassthroughMLP(nn.Module):
            def __call__(self, x):
                return x

        model.model.layers[1].mlp = PassthroughMLP()

        ctx, _ = _patch_mlx_lm(model, FakeTokenizer())
        with ctx:
            recordings, _, _, _ = _stream_record_activations("fake_path", ["Hello"])

        # Layer 0 should have recordings
        assert len(recordings[0][0]) == 1
        # Layer 1 should have empty recordings (no gate_proj/up_proj)
        assert len(recordings[1][0]) == 0


class TestFindFFNWeights:
    """Tests for _find_ffn_weights in the bundler."""

    def test_vlm_key_prefix(self, tmp_path):
        """VLM weights with language_model.model.layers prefix should be found."""
        from applerum.engine.flash.bundler import _find_ffn_weights

        # Create a safetensors file with VLM-style keys
        weights = {
            "language_model.model.layers.0.mlp.gate_proj.weight": mx.zeros((4, 2)),
            "language_model.model.layers.0.mlp.up_proj.weight": mx.zeros((4, 2)),
            "language_model.model.layers.0.mlp.down_proj.weight": mx.zeros((2, 4)),
            "language_model.model.layers.1.mlp.gate_proj.weight": mx.zeros((4, 2)),
            "language_model.model.layers.1.mlp.up_proj.weight": mx.zeros((4, 2)),
            "language_model.model.layers.1.mlp.down_proj.weight": mx.zeros((2, 4)),
        }
        mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)

        layers, quant_config = _find_ffn_weights(tmp_path)

        assert 0 in layers
        assert 1 in layers
        assert "gate_proj.weight" in layers[0]
        assert "up_proj.weight" in layers[0]
        assert "down_proj.weight" in layers[0]

    def test_bfloat16_weights(self, tmp_path):
        """bfloat16 weights should load without error."""
        from applerum.engine.flash.bundler import _find_ffn_weights

        weights = {
            "model.layers.0.mlp.gate_proj.weight": mx.zeros((4, 2), dtype=mx.bfloat16),
            "model.layers.0.mlp.up_proj.weight": mx.zeros((4, 2), dtype=mx.bfloat16),
            "model.layers.0.mlp.down_proj.weight": mx.zeros((2, 4), dtype=mx.bfloat16),
        }
        mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)

        layers, _ = _find_ffn_weights(tmp_path)

        assert 0 in layers
        assert (
            layers[0]["gate_proj.weight"].dtype == np.float16
        )  # bfloat16 → float16 via mlx
