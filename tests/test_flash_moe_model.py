"""Tests for applerum.engine.flash.flash_moe_model — Flash-MoE model wrapper."""

import json

import mlx.core as mx
import mlx.nn as nn
import pytest

from tests.test_flash_moe_bundler import _make_synthetic_moe_weights


# ---------------------------------------------------------------------------
# Synthetic DeepSeek-V3-like model for testing
# ---------------------------------------------------------------------------


class _MockMLP(nn.Module):
    """Standard dense MLP."""

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockSwitchGLU(nn.Module):
    """Mock SwitchGLU with stacked expert weights."""

    def __init__(self, hidden_size, intermediate_size, num_experts):
        super().__init__()
        self.gate_proj = _MockSwitchLinear(hidden_size, intermediate_size, num_experts)
        self.up_proj = _MockSwitchLinear(hidden_size, intermediate_size, num_experts)
        self.down_proj = _MockSwitchLinear(intermediate_size, hidden_size, num_experts)


class _MockSwitchLinear(nn.Module):
    def __init__(self, in_dim, out_dim, num_experts):
        super().__init__()
        self.weight = mx.random.normal((num_experts, out_dim, in_dim))


class _MockMoEGate(nn.Module):
    """Mock router that returns fixed indices and uniform scores."""

    def __init__(self, num_experts, num_experts_per_tok):
        super().__init__()
        self.weight = mx.random.normal((num_experts, 8))  # dummy
        self.num_experts_per_tok = num_experts_per_tok

    def __call__(self, x):
        B, L, _ = x.shape
        K = self.num_experts_per_tok
        inds = mx.zeros((B, L, K), dtype=mx.int32)
        scores = mx.ones((B, L, K)) / K
        return inds, scores


class _MockMoE(nn.Module):
    """Mock DeepseekV3MoE."""

    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok
    ):
        super().__init__()
        self.config = type(
            "Config",
            (),
            {
                "n_shared_experts": 1,
                "moe_intermediate_size": intermediate_size,
                "n_routed_experts": num_experts,
                "num_experts_per_tok": num_experts_per_tok,
            },
        )()
        self.gate = _MockMoEGate(num_experts, num_experts_per_tok)
        self.switch_mlp = _MockSwitchGLU(hidden_size, intermediate_size, num_experts)
        self.shared_experts = _MockMLP(hidden_size, intermediate_size)
        self.sharding_group = None
        # Tag for detection
        self._is_moe = True

    def __call__(self, x):
        inds, scores = self.gate(x)
        return x  # Simplified — just return x for testing


class _MockDecoderLayer(nn.Module):
    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok, is_moe
    ):
        super().__init__()
        if is_moe:
            self.mlp = _MockMoE(
                hidden_size, intermediate_size, num_experts, num_experts_per_tok
            )
        else:
            self.mlp = _MockMLP(hidden_size, intermediate_size)


class _MockModel(nn.Module):
    """Mock model with mix of dense and MoE layers."""

    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_experts,
        num_experts_per_tok,
        num_dense,
        num_moe,
    ):
        super().__init__()
        self.args = type(
            "Args",
            (),
            {
                "hidden_size": hidden_size,
                "moe_intermediate_size": intermediate_size,
                "n_routed_experts": num_experts,
                "num_experts_per_tok": num_experts_per_tok,
            },
        )()
        layers = []
        for i in range(num_dense):
            layers.append(
                _MockDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=False,
                )
            )
        for i in range(num_moe):
            layers.append(
                _MockDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=True,
                )
            )
        self.layers = layers

    def __call__(self, x, cache=None):
        for layer in self.layers:
            x = layer.mlp(x)
        return x


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFlashMoeModelWrapper:
    @pytest.fixture()
    def model_and_store(self, tmp_path):
        """Create a mock model and matching FlashMoeWeightStore."""
        hidden, inter, experts = 64, 32, 8
        num_dense, num_moe = 1, 2
        num_experts_per_tok = 2

        # Create bundled weights for the MoE layers (layers 1 and 2)
        model_dir = _make_synthetic_moe_weights(
            hidden, inter, experts, num_moe, num_dense, tmp_path
        )
        output_dir = tmp_path / "flash_moe"

        from applerum.engine.flash.moe_bundler import bundle_moe_experts

        bundle_moe_experts(model_dir, output_dir)

        from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

        store = FlashMoeWeightStore(
            output_dir, num_io_threads=4, cache_budget_experts=16
        )

        model = _MockModel(
            hidden, inter, experts, num_experts_per_tok, num_dense, num_moe
        )
        return model, store, hidden, inter, experts, num_experts_per_tok

    def test_replaces_moe_layers(self, model_and_store):
        """MoE layers should be replaced with FlashMoE, dense layers preserved."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe import FlashMoE
        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        # Layer 0 (dense) should be unchanged
        assert isinstance(wrapped.layers[0].mlp, _MockMLP)
        # Layers 1, 2 (MoE) should be replaced entirely
        from applerum.engine.flash.flash_moe_model import _FlashMoEDeepSeek

        for i in [1, 2]:
            mlp = wrapped.layers[i].mlp
            assert isinstance(mlp, _FlashMoEDeepSeek)
            assert isinstance(mlp._flash_moe, FlashMoE)

    def test_preserves_gate_and_shared(self, model_and_store):
        """Gate (router) and shared experts should remain in the MoE layer."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        for i in [1, 2]:
            mlp = wrapped.layers[i].mlp
            assert hasattr(mlp, "gate")
            assert mlp.shared_experts is not None

    def test_frees_switch_mlp_weights(self, model_and_store):
        """Original SwitchGLU weights should be deleted after wrapping."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        for i in [1, 2]:
            mlp = wrapped.layers[i].mlp
            # The replacement should not have switch_mlp or experts
            assert not hasattr(mlp, "switch_mlp")
            assert not hasattr(mlp, "experts")

    def test_proxies_attributes(self, model_and_store):
        """Wrapper should proxy model attributes like layers and args."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        assert wrapped.layers is model.layers
        assert wrapped.args is model.args

    def test_base_class_sharding_check(self):
        """_FlashMoEBase should reject modules with a sharding group."""
        from applerum.engine.flash.flash_moe_model import _FlashMoEBase

        class _FakeMoE:
            sharding_group = object()

        with pytest.raises(NotImplementedError, match="distributed tensor parallelism"):
            _FlashMoEBase(_FakeMoE(), flash_moe=None)

    def test_base_class_route_not_implemented(self):
        """_FlashMoEBase.__call__ should raise when _route is not overridden."""
        from applerum.engine.flash.flash_moe_model import _FlashMoEBase

        class _FakeMoE:
            sharding_group = None

        base = _FlashMoEBase(_FakeMoE(), flash_moe=None)
        with pytest.raises(NotImplementedError):
            base(mx.zeros((1, 1, 8)))

    def test_subclasses_inherit_base(self, model_and_store):
        """All Flash-MoE replacement classes should inherit _FlashMoEBase."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import (
            FlashMoeModelWrapper,
            _FlashMoEBase,
        )

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        for i in [1, 2]:
            assert isinstance(wrapped.layers[i].mlp, _FlashMoEBase)


class TestWrapFlashMoeMaterializesParams:
    """``wrap_flash_moe`` must materialize the inner model's (non-expert) params.

    Regression: the wrapper stores the model under ``self._model`` (underscore),
    which mlx's ``nn.Module.parameters()`` does NOT traverse — so
    ``wrapped.parameters()`` is EMPTY and ``mx.eval(wrapped.parameters())`` was a
    no-op that materialized nothing. Every weight stayed *lazy*, bound to the
    thread that loaded it. Under mlx thread-local streams (#499) the server loads
    on one ``asyncio.to_thread`` worker and generates on another, so the forward
    evaluated load-thread-bound lazy weights and crashed with "There is no
    Stream(cpu, N) in current thread" at flash-MoE's ``mx.eval(inds)`` —
    ``embed_tokens.weight`` (and every other in-RAM weight) is the lazy leaf hit.
    Deterministic for every ``kv_cache_quant`` flash-MoE model (GLM-4.5-Air,
    Qwen3-235B, ...). Fix: eval the inner model's params, not the wrapper's.
    """

    def _setup(self, tmp_path):
        import json

        from applerum.engine.flash.moe_bundler import bundle_moe_experts

        hidden, inter, experts = 64, 32, 8
        num_dense, num_moe = 1, 2
        num_experts_per_tok = 2

        model_dir = _make_synthetic_moe_weights(
            hidden, inter, experts, num_moe, num_dense, tmp_path
        )
        output_dir = tmp_path / "flash_moe"
        bundle_moe_experts(model_dir, output_dir)
        # The bundler writes flash_moe_layout.json; wrap_flash_moe additionally
        # reads flash_moe_config.json (normally emitted by the serving prepare
        # step). Write the minimal config it needs.
        (output_dir / "flash_moe_config.json").write_text(
            json.dumps(
                {
                    "moe_layer_indices": [1, 2],
                    "hidden_size": hidden,
                    "intermediate_size": inter,
                    "num_experts": experts,
                    "num_experts_per_tok": num_experts_per_tok,
                }
            )
        )
        model = _MockModel(
            hidden, inter, experts, num_experts_per_tok, num_dense, num_moe
        )
        return model, output_dir

    def test_inner_params_materialized_cross_thread(self, tmp_path):
        """After wrap, the inner model's params must eval safely from another
        thread — i.e. they were materialized on the wrapping thread, not left
        lazy and stream-bound."""
        import threading

        from mlx.utils import tree_flatten

        from applerum.engine.flash.flash_moe_model import wrap_flash_moe

        model, flash_dir = self._setup(tmp_path)
        # wrap_flash_moe runs on THIS (main) thread — same as the server's load
        # worker. Its mx.eval must materialize the inner weights here.
        wrapped, store = wrap_flash_moe(
            model, flash_dir, io_threads=2, cache_budget_experts=8
        )
        try:
            leaves = [v for _, v in tree_flatten(wrapped._model.parameters())]
            assert leaves, "inner model exposed no parameters — test setup is wrong"

            errors: list[Exception] = []

            def use() -> None:
                try:
                    mx.eval(leaves)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            t = threading.Thread(target=use)
            t.start()
            t.join()
            assert not errors, (
                "inner params not materialized by wrap_flash_moe — cross-thread "
                f"eval failed: {errors!r}"
            )
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Synthetic Qwen3-Next-like model for testing (plain nn.Linear gate)
# ---------------------------------------------------------------------------


class _MockQwen3NextSparseMoeBlock(nn.Module):
    """Mock Qwen3NextSparseMoeBlock — gate is a plain nn.Linear."""

    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok
    ):
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.switch_mlp = _MockSwitchGLU(hidden_size, intermediate_size, num_experts)
        self.shared_expert = _MockMLP(hidden_size, intermediate_size)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)
        self.top_k = num_experts_per_tok
        self.norm_topk_prob = False
        self.sharding_group = None

    def __call__(self, x):
        gates = self.gate(x)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]  # noqa: F841
        y = x  # simplified
        shared_y = self.shared_expert(x)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
        return y + shared_y


class _MockQwen3NextDecoderLayer(nn.Module):
    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok, is_moe
    ):
        super().__init__()
        if is_moe:
            self.mlp = _MockQwen3NextSparseMoeBlock(
                hidden_size, intermediate_size, num_experts, num_experts_per_tok
            )
        else:
            self.mlp = _MockMLP(hidden_size, intermediate_size)


class _MockQwen3NextModel(nn.Module):
    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_experts,
        num_experts_per_tok,
        num_dense,
        num_moe,
    ):
        super().__init__()
        self.args = type(
            "Args",
            (),
            {
                "hidden_size": hidden_size,
                "moe_intermediate_size": intermediate_size,
                "num_experts": num_experts,
                "num_experts_per_tok": num_experts_per_tok,
            },
        )()
        layers = []
        for i in range(num_dense):
            layers.append(
                _MockQwen3NextDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=False,
                )
            )
        for i in range(num_moe):
            layers.append(
                _MockQwen3NextDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=True,
                )
            )
        self.layers = layers

    def __call__(self, x, cache=None):
        for layer in self.layers:
            x = layer.mlp(x)
        return x


class TestFlashMoeQwen3Next:
    @pytest.fixture()
    def model_and_store(self, tmp_path):
        hidden, inter, experts = 64, 32, 8
        num_dense, num_moe = 1, 2
        num_experts_per_tok = 2

        model_dir = _make_synthetic_moe_weights(
            hidden, inter, experts, num_moe, num_dense, tmp_path
        )
        output_dir = tmp_path / "flash_moe"

        from applerum.engine.flash.moe_bundler import bundle_moe_experts

        bundle_moe_experts(model_dir, output_dir)

        from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

        store = FlashMoeWeightStore(
            output_dir, num_io_threads=4, cache_budget_experts=16
        )

        model = _MockQwen3NextModel(
            hidden, inter, experts, num_experts_per_tok, num_dense, num_moe
        )
        return model, store, hidden, inter, experts, num_experts_per_tok

    def test_replaces_qwen3_next_moe_layers(self, model_and_store):
        """Qwen3-Next MoE layers (plain nn.Linear gate) should be detected and replaced."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import (
            FlashMoeModelWrapper,
            _FlashMoEBase,
        )

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        # Layer 0 (dense) should be unchanged
        assert isinstance(wrapped.layers[0].mlp, _MockMLP)

        # Layers 1, 2 (MoE) should be replaced
        for i in [1, 2]:
            mlp = wrapped.layers[i].mlp
            assert isinstance(mlp, _FlashMoEBase)
            assert hasattr(mlp, "_flash_moe")
            assert hasattr(mlp, "shared_expert")
            assert hasattr(mlp, "shared_expert_gate")

    def test_qwen3_next_forward_pass(self, model_and_store):
        """Forward pass through Qwen3-Next Flash-MoE wrapper should not raise."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        x = mx.random.normal((1, 4, hidden))
        # This should NOT raise "not enough values to unpack"
        result = wrapped.layers[1].mlp(x)
        mx.eval(result)
        assert result.shape == (1, 4, hidden)


# ---------------------------------------------------------------------------
# Synthetic plain Qwen3-MoE model (e.g. Qwen3-235B-A22B): linear gate, NO
# shared_expert_gate and NO e_score_correction_bias. Must NOT fall through to
# the DeepSeek branch (whose _route expects a custom gate returning
# (inds, scores)) — that produced "not enough values to unpack".
# ---------------------------------------------------------------------------


class _MockQwen3SparseMoeBlock(nn.Module):
    """Mock Qwen3MoeSparseMoeBlock — plain nn.Linear gate, no shared experts."""

    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok
    ):
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.switch_mlp = _MockSwitchGLU(hidden_size, intermediate_size, num_experts)
        self.top_k = num_experts_per_tok
        self.norm_topk_prob = True
        self.sharding_group = None

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]  # noqa: F841
        return x  # simplified — real expert dispatch is replaced by FlashMoE


class _MockQwen3DecoderLayer(nn.Module):
    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok, is_moe
    ):
        super().__init__()
        if is_moe:
            self.mlp = _MockQwen3SparseMoeBlock(
                hidden_size, intermediate_size, num_experts, num_experts_per_tok
            )
        else:
            self.mlp = _MockMLP(hidden_size, intermediate_size)


class _MockQwen3Model(nn.Module):
    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_experts,
        num_experts_per_tok,
        num_dense,
        num_moe,
    ):
        super().__init__()
        layers = []
        for _ in range(num_dense):
            layers.append(
                _MockQwen3DecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=False,
                )
            )
        for _ in range(num_moe):
            layers.append(
                _MockQwen3DecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=True,
                )
            )
        self.layers = layers

    def __call__(self, x, cache=None):
        for layer in self.layers:
            x = layer.mlp(x)
        return x


class TestFlashMoeQwen3:
    @pytest.fixture()
    def model_and_store(self, tmp_path):
        hidden, inter, experts = 64, 32, 8
        num_dense, num_moe = 1, 2
        num_experts_per_tok = 2

        model_dir = _make_synthetic_moe_weights(
            hidden, inter, experts, num_moe, num_dense, tmp_path
        )
        output_dir = tmp_path / "flash_moe"

        from applerum.engine.flash.moe_bundler import bundle_moe_experts

        bundle_moe_experts(model_dir, output_dir)

        from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

        store = FlashMoeWeightStore(
            output_dir, num_io_threads=4, cache_budget_experts=16
        )

        model = _MockQwen3Model(
            hidden, inter, experts, num_experts_per_tok, num_dense, num_moe
        )
        return model, store, hidden, inter, experts, num_experts_per_tok

    def test_replaces_qwen3_moe_with_qwen3_class(self, model_and_store):
        """Plain Qwen3-MoE layers must map to _FlashMoEQwen3, not _FlashMoEDeepSeek."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import (
            FlashMoeModelWrapper,
            _FlashMoEDeepSeek,
            _FlashMoEQwen3,
        )

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        assert isinstance(wrapped.layers[0].mlp, _MockMLP)
        for i in [1, 2]:
            mlp = wrapped.layers[i].mlp
            assert isinstance(mlp, _FlashMoEQwen3)
            assert not isinstance(mlp, _FlashMoEDeepSeek)

    def test_qwen3_forward_pass(self, model_and_store):
        """Forward through plain Qwen3 Flash-MoE wrapper must not raise on routing."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        x = mx.random.normal((1, 4, hidden))
        # This is the regression: a plain linear gate routed through the
        # DeepSeek branch raised "not enough values to unpack (expected 2, got 1)".
        result = wrapped.layers[1].mlp(x)
        mx.eval(result)
        assert result.shape == (1, 4, hidden)


# ---------------------------------------------------------------------------
# Synthetic MiniMax-like model (block_sparse_moe instead of mlp)
# ---------------------------------------------------------------------------


class _MockMiniMaxSparseMoeBlock(nn.Module):
    """Mock MiniMaxSparseMoeBlock — sigmoid routing with correction bias."""

    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok
    ):
        super().__init__()
        self.num_experts_per_tok = num_experts_per_tok
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.switch_mlp = _MockSwitchGLU(hidden_size, intermediate_size, num_experts)
        self.e_score_correction_bias = mx.zeros((num_experts,))
        self.sharding_group = None

    def __call__(self, x):
        gates = self.gate(x.astype(mx.float32))
        scores = mx.sigmoid(gates)
        orig_scores = scores
        scores = scores + self.e_score_correction_bias
        k = self.num_experts_per_tok
        inds = mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]
        scores = mx.take_along_axis(orig_scores, inds, axis=-1)
        scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-20)
        scores = scores.astype(x.dtype)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        return y


class _MockMiniMaxDecoderLayer(nn.Module):
    """MiniMax decoder layer: MoE is at block_sparse_moe, NOT mlp."""

    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok, is_moe
    ):
        super().__init__()
        if is_moe:
            self.block_sparse_moe = _MockMiniMaxSparseMoeBlock(
                hidden_size, intermediate_size, num_experts, num_experts_per_tok
            )
        else:
            self.mlp = _MockMLP(hidden_size, intermediate_size)


class _MockMiniMaxModel(nn.Module):
    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_experts,
        num_experts_per_tok,
        num_dense,
        num_moe,
    ):
        super().__init__()
        self.args = type(
            "Args",
            (),
            {
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_local_experts": num_experts,
                "num_experts_per_tok": num_experts_per_tok,
            },
        )()
        layers = []
        for i in range(num_dense):
            layers.append(
                _MockMiniMaxDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=False,
                )
            )
        for i in range(num_moe):
            layers.append(
                _MockMiniMaxDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=True,
                )
            )
        self.layers = layers

    def __call__(self, x, cache=None):
        for layer in self.layers:
            if hasattr(layer, "block_sparse_moe"):
                x = layer.block_sparse_moe(x)
            else:
                x = layer.mlp(x)
        return x


class TestFlashMoeMiniMax:
    @pytest.fixture()
    def model_and_store(self, tmp_path):
        from tests.test_flash_moe_bundler import _make_synthetic_minimax_moe_weights

        hidden, inter, experts = 64, 32, 8
        num_dense, num_moe = 0, 2
        num_experts_per_tok = 2

        model_dir = _make_synthetic_minimax_moe_weights(
            hidden, inter, experts, num_moe, tmp_path
        )
        output_dir = tmp_path / "flash_moe"

        from applerum.engine.flash.moe_bundler import bundle_moe_experts

        bundle_moe_experts(model_dir, output_dir)

        from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

        store = FlashMoeWeightStore(
            output_dir, num_io_threads=4, cache_budget_experts=16
        )

        model = _MockMiniMaxModel(
            hidden, inter, experts, num_experts_per_tok, num_dense, num_moe
        )
        return model, store, hidden, inter, experts, num_experts_per_tok

    def test_replaces_block_sparse_moe_layers(self, model_and_store):
        """MoE layers at block_sparse_moe should be replaced with FlashMoE."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import (
            FlashMoeModelWrapper,
            _FlashMoEBase,
        )

        moe_layer_indices = [0, 1]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        for i in [0, 1]:
            layer = wrapped.layers[i]
            # The MoE module should be replaced
            moe_module = getattr(layer, "block_sparse_moe", None)
            assert moe_module is not None
            assert isinstance(moe_module, _FlashMoEBase)
            assert hasattr(moe_module, "_flash_moe")

    def test_preserves_minimax_gate_and_bias(self, model_and_store):
        """Gate and correction bias should be preserved in the wrapper."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [0, 1]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        for i in [0, 1]:
            moe = wrapped.layers[i].block_sparse_moe
            assert hasattr(moe, "gate")
            assert hasattr(moe, "e_score_correction_bias")

    def test_minimax_forward_pass(self, model_and_store):
        """Forward pass through MiniMax Flash-MoE wrapper should produce correct shape."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [0, 1]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        x = mx.random.normal((1, 4, hidden))
        result = wrapped.layers[0].block_sparse_moe(x)
        mx.eval(result)
        assert result.shape == (1, 4, hidden)


# ---------------------------------------------------------------------------
# Gemma4 VLM-style model (router + experts on layer, dense mlp separate)
# ---------------------------------------------------------------------------


class _MockGemma4Router(nn.Module):
    """Mock Gemma4 Router that returns fixed indices and uniform scores."""

    def __init__(self, hidden_size, num_experts, num_experts_per_tok):
        super().__init__()
        self.proj = nn.Linear(hidden_size, num_experts, bias=False)
        self.num_experts_per_tok = num_experts_per_tok

    def __call__(self, x):
        B, L, _ = x.shape
        K = self.num_experts_per_tok
        inds = mx.zeros((B, L, K), dtype=mx.int32)
        scores = mx.ones((B, L, K)) / K
        return inds, scores


class _MockGemma4Experts(nn.Module):
    """Mock Gemma4 Experts wrapping SwitchGLU."""

    def __init__(self, hidden_size, intermediate_size, num_experts):
        super().__init__()
        self.switch_glu = _MockSwitchGLU(hidden_size, intermediate_size, num_experts)

    def __call__(self, x, top_k_indices, top_k_weights):
        return x  # Simplified for testing


class _MockGemma4DecoderLayer(nn.Module):
    """Gemma4 VLM decoder layer: dense mlp + separate router/experts."""

    def __init__(
        self, hidden_size, intermediate_size, num_experts, num_experts_per_tok, is_moe
    ):
        super().__init__()
        self.mlp = _MockMLP(hidden_size, intermediate_size)
        self.enable_moe = is_moe
        if is_moe:
            self.router = _MockGemma4Router(
                hidden_size, num_experts, num_experts_per_tok
            )
            self.experts = _MockGemma4Experts(
                hidden_size, intermediate_size, num_experts
            )

    def __call__(self, x):
        h = self.mlp(x)
        if self.enable_moe:
            inds, weights = self.router(x)
            h = h + self.experts(x, inds, weights)
        return h


class _MockGemma4Model(nn.Module):
    """Mock Gemma4 VLM language model."""

    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_experts,
        num_experts_per_tok,
        num_dense,
        num_moe,
    ):
        super().__init__()
        self.args = type(
            "Args",
            (),
            {
                "hidden_size": hidden_size,
                "moe_intermediate_size": intermediate_size,
                "num_experts": num_experts,
                "num_experts_per_tok": num_experts_per_tok,
            },
        )()
        layers = []
        for _ in range(num_dense):
            layers.append(
                _MockGemma4DecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=False,
                )
            )
        for _ in range(num_moe):
            layers.append(
                _MockGemma4DecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    num_experts_per_tok,
                    is_moe=True,
                )
            )
        self.layers = layers

    def __call__(self, x, cache=None):
        for layer in self.layers:
            x = layer(x)
        return x


class TestFlashMoeGemma4Vlm:
    """Test Flash-MoE with Gemma4 VLM layer structure (router+experts on layer)."""

    @pytest.fixture()
    def model_and_store(self, tmp_path):
        hidden, inter, experts = 64, 32, 8
        num_dense, num_moe = 1, 2
        num_experts_per_tok = 2

        model_dir = _make_synthetic_moe_weights(
            hidden, inter, experts, num_moe, num_dense, tmp_path
        )
        output_dir = tmp_path / "flash_moe"

        from applerum.engine.flash.moe_bundler import bundle_moe_experts

        bundle_moe_experts(model_dir, output_dir)

        from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

        store = FlashMoeWeightStore(
            output_dir, num_io_threads=4, cache_budget_experts=16
        )

        model = _MockGemma4Model(
            hidden, inter, experts, num_experts_per_tok, num_dense, num_moe
        )
        return model, store, hidden, inter, experts, num_experts_per_tok

    def test_replaces_experts_not_mlp(self, model_and_store):
        """Gemma4 VLM: should replace layer.experts, keep layer.mlp intact."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        # Dense MLP should be preserved on all layers
        for i in range(3):
            assert isinstance(wrapped.layers[i].mlp, _MockMLP)

        # Experts should be replaced on MoE layers
        for i in [1, 2]:
            layer = wrapped.layers[i]
            assert not isinstance(layer.experts, _MockGemma4Experts)
            assert hasattr(layer, "router")  # router stays

    def test_preserves_router(self, model_and_store):
        """Gemma4 VLM: router should remain untouched."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        for i in [1, 2]:
            assert isinstance(wrapped.layers[i].router, _MockGemma4Router)

    def test_dense_layer_untouched(self, model_and_store):
        """Gemma4 VLM: dense layers should not be modified at all."""
        model, store, hidden, inter, experts, num_experts_per_tok = model_and_store

        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        moe_layer_indices = [1, 2]
        wrapped = FlashMoeModelWrapper(
            model, store, moe_layer_indices, hidden, inter, experts, num_experts_per_tok
        )

        assert isinstance(wrapped.layers[0].mlp, _MockMLP)
        assert not hasattr(wrapped.layers[0], "router")


class TestFlashMoEDeepSeekShareExpertSingular:
    """Step-3.5MoE uses share_expert (singular), not shared_experts (plural)."""

    def test_share_expert_singular_picked_up(self):
        from applerum.engine.flash.flash_moe_model import _FlashMoEDeepSeek

        class _FakeGate(nn.Module):
            def __call__(self, x):
                B, L, _ = x.shape
                inds = mx.zeros((B, L, 1), dtype=mx.int32)
                scores = mx.ones((B, L, 1))
                return inds, scores

        class _FakeShareExpert(nn.Module):
            def __call__(self, x):
                return x * 2.0

        class _FakeMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = _FakeGate()
                # Singular name — Step-3.5 style.
                self.share_expert = _FakeShareExpert()

        class _StubFlashMoE:
            def __call__(self, x, inds, scores):
                return mx.zeros_like(x)

        replacement = _FlashMoEDeepSeek(_FakeMoE(), _StubFlashMoE())

        x = mx.ones((1, 1, 4))
        y = replacement(x)
        # Routed output is zeros; share_expert doubles input → expect 2.0.
        assert mx.allclose(y, mx.full((1, 1, 4), 2.0))


def test_load_flash_moe_model_builds_wrapper_and_returns_store(tmp_path):
    import json
    from unittest.mock import MagicMock, patch

    from applerum.engine.flash.moe_bundler import bundle_moe_experts
    from applerum.engine.flash.flash_moe_model import (
        FlashMoeModelWrapper,
        _FlashMoEBase,
        load_flash_moe_model,
    )

    hidden, inter, experts = 64, 32, 8
    num_dense, num_moe, ntok = 1, 2, 2
    model_dir = _make_synthetic_moe_weights(
        hidden, inter, experts, num_moe, num_dense, tmp_path
    )
    flash_dir = tmp_path / "flash_moe"
    bundle_moe_experts(model_dir, flash_dir)

    # Create the flash_moe_config.json file that the loader expects
    moe_config = {
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_experts": experts,
        "num_experts_per_tok": 2,
        "moe_layer_indices": [1, 2],
    }
    (flash_dir / "flash_moe_config.json").write_text(json.dumps(moe_config))

    synth = _MockModel(hidden, inter, experts, ntok, num_dense, num_moe)
    tok = MagicMock()

    with patch(
        "applerum.engine.flash.prepare.load_model_with_strict_fallback",
        return_value=(synth, tok),
    ) as load_mock:
        model, tokenizer, store = load_flash_moe_model(
            str(model_dir), flash_dir, cache_budget_experts=4, io_threads=4
        )
    try:
        # lazy load is mandatory so experts are never materialized
        assert load_mock.call_args.kwargs["lazy"] is True
        assert isinstance(model, FlashMoeModelWrapper)
        assert tokenizer is tok
        for i in (1, 2):
            assert isinstance(model.layers[i].mlp, _FlashMoEBase)
        assert hasattr(store, "close")
    finally:
        store.close()


def test_flash_moe_wrapper_forwards_cache_to_inner_model(tmp_path):
    import json
    from unittest.mock import MagicMock, patch

    import mlx.core as mx

    from applerum.engine.flash.moe_bundler import bundle_moe_experts
    from applerum.engine.flash.flash_moe_model import load_flash_moe_model

    hidden, inter, experts = 64, 32, 8
    num_dense, num_moe, ntok = 1, 2, 2
    model_dir = _make_synthetic_moe_weights(
        hidden, inter, experts, num_moe, num_dense, tmp_path
    )
    flash_dir = tmp_path / "flash_moe"
    bundle_moe_experts(model_dir, flash_dir)

    # Create the flash_moe_config.json file that the loader expects
    moe_config = {
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_experts": experts,
        "num_experts_per_tok": 2,
        "moe_layer_indices": [1, 2],
    }
    (flash_dir / "flash_moe_config.json").write_text(json.dumps(moe_config))

    synth = _MockModel(hidden, inter, experts, ntok, num_dense, num_moe)
    with patch(
        "applerum.engine.flash.prepare.load_model_with_strict_fallback",
        return_value=(synth, MagicMock()),
    ):
        wrapped, _, store = load_flash_moe_model(
            str(model_dir), flash_dir, cache_budget_experts=4, io_threads=4
        )
    try:
        spy = MagicMock(return_value=mx.zeros((1, ntok, hidden)))
        wrapped._model = spy  # replace inner so we observe the forward call
        sentinel_cache = [object(), object()]
        wrapped(mx.zeros((1, ntok, hidden)), cache=sentinel_cache)
        spy.assert_called_once()
        assert spy.call_args.kwargs["cache"] is sentinel_cache
    finally:
        store.close()


def test_load_flash_moe_model_falls_back_to_vlm_loader(tmp_path):
    """VLM-shaped MoE architectures that mlx-lm rejects load via mlx_vlm on
    the serving path (``ModelManager._load_flash_moe_model`` →
    ``_vlm_fallback_load``); the calibration loader needs the same escape
    hatch or bundle-bearing VLMs (Gemma4-class, Kimi-K2.5) cannot be
    calibrated at all."""
    import json
    from unittest.mock import MagicMock, patch

    from applerum.engine.flash.moe_bundler import bundle_moe_experts
    from applerum.engine.flash.flash_moe_model import (
        FlashMoeModelWrapper,
        load_flash_moe_model,
    )

    hidden, inter, experts = 64, 32, 8
    num_dense, num_moe, ntok = 1, 2, 2
    model_dir = _make_synthetic_moe_weights(
        hidden, inter, experts, num_moe, num_dense, tmp_path
    )
    flash_dir = tmp_path / "flash_moe"
    bundle_moe_experts(model_dir, flash_dir)
    (flash_dir / "flash_moe_config.json").write_text(
        json.dumps(
            {
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_experts": experts,
                "num_experts_per_tok": 2,
                "moe_layer_indices": [1, 2],
            }
        )
    )

    synth = _MockModel(hidden, inter, experts, ntok, num_dense, num_moe)
    tok = MagicMock()
    processor = MagicMock()
    processor.tokenizer = tok
    fake_vlm = MagicMock()
    fake_vlm.load.return_value = (synth, processor)

    with (
        patch(
            "applerum.engine.flash.prepare.load_model_with_strict_fallback",
            side_effect=ValueError("Model type gemma4 not supported"),
        ),
        patch.dict("sys.modules", {"mlx_vlm": fake_vlm}),
    ):
        model, tokenizer, store = load_flash_moe_model(
            str(model_dir), flash_dir, cache_budget_experts=4, io_threads=4
        )
    try:
        fake_vlm.load.assert_called_once()
        assert fake_vlm.load.call_args.kwargs["lazy"] is True
        assert tokenizer is tok
        assert isinstance(model, FlashMoeModelWrapper)
    finally:
        store.close()


class TestWrapFlashMoe:
    """wrap_flash_moe is the shared store/wrap/eval/close kernel used by both
    the serving loader (ModelManager._load_flash_moe_model) and the offline
    calibration loader (load_flash_moe_model)."""

    def _bundle(self, tmp_path, hidden=64, inter=32, experts=8):
        import json

        from applerum.engine.flash.moe_bundler import bundle_moe_experts

        model_dir = _make_synthetic_moe_weights(hidden, inter, experts, 2, 1, tmp_path)
        flash_dir = tmp_path / "flash_moe"
        bundle_moe_experts(model_dir, flash_dir)
        (flash_dir / "flash_moe_config.json").write_text(
            json.dumps(
                {
                    "hidden_size": hidden,
                    "intermediate_size": inter,
                    "num_experts": experts,
                    "num_experts_per_tok": 2,
                    "moe_layer_indices": [1, 2],
                }
            )
        )
        return flash_dir

    def test_wraps_model_and_returns_store(self, tmp_path):
        from applerum.engine.flash.flash_moe_model import (
            FlashMoeModelWrapper,
            _FlashMoEBase,
            wrap_flash_moe,
        )

        flash_dir = self._bundle(tmp_path)
        synth = _MockModel(64, 32, 8, 2, 1, 2)

        wrapped, store = wrap_flash_moe(
            synth, flash_dir, io_threads=4, cache_budget_experts=4
        )
        try:
            assert isinstance(wrapped, FlashMoeModelWrapper)
            for i in (1, 2):
                assert isinstance(wrapped.layers[i].mlp, _FlashMoEBase)
        finally:
            store.close()

    def test_closes_store_when_wrapping_fails(self, tmp_path):
        from unittest.mock import MagicMock, patch

        from applerum.engine.flash import flash_moe_model as fmm

        flash_dir = self._bundle(tmp_path)
        spy_store = MagicMock()

        with (
            patch(
                "applerum.engine.flash.moe_weight_store.FlashMoeWeightStore",
                return_value=spy_store,
            ),
            patch.object(fmm, "FlashMoeModelWrapper", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError, match="boom"),
        ):
            fmm.wrap_flash_moe(
                MagicMock(), flash_dir, io_threads=4, cache_budget_experts=4
            )
        spy_store.close.assert_called_once()


# ---------------------------------------------------------------------------
# mlx-vlm Qwen3.5-family MoE blocks (Qwen4-Exp / Qwen3.8-Flash-Next).
# These carry no ``norm_topk_prob`` (top-k scores are always renormalized)
# and compute the shared-expert scale through an overridable
# ``_shared_expert_scale`` (Qwen4-Exp uses a row-invariant quantized
# projection). Tested against the REAL upstream block for numerical parity.
# ---------------------------------------------------------------------------


def _tiny_qwen4_exp_text_config():
    from mlx_vlm.models.qwen4_exp.config import TextConfig

    return TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=3,
        shared_expert_intermediate_size=32,
        moe_intermediate_size=32,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )


class _Qwen4ExpMoeLayer(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.mlp = block


class _Qwen4ExpMoeModel(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.layers = [_Qwen4ExpMoeLayer(block)]


class TestFlashMoeQwen4ExpVlm:
    @pytest.fixture()
    def block_and_store(self, tmp_path):
        from mlx.utils import tree_map
        from safetensors.numpy import save_file

        import numpy as np

        from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock

        from applerum.engine.flash.moe_bundler import bundle_moe_experts
        from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

        mx.random.seed(0)
        cfg = _tiny_qwen4_exp_text_config()
        block = Qwen4ExpSparseMoeBlock(cfg)
        # float32: CPU GatherMM (CI runners) only supports float32.
        block.update(tree_map(lambda a: a.astype(mx.float32), block.parameters()))
        mx.eval(block.parameters())

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        tensors = {
            f"model.layers.0.mlp.switch_mlp.{proj}.weight": np.array(
                getattr(block.switch_mlp, proj).weight
            )
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
        save_file(tensors, str(model_dir / "model.safetensors"))
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "hidden_size": cfg.hidden_size,
                    "moe_intermediate_size": cfg.moe_intermediate_size,
                    "num_hidden_layers": 1,
                    "num_experts": cfg.num_experts,
                    "num_experts_per_tok": cfg.num_experts_per_tok,
                }
            )
        )
        bundle_moe_experts(model_dir, tmp_path / "flash_moe")
        store = FlashMoeWeightStore(
            tmp_path / "flash_moe", num_io_threads=2, cache_budget_experts=8
        )
        yield block, store, cfg
        store.close()

    def test_dispatches_to_vlm_qwen35_class(self, block_and_store):
        from applerum.engine.flash.flash_moe_model import (
            FlashMoeModelWrapper,
            _FlashMoEQwen35Vlm,
        )

        block, store, cfg = block_and_store
        model = _Qwen4ExpMoeModel(block)
        FlashMoeModelWrapper(
            model,
            store,
            [0],
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
        )
        assert isinstance(model.layers[0].mlp, _FlashMoEQwen35Vlm)

    def test_matches_upstream_block_output(self, block_and_store):
        from applerum.engine.flash.flash_moe_model import FlashMoeModelWrapper

        block, store, cfg = block_and_store
        x = mx.random.normal((1, 5, cfg.hidden_size)).astype(mx.float32)
        expected = block(x)
        mx.eval(expected)

        model = _Qwen4ExpMoeModel(block)
        FlashMoeModelWrapper(
            model,
            store,
            [0],
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
        )
        actual = model.layers[0].mlp(x)
        mx.eval(actual)
        assert actual.shape == expected.shape
        assert mx.allclose(
            actual.astype(mx.float32), expected.astype(mx.float32), atol=2e-2
        ).item()

    def test_wraps_full_vlm_model_without_top_level_layers(self, block_and_store):
        """mlx-vlm's qwen3_5/qwen4_exp top-level Model exposes no ``layers``;
        the wrapper replaces MoE layers on ``language_model`` but keeps the
        full VLM as the wrapped model (``mlx_vlm.stream_generate`` reads
        ``model.language_model``), and ``layers`` resolves to the decoder."""
        from applerum.engine.flash.flash_moe_model import (
            FlashMoeModelWrapper,
            _FlashMoEQwen35Vlm,
        )

        block, store, cfg = block_and_store
        language_model = _Qwen4ExpMoeModel(block)

        class _Vlm(nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model = language_model
                self.vision_tower = nn.Linear(4, 4)

        vlm = _Vlm()
        wrapped = FlashMoeModelWrapper(
            vlm,
            store,
            [0],
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.num_experts,
            cfg.num_experts_per_tok,
        )
        assert wrapped._model is vlm
        assert wrapped.language_model is language_model
        assert isinstance(language_model.layers[0].mlp, _FlashMoEQwen35Vlm)
        assert wrapped.layers is language_model.layers


def test_qwen3_next_branch_without_norm_topk_prob_raises_clearly():
    """A Qwen3.5-family mlx-vlm block that no longer matches the
    _FlashMoEQwen35Vlm dispatch (e.g. upstream renamed _shared_expert_scale)
    must fail with an actionable error, not a bare AttributeError."""
    from unittest.mock import MagicMock

    from applerum.engine.flash.flash_moe_model import _FlashMoEQwen3Next

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(4, 2, bias=False)
            self.top_k = 1
            self.shared_expert = nn.Linear(4, 4)
            self.shared_expert_gate = nn.Linear(4, 1, bias=False)

    with pytest.raises(NotImplementedError, match="norm_topk_prob"):
        _FlashMoEQwen3Next(_Block(), MagicMock())
