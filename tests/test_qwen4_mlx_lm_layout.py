"""mlx-lm-layout Qwen4 checkpoints are rewritten to mlx-vlm's layout at load.

The reference direction (mlx-vlm layout -> mlx-lm layout) is ported from the
``sanitize`` of ml-explore/mlx-lm#2140, which made the published
``mlx-community/Qwen4-35B-A3B-{3,4,6}bit`` checkpoints. The converter under
test must undo it exactly.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from applerum.engine.qwen4_mlx_lm_layout import (
    _FOLDED_NORMS,
    _reshard,
    convert_to_mlx_vlm_layout,
    install_qwen4_mlx_lm_layout_hook,
    is_mlx_lm_layout,
)
from tests.test_vlm_checkpoint_path import _tiny_qwen4_exp


def _split_rows(shards, sizes):
    rows = shards[0].shape[0]
    tables, start = [], 0
    for size in sizes:
        end = start + size
        first, last = start // rows, (end - 1) // rows
        pieces = [
            s[max(start - i * rows, 0) : min(end - i * rows, rows)]
            for i, s in enumerate(shards[first : last + 1], first)
        ]
        tables.append(mx.concatenate(pieces))
        start = end
    return tables


def _to_mlx_lm_layout(vlm, weights):
    """The mlx-lm port's ``sanitize`` for an mlx-vlm-layout checkpoint."""
    out = {}
    for k, v in weights.items():
        if k.startswith("vision_tower."):
            if v.ndim == 5:
                v = v.transpose(0, 4, 1, 2, 3)
                v = v.reshape(v.shape[0], -1)
            out["model." + k] = v
            continue
        k = k[len("language_model.") :]
        if k.endswith(
            (
                "ple_embedding.layer_multipliers",
                "ple_embedding.ngram_heads_vocab_sizes",
                "ple_embedding.ngram_heads_offsets",
            )
        ):
            continue
        if k.endswith(_FOLDED_NORMS):
            v = 1.0 + v
        out[k] = v
    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down.weight"
        out[down] = mx.concatenate([out[down], out.pop(k)], axis=-2)
    for k in [k for k in out if k.endswith("ngram_embedding.shards.0.weight")]:
        p = k[: -len("shards.0.weight")]
        n = sum(q.startswith(p + "shards.") for q in out)
        layer = int(k.split(".layers.")[1].split(".")[0])
        embedding = vlm.language_model.model.layers[layer].ple.ple_embedding
        sizes = embedding.ngram_heads_vocab_sizes.tolist()
        shards = [out.pop(f"{p}shards.{i}.weight") for i in range(n)]
        for h, table in enumerate(_split_rows(shards, sizes)):
            out[f"{p}{h}.weight"] = table
    return out


@pytest.fixture(scope="module")
def vlm():
    return _tiny_qwen4_exp()


@pytest.fixture(scope="module")
def vlm_weights(vlm):
    weights = {
        "language_model." + k: v
        for k, v in tree_flatten(vlm.language_model.parameters())
    }
    # Unused padding rows are zero in a real checkpoint.
    for k in [k for k in weights if ".ngram_embedding.shards." in k]:
        layer = int(k.split(".layers.")[1].split(".")[0])
        embedding = vlm.language_model.model.layers[layer].ple.ple_embedding
        used = int(embedding.ngram_heads_vocab_sizes.sum().item())
        sizes = embedding.ngram_embedding.shard_sizes
        index = int(k.split(".shards.")[1].split(".")[0])
        start = sum(sizes[:index])
        keep = max(0, min(sizes[index], used - start))
        rows = mx.arange(sizes[index])[:, None] < keep
        weights[k] = mx.where(rows, weights[k], 0)
    return weights


class TestDetection:
    def test_mlx_lm_layout(self, vlm, vlm_weights):
        assert is_mlx_lm_layout(_to_mlx_lm_layout(vlm, vlm_weights)) is True

    def test_mlx_vlm_layout(self, vlm_weights):
        assert is_mlx_lm_layout(vlm_weights) is False

    def test_original_layout(self):
        assert is_mlx_lm_layout({"model.language_model.layers.0.x": 1}) is False

    def test_mlx_vlm_text_only_layout(self):
        """A text-only mlx-vlm checkpoint also starts at ``model.layers``."""
        weights = {
            "model.layers.0.mlp.gate.weight": 1,
            "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": 1,
        }
        assert is_mlx_lm_layout(weights) is False

    def test_mlx_vlm_text_only_single_table_layout(self):
        """mlx-vlm's ``save_original_format=False`` stores one table."""
        weights = {
            "model.layers.0.mlp.gate.weight": 1,
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight": 1,
        }
        assert is_mlx_lm_layout(weights) is False

    def test_decoder_without_head_tables_is_not_claimed(self):
        assert is_mlx_lm_layout({"model.layers.0.mlp.gate.weight": 1}) is False

    def test_unrelated_weights(self):
        assert is_mlx_lm_layout({"vision_tower.blocks.0.norm1.weight": 1}) is False


class TestConvert:
    def test_round_trip_is_exact(self, vlm, vlm_weights):
        mlx_lm = _to_mlx_lm_layout(vlm, vlm_weights)
        back = convert_to_mlx_vlm_layout(vlm, mlx_lm)
        assert set(back) == set(vlm_weights)
        for key, value in vlm_weights.items():
            assert back[key].shape == value.shape, key
            if key.endswith(_FOLDED_NORMS):
                # (1 + w) - 1 is exact only up to float rounding.
                assert mx.allclose(back[key], value, atol=1e-6), key
            else:
                assert mx.array_equal(back[key], value), key

    def test_converted_weights_load(self, vlm, vlm_weights):
        mlx_lm = _to_mlx_lm_layout(vlm, vlm_weights)
        back = convert_to_mlx_vlm_layout(vlm, mlx_lm)
        prefix = "language_model."
        vlm.language_model.load_weights(
            [(k[len(prefix) :], v) for k, v in back.items()], strict=True
        )

    def test_quantized_block_inject_rows_split_with_their_scales(self, vlm):
        lowrank = vlm.config.text_config.hc_lowrank
        hc = vlm.config.text_config.hc_count
        weights = {
            "model.layers.0.mlp.gate.weight": mx.zeros((1,)),
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (
                mx.arange((lowrank + hc) * 4).reshape(lowrank + hc, 4)
            ),
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.scales": (
                mx.arange(lowrank + hc)[:, None] * 1.0
            ),
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.biases": (
                mx.arange(lowrank + hc)[:, None] * 2.0
            ),
        }
        out = convert_to_mlx_vlm_layout(vlm, weights)
        base = "language_model.model.layers.0.attn_hyper_connection."
        for part in ("weight", "scales", "biases"):
            assert out[base + f"input_mix_weight_down.{part}"].shape[0] == lowrank
            assert out[base + f"block_inject_weight.{part}"].shape[0] == hc
        assert out[base + "block_inject_weight.scales"][0, 0].item() == lowrank

    def test_mixer_without_block_inject_is_left_whole(self, vlm):
        lowrank = vlm.config.text_config.hc_lowrank
        key = "model.hyper_connection_mixer.input_mix_weight_down.weight"
        out = convert_to_mlx_vlm_layout(vlm, {key: mx.zeros((lowrank, 4))})
        assert list(out) == ["language_model." + key]

    def test_patch_embedding_becomes_channels_last_conv3d(self):
        vision = SimpleNamespace(in_channels=3, temporal_patch_size=2, patch_size=4)
        model = SimpleNamespace(
            config=SimpleNamespace(
                text_config=SimpleNamespace(hc_lowrank=8), vision_config=vision
            )
        )
        conv = mx.random.normal((5, 2, 4, 4, 3))  # mlx-vlm: (out, T, H, W, C)
        flat = conv.transpose(0, 4, 1, 2, 3).reshape(5, -1)
        out = convert_to_mlx_vlm_layout(
            model, {"model.vision_tower.patch_embed.proj.weight": flat}
        )
        assert mx.array_equal(out["vision_tower.patch_embed.proj.weight"], conv)


class TestReshard:
    def test_pads_the_tail_with_zeros(self):
        tables = [mx.arange(5)[:, None], mx.arange(5, 8)[:, None]]
        shards = _reshard(tables, [3, 3, 3])
        assert [s[:, 0].tolist() for s in shards] == [[0, 1, 2], [3, 4, 5], [6, 7, 0]]

    def test_rejects_tables_larger_than_the_shards(self):
        with pytest.raises(ValueError):
            _reshard([mx.zeros((7, 1))], [3, 3])


class TestHook:
    def test_sanitize_converts_before_mlx_vlm_sees_the_weights(self, vlm, vlm_weights):
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

        install_qwen4_mlx_lm_layout_hook()
        install_qwen4_mlx_lm_layout_hook()  # idempotent
        mlx_lm = _to_mlx_lm_layout(vlm, vlm_weights)
        model = SimpleNamespace(config=vlm.config, language_model=vlm.language_model)
        sanitized = Model.sanitize(model, mlx_lm)
        assert "language_model.model.layers.0.mlp.gate.weight" in sanitized
        assert not any(k.startswith("model.layers.") for k in sanitized)


class TestModelTypeRouting:
    def test_qwen4_moe_stays_on_mlx_vlm_and_takes_checkpoints(self):
        from applerum.engine.cache_capabilities import _VLM_CHECKPOINT_MODEL_TYPES
        from applerum.engine.model_manager import ModelManager

        assert "qwen4_moe" in ModelManager._MLX_VLM_NATIVE_HYBRIDS
        assert "qwen4_moe" in _VLM_CHECKPOINT_MODEL_TYPES


class TestFoldedNormList:
    def test_matches_the_norms_mlx_vlm_adds_one_to(self, vlm):
        """``_FOLDED_NORMS`` is checked against mlx-vlm's own classes, not
        against itself: ``Qwen4ExpRMSNorm`` scales by ``1 + weight``, every
        other norm uses the weight as stored. A norm missing from the list
        would load off by one on every element, without any error."""
        from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNorm

        seen = 0
        for name, module in vlm.language_model.named_modules():
            if "weight" not in module or "Norm" not in type(module).__name__:
                continue
            seen += 1
            adds_one = type(module) is Qwen4ExpRMSNorm
            assert f"{name}.weight".endswith(_FOLDED_NORMS) is adds_one, name
        assert seen > 10


class TestPatchEmbeddingWidth:
    def test_unexpected_width_is_rejected(self):
        vision = SimpleNamespace(in_channels=3, temporal_patch_size=2, patch_size=4)
        model = SimpleNamespace(
            config=SimpleNamespace(
                text_config=SimpleNamespace(hc_lowrank=8), vision_config=vision
            )
        )
        with pytest.raises(ValueError, match="patch embedding"):
            convert_to_mlx_vlm_layout(
                model, {"model.vision_tower.patch_embed.proj.weight": mx.zeros((5, 12))}
            )
