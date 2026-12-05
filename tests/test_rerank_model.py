import mlx.core as mx
import numpy as np

from applerum.engine.rerank.config import RerankerConfig
from applerum.engine.rerank.model import (
    XLMRobertaCrossEncoder,
    XLMRobertaEmbeddings,
    XLMRobertaSelfAttention,
    roberta_position_ids,
)
from applerum.engine.rerank.weights import detect_layout, remap_flash, remap_standard


def test_rerankerconfig_from_dict_bge():
    raw = {
        "architectures": ["XLMRobertaForSequenceClassification"],
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "intermediate_size": 4096,
        "max_position_embeddings": 8194,
        "vocab_size": 250002,
        "type_vocab_size": 1,
        "layer_norm_eps": 1e-5,
        "pad_token_id": 1,
        "hidden_act": "gelu",
        "id2label": {"0": "LABEL_0"},
    }
    cfg = RerankerConfig.from_dict(raw)
    assert cfg.hidden_size == 1024
    assert cfg.num_hidden_layers == 24
    assert cfg.num_attention_heads == 16
    assert cfg.intermediate_size == 4096
    assert cfg.max_position_embeddings == 8194
    assert cfg.vocab_size == 250002
    assert cfg.type_vocab_size == 1
    assert cfg.pad_token_id == 1
    assert cfg.num_labels == 1
    assert cfg.head_dim == 64
    assert cfg.hidden_act == "gelu"


def test_rerankerconfig_num_labels_from_num_labels_key():
    raw = {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 1026,
        "vocab_size": 250002,
        "type_vocab_size": 1,
        "layer_norm_eps": 1e-5,
        "pad_token_id": 1,
        "num_labels": 1,
    }
    cfg = RerankerConfig.from_dict(raw)
    assert cfg.num_labels == 1
    assert cfg.head_dim == 64
    assert cfg.hidden_act == "gelu"  # default applied when key absent


def test_roberta_position_ids_offset_no_padding():
    # pad_token_id=1; a fully-real sequence -> positions start at 2
    input_ids = mx.array([[5, 6, 7, 8]])
    pos = roberta_position_ids(input_ids, pad_token_id=1)
    assert pos.tolist() == [[2, 3, 4, 5]]


def test_roberta_position_ids_offset_with_padding():
    # trailing pad tokens (id=1) keep position == pad_token_id (1)
    input_ids = mx.array([[5, 6, 1, 1]])
    pos = roberta_position_ids(input_ids, pad_token_id=1)
    assert pos.tolist() == [[2, 3, 1, 1]]


def _tiny_config() -> RerankerConfig:
    return RerankerConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        vocab_size=50,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        pad_token_id=1,
        num_labels=1,
    )


def test_embeddings_output_shape():
    cfg = _tiny_config()
    emb = XLMRobertaEmbeddings(cfg)
    input_ids = mx.array([[5, 6, 7, 2], [5, 6, 1, 1]])
    out = emb(input_ids)
    mx.eval(out)
    assert out.shape == (2, 4, cfg.hidden_size)


def test_cross_encoder_forward_shape():
    cfg = _tiny_config()
    model = XLMRobertaCrossEncoder(cfg)
    input_ids = mx.array([[5, 6, 7, 2], [5, 6, 1, 1]])  # 2nd row padded
    attention_mask = mx.array([[1, 1, 1, 1], [1, 1, 0, 0]])
    logits = model(input_ids, attention_mask)
    mx.eval(logits)
    assert logits.shape == (2, 1)
    assert not bool(mx.any(mx.isnan(logits)))  # masking must not produce NaN


def test_self_attention_fused_sdpa_matches_reference():
    # The attention must run through mx.fast.scaled_dot_product_attention (no
    # materialized [b, heads, s, s] score tensor — issue #625) and match the
    # unfused reference math on a random masked case.
    cfg = _tiny_config()
    attn = XLMRobertaSelfAttention(cfg)
    mx.eval(attn.parameters())

    calls: list[bool] = []
    real_sdpa = mx.fast.scaled_dot_product_attention

    def spy(*args, **kwargs):
        calls.append(True)
        return real_sdpa(*args, **kwargs)

    b, s = 2, 6
    x = mx.random.normal((b, s, cfg.hidden_size))
    keep = mx.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    additive = (1.0 - keep.astype(mx.float32))[:, None, None, :] * -1.0e4

    try:
        mx.fast.scaled_dot_product_attention = spy
        out = attn(x, additive)
        mx.eval(out)
    finally:
        mx.fast.scaled_dot_product_attention = real_sdpa

    assert calls, "attention must use mx.fast.scaled_dot_product_attention"

    # Reference: the unfused attention math with the same projections.
    q = attn.query(x).reshape(b, s, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
    k = attn.key(x).reshape(b, s, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
    v = attn.value(x).reshape(b, s, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
    scores = (q @ k.transpose(0, 1, 3, 2)) * attn.scale + additive
    ref = (mx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(b, s, -1)
    mx.eval(ref)
    assert out.shape == ref.shape
    assert float(mx.max(mx.abs(out - ref))) < 1e-4


def test_cross_encoder_padding_invariance():
    # Scoring a sequence must not change when extra pad tokens are appended,
    # because the attention mask zeroes them out.
    cfg = _tiny_config()
    model = XLMRobertaCrossEncoder(cfg)
    short_ids = mx.array([[5, 6, 7, 2]])
    short_mask = mx.array([[1, 1, 1, 1]])
    padded_ids = mx.array([[5, 6, 7, 2, 1, 1]])
    padded_mask = mx.array([[1, 1, 1, 1, 0, 0]])
    a = model(short_ids, short_mask)
    b = model(padded_ids, padded_mask)
    mx.eval(a, b)
    assert abs(float(a[0, 0]) - float(b[0, 0])) < 1e-5


def test_detect_layout():
    assert (
        detect_layout(["roberta.encoder.layer.0.attention.self.query.weight"])
        == "standard"
    )
    assert detect_layout(["roberta.encoder.layers.0.mixer.Wqkv.weight"]) == "flash"
    assert detect_layout(["roberta.emb_ln.weight"]) == "flash"
    # Unrecognised keys fall back to standard (the deliberate default).
    assert detect_layout(["some.unknown.key"]) == "standard"


def test_remap_standard_keys():
    cfg = _tiny_config()
    h = cfg.hidden_size
    sd = {
        "roberta.embeddings.word_embeddings.weight": np.zeros(
            (cfg.vocab_size, h), np.float32
        ),
        "roberta.embeddings.position_embeddings.weight": np.zeros(
            (cfg.max_position_embeddings, h), np.float32
        ),
        "roberta.embeddings.token_type_embeddings.weight": np.zeros(
            (cfg.type_vocab_size, h), np.float32
        ),
        "roberta.embeddings.LayerNorm.weight": np.ones((h,), np.float32),
        "roberta.embeddings.LayerNorm.bias": np.zeros((h,), np.float32),
        "classifier.dense.weight": np.zeros((h, h), np.float32),
        "classifier.dense.bias": np.zeros((h,), np.float32),
        "classifier.out_proj.weight": np.zeros((1, h), np.float32),
        "classifier.out_proj.bias": np.zeros((1,), np.float32),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"roberta.encoder.layer.{i}."
        for proj in ("query", "key", "value"):
            sd[f"{p}attention.self.{proj}.weight"] = np.zeros((h, h), np.float32)
            sd[f"{p}attention.self.{proj}.bias"] = np.zeros((h,), np.float32)
        sd[f"{p}attention.output.dense.weight"] = np.zeros((h, h), np.float32)
        sd[f"{p}attention.output.dense.bias"] = np.zeros((h,), np.float32)
        sd[f"{p}attention.output.LayerNorm.weight"] = np.ones((h,), np.float32)
        sd[f"{p}attention.output.LayerNorm.bias"] = np.zeros((h,), np.float32)
        sd[f"{p}intermediate.dense.weight"] = np.zeros(
            (cfg.intermediate_size, h), np.float32
        )
        sd[f"{p}intermediate.dense.bias"] = np.zeros(
            (cfg.intermediate_size,), np.float32
        )
        sd[f"{p}output.dense.weight"] = np.zeros((h, cfg.intermediate_size), np.float32)
        sd[f"{p}output.dense.bias"] = np.zeros((h,), np.float32)
        sd[f"{p}output.LayerNorm.weight"] = np.ones((h,), np.float32)
        sd[f"{p}output.LayerNorm.bias"] = np.zeros((h,), np.float32)
    flat = remap_standard(sd, cfg)
    model = XLMRobertaCrossEncoder(cfg)
    model.load_weights(list(flat.items()))  # raises if any key/shape mismatches
    mx.eval(model.parameters())


def test_remap_flash_splits_fused_qkv():
    cfg = _tiny_config()
    h = cfg.hidden_size
    # Fused QKV: rows [q | k | v] each h.
    wqkv = np.arange(3 * h * h, dtype=np.float32).reshape(3 * h, h)
    bqkv = np.arange(3 * h, dtype=np.float32)
    sd = {
        "roberta.embeddings.word_embeddings.weight": np.zeros(
            (cfg.vocab_size, h), np.float32
        ),
        "roberta.embeddings.position_embeddings.weight": np.zeros(
            (cfg.max_position_embeddings, h), np.float32
        ),
        "roberta.embeddings.token_type_embeddings.weight": np.zeros(
            (cfg.type_vocab_size, h), np.float32
        ),
        "roberta.emb_ln.weight": np.ones((h,), np.float32),
        "roberta.emb_ln.bias": np.zeros((h,), np.float32),
        "classifier.dense.weight": np.zeros((h, h), np.float32),
        "classifier.dense.bias": np.zeros((h,), np.float32),
        "classifier.out_proj.weight": np.zeros((1, h), np.float32),
        "classifier.out_proj.bias": np.zeros((1,), np.float32),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"roberta.encoder.layers.{i}."
        sd[f"{p}mixer.Wqkv.weight"] = wqkv.copy()
        sd[f"{p}mixer.Wqkv.bias"] = bqkv.copy()
        sd[f"{p}mixer.out_proj.weight"] = np.zeros((h, h), np.float32)
        sd[f"{p}mixer.out_proj.bias"] = np.zeros((h,), np.float32)
        sd[f"{p}norm1.weight"] = np.ones((h,), np.float32)
        sd[f"{p}norm1.bias"] = np.zeros((h,), np.float32)
        sd[f"{p}mlp.fc1.weight"] = np.zeros((cfg.intermediate_size, h), np.float32)
        sd[f"{p}mlp.fc1.bias"] = np.zeros((cfg.intermediate_size,), np.float32)
        sd[f"{p}mlp.fc2.weight"] = np.zeros((h, cfg.intermediate_size), np.float32)
        sd[f"{p}mlp.fc2.bias"] = np.zeros((h,), np.float32)
        sd[f"{p}norm2.weight"] = np.ones((h,), np.float32)
        sd[f"{p}norm2.bias"] = np.zeros((h,), np.float32)
    flat = remap_flash(sd, cfg)
    # Q slice is the first h rows of the fused matrix.
    assert np.allclose(np.array(flat["layers.0.attention_self.query.weight"]), wqkv[:h])
    assert np.allclose(
        np.array(flat["layers.0.attention_self.key.weight"]), wqkv[h : 2 * h]
    )
    assert np.allclose(
        np.array(flat["layers.0.attention_self.value.weight"]), wqkv[2 * h :]
    )
    model = XLMRobertaCrossEncoder(cfg)
    model.load_weights(list(flat.items()))
    mx.eval(model.parameters())


def test_remap_flash_handles_bfloat16_weights():
    # jina-reranker-v2 ships bfloat16 weights; mx.load returns bf16 mx.arrays.
    # numpy has no bf16 dtype, so the remap must stay in mx-land (not route
    # through np.asarray) and cast to float32 for uniform compute. Regression
    # for the live-test crash on the real jina checkpoint.
    cfg = _tiny_config()
    h = cfg.hidden_size

    def bf16(*shape):
        return mx.zeros(shape, dtype=mx.bfloat16)

    sd = {
        "roberta.embeddings.word_embeddings.weight": bf16(cfg.vocab_size, h),
        "roberta.embeddings.position_embeddings.weight": bf16(
            cfg.max_position_embeddings, h
        ),
        "roberta.embeddings.token_type_embeddings.weight": bf16(cfg.type_vocab_size, h),
        "roberta.emb_ln.weight": bf16(h),
        "roberta.emb_ln.bias": bf16(h),
        "classifier.dense.weight": bf16(h, h),
        "classifier.dense.bias": bf16(h),
        "classifier.out_proj.weight": bf16(1, h),
        "classifier.out_proj.bias": bf16(1),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"roberta.encoder.layers.{i}."
        sd[f"{p}mixer.Wqkv.weight"] = bf16(3 * h, h)
        sd[f"{p}mixer.Wqkv.bias"] = bf16(3 * h)
        sd[f"{p}mixer.out_proj.weight"] = bf16(h, h)
        sd[f"{p}mixer.out_proj.bias"] = bf16(h)
        sd[f"{p}norm1.weight"] = bf16(h)
        sd[f"{p}norm1.bias"] = bf16(h)
        sd[f"{p}mlp.fc1.weight"] = bf16(cfg.intermediate_size, h)
        sd[f"{p}mlp.fc1.bias"] = bf16(cfg.intermediate_size)
        sd[f"{p}mlp.fc2.weight"] = bf16(h, cfg.intermediate_size)
        sd[f"{p}mlp.fc2.bias"] = bf16(h)
        sd[f"{p}norm2.weight"] = bf16(h)
        sd[f"{p}norm2.bias"] = bf16(h)
    flat = remap_flash(sd, cfg)  # must not raise on bf16
    # Weights are upcast to float32 for uniform compute.
    assert flat["layers.0.attention_self.query.weight"].dtype == mx.float32
    model = XLMRobertaCrossEncoder(cfg)
    model.load_weights(list(flat.items()))
    mx.eval(model.parameters())


def test_load_cross_encoder_rejects_multilabel(tmp_path):
    import json

    import pytest

    from applerum.engine.rerank.weights import load_cross_encoder

    # num_labels=2 is out of scope (#369); load must fail loudly before reading
    # any weights.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["XLMRobertaForSequenceClassification"],
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "intermediate_size": 32,
                "max_position_embeddings": 32,
                "vocab_size": 50,
                "type_vocab_size": 1,
                "pad_token_id": 1,
                "num_labels": 2,
            }
        )
    )
    with pytest.raises(ValueError, match="num_labels"):
        load_cross_encoder(str(tmp_path))


def test_cross_encoder_rejects_input_past_position_table():
    """#760 item 14: positions run to ``seq_len + pad_token_id``; past the
    table, MLX's gather reads out of bounds and scores are silently wrong.
    The forward must refuse instead (a clean ValueError → 400)."""
    import pytest

    cfg = _tiny_config()  # 32 positions, pad 1 → 30 usable
    model = XLMRobertaCrossEncoder(cfg)
    assert model.max_input_tokens == 30
    ok = mx.array([[5] * 30])
    mx.eval(model(ok, mx.ones_like(ok)))
    too_long = mx.array([[5] * 31])
    with pytest.raises(ValueError, match="31 tokens"):
        model(too_long, mx.ones_like(too_long))
