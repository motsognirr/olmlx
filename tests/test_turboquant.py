"""Tests for TurboQuant KV cache quantization."""

import threading

import mlx.core as mx
import numpy as np
import pytest


def _run_cache_in_thread(fn):
    """Run ``fn()`` on a fresh thread; return {'value': ...} or {'error': exc}.

    Used to reproduce the mlx >=0.31.2 thread-local-stream (#499) hazard where a
    lazy graph built on one thread cannot be evaluated from another.
    """
    result: dict = {}

    def _target():
        try:
            result["value"] = fn()
        except Exception as exc:  # noqa: BLE001 — the exception IS the result
            result["error"] = exc

    t = threading.Thread(target=_target)
    t.start()
    t.join(timeout=30)
    assert not t.is_alive(), "worker thread hung"
    return result


# ---------------------------------------------------------------------------
# Core algorithm tests
# ---------------------------------------------------------------------------


class TestCodebook:
    """Tests for precomputed Lloyd-Max codebooks."""

    def test_codebook_has_2_and_4_bit(self):
        from applerum.engine.turboquant import GAUSSIAN_CODEBOOKS

        assert 2 in GAUSSIAN_CODEBOOKS
        assert 4 in GAUSSIAN_CODEBOOKS

    def test_codebook_count(self):
        from applerum.engine.turboquant import GAUSSIAN_CODEBOOKS

        assert len(GAUSSIAN_CODEBOOKS[2]) == 4
        assert len(GAUSSIAN_CODEBOOKS[4]) == 16

    def test_codebook_symmetry(self):
        """Centroids should be symmetric around 0."""
        from applerum.engine.turboquant import GAUSSIAN_CODEBOOKS

        for bits in [2, 4]:
            c = np.array(GAUSSIAN_CODEBOOKS[bits])
            np.testing.assert_allclose(c, -c[::-1], atol=1e-6)

    def test_codebook_sorted(self):
        from applerum.engine.turboquant import GAUSSIAN_CODEBOOKS

        for bits in [2, 4]:
            c = GAUSSIAN_CODEBOOKS[bits]
            assert all(c[i] < c[i + 1] for i in range(len(c) - 1))

    def test_scaled_codebook(self):
        """get_codebook should return centroids scaled by 1/sqrt(dim)."""
        from applerum.engine.turboquant import GAUSSIAN_CODEBOOKS, get_codebook

        cb = get_codebook(bits=2, dim=128)
        expected = mx.array(GAUSSIAN_CODEBOOKS[2]) / mx.sqrt(mx.array(128.0))
        np.testing.assert_allclose(np.array(cb), np.array(expected), atol=1e-6)


class TestRotation:
    """Tests for per-layer rotation matrices."""

    def test_orthogonality(self):
        """Π @ Πᵀ should be identity."""
        from applerum.engine.turboquant import TurboQuantRotation

        rot = TurboQuantRotation(head_dim=128, seed=42)
        # mlx >= 0.32.0 routes fp32 matmul through M5 NAX (~1e-3 element
        # precision); reference on CPU stream stays exact, tolerance covers
        # the NAX delta. The subject here is the rotation's orthogonality,
        # not the GPU matmul, so the check runs on the CPU stream and keeps
        # the tight tolerance.
        product = mx.matmul(rot.matrix, rot.matrix.T, stream=mx.cpu)
        identity = mx.eye(128)
        np.testing.assert_allclose(np.array(product), np.array(identity), atol=1e-5)

    def test_deterministic(self):
        """Same seed should produce same rotation."""
        from applerum.engine.turboquant import TurboQuantRotation

        r1 = TurboQuantRotation(head_dim=64, seed=7)
        r2 = TurboQuantRotation(head_dim=64, seed=7)
        np.testing.assert_array_equal(np.array(r1.matrix), np.array(r2.matrix))

    def test_per_layer_different(self):
        """Different seeds should produce different rotations."""
        from applerum.engine.turboquant import TurboQuantRotation

        r1 = TurboQuantRotation(head_dim=64, seed=0)
        r2 = TurboQuantRotation(head_dim=64, seed=1)
        assert not np.allclose(np.array(r1.matrix), np.array(r2.matrix))

    def test_shape(self):
        from applerum.engine.turboquant import TurboQuantRotation

        rot = TurboQuantRotation(head_dim=128, seed=0)
        assert rot.matrix.shape == (128, 128)

    def test_matrix_T_equals_transpose(self):
        """Cached transpose used by the compiled hot path must match matrix.T."""
        from applerum.engine.turboquant import TurboQuantRotation

        rot = TurboQuantRotation(head_dim=64, seed=0)
        np.testing.assert_array_equal(np.array(rot.matrix_T), np.array(rot.matrix.T))


class TestQuantizeDequantize:
    """Tests for quantize/dequantize roundtrip."""

    def _random_vectors(self, shape, seed=0):
        """Generate random vectors with varying norms (like real KV vectors)."""
        np.random.seed(seed)
        x = np.random.randn(*shape).astype(np.float32)
        return mx.array(x)

    def test_pack_unpack_4bit(self):
        """4-bit pack/unpack should roundtrip perfectly."""
        from applerum.engine.turboquant import pack_indices, unpack_indices

        indices = mx.array([0, 15, 3, 12, 7, 8, 1, 14], dtype=mx.uint8).reshape(
            1, 1, 1, 8
        )
        packed = pack_indices(indices, bits=4)
        assert packed.shape == (1, 1, 1, 4)
        unpacked = unpack_indices(packed, bits=4, head_dim=8)
        np.testing.assert_array_equal(np.array(unpacked), np.array(indices))

    def test_pack_unpack_2bit(self):
        """2-bit pack/unpack should roundtrip perfectly."""
        from applerum.engine.turboquant import pack_indices, unpack_indices

        indices = mx.array([0, 3, 1, 2, 3, 0, 2, 1], dtype=mx.uint8).reshape(1, 1, 1, 8)
        packed = pack_indices(indices, bits=2)
        assert packed.shape == (1, 1, 1, 2)
        unpacked = unpack_indices(packed, bits=2, head_dim=8)
        np.testing.assert_array_equal(np.array(unpacked), np.array(indices))

    def test_roundtrip_mse_4bit(self):
        """4-bit roundtrip should have low MSE."""
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_dequantize,
            turboquant_quantize,
        )

        rot = TurboQuantRotation(head_dim=128, seed=0)
        x = self._random_vectors((1, 1, 16, 128))

        indices, norms = turboquant_quantize(x, rot, bits=4)
        x_hat = turboquant_dequantize(indices, norms, rot, bits=4)

        # Relative MSE should be small for 4-bit
        mse = float(mx.mean((x - x_hat) ** 2))
        var = float(mx.mean(x**2))
        relative_mse = mse / var
        assert relative_mse < 0.05, f"4-bit relative MSE {relative_mse} too high"

    def test_roundtrip_mse_2bit(self):
        """2-bit roundtrip has higher MSE but still bounded."""
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_dequantize,
            turboquant_quantize,
        )

        rot = TurboQuantRotation(head_dim=128, seed=0)
        x = self._random_vectors((1, 1, 16, 128))

        indices, norms = turboquant_quantize(x, rot, bits=2)
        x_hat = turboquant_dequantize(indices, norms, rot, bits=2)

        mse = float(mx.mean((x - x_hat) ** 2))
        var = float(mx.mean(x**2))
        relative_mse = mse / var
        assert relative_mse < 0.25, f"2-bit relative MSE {relative_mse} too high"

    def test_output_shapes(self):
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_dequantize,
            turboquant_quantize,
        )

        rot = TurboQuantRotation(head_dim=64, seed=0)
        x = self._random_vectors((1, 4, 32, 64))

        indices, norms = turboquant_quantize(x, rot, bits=4)
        # 4-bit: 2 indices per byte → head_dim // 2
        assert indices.shape == (1, 4, 32, 32)
        assert indices.dtype == mx.uint8
        assert norms.shape == (1, 4, 32, 1)

        x_hat = turboquant_dequantize(indices, norms, rot, bits=4)
        assert x_hat.shape == x.shape

    def test_output_shapes_2bit(self):
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_quantize,
        )

        rot = TurboQuantRotation(head_dim=64, seed=0)
        x = self._random_vectors((1, 4, 32, 64))

        indices, norms = turboquant_quantize(x, rot, bits=2)
        # 2-bit: 4 indices per byte → head_dim // 4
        assert indices.shape == (1, 4, 32, 16)
        assert indices.dtype == mx.uint8

    def test_batch_dimensions(self):
        """Should handle batch>1 and multiple heads."""
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_dequantize,
            turboquant_quantize,
        )

        rot = TurboQuantRotation(head_dim=64, seed=0)
        x = self._random_vectors((2, 8, 10, 64))

        indices, norms = turboquant_quantize(x, rot, bits=2)
        x_hat = turboquant_dequantize(indices, norms, rot, bits=2)

        assert x_hat.shape == x.shape

    def test_single_token(self):
        """Should work with seq_len=1 (decoding step)."""
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_dequantize,
            turboquant_quantize,
        )

        rot = TurboQuantRotation(head_dim=128, seed=0)
        x = self._random_vectors((1, 8, 1, 128))

        indices, norms = turboquant_quantize(x, rot, bits=4)
        x_hat = turboquant_dequantize(indices, norms, rot, bits=4)

        assert x_hat.shape == x.shape

    def test_zero_norm_float16_quantizes_to_center(self):
        """Zero-norm float16 input must quantize to center codebook indices.

        Regression for #241. The normalization epsilon was expressed in the
        input dtype: ``mx.array(1e-8, dtype=float16)`` underflows to 0, so
        the clamp ``mx.maximum(norms, 0) = norms`` does nothing for zero-norm
        rows. Division becomes 0/0 = NaN, and ``NaN < inf`` is False, so the
        quantization loop's ``best_idx`` stays at its default 0 for every
        coordinate instead of the centroid closest to 0.

        Fix: do normalization in float32 where 1e-8 is representable.
        """
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_quantize,
            unpack_indices,
        )

        rot = TurboQuantRotation(head_dim=64, seed=0)
        x = mx.zeros((1, 1, 1, 64), dtype=mx.float16)

        # Gaussian codebooks are symmetric around 0 and sorted ascending, so
        # zero input (after rotation → still zero) should quantize to the two
        # centroids straddling 0: indices 7/8 for 4-bit, 1/2 for 2-bit.
        for bits, center in [(4, {7, 8}), (2, {1, 2})]:
            indices, _ = turboquant_quantize(x, rot, bits=bits)
            unpacked = np.array(unpack_indices(indices, bits=bits, head_dim=64))
            assert set(np.unique(unpacked).tolist()) <= center, (
                f"{bits}-bit: expected center indices {center}, "
                f"got unique={np.unique(unpacked)}. "
                "All-zero indices indicate NaN propagation in normalization."
            )

    def test_norm_preservation(self):
        """Dequantized vectors should approximately preserve input norms."""
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_dequantize,
            turboquant_quantize,
        )

        rot = TurboQuantRotation(head_dim=128, seed=0)
        x = self._random_vectors((1, 1, 100, 128))

        indices, norms = turboquant_quantize(x, rot, bits=4)
        x_hat = turboquant_dequantize(indices, norms, rot, bits=4)

        orig_norms = mx.sqrt(mx.sum(x**2, axis=-1))
        recon_norms = mx.sqrt(mx.sum(x_hat**2, axis=-1))

        # Norms should be close (within 20%)
        ratio = np.array(recon_norms / orig_norms)
        assert np.all(ratio > 0.7) and np.all(ratio < 1.3)


# ---------------------------------------------------------------------------
# TurboQuantKVCache tests
# ---------------------------------------------------------------------------


class TestTurboQuantKVCache:
    """Tests for the KV cache wrapper."""

    def _make_cache(self, bits=4, head_dim=64):
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        rot_k = TurboQuantRotation(head_dim=head_dim, seed=0)
        rot_v = TurboQuantRotation(head_dim=head_dim, seed=1)
        return TurboQuantKVCache(bits=bits, rotation_key=rot_k, rotation_value=rot_v)

    def test_update_and_fetch_basic(self):
        """First update should store and return data."""
        cache = self._make_cache(bits=4, head_dim=64)
        keys = mx.random.normal((1, 4, 8, 64))
        values = mx.random.normal((1, 4, 8, 64))

        k_out, v_out = cache.update_and_fetch(keys, values)

        assert k_out.shape == (1, 4, 8, 64)
        assert v_out.shape == (1, 4, 8, 64)
        assert cache.offset == 8

    def test_release_dequant_buffers_frees_side_buffer(self):
        """release_dequant_buffers() drops the side buffers but keeps the
        packed state (indices/norms) and offset intact."""
        cache = self._make_cache(bits=4, head_dim=64)
        cache.update_and_fetch(
            mx.random.normal((1, 4, 16, 64)), mx.random.normal((1, 4, 16, 64))
        )
        assert cache._key_dequant is not None
        assert cache._value_dequant is not None

        cache.release_dequant_buffers()

        assert cache._key_dequant is None
        assert cache._value_dequant is None
        # Packed state and offset survive — the cache is still usable.
        assert cache.offset == 16
        assert cache._key_indices is not None
        assert len(cache.state) == 4

    def test_update_after_release_matches_never_released(self):
        """A cache resumed after release_dequant_buffers() must produce output
        identical to a cache that was never released (lazy rebuild is exact)."""
        head_dim = 64
        chunk1_k = mx.random.normal((1, 4, 16, head_dim))
        chunk1_v = mx.random.normal((1, 4, 16, head_dim))
        chunk2_k = mx.random.normal((1, 4, 1, head_dim))
        chunk2_v = mx.random.normal((1, 4, 1, head_dim))

        # Reference: never released.
        ref = self._make_cache(bits=4, head_dim=head_dim)
        ref.update_and_fetch(chunk1_k, chunk1_v)
        ref_k, ref_v = ref.update_and_fetch(chunk2_k, chunk2_v)

        # Released between the two updates, then resumed.
        released = self._make_cache(bits=4, head_dim=head_dim)
        released.update_and_fetch(chunk1_k, chunk1_v)
        released.release_dequant_buffers()
        got_k, got_v = released.update_and_fetch(chunk2_k, chunk2_v)

        assert got_k.shape == ref_k.shape == (1, 4, 17, head_dim)
        assert mx.allclose(got_k, ref_k, atol=1e-5)
        assert mx.allclose(got_v, ref_v, atol=1e-5)

    def test_store_insert_sheds_dequant_buffers(self):
        """Storing a TurboQuant cache sheds its dequant buffers at the store
        chokepoint, so its RAM-budget footprint reflects the packed size —
        for EVERY store path, not just the post-generation one."""
        from applerum.engine.model_manager import CachedPromptState, PromptCacheStore
        from applerum.engine.prompt_cache.store import _estimate_state_bytes

        cache = self._make_cache(bits=4, head_dim=128)
        cache.update_and_fetch(
            mx.random.normal((1, 8, 512, 128)), mx.random.normal((1, 8, 512, 128))
        )
        before = _estimate_state_bytes(CachedPromptState(tokens=[], cache=[cache]))

        store = PromptCacheStore(max_slots=4)
        store.set("x", CachedPromptState(tokens=list(range(512)), cache=[cache]))

        # Shed on insert: the full-precision side buffer is gone...
        assert cache._key_dequant is None
        assert cache._value_dequant is None
        # ...the store's byte accounting reflects the packed size (well under
        # half the unshed estimate, which the dequant buffer dominated)...
        assert store.metrics.bytes_in_ram < before * 0.5
        # ...and the retrieved cache still generates (rebuilds on next update).
        got = store.get("x")
        k_out, _ = got.cache[0].update_and_fetch(
            mx.random.normal((1, 8, 1, 128)), mx.random.normal((1, 8, 1, 128))
        )
        assert k_out.shape == (1, 8, 513, 128)

    def test_trim_after_release_does_not_crash(self):
        """A shed cache is trimmed to the common prefix before it resumes
        (the cross-request reuse path). ``trim``'s buffer-shrink branch must
        tolerate absent dequant buffers rather than indexing ``None``."""
        cache = self._make_cache(bits=4, head_dim=64)
        # 512 tokens → capacity 512; trimming to 112 (< capacity//2) triggers
        # the buffer-shrink branch that touches the dequant side buffers.
        cache.update_and_fetch(
            mx.random.normal((1, 4, 512, 64)), mx.random.normal((1, 4, 512, 64))
        )
        cache.release_dequant_buffers()

        cache.trim(400)  # must not raise

        assert cache.offset == 112
        # Resumes correctly afterwards (rebuild on next update).
        k_out, _ = cache.update_and_fetch(
            mx.random.normal((1, 4, 1, 64)), mx.random.normal((1, 4, 1, 64))
        )
        assert k_out.shape == (1, 4, 113, 64)

    def test_sequential_updates(self):
        """Multiple updates should accumulate tokens."""
        cache = self._make_cache(bits=4, head_dim=64)

        # Prefill: 16 tokens
        k1 = mx.random.normal((1, 4, 16, 64))
        v1 = mx.random.normal((1, 4, 16, 64))
        k_out, v_out = cache.update_and_fetch(k1, v1)
        assert k_out.shape == (1, 4, 16, 64)
        assert cache.offset == 16

        # Decode: 1 token at a time
        k2 = mx.random.normal((1, 4, 1, 64))
        v2 = mx.random.normal((1, 4, 1, 64))
        k_out, v_out = cache.update_and_fetch(k2, v2)
        assert k_out.shape == (1, 4, 17, 64)
        assert v_out.shape == (1, 4, 17, 64)
        assert cache.offset == 17

    def test_trim_capacity_cap(self):
        """Trim should shrink buffers when offset drops below 50% of capacity."""
        cache = self._make_cache(bits=4, head_dim=64)
        # 1. Fill cache: 1 token * 256 step = 256 capacity
        keys = mx.random.normal((1, 4, 1, 64))
        values = mx.random.normal((1, 4, 1, 64))
        cache.update_and_fetch(keys, values)
        initial_capacity = cache._key_indices.shape[2]
        assert initial_capacity == 256

        # 2. Trim to 100 tokens: 100 < 256 // 2 is True
        cache.trim(156)  # offset = 1 - 156 = -155 -> clamped to 0
        # Full trim resets to None
        assert cache._key_indices is None

        # 3. Refill to 300 tokens
        keys = mx.random.normal((1, 4, 300, 64))
        values = mx.random.normal((1, 4, 300, 64))
        cache.update_and_fetch(keys, values)
        # Capacity should be 512 (300 rounded up to 256 step)
        current_capacity = cache._key_indices.shape[2]
        assert current_capacity == 512

        # 4. Trim to 100 tokens: 100 < 512 // 2 is True
        # Offset is currently 300, trim 200 -> offset = 100
        cache.trim(200)
        assert cache.offset == 100
        # Should shrink to new_capacity = (100 + 256 - 1) // 256 * 256 = 256
        shrunk_capacity = cache._key_indices.shape[2]
        assert shrunk_capacity == 256
        assert shrunk_capacity < current_capacity

    def test_trim_no_capacity_cap_above_threshold(self):
        """Buffers should not shrink if offset is above 50% of capacity."""
        cache = self._make_cache(bits=4, head_dim=64)
        keys = mx.random.normal((1, 4, 300, 64))
        values = mx.random.normal((1, 4, 300, 64))
        cache.update_and_fetch(keys, values)
        # Capacity is 512
        capacity = cache._key_indices.shape[2]
        assert capacity == 512

        # Trim to 300: 300 < 512 // 2 is False
        cache.trim(10)  # offset = 290
        assert cache.offset == 290
        # Capacity should remain 512
        assert cache._key_indices.shape[2] == 512

    def test_trim_clamps_to_offset(self):
        """Trim more than offset should clamp."""
        cache = self._make_cache(bits=4, head_dim=64)
        keys = mx.random.normal((1, 4, 5, 64))
        values = mx.random.normal((1, 4, 5, 64))
        cache.update_and_fetch(keys, values)

        trimmed = cache.trim(100)
        assert trimmed == 5
        assert cache.offset == 0

    def test_is_trimmable(self):
        cache = self._make_cache()
        assert cache.is_trimmable()

    def test_empty(self):
        cache = self._make_cache()
        assert cache.empty()

        keys = mx.random.normal((1, 4, 1, 64))
        values = mx.random.normal((1, 4, 1, 64))
        cache.update_and_fetch(keys, values)
        assert not cache.empty()

    def test_reconstruction_quality(self):
        """Dequantized cache should be close to original (4-bit)."""
        cache = self._make_cache(bits=4, head_dim=128)
        keys = mx.random.normal((1, 8, 32, 128))
        values = mx.random.normal((1, 8, 32, 128))

        k_out, v_out = cache.update_and_fetch(keys, values)

        # Check relative MSE
        k_mse = float(mx.mean((keys - k_out) ** 2))
        k_var = float(mx.mean(keys**2))
        assert k_mse / k_var < 0.05, f"Key 4-bit relative MSE too high: {k_mse / k_var}"

        v_mse = float(mx.mean((values - v_out) ** 2))
        v_var = float(mx.mean(values**2))
        assert v_mse / v_var < 0.05, (
            f"Value 4-bit relative MSE too high: {v_mse / v_var}"
        )

    def test_no_public_bits_attribute(self):
        """TurboQuantKVCache must not expose a public 'bits' attribute.

        mlx-lm's scaled_dot_product_attention uses ``hasattr(cache, 'bits')``
        to decide whether to use quantized SDPA. TurboQuantKVCache returns
        dequantized tensors, so it must not trigger that path.
        """
        cache = self._make_cache(bits=4, head_dim=64)
        assert not hasattr(cache, "bits"), (
            "TurboQuantKVCache must not have a public 'bits' attribute — "
            "mlx-lm uses hasattr(cache, 'bits') to dispatch to quantized SDPA"
        )

    def test_state_returns_arrays_for_eval(self):
        """state property must return arrays so mx.eval(c.state) works.

        mlx-lm's generate_step calls mx.eval([c.state for c in prompt_cache])
        to force lazy evaluation. This must not raise.
        """
        cache = self._make_cache(bits=4, head_dim=64)
        keys = mx.random.normal((1, 4, 8, 64))
        values = mx.random.normal((1, 4, 8, 64))
        cache.update_and_fetch(keys, values)

        state = cache.state
        # Should be evaluable without error
        mx.eval(state)

    def test_state_empty_cache(self):
        """state on an empty cache should return an empty list (like _BaseCache)."""
        cache = self._make_cache(bits=4, head_dim=64)
        state = cache.state
        assert state == []

    def test_make_mask(self):
        """make_mask should delegate to create_attention_mask."""
        cache = self._make_cache()
        keys = mx.random.normal((1, 4, 10, 64))
        values = mx.random.normal((1, 4, 10, 64))
        cache.update_and_fetch(keys, values)

        # Should not raise — just verify it's callable
        mask = cache.make_mask(N=1, return_array=True, window_size=None)
        # For N=1, mask should be None (single token attention)
        assert mask is None

    def test_fetch_after_trim_returns_correct_length(self):
        """After trim, next fetch should return trimmed + new tokens."""
        cache = self._make_cache(bits=4, head_dim=64)

        # Add 20 tokens
        k1 = mx.random.normal((1, 4, 20, 64))
        v1 = mx.random.normal((1, 4, 20, 64))
        cache.update_and_fetch(k1, v1)

        # Trim 5
        cache.trim(5)
        assert cache.offset == 15

        # Add 3 more
        k2 = mx.random.normal((1, 4, 3, 64))
        v2 = mx.random.normal((1, 4, 3, 64))
        k_out, v_out = cache.update_and_fetch(k2, v2)

        assert k_out.shape == (1, 4, 18, 64)
        assert cache.offset == 18

    @pytest.mark.parametrize("bits", [2, 4])
    @pytest.mark.parametrize("n_steps", [1, 8, 64, 256, 257, 513])
    def test_incremental_dequant_matches_full_dequant(self, bits, n_steps):
        """Per-step incremental dequant must be bit-equal to full-cache dequant."""
        from applerum.engine.turboquant import (
            TurboQuantRotation,
            turboquant_quantize,
            turboquant_dequantize,
        )
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        B, H, D = 1, 2, 32
        mx.random.seed(42)
        keys = [
            mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(n_steps)
        ]
        values = [
            mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(n_steps)
        ]

        rk = TurboQuantRotation(head_dim=D, seed=7)
        rv = TurboQuantRotation(head_dim=D, seed=8)
        cache = TurboQuantKVCache(bits=bits, rotation_key=rk, rotation_value=rv)
        k_out = v_out = None
        for k, v in zip(keys, values):
            k_out, v_out = cache.update_and_fetch(k, v)

        # Oracle: quantize+dequantize the concatenated tensor in one shot.
        # turboquant_quantize is row-wise (per-token norms, rotation matmul with
        # no cross-row state), so concatenating then quantizing is equivalent to
        # quantizing each row then stacking — which is what the cache does
        # internally during prefill, decode, and now the side-buffer splice.
        rk_ref = TurboQuantRotation(head_dim=D, seed=7)
        rv_ref = TurboQuantRotation(head_dim=D, seed=8)
        K = mx.concatenate(keys, axis=2)
        V = mx.concatenate(values, axis=2)
        k_idx, k_nrm = turboquant_quantize(K, rk_ref, bits)
        v_idx, v_nrm = turboquant_quantize(V, rv_ref, bits)
        k_ref = turboquant_dequantize(k_idx, k_nrm, rk_ref, bits, dtype=mx.float16)
        v_ref = turboquant_dequantize(v_idx, v_nrm, rv_ref, bits, dtype=mx.float16)

        assert mx.allclose(k_out, k_ref, atol=0, rtol=0)
        assert mx.allclose(v_out, v_ref, atol=0, rtol=0)

    def test_trim_preserves_incremental_side_buffer(self):
        """After trim+resume, fetched tensors must match a fresh cache fed the
        equivalent sequence from scratch."""
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        B, H, D, bits = 1, 2, 32, 4
        mx.random.seed(123)
        keys = [mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(20)]
        values = [mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(20)]

        rk = TurboQuantRotation(head_dim=D, seed=9)
        rv = TurboQuantRotation(head_dim=D, seed=10)
        cache = TurboQuantKVCache(bits=bits, rotation_key=rk, rotation_value=rv)
        for k, v in zip(keys, values):
            cache.update_and_fetch(k, v)
        cache.trim(5)
        # Feed three more tokens from the start of the sequence.
        for k, v in zip(keys[:3], values[:3]):
            cache.update_and_fetch(k, v)
        k_out, v_out = cache.update_and_fetch(keys[10], values[10])

        # Oracle: fresh cache fed the equivalent sequence (first 15, then first 3, then #10).
        rk2 = TurboQuantRotation(head_dim=D, seed=9)
        rv2 = TurboQuantRotation(head_dim=D, seed=10)
        oracle = TurboQuantKVCache(bits=bits, rotation_key=rk2, rotation_value=rv2)
        seq = (
            list(zip(keys[:15], values[:15]))
            + list(zip(keys[:3], values[:3]))
            + [(keys[10], values[10])]
        )
        k_ref = v_ref = None
        for k, v in seq:
            k_ref, v_ref = oracle.update_and_fetch(k, v)
        assert mx.allclose(k_out, k_ref, atol=0, rtol=0)
        assert mx.allclose(v_out, v_ref, atol=0, rtol=0)

    def test_resize_after_filling_to_step_boundary(self):
        """Fill exactly to a step boundary, then append one more.

        Exercises the ``prev % self.step == 0`` branch of the resize path
        (where the old code's ``prev % self.step != 0`` truncation fallback
        does **not** apply); the side buffer must still splice correctly.
        """
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        B, H, D, bits = 1, 2, 32, 4
        mx.random.seed(321)
        # Fill exactly 256 tokens (one step worth), then append one.
        keys = [mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(257)]
        values = [mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(257)]

        rk = TurboQuantRotation(head_dim=D, seed=33)
        rv = TurboQuantRotation(head_dim=D, seed=34)
        cache = TurboQuantKVCache(bits=bits, rotation_key=rk, rotation_value=rv)
        k_out = v_out = None
        for i, (k, v) in enumerate(zip(keys, values)):
            if i == 256:
                # Before appending the 257th token, the resize must grow the
                # buffers from 256 -> 512 with prev % self.step == 0.
                assert cache.offset == 256
            k_out, v_out = cache.update_and_fetch(k, v)
        assert cache.offset == 257

        # Oracle: fresh cache fed the same 257-token sequence.
        rk2 = TurboQuantRotation(head_dim=D, seed=33)
        rv2 = TurboQuantRotation(head_dim=D, seed=34)
        oracle = TurboQuantKVCache(bits=bits, rotation_key=rk2, rotation_value=rv2)
        k_ref = v_ref = None
        for k, v in zip(keys, values):
            k_ref, v_ref = oracle.update_and_fetch(k, v)
        assert mx.allclose(k_out, k_ref, atol=0, rtol=0)
        assert mx.allclose(v_out, v_ref, atol=0, rtol=0)

    def test_trim_to_step_boundary_overwrites_stale_tail(self):
        """Fill 2·step, trim back to step, then append new tokens that
        partially overlap the stale second step-block in the side buffer.

        After ``trim(step)`` the dequant side buffer still holds the original
        second-step-block values at ``[step : 2·step, :]``.  When
        ``update_and_fetch`` appends new tokens starting at ``step``, it must
        overwrite that stale range before returning it.
        """
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        B, H, D, bits = 1, 2, 32, 4
        step = TurboQuantKVCache.step  # 256
        mx.random.seed(444)
        keys = [
            mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(2 * step)
        ]
        values = [
            mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(2 * step)
        ]
        # New tokens fed after trim — different samples so a stale readback
        # would diverge from the oracle.
        new_keys = [
            mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(10)
        ]
        new_values = [
            mx.random.normal((B, H, 1, D)).astype(mx.float16) for _ in range(10)
        ]

        rk = TurboQuantRotation(head_dim=D, seed=77)
        rv = TurboQuantRotation(head_dim=D, seed=78)
        cache = TurboQuantKVCache(bits=bits, rotation_key=rk, rotation_value=rv)
        for k, v in zip(keys, values):
            cache.update_and_fetch(k, v)
        assert cache.offset == 2 * step
        cache.trim(step)
        assert cache.offset == step
        k_out = v_out = None
        for k, v in zip(new_keys, new_values):
            k_out, v_out = cache.update_and_fetch(k, v)
        assert cache.offset == step + 10

        # Oracle: fresh cache fed prefix + new tokens (skipping the trimmed block).
        rk2 = TurboQuantRotation(head_dim=D, seed=77)
        rv2 = TurboQuantRotation(head_dim=D, seed=78)
        oracle = TurboQuantKVCache(bits=bits, rotation_key=rk2, rotation_value=rv2)
        for k, v in zip(keys[:step], values[:step]):
            oracle.update_and_fetch(k, v)
        k_ref = v_ref = None
        for k, v in zip(new_keys, new_values):
            k_ref, v_ref = oracle.update_and_fetch(k, v)
        assert mx.allclose(k_out, k_ref, atol=0, rtol=0)
        assert mx.allclose(v_out, v_ref, atol=0, rtol=0)

    def test_dtype_change_is_rejected(self):
        """Changing keys.dtype across update_and_fetch must raise, not mix
        dtypes in the side-buffer grow path."""
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        B, H, D = 1, 2, 32
        rk = TurboQuantRotation(head_dim=D, seed=55)
        rv = TurboQuantRotation(head_dim=D, seed=56)
        cache = TurboQuantKVCache(bits=4, rotation_key=rk, rotation_value=rv)
        k1 = mx.random.normal((B, H, 1, D)).astype(mx.float16)
        v1 = mx.random.normal((B, H, 1, D)).astype(mx.float16)
        cache.update_and_fetch(k1, v1)

        k2 = mx.random.normal((B, H, 1, D)).astype(mx.float32)
        v2 = mx.random.normal((B, H, 1, D)).astype(mx.float32)
        with pytest.raises(ValueError, match="dtype"):
            cache.update_and_fetch(k2, v2)

    def test_full_trim_allows_dtype_change(self):
        """A full trim resets ``_dequant_dtype``; a subsequent update with a
        different dtype must succeed (the lock is per cache lifetime, not per
        cache instance)."""
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        B, H, D = 1, 2, 32
        rk = TurboQuantRotation(head_dim=D, seed=57)
        rv = TurboQuantRotation(head_dim=D, seed=58)
        cache = TurboQuantKVCache(bits=4, rotation_key=rk, rotation_value=rv)

        k1 = mx.random.normal((B, H, 1, D)).astype(mx.float16)
        v1 = mx.random.normal((B, H, 1, D)).astype(mx.float16)
        cache.update_and_fetch(k1, v1)
        assert cache._dequant_dtype == mx.float16

        cache.trim(cache.offset)
        assert cache._dequant_dtype is None
        assert cache._key_dequant is None
        assert cache._value_dequant is None

        k2 = mx.random.normal((B, H, 1, D)).astype(mx.float32)
        v2 = mx.random.normal((B, H, 1, D)).astype(mx.float32)
        k_out, v_out = cache.update_and_fetch(k2, v2)
        assert k_out.dtype == mx.float32
        assert v_out.dtype == mx.float32
        assert cache._dequant_dtype == mx.float32

    def test_state_getter_excludes_side_buffer(self):
        """state must still be [key_indices, key_norms, value_indices, value_norms]."""
        cache = self._make_cache(bits=4, head_dim=32)
        k = mx.random.normal((1, 2, 4, 32)).astype(mx.float16)
        v = mx.random.normal((1, 2, 4, 32)).astype(mx.float16)
        cache.update_and_fetch(k, v)
        state = cache.state
        assert len(state) == 4
        # Indices: (B, H, offset, packed_dim)
        assert state[0].shape[2] == 4
        # Norms: (B, H, offset, 1)
        assert state[1].shape[-1] == 1

    @pytest.mark.usefixtures("metal_default_device")
    def test_flat_path_reuse_survives_worker_thread_handoff(self):
        """A TurboQuant cache built + shed on one worker thread, then reused on
        a *different* worker thread, must not crash with "no Stream(gpu, N)".

        This reproduces the flat-path cross-request crash: unlike the checkpoint
        path (``snapshot_cache_for_persistence`` → ``_pin_state_to_offset``), the
        flat store path never force-evaluates the packed buffers. Because
        ``update_and_fetch`` returns from the ``_key_dequant`` *side* buffer, the
        packed-buffer writes (``_key_indices`` etc.) never enter the returned
        token's eval graph, so mlx-lm's per-token ``mx.eval`` leaves them a lazy
        graph bound to the generating worker thread's Metal stream. Reusing the
        cache on the next request's worker thread then dies at the first forward
        (flash-MoE ``mx.eval(inds)``). ``ensure_state_materialized`` — called on
        the generating worker before the cache can cross threads — turns the
        packed buffers into materialized leaves that any thread can read.
        """
        head_dim = 64
        holder: dict = {}

        def build_and_shed():
            # Runs on worker thread 1 — mirrors a generation request that
            # prefills, decodes a few tokens, then hands the cache to the store.
            cache = self._make_cache(bits=4, head_dim=head_dim)
            k, v = cache.update_and_fetch(
                mx.random.normal((1, 4, 16, head_dim)),
                mx.random.normal((1, 4, 16, head_dim)),
            )
            mx.eval(k, v)  # simulate token eval: materializes dequant, NOT packed
            for _ in range(3):
                k, v = cache.update_and_fetch(
                    mx.random.normal((1, 4, 1, head_dim)),
                    mx.random.normal((1, 4, 1, head_dim)),
                )
                mx.eval(k, v)
            cache.release_dequant_buffers()  # store chokepoint sheds the side buffer
            cache.ensure_state_materialized()  # flat-path worker-side finalization
            holder["cache"] = cache

        r1 = _run_cache_in_thread(build_and_shed)
        assert "error" not in r1, f"build thread crashed: {r1.get('error')!r}"
        cache = holder["cache"]

        def reuse():
            # Runs on worker thread 2 — the next request rebuilds the shed
            # dequant buffers from the packed state and appends a token.
            k, v = cache.update_and_fetch(
                mx.random.normal((1, 4, 1, head_dim)),
                mx.random.normal((1, 4, 1, head_dim)),
            )
            mx.eval(k, v)
            return float(k.sum().item())

        r2 = _run_cache_in_thread(reuse)
        assert "error" not in r2, (
            f"cross-thread reuse crashed: {r2.get('error')!r} — packed buffers "
            "were still bound to the build thread's Metal stream"
        )

    def test_ensure_state_materialized_no_packed_state_is_noop(self):
        """ensure_state_materialized on a fresh (never-updated) cache is a no-op:
        there are no packed buffers to evaluate, so it must not raise."""
        cache = self._make_cache(bits=4, head_dim=32)
        assert cache._key_indices is None
        cache.ensure_state_materialized()  # must not raise

    @pytest.mark.usefixtures("metal_default_device")
    def test_store_time_shrink_trim_then_materialize_survives_handoff(self):
        """The store-time ``max_cache_tokens`` trim runs on the event-loop
        thread; for a large shrink it takes ``trim``'s buffer-shrink branch
        (`_key_indices = _key_indices[..., :cap, :]` — a lazy slice) and
        re-binds the packed buffers to THAT thread, *after* the worker-side
        materialize already ran. ``_store_prompt_cache_after_generation`` calls
        ``ensure_state_materialized`` again after the trim; without it the
        stored slice stays lazy and the next request's worker crashes with
        "no Stream(gpu, N)".
        """
        head_dim = 64
        holder: dict = {}

        def build():
            cache = self._make_cache(bits=4, head_dim=head_dim)
            # 600 tokens -> capacity rounds up to 768 (step=256).
            k, v = cache.update_and_fetch(
                mx.random.normal((1, 4, 600, head_dim)),
                mx.random.normal((1, 4, 600, head_dim)),
            )
            mx.eval(k, v)
            cache.release_dequant_buffers()
            cache.ensure_state_materialized()  # worker-side end-of-gen fix
            holder["cache"] = cache

        r0 = _run_cache_in_thread(build)
        assert "error" not in r0, f"build thread crashed: {r0.get('error')!r}"
        cache = holder["cache"]

        # 'Event-loop' thread (this test thread): the store-time shrink trim
        # (offset 600 -> 200 < capacity//2 fires the shrink branch), then the
        # store path's re-materialize.
        from applerum.utils.streaming import materialize_lazy_cache_state

        got = cache.trim(400)
        assert got == 400 and cache.offset == 200
        assert cache._key_indices.shape[2] < 600, "shrink branch did not fire"
        materialize_lazy_cache_state([cache])

        def reuse():
            k, v = cache.update_and_fetch(
                mx.random.normal((1, 4, 1, head_dim)),
                mx.random.normal((1, 4, 1, head_dim)),
            )
            mx.eval(k, v)
            return float(k.sum().item())

        r = _run_cache_in_thread(reuse)
        assert "error" not in r, (
            f"reuse after store-time shrink trim crashed: {r.get('error')!r}"
        )


# ---------------------------------------------------------------------------
# make_turboquant_cache tests
# ---------------------------------------------------------------------------


class TestMakeTurboQuantCache:
    """Tests for the factory function that creates per-layer caches."""

    def test_creates_correct_number_of_layers(self):
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import make_turboquant_cache

        model = MagicMock()
        model.layers = [MagicMock() for _ in range(4)]
        # head_dim from model.args
        model.args.head_dim = 64

        cache = make_turboquant_cache(model, bits=4)
        assert len(cache) == 4

    def test_each_layer_is_turboquant_cache(self):
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import (
            TurboQuantKVCache,
            make_turboquant_cache,
        )

        model = MagicMock()
        model.layers = [MagicMock() for _ in range(2)]
        model.args.head_dim = 64

        cache = make_turboquant_cache(model, bits=4)
        for c in cache:
            assert isinstance(c, TurboQuantKVCache)

    def test_per_layer_different_rotations(self):
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import make_turboquant_cache

        model = MagicMock()
        model.layers = [MagicMock() for _ in range(2)]
        model.args.head_dim = 64

        cache = make_turboquant_cache(model, bits=4)
        # Different layers should have different rotation matrices
        r0 = np.array(cache[0].rotation_key.matrix)
        r1 = np.array(cache[1].rotation_key.matrix)
        assert not np.allclose(r0, r1)

    def test_head_dim_iterates_past_ssm_layer_via_hint(self):
        """Hybrid models: _detect_head_dim must iterate past SSM layers to find k_proj.

        Qwen3Next-style layout: layer 0 is an SSM layer (no self_attn), layer 1
        is an attention layer with k_proj. `layers_hint` lets the weight-shape
        fallback walk the backbone rather than the hybrid wrapper.
        """
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import _detect_head_dim

        class FakeArgs:
            num_key_value_heads = 4
            # Intentionally omit head_dim so the k_proj fallback is required.

        # SSM layer: explicitly has no self_attn attribute
        ssm_layer = MagicMock(spec=["linear_attn"])
        # Attention layer with a valid k_proj weight
        attn_layer = MagicMock()
        attn_layer.self_attn = MagicMock(spec=[])
        attn_layer.self_attn.k_proj = MagicMock()
        # k_proj output dim = num_kv_heads * head_dim = 4 * 128 = 512
        attn_layer.self_attn.k_proj.weight = mx.zeros((512, 2048))

        backbone = MagicMock()
        backbone.layers = [ssm_layer, attn_layer]

        # Config holder (top-level model) has args but no .layers
        cfg_holder = MagicMock(spec=[])
        cfg_holder.args = FakeArgs()

        head_dim = _detect_head_dim(cfg_holder, layers_hint=backbone)
        assert head_dim == 128

    def test_head_dim_fallback_from_k_proj(self):
        """When model.args.head_dim is missing, derive from k_proj weight shape."""
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import make_turboquant_cache

        class FakeArgs:
            # Gemma 3 style: head_dim not in args, and hidden_size // num_heads is wrong
            num_key_value_heads = 4

        model = MagicMock()
        layer = MagicMock()
        layer.self_attn = MagicMock(spec=[])
        layer.self_attn.k_proj = MagicMock()
        # k_proj output dim = num_kv_heads * head_dim = 4 * 64 = 256
        layer.self_attn.k_proj.weight = mx.zeros((256, 512))
        model.layers = [layer]
        model.args = FakeArgs()

        cache = make_turboquant_cache(model, bits=4)
        assert cache[0].rotation_key.matrix.shape == (64, 64)

    def test_head_dim_from_args(self):
        """When model.args.head_dim is present, use it directly."""
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import make_turboquant_cache

        model = MagicMock()
        model.layers = [MagicMock() for _ in range(1)]
        model.args.head_dim = 128

        cache = make_turboquant_cache(model, bits=4)
        assert cache[0].rotation_key.matrix.shape == (128, 128)

    def test_head_dim_from_text_config(self):
        """VL models (e.g. Qwen3.5) store head_dim in args.text_config dict."""
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import make_turboquant_cache

        class FakeArgs:
            text_config = {
                "head_dim": 96,
                "hidden_size": 3072,
                "num_attention_heads": 32,
            }

        model = MagicMock()
        # Layer 0 has linear_attn (GatedDeltaNet), no self_attn — k_proj fallback fails
        layer = MagicMock(spec=["linear_attn"])
        del layer.self_attn
        model.layers = [layer]
        model.args = FakeArgs()

        cache = make_turboquant_cache(model, bits=4)
        assert cache[0].rotation_key.matrix.shape == (96, 96)

    def test_head_dim_derived_from_text_config_hidden_size(self):
        """VL models without explicit head_dim derive it from text_config."""
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import make_turboquant_cache

        class FakeArgs:
            text_config = {"hidden_size": 3584, "num_attention_heads": 28}

        model = MagicMock()
        layer = MagicMock(spec=["linear_attn"])
        del layer.self_attn
        model.layers = [layer]
        model.args = FakeArgs()

        cache = make_turboquant_cache(model, bits=4)
        assert cache[0].rotation_key.matrix.shape == (128, 128)

    def test_hybrid_model_preserves_non_kv_caches(self):
        """Hybrid models (e.g. Nemotron-H) have SSM layers needing ArraysCache."""
        from unittest.mock import MagicMock

        from mlx_lm.models.cache import ArraysCache, KVCache

        from applerum.engine.turboquant_cache import (
            TurboQuantKVCache,
            make_turboquant_cache,
        )

        model = MagicMock()
        model.layers = [MagicMock() for _ in range(4)]
        model.args.head_dim = 64
        # Simulate Nemotron-H: SSM, attention, SSM, attention
        model.make_cache.return_value = [
            ArraysCache(size=2),
            KVCache(),
            ArraysCache(size=2),
            KVCache(),
        ]

        cache = make_turboquant_cache(model, bits=4)
        assert len(cache) == 4
        assert isinstance(cache[0], ArraysCache)
        assert isinstance(cache[1], TurboQuantKVCache)
        assert isinstance(cache[2], ArraysCache)
        assert isinstance(cache[3], TurboQuantKVCache)

    def test_hybrid_model_sparse_cache(self):
        """Nemotron-H: make_cache() returns fewer entries than model.layers.

        Nemotron-H has block types M, *, -, E but only M and * get cache entries.
        make_cache() returns a list shorter than len(model.layers). The factory
        must iterate over default_caches as-is, not pad to num_layers.
        """
        from unittest.mock import MagicMock

        from mlx_lm.models.cache import ArraysCache, KVCache

        from applerum.engine.turboquant_cache import (
            TurboQuantKVCache,
            make_turboquant_cache,
        )

        model = MagicMock()
        # 6 layers total: M, *, -, E, M, *
        model.layers = [MagicMock() for _ in range(6)]
        model.args.head_dim = 64
        # make_cache returns only 4 entries (for M and * blocks)
        model.make_cache.return_value = [
            ArraysCache(size=2),  # M
            KVCache(),  # *
            ArraysCache(size=2),  # M
            KVCache(),  # *
        ]

        cache = make_turboquant_cache(model, bits=4)
        # Result should have 4 entries matching make_cache output, not 6
        assert len(cache) == 4
        assert isinstance(cache[0], ArraysCache)
        assert isinstance(cache[1], TurboQuantKVCache)
        assert isinstance(cache[2], ArraysCache)
        assert isinstance(cache[3], TurboQuantKVCache)

    def test_model_without_make_cache_all_turboquant(self):
        """Models without make_cache() get TurboQuantKVCache for all layers."""
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import (
            TurboQuantKVCache,
            make_turboquant_cache,
        )

        model = MagicMock(spec=[])  # no make_cache attribute
        model.layers = [MagicMock() for _ in range(3)]
        model.args = MagicMock()
        model.args.head_dim = 64

        cache = make_turboquant_cache(model, bits=4)
        assert len(cache) == 3
        assert all(isinstance(c, TurboQuantKVCache) for c in cache)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestKvCacheQuantConfig:
    """Tests for the kv_cache_quant setting (now on Settings, not ExperimentalSettings)."""

    def test_default_is_none(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_KV_CACHE_QUANT", raising=False)
        from applerum.config import Settings

        s = Settings(_env_file=None)
        assert s.kv_cache_quant is None

    def test_turboquant_4(self, monkeypatch):
        monkeypatch.setenv("APPLERUM_KV_CACHE_QUANT", "turboquant:4")
        from applerum.config import Settings

        s = Settings(_env_file=None)
        assert s.kv_cache_quant == "turboquant:4"

    def test_turboquant_2(self, monkeypatch):
        monkeypatch.setenv("APPLERUM_KV_CACHE_QUANT", "turboquant:2")
        from applerum.config import Settings

        s = Settings(_env_file=None)
        assert s.kv_cache_quant == "turboquant:2"

    def test_invalid_bits_rejected(self, monkeypatch):
        """Unsupported bit-width should fail at config validation time."""
        from pydantic import ValidationError

        monkeypatch.setenv("APPLERUM_KV_CACHE_QUANT", "turboquant:3")
        with pytest.raises(ValidationError):
            from applerum.config import Settings

            Settings(_env_file=None)

    def test_missing_bits_rejected(self, monkeypatch):
        """Malformed value without bits should fail at config validation."""
        from pydantic import ValidationError

        monkeypatch.setenv("APPLERUM_KV_CACHE_QUANT", "turboquant:")
        with pytest.raises(ValidationError):
            from applerum.config import Settings

            Settings(_env_file=None)

    def test_unknown_method_rejected(self, monkeypatch):
        from pydantic import ValidationError

        monkeypatch.setenv("APPLERUM_KV_CACHE_QUANT", "foo:4")
        with pytest.raises(ValidationError):
            from applerum.config import Settings

            Settings(_env_file=None)

    def test_bare_string_rejected(self, monkeypatch):
        from pydantic import ValidationError

        monkeypatch.setenv("APPLERUM_KV_CACHE_QUANT", "turboquant")
        with pytest.raises(ValidationError):
            from applerum.config import Settings

            Settings(_env_file=None)


# ---------------------------------------------------------------------------
# Integration: _make_turboquant_prompt_cache
# ---------------------------------------------------------------------------


class TestInferenceIntegration:
    """Tests for TurboQuant integration in inference.py."""

    def test_make_turboquant_prompt_cache_creates_turboquant(self):
        from unittest.mock import MagicMock

        from applerum.engine.inference import _make_turboquant_prompt_cache
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        model = MagicMock()
        model.layers = [MagicMock() for _ in range(2)]
        model.args.head_dim = 64

        cache = _make_turboquant_prompt_cache(model, bits=4)
        assert len(cache) == 2
        assert all(isinstance(c, TurboQuantKVCache) for c in cache)

    def test_make_turboquant_prompt_cache_bits(self):
        from unittest.mock import MagicMock

        from applerum.engine.inference import _make_turboquant_prompt_cache

        model = MagicMock()
        model.layers = [MagicMock() for _ in range(1)]
        model.args.head_dim = 64

        cache_4 = _make_turboquant_prompt_cache(model, bits=4)
        assert cache_4[0]._key_bits == cache_4[0]._value_bits == 4

        cache_2 = _make_turboquant_prompt_cache(model, bits=2)
        assert cache_2[0]._key_bits == cache_2[0]._value_bits == 2


class TestBitsValidation:
    """Validate that unsupported bit-widths raise clear errors."""

    def test_invalid_bits_raises(self):
        from applerum.engine.turboquant import get_codebook

        with pytest.raises(ValueError, match="TurboQuant supports"):
            get_codebook(bits=3, dim=128)

    def test_valid_bits_no_error(self):
        from applerum.engine.turboquant import get_codebook

        get_codebook(bits=2, dim=128)
        get_codebook(bits=4, dim=128)


class TestDiskCacheGuard:
    """Verify TurboQuant caches are not saved to disk."""

    def test_turboquant_cache_not_serializable(self):
        from applerum.engine.model_manager import _is_serializable_cache
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        rot = TurboQuantRotation(head_dim=64, seed=0)
        cache = [TurboQuantKVCache(bits=4, rotation_key=rot, rotation_value=rot)]
        assert not _is_serializable_cache(cache)

    def test_standard_cache_serializable(self):
        from mlx_lm.models.cache import KVCache

        from applerum.engine.model_manager import _is_serializable_cache

        cache = [KVCache()]
        assert _is_serializable_cache(cache)

    def test_mixed_cache_not_serializable(self):
        """Mixed KVCache + TurboQuantKVCache list must block disk offload."""
        from mlx_lm.models.cache import KVCache

        from applerum.engine.model_manager import _is_serializable_cache
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        rot = TurboQuantRotation(head_dim=64, seed=0)
        cache = [
            KVCache(),  # fallback layer
            TurboQuantKVCache(bits=4, rotation_key=rot, rotation_value=rot),
        ]
        assert not _is_serializable_cache(cache)


class TestDetectHeadDim:
    """Tests for _detect_head_dim fallback to model.config."""

    def test_from_args(self):
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import _detect_head_dim

        model = MagicMock(spec=[])
        model.args = MagicMock(spec=[])
        model.args.head_dim = 128
        assert _detect_head_dim(model) == 128

    def test_from_config(self):
        """Falls back to model.config when model.args is missing."""
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import _detect_head_dim

        model = MagicMock(spec=[])
        model.config = MagicMock(spec=[])
        model.config.head_dim = 256
        assert _detect_head_dim(model) == 256

    def test_from_config_hidden_size_fallback(self):
        """Falls back to hidden_size // num_attention_heads via config."""
        from unittest.mock import MagicMock

        from applerum.engine.turboquant_cache import _detect_head_dim

        model = MagicMock(spec=[])
        model.config = MagicMock(spec=[])
        model.config.hidden_size = 4096
        model.config.num_attention_heads = 32
        del model.config.head_dim
        # No layers for k_proj fallback
        assert _detect_head_dim(model) == 128


class TestRotationCrossThreadStreamSafety:
    """Rotation matrices must build on one thread and evaluate on another.

    Reproduces the TurboQuant + flash-MoE ``RuntimeError: There is no
    Stream(gpu, N) in current thread`` crash.  The prompt cache — and the
    ``TurboQuantRotation`` matrices it holds — is constructed on the event-loop
    thread (``_make_prompt_cache_for_lm`` at ``inference.py``), while prefill
    and decode run on a separate generation worker thread via
    ``asyncio.to_thread``.  Under mlx >= 0.31.2 thread-local streams (#499), a
    *lazy* op built on the constructing thread cannot be evaluated from the
    worker thread.  ``matrix_T = self.matrix.T`` was such a lazy op, so the
    router ``inds`` graph that transitively references it crashed at
    ``flash_moe.py``'s ``mx.eval(inds)``.
    """

    def _build_on_thread(self, head_dim: int, seed: int):
        import threading

        from applerum.engine.turboquant import TurboQuantRotation

        holder: dict = {}

        def build() -> None:
            holder["rot"] = TurboQuantRotation(head_dim=head_dim, seed=seed)

        t = threading.Thread(target=build)
        t.start()
        t.join()
        return holder["rot"]

    def test_matrix_T_eval_safe_from_other_thread(self):
        import threading

        rot = self._build_on_thread(head_dim=64, seed=1)
        errors: list[Exception] = []

        def use() -> None:
            try:
                mx.eval(rot.matrix_T)
                mx.eval(rot.matrix)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        u = threading.Thread(target=use)
        u.start()
        u.join()
        assert not errors, f"cross-thread matrix eval failed: {errors!r}"

    def test_quantize_eval_safe_from_other_thread(self):
        import threading

        from applerum.engine.turboquant import turboquant_quantize

        rot = self._build_on_thread(head_dim=64, seed=2)
        errors: list[Exception] = []

        def use() -> None:
            try:
                x = mx.random.normal((1, 2, 4, 64))
                idx, nrm = turboquant_quantize(x, rot, bits=4)
                mx.eval(idx, nrm)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        u = threading.Thread(target=use)
        u.start()
        u.join()
        assert not errors, f"cross-thread quantize eval failed: {errors!r}"


class TestCodebookCrossThreadStreamSafety:
    """The module-global codebook cache must hold materialized leaves.

    ``get_codebook`` caches ``centroids / mx.sqrt(mx.array(dim))`` — a *lazy*
    divide op — in the module-global ``_codebook_cache``, shared across every
    request and worker thread.  Under mlx >= 0.31.2 thread-local streams
    (#499) a lazy op is bound to its constructing thread's stream, so the
    first thread to build a given codebook binds it; a *second* concurrent
    request whose worker thread references the same cached codebook then
    crashes at ``mx.eval`` with "There is no Stream(cpu, N) in current
    thread".  It surfaces at flash-MoE's ``mx.eval(inds)`` because the router
    ``inds`` graph transitively references the dequantized K/V, hence the
    codebook.  Same class of bug as ``TurboQuantRotation`` (both must
    eager-eval), but the codebook was missed — the existing quantize test
    happened to build the codebook on the same thread that evaluates it.
    """

    def test_codebook_built_on_one_thread_eval_safe_on_another(self):
        import threading

        from applerum.engine import turboquant

        # Force the *build* to happen on the builder thread, not the consumer:
        # drop any entry a prior test cached on this (the main) thread.
        turboquant._codebook_cache.pop((4, 64), None)

        def build() -> None:
            turboquant.get_codebook(bits=4, dim=64)

        b = threading.Thread(target=build)
        b.start()
        b.join()

        errors: list[Exception] = []

        def use() -> None:
            try:
                # Evaluate the cached codebook directly...
                cb = turboquant.get_codebook(bits=4, dim=64)
                mx.eval(cb)
                # ...and inside a real quantize graph, as production does.
                rot = turboquant.TurboQuantRotation(head_dim=64, seed=7)
                x = mx.random.normal((1, 2, 4, 64))
                idx, nrm = turboquant.turboquant_quantize(x, rot, bits=4)
                mx.eval(idx, nrm)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        u = threading.Thread(target=use)
        u.start()
        u.join()
        assert not errors, f"cross-thread codebook eval failed: {errors!r}"
