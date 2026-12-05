"""Tests for prompt caching (KV cache reuse across requests)."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from applerum.utils.streaming import CancellableStream, StreamToken


@pytest.fixture(autouse=True)
def _safe_memory_defaults():
    """Mock memory utils so prompt cache tests aren't affected by real Metal state."""
    with (
        patch("applerum.utils.memory.mx.get_active_memory", return_value=0),
        patch("applerum.utils.memory.mx.get_cache_memory", return_value=0),
    ):
        yield


class TestFindCommonPrefix:
    def test_identical(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([1, 2, 3], [1, 2, 3]) == 3

    def test_partial_match(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([1, 2, 3, 4], [1, 2, 5, 6]) == 2

    def test_no_match(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([1, 2, 3], [4, 5, 6]) == 0

    def test_empty_first(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([], [1, 2, 3]) == 0

    def test_empty_second(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([1, 2, 3], []) == 0

    def test_both_empty(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([], []) == 0

    def test_different_lengths_prefix_match(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([1, 2], [1, 2, 3, 4, 5]) == 2

    def test_single_element_match(self):
        from applerum.engine.inference import _find_common_prefix

        assert _find_common_prefix([1], [1]) == 1


class TestTokenizeForCache:
    def test_with_bos_in_prompt(self):
        from applerum.engine.inference import tokenize_for_cache

        tokenizer = MagicMock()
        tokenizer.bos_token = "<s>"
        tokenizer.encode = MagicMock(return_value=[1, 2, 3])
        result = tokenize_for_cache(tokenizer, "<s>hello")
        tokenizer.encode.assert_called_once_with("<s>hello", add_special_tokens=False)
        assert result == [1, 2, 3]

    def test_without_bos_in_prompt(self):
        from applerum.engine.inference import tokenize_for_cache

        tokenizer = MagicMock()
        tokenizer.bos_token = "<s>"
        tokenizer.encode = MagicMock(return_value=[1, 2, 3])
        result = tokenize_for_cache(tokenizer, "hello")
        tokenizer.encode.assert_called_once_with("hello", add_special_tokens=True)
        assert result == [1, 2, 3]

    def test_no_bos_token(self):
        from applerum.engine.inference import tokenize_for_cache

        tokenizer = MagicMock(spec=[])  # no bos_token attribute
        tokenizer.encode = MagicMock(return_value=[1, 2, 3])
        result = tokenize_for_cache(tokenizer, "hello")
        tokenizer.encode.assert_called_once_with("hello", add_special_tokens=True)
        assert result == [1, 2, 3]

    def test_bos_token_is_none(self):
        from applerum.engine.inference import tokenize_for_cache

        tokenizer = MagicMock()
        tokenizer.bos_token = None
        tokenizer.encode = MagicMock(return_value=[1, 2, 3])
        result = tokenize_for_cache(tokenizer, "hello")
        tokenizer.encode.assert_called_once_with("hello", add_special_tokens=True)
        assert result == [1, 2, 3]


def _make_mock_stream(tokens):
    """Create a mock CancellableStream that yields the given StreamTokens."""
    mock_stream = MagicMock(spec=CancellableStream)
    mock_stream.drain_and_join = AsyncMock()
    mock_stream._thread = None  # No thread — normal completion path
    token_iter = iter(tokens)

    async def anext_impl():
        try:
            return next(token_iter)
        except StopIteration:
            raise StopAsyncIteration

    mock_stream.__aiter__ = lambda self: self
    mock_stream.__anext__ = lambda self: anext_impl()
    return mock_stream


def _make_stream_tokens(*texts, prompt_tokens=10):
    """Create StreamToken objects for testing."""
    return [
        StreamToken(
            text=text,
            token=100 + i,
            prompt_tokens=prompt_tokens,
            generation_tokens=i + 1,
            prompt_tps=100.0,
            generation_tps=50.0,
        )
        for i, text in enumerate(texts)
    ]


class TestCacheCreatedOnFirstRequest:
    @pytest.mark.asyncio
    async def test_fresh_cache_created_and_stored(self, mock_manager):
        """On first streaming chat request, a fresh cache is created and stored after generation."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # Cache should have been created
        mock_make_cache.assert_called_once_with(lm.model)
        # After successful generation, cache state should be stored
        assert lm.prompt_cache_store.get("") is not None
        assert isinstance(lm.prompt_cache_store.get(""), CachedPromptState)
        # Stored tokens should include prompt tokens + generated tokens
        assert lm.prompt_cache_store.get("").tokens[:5] == [10, 20, 30, 40, 50]
        assert len(lm.prompt_cache_store.get("").tokens) == 7  # 5 prompt + 2 generated


class TestCacheReusedOnPrefixMatch:
    @pytest.mark.asyncio
    async def test_cache_trimmed_and_reused(self, mock_manager):
        """When cached tokens share a prefix with new tokens, cache is trimmed and reused."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt v2")
        lm.tokenizer.bos_token = None

        # Previously cached: 5 prompt tokens + 2 generated tokens
        existing_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],  # prompt + generated
                cache=existing_cache,
            ),
        )

        # New prompt: shares first 5 tokens, adds 3 more
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        tokens = _make_stream_tokens("New", " output", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        mock_trim = MagicMock(return_value=2)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # Cache should have been trimmed by 2 (generated tokens beyond prefix)
        # Note: after Bug #123 fix, trim is called on a deep copy, not the original
        mock_trim.assert_called_once()
        trim_args = mock_trim.call_args
        assert trim_args[0][1] == 2  # trim amount is still 2

        # async_mlx_stream should receive only suffix tokens (3 new ones)
        call_args = mock_async_stream.call_args
        prompt_arg = call_args[1].get("prompt") or call_args[0][2]
        assert prompt_arg == [60, 70, 80]

        # Bug #123: cache is removed from store before mutation (not deep-copied)
        # so the generator receives the original cache object directly
        prompt_cache_arg = call_args[1].get("prompt_cache")
        assert prompt_cache_arg is not None
        assert (
            prompt_cache_arg is existing_cache
        )  # same object, removed from store before use

    @pytest.mark.asyncio
    async def test_lazy_state_cache_defers_trim_to_worker(self, mock_manager):
        """A lazy-state (quantized) cache on the flat reuse path must NOT be
        trimmed inline on the event-loop thread — the trim is deferred into the
        generation worker via ``deferred_prefill`` (else the loop-thread lazy
        slice crashes the worker's ``mx.eval`` under thread-local streams).

        Locks the actual fix wiring, not just the ``_cache_list_contains_lazy_state``
        helper: asserts ``trim_prompt_cache`` is not called during setup, that a
        ``deferred_prefill`` closure reaches ``async_mlx_stream``, and that
        invoking it performs the trim.
        """
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt v2")
        lm.tokenizer.bos_token = None

        # A cache whose layer's class name matches the lazy-state allowlist
        # (TurboQuant/Spectral/Shard), without constructing a real GPU cache.
        # MagicMock base supplies the incidental cache methods (is_trimmable, …);
        # the class name is what _cache_list_contains_lazy_state matches on.
        lazy_layer = type("TurboQuantKVCache", (MagicMock,), {})()
        existing_cache = [lazy_layer]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],  # prompt + generated
                cache=existing_cache,
            ),
        )
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        tokens = _make_stream_tokens("New", " output", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)
        mock_trim = MagicMock(return_value=2)
        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ) as mock_async_stream,
            patch("applerum.engine.inference.trim_prompt_cache", mock_trim),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=True,
            )
            async for _chunk in gen:
                pass

            # The mocked async_mlx_stream never invokes deferred_prefill, so the
            # trim must NOT have run inline during event-loop-thread setup.
            mock_trim.assert_not_called()

            # A deferred_prefill closure must have been handed to async_mlx_stream…
            deferred = mock_async_stream.call_args[1].get("deferred_prefill")
            assert deferred is not None

            # …and invoking it (as the worker thread would) performs the trim by
            # 2 (still inside the patch so trim_prompt_cache is the mock).
            deferred(None)
            mock_trim.assert_called_once()
            assert mock_trim.call_args[0][1] == 2


class TestNonTrimmableCacheFallback:
    @pytest.mark.asyncio
    async def test_non_trimmable_cache_creates_fresh(self, mock_manager):
        """When trim_prompt_cache returns 0 (e.g. ArraysCache layers), fall back to fresh cache.

        Regression test for Qwen3-Next hybrid cache: ArraysCache.is_trimmable()
        returns False, causing trim_prompt_cache to silently return 0.  Without
        the fallback, the stale untrimmed cache is passed to stream_generate
        with misaligned prompt tokens, producing garbage output.
        """
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt v2")
        lm.tokenizer.bos_token = None

        # Previously cached: 5 prompt tokens + 2 generated tokens
        stale_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=stale_cache,
            ),
        )

        # New prompt: shares first 5 tokens, adds 3 more
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        tokens = _make_stream_tokens("New", " output", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        # trim_prompt_cache returns 0 — simulates non-trimmable cache (ArraysCache)
        mock_trim = MagicMock(return_value=0)

        fresh_cache = [MagicMock()]
        mock_make_cache = MagicMock(return_value=fresh_cache)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # trim was attempted
        mock_trim.assert_called_once()

        # Since trim returned 0, should fall back to fresh cache
        mock_make_cache.assert_called_once_with(lm.model)

        # async_mlx_stream should receive the FULL prompt (not suffix)
        # and the fresh cache (not the stale one)
        call_args = mock_async_stream.call_args
        prompt_cache_arg = call_args[1].get("prompt_cache")
        assert prompt_cache_arg is fresh_cache
        assert prompt_cache_arg is not stale_cache

        # Critical: the full prompt must be passed, not the suffix.  A
        # regression where suffix_tokens is computed alongside the fresh
        # cache would produce misaligned generation.  `prompt` is the third
        # positional arg to async_mlx_stream — fail loudly if the call
        # signature changes rather than silently falling back to a wrong
        # value.
        assert len(call_args.args) >= 3, (
            "async_mlx_stream call signature changed; update this test"
        )
        prompt_arg = call_args.args[2]
        assert prompt_arg == [10, 20, 30, 40, 50, 60, 70, 80]


class _FakeRotatingKVCache:
    """Stand-in for mlx-lm's RotatingKVCache (matched by class name)."""

    def is_trimmable(self) -> bool:  # noqa: D401 — fake matches real API
        return True  # offset==0 fresh; real cache returns False once full


class _FakeKVCache:
    def is_trimmable(self) -> bool:
        return True


class _FakeArraysCache:
    """Stand-in for mlx-lm's ArraysCache (matched by class name).

    Used by hybrid SSM-style layers (Qwen3.5/Qwen3-Next gated_delta).
    """

    def is_trimmable(self) -> bool:  # noqa: D401 — matches real API
        return False


_FakeKVCache.__name__ = "KVCache"
_FakeRotatingKVCache.__name__ = "RotatingKVCache"
_FakeArraysCache.__name__ = "ArraysCache"


class TestCacheTrimProbe:
    def test_probe_detects_pure_kvcache_as_trimmable(self):
        from applerum.engine.model_manager import _cache_supports_trim

        assert _cache_supports_trim([_FakeKVCache(), _FakeKVCache()]) is True

    def test_probe_detects_rotating_kv_cache_as_non_trimmable(self):
        from applerum.engine.model_manager import _cache_supports_trim

        # Hybrid: KVCache for full-attn layers, RotatingKVCache for SWA layers
        assert _cache_supports_trim([_FakeKVCache(), _FakeRotatingKVCache()]) is False

    def test_probe_detects_unknown_cache_class_as_non_trimmable(self):
        from applerum.engine.model_manager import _cache_supports_trim

        class _UnknownCache:
            def is_trimmable(self) -> bool:
                return True

        # Unknown classes are conservatively treated as non-trimmable —
        # the allowlist is authoritative.
        assert _cache_supports_trim([_FakeKVCache(), _UnknownCache()]) is False

    def test_allowlist_covers_all_mlx_lm_cache_types(self):
        """Regression fence: every `*KVCache` class shipped by the installed
        mlx-lm must be explicitly classified as trimmable or non-trimmable.

        When mlx-lm ships a new cache type, it lands here by default.  Adding
        it silently to the non-trimmable bucket would hide a perf regression;
        this test forces a reviewer to classify it.  See ml-explore/mlx-lm#980.
        """
        import inspect

        import mlx_lm.models.cache as mlx_cache

        from applerum.engine.model_manager import _TRIMMABLE_CACHE_CLASSES

        # Known non-trimmable; document reason next to each name.
        known_non_trimmable = {
            "RotatingKVCache",  # is_trimmable() False once ring buffer full
            "ChunkedKVCache",  # trim() clamps to (offset - start_position)
            "BatchKVCache",  # batch path untested in this probe
            "BatchRotatingKVCache",  # same ring-buffer issue
        }

        mlx_lm_cache_classes = {
            name
            for name, obj in inspect.getmembers(mlx_cache, inspect.isclass)
            if obj.__module__ == mlx_cache.__name__ and name.endswith("KVCache")
        }
        classified = _TRIMMABLE_CACHE_CLASSES | known_non_trimmable
        unclassified = mlx_lm_cache_classes - classified
        assert not unclassified, (
            f"mlx-lm shipped new cache classes that applerum has not classified: "
            f"{sorted(unclassified)}.  Add each to _TRIMMABLE_CACHE_CLASSES in "
            f"applerum/engine/model_manager.py (if trim(n) removes exactly n at "
            f"any offset) or to `known_non_trimmable` in this test."
        )
        # Reverse direction: every allowlist entry must be a real class in the
        # installed mlx-lm — catches preemptive entries or typos where the
        # probe would silently misclassify an unknown class as trimmable.
        missing = _TRIMMABLE_CACHE_CLASSES - mlx_lm_cache_classes
        assert not missing, (
            f"Allowlist entries not found in mlx_lm.models.cache: "
            f"{sorted(missing)}.  Either remove them or confirm the class "
            f"exists in the installed mlx-lm version."
        )


class TestCachePersistenceProbe:
    """Issue #284: ArraysCache layers (hybrid SSM-style models like Qwen3.5,
    Qwen3-Next) cannot be safely persisted across inference invocations.

    The bug: a stored cache containing ArraysCache state crashes on the next
    request with "RuntimeError: There is no Stream(gpu, N) in current thread"
    when mlx-lm calls ``mx.eval([c.state for c in prompt_cache])`` during
    chunked prefill.  Skipping storage for these models avoids the crash.
    """

    def test_pure_kvcache_supports_persistence(self):
        from applerum.engine.model_manager import _cache_supports_persistence

        assert _cache_supports_persistence([_FakeKVCache(), _FakeKVCache()]) is True

    def test_kvcache_plus_rotating_supports_persistence(self):
        """Gemma 4 / hybrid sliding-window models pass the layout-level
        persistence check (``RotatingKVCache`` is in the persist
        allowlist), but ``_probe_cache_capabilities`` folds the result
        with the trim check post-#343 — so the effective
        ``lm.supports_cache_persistence`` is False for these models and
        they get zero cross-request prompt cache reuse.  This test
        asserts the raw layout signal only; the probe-level fold is
        covered by
        ``TestProbeCacheCapabilities::test_non_trimmable_layout_disables_persistence``
        in ``tests/test_model_manager.py``."""
        from applerum.engine.model_manager import _cache_supports_persistence

        assert (
            _cache_supports_persistence([_FakeKVCache(), _FakeRotatingKVCache()])
            is True
        )

    def test_arrays_cache_breaks_persistence(self):
        from applerum.engine.model_manager import _cache_supports_persistence

        # Hybrid linear+full attention: ArraysCache for SSM layers,
        # KVCache for full-attention layers (Qwen3.5/Qwen3-Next layout).
        assert (
            _cache_supports_persistence([_FakeArraysCache(), _FakeKVCache()]) is False
        )

    def test_arrays_cache_only_breaks_persistence(self):
        from applerum.engine.model_manager import _cache_supports_persistence

        assert _cache_supports_persistence([_FakeArraysCache()]) is False

    def test_subclass_of_allowlisted_cache_defaults_to_non_persistable(self):
        """Allowlist semantics + exact-name match: a subclass of an
        allowlisted class (e.g. a hypothetical ``BadSSMCache(KVCache)``
        that grafts unsafe state onto a safe base) is correctly treated
        as non-persistable until explicitly added to the allowlist.

        An MRO walk here would invert the safety guarantee — anything
        inheriting from an allowlisted class would auto-pass even if the
        subclass introduces unsafe state.
        """
        from applerum.engine.model_manager import _cache_supports_persistence

        class _BadSSMCache(_FakeKVCache):
            pass

        _BadSSMCache.__name__ = "BadSSMCache"
        assert _cache_supports_persistence([_BadSSMCache()]) is False

    def test_unknown_cache_class_defaults_to_non_persistable(self):
        """Allowlist semantics: an unknown cache class (e.g. a hypothetical
        future ``MambaCache`` from mlx-lm) defaults to non-persistable.
        A false-negative here just costs a cache miss; a false-positive
        crashes mlx-lm on the next request."""
        from applerum.engine.model_manager import _cache_supports_persistence

        class _MambaCache:
            pass

        _MambaCache.__name__ = "MambaCache"
        assert _cache_supports_persistence([_MambaCache()]) is False

    def test_empty_cache_list_is_non_persistable(self):
        """An empty cache list is not evidence that the cache is safe to
        reuse — the same false-positive risk that motivated the allowlist
        applies.  Trim returns vacuously True for an empty list, but a
        trim false-positive falls back gracefully; persistence does not."""
        from applerum.engine.model_manager import _cache_supports_persistence

        assert _cache_supports_persistence([]) is False

    def test_persistable_allowlist_covers_all_mlx_lm_cache_types(self):
        """Regression fence: every ``*KVCache`` / ``*Cache`` class shipped by
        the installed mlx-lm must be classified as persistable or not.

        Mirrors ``test_allowlist_covers_all_mlx_lm_cache_types`` for the
        trim allowlist.  When mlx-lm ships a new cache class it lands here
        and forces a reviewer to classify it explicitly — silently leaving
        it out of the allowlist is safe (the worst case is a missed cache
        hit), but adding it to the allowlist without verifying is not.
        """
        import inspect

        import mlx_lm.models.cache as mlx_cache

        from applerum.engine.model_manager import _PERSISTABLE_CACHE_CLASSES

        # Known non-persistable; document reason next to each name.
        known_non_persistable = {
            "ArraysCache",  # gated-delta SSM state, see issue #284
            "CacheList",  # wraps other caches; would need recursion
            "BatchKVCache",  # batch path untested in this server
            "BatchRotatingKVCache",  # same: batch path untested
        }

        # Per-layer cache classes only.  Skip helpers (_BaseCache),
        # the top-level prompt cache wrapper (LRUPromptCache — applerum uses
        # its own PromptCacheStore), and `CacheList` is in the
        # known_non_persistable set above.
        excluded = {"_BaseCache", "LRUPromptCache"}
        mlx_lm_cache_classes = {
            name
            for name, obj in inspect.getmembers(mlx_cache, inspect.isclass)
            if obj.__module__ == mlx_cache.__name__
            and name.endswith("Cache")
            and name not in excluded
        }
        classified = _PERSISTABLE_CACHE_CLASSES | known_non_persistable
        unclassified = mlx_lm_cache_classes - classified
        assert not unclassified, (
            f"mlx-lm shipped new cache classes that applerum has not classified "
            f"for persistence: {sorted(unclassified)}.  Add each to "
            f"_PERSISTABLE_CACHE_CLASSES in applerum/engine/model_manager.py "
            f"(if its stored state is safe to reuse across requests) or to "
            f"`known_non_persistable` in this test."
        )
        # Reverse direction: every allowlist entry must be a real class in
        # the installed mlx-lm.
        missing = _PERSISTABLE_CACHE_CLASSES - mlx_lm_cache_classes
        assert not missing, (
            f"_PERSISTABLE_CACHE_CLASSES entries not found in "
            f"mlx_lm.models.cache: {sorted(missing)}.  Either remove them "
            f"or confirm the class exists in the installed mlx-lm version."
        )

    def test_trimmable_is_subset_of_persistable(self):
        """``_TRIMMABLE_CACHE_CLASSES`` ⊂ ``_PERSISTABLE_CACHE_CLASSES``.

        Post-#343 the probe folds ``persist_ok = persist_layout_ok and
        trim_ok``, which is equivalent to ``persist_ok = trim_ok`` under
        this subset invariant.  The formula is kept in two-term form on
        purpose so it self-corrects if a future allowlist edit ever breaks
        the subset relation (the resulting ``persist_ok`` value would
        still be safe — False — but the load-time log dispatch would
        misattribute the model as ``ArraysCache`` (#284) instead of
        flagging a novel trimmable-but-non-persistable case.  This test
        catches that drift at test time before it ships.
        """
        from applerum.engine.model_manager import (
            _PERSISTABLE_CACHE_CLASSES,
            _TRIMMABLE_CACHE_CLASSES,
        )

        rogue = _TRIMMABLE_CACHE_CLASSES - _PERSISTABLE_CACHE_CLASSES
        assert not rogue, (
            f"Cache classes in _TRIMMABLE_CACHE_CLASSES but not "
            f"_PERSISTABLE_CACHE_CLASSES: {sorted(rogue)}.  This breaks "
            f"the subset invariant the #343 fold (persist_ok = "
            f"persist_layout_ok and trim_ok) relies on for correct "
            f"log attribution.  Either add each to "
            f"_PERSISTABLE_CACHE_CLASSES (if its stored state is safe "
            f"to reuse) or audit _probe_cache_capabilities' log dispatch "
            f"to handle the trimmable-but-non-persistable case."
        )


class TestNonPersistableLookupShortCircuit:
    """Post-#343 contract for non-trimmable cache layouts: the probe
    folds ``supports_cache_persistence`` to False, so the lookup in
    ``_setup_prompt_cache`` short-circuits at the persistence gate before
    consulting the trim check.  Both a divergent next-turn prompt
    (cache discarded) and an artificial strict-extension turn (would
    have been reusable pre-#343) land in the fresh-cache branch without
    ever calling ``trim_prompt_cache``.  Pre-fix this class was named
    ``TestNonTrimmableModelSkipsTrim`` — that suggested trim was the
    gate being skipped, but post-#343 trim is never reached at all."""

    @pytest.mark.asyncio
    async def test_diverging_prompt_creates_fresh(self, mock_manager):
        """Divergent next-turn prompt against a non-persistable cache
        lands in the fresh-cache branch.  Trim must NOT be consulted
        — the persistence gate already short-circuited the lookup."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        # Only the persistence gate drives this branch — _setup_prompt_cache
        # short-circuits at `not lm.supports_cache_persistence` before any
        # trim check.  supports_cache_trim is intentionally left at the
        # fixture default to avoid suggesting trim still gates the lookup.
        lm.supports_cache_persistence = False
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt v2")
        lm.tokenizer.bos_token = None

        stale_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=stale_cache,
            ),
        )
        # Divergent: shares 5, then differs
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        tokens = _make_stream_tokens("New", " output", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)
        mock_trim = MagicMock(return_value=0)
        fresh_cache = [MagicMock()]
        mock_make_cache = MagicMock(return_value=fresh_cache)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch("applerum.engine.inference.trim_prompt_cache", mock_trim),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=True,
            )
            async for _chunk in gen:
                pass

        # Critical: trim_prompt_cache must NOT be called for non-trimmable models
        mock_trim.assert_not_called()
        # Fresh cache was created and used
        mock_make_cache.assert_called_once_with(lm.model)
        call_args = mock_async_stream.call_args
        assert call_args[1].get("prompt_cache") is fresh_cache
        # Full prompt passed
        assert call_args.args[2] == [10, 20, 30, 40, 50, 60, 70, 80]
        # The pre-populated stale entry must have been removed by the
        # non-persistable lookup short-circuit (peek/remove branch in
        # _setup_prompt_cache).  This is the cleanup the PR description
        # cites as a benefit; without this assertion, a regression that
        # dropped the remove() call would still pass the other checks.
        assert lm.prompt_cache_store.peek("") is None

    @pytest.mark.asyncio
    async def test_non_persistable_strict_extension_creates_fresh(self, mock_manager):
        """Issue #343: a strict-extension turn (new prompt = cached
        prompt + suffix, trim_amount==0) on a non-trimmable / non-
        persistable model must NOT reuse the cache.  Pre-#343 the lookup
        path would happily reuse the existing cache here — but in real
        chat flow that strict-extension never fires, because the cached
        ``tokens`` array includes the model's *generated* tokens which
        the client retokenizes differently on its next turn.  Post-#343
        the probe forces ``supports_cache_persistence = False`` for
        non-trimmable layouts and the lookup short-circuits before
        examining the prefix.  Assert the fresh-cache fallback fires
        even on an artificial strict-extension setup."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        # Post-#343 probe output for a RotatingKVCache model: persistence
        # is the gate that drives this branch.  supports_cache_trim is left
        # at the fixture default — _setup_prompt_cache short-circuits at
        # the persistence check before consulting trim, so setting the trim
        # flag here would suggest a dependency that no longer exists.
        lm.supports_cache_persistence = False
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted")
        lm.tokenizer.bos_token = None

        existing_cache = [MagicMock()]
        # Cached: 7 tokens (5 prompt + 2 generated)
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=existing_cache,
            ),
        )
        # Strict extension: cached tokens + 2 new.  Pre-#343 this would
        # have hit the strict-extension reuse path; post-#343 the
        # non-persistable short-circuit at lookup time prevents it.
        lm.tokenizer.encode = MagicMock(
            return_value=[10, 20, 30, 40, 50, 100, 101, 200, 201]
        )

        tokens = _make_stream_tokens("More", prompt_tokens=9)
        mock_stream = _make_mock_stream(tokens)
        mock_trim = MagicMock(return_value=0)
        fresh_cache = [MagicMock()]
        mock_make_cache = MagicMock(return_value=fresh_cache)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch("applerum.engine.inference.trim_prompt_cache", mock_trim),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=True,
            )
            async for _chunk in gen:
                pass

        # Non-persistable: lookup short-circuits, trim never consulted,
        # a fresh cache is allocated for the full prompt.
        mock_trim.assert_not_called()
        mock_make_cache.assert_called_once_with(lm.model)
        call_args = mock_async_stream.call_args
        assert call_args[1].get("prompt_cache") is fresh_cache
        # Full prompt fed to stream_generate (no suffix split).
        assert call_args.args[2] == [10, 20, 30, 40, 50, 100, 101, 200, 201]
        # Pre-populated stale entry must have been removed by the
        # non-persistable lookup short-circuit (peek/remove branch in
        # _setup_prompt_cache).  Without this assertion, a regression that
        # dropped the remove() call would still pass the other checks.
        assert lm.prompt_cache_store.peek("") is None


class TestCacheMissCreatesFresh:
    @pytest.mark.asyncio
    async def test_no_common_prefix_creates_fresh_cache(self, mock_manager):
        """Completely different prompt creates a fresh cache."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="different prompt")
        lm.tokenizer.bos_token = None

        # Previously cached: completely different tokens
        old_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[99, 98, 97],
                cache=old_cache,
            ),
        )

        # New prompt: no common prefix
        lm.tokenizer.encode = MagicMock(return_value=[1, 2, 3])

        tokens = _make_stream_tokens("output", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        new_cache = [MagicMock()]
        mock_make_cache = MagicMock(return_value=new_cache)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # Should create fresh cache, not reuse old one
        mock_make_cache.assert_called_once_with(lm.model)
        assert lm.prompt_cache_store.get("") is not None
        assert lm.prompt_cache_store.get("").cache is new_cache


class TestCacheInvalidatedOnCancel:
    @pytest.mark.asyncio
    async def test_client_disconnect_clears_cache(self, mock_manager):
        """When streaming is interrupted (client disconnect), cache is invalidated."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        # Create a stream that will be interrupted
        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None  # No thread — normal completion path

        call_count = 0

        async def anext_impl():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return StreamToken(
                    text="partial",
                    token=100,
                    prompt_tokens=3,
                    generation_tokens=1,
                    prompt_tps=100.0,
                    generation_tps=50.0,
                )
            # Simulate client disconnect
            raise asyncio.CancelledError()

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            chunks = []
            try:
                async for chunk in gen:
                    chunks.append(chunk)
            except (asyncio.CancelledError, RuntimeError):
                pass

        # Cache should be invalidated after cancellation
        assert lm.prompt_cache_store.get("") is None


class TestCacheClearedOnModelUnload:
    @pytest.mark.asyncio
    async def test_unloaded_model_has_no_cache(self, mock_manager):
        """When a model is unloaded, its cache state is released."""
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[1, 2, 3],
                cache=[MagicMock()],
            ),
        )

        await mock_manager.unload("qwen3")
        # LoadedModel is removed from _loaded, so its cache is freed with it
        assert "qwen3:latest" not in mock_manager._loaded


class TestCacheDisabledViaConfig:
    @pytest.mark.asyncio
    async def test_no_cache_when_disabled(self, mock_manager):
        """With APPLERUM_PROMPT_CACHE=false, no caching occurs."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")

        tokens = _make_stream_tokens("Hello", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = False
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # prompt should be passed as string (no tokenization for cache)
        call_args = mock_async_stream.call_args
        prompt_arg = call_args[1].get("prompt") or call_args[0][2]
        assert isinstance(prompt_arg, str)
        # No cache state should be set
        assert lm.prompt_cache_store.get("") is None
        # No prompt_cache kwarg
        assert "prompt_cache" not in call_args[1]


def _make_gen_response(text, token, prompt_tokens, generation_tokens):
    """Build a stream_generate-style response for the non-streaming inner path."""
    resp = MagicMock()
    resp.text = text
    resp.token = token
    resp.prompt_tokens = prompt_tokens
    resp.generation_tokens = generation_tokens
    resp.prompt_tps = 100.0
    resp.generation_tps = 50.0
    return resp


class TestNonStreamingCacheHit:
    """Issue #342: non-streaming requests must also benefit from prompt caching."""

    @pytest.mark.asyncio
    async def test_non_streaming_creates_and_stores_cache(self, mock_manager):
        """First non-streaming chat creates a fresh cache and stores it.

        Result dict surfaces ``cache_creation_tokens`` (full prompt) and
        ``cache_read_tokens`` (0 on cold start) so the Anthropic router's
        usage counters are populated correctly.
        """
        import mlx_lm

        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        responses = [
            _make_gen_response("Hello", 100, prompt_tokens=5, generation_tokens=1),
            _make_gen_response(" world", 101, prompt_tokens=5, generation_tokens=2),
        ]
        mock_stream_generate = MagicMock(return_value=iter(responses))

        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch.object(mlx_lm, "stream_generate", mock_stream_generate),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            result = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=False,
            )

        # Fresh cache was created and stored
        mock_make_cache.assert_called_once_with(lm.model)
        stored = lm.prompt_cache_store.get("")
        assert stored is not None
        assert isinstance(stored, CachedPromptState)
        assert stored.tokens[:5] == [10, 20, 30, 40, 50]
        # 5 prompt + 2 generated
        assert len(stored.tokens) == 7

        # Result dict surfaces cache token counts (issue #342)
        assert result.get("cache_read_tokens") == 0
        assert result.get("cache_creation_tokens") == 5

    @pytest.mark.asyncio
    async def test_non_streaming_reuses_cache_on_prefix_match(self, mock_manager):
        """Second non-streaming chat with a shared prefix reuses cache.

        Inner generation receives only the suffix tokens (not the full
        prompt), and the result dict reports the reused prefix length.
        """
        import mlx_lm

        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt v2")
        lm.tokenizer.bos_token = None

        existing_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=existing_cache,
            ),
        )

        # Shares first 5 tokens with the cached prefix, adds 3 more
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        responses = [
            _make_gen_response("X", 200, prompt_tokens=3, generation_tokens=1),
        ]
        mock_stream_generate = MagicMock(return_value=iter(responses))
        mock_trim = MagicMock(return_value=2)
        mock_mx = MagicMock()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch.object(mlx_lm, "stream_generate", mock_stream_generate),
            patch("applerum.engine.inference.trim_prompt_cache", mock_trim),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            result = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=False,
            )

        # Cache was trimmed by 2 (the prior generated tokens beyond the prefix)
        mock_trim.assert_called_once()
        assert mock_trim.call_args[0][1] == 2

        # stream_generate received only the 3 suffix tokens, with prompt_cache
        call_kwargs = mock_stream_generate.call_args.kwargs
        assert call_kwargs.get("prompt") == [60, 70, 80]
        assert call_kwargs.get("prompt_cache") is existing_cache

        # Result dict reports the reused prefix and the new suffix size
        assert result.get("cache_read_tokens") == 5
        assert result.get("cache_creation_tokens") == 3

    @pytest.mark.asyncio
    async def test_non_streaming_cache_disabled_for_speculative(self, mock_manager):
        """Speculative decoders manage their own internal caches and would
        receive a suffix-only prompt on a hit. Keep prompt cache OFF for
        non-streaming speculative to avoid feeding a misaligned prompt."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.speculative_decoder = MagicMock()  # is_speculative becomes True
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()

        # Make speculative_stream_generate yield a single token then stop
        spec_response = _make_gen_response(
            "hi", 50, prompt_tokens=3, generation_tokens=1
        )
        spec_response.finish_reason = "stop"

        def fake_spec_stream(*args, **kwargs):
            yield spec_response

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.speculative_stream.speculative_stream_generate",
                fake_spec_stream,
            ),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            result = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=False,
            )

        # No prompt cache created; no cache counters surfaced as positive
        mock_make_cache.assert_not_called()
        assert lm.prompt_cache_store.get("") is None
        # Counters are either absent or zero; both signal "no cache"
        assert (result.get("cache_read_tokens") or 0) == 0
        assert (result.get("cache_creation_tokens") or 0) == 0

    @pytest.mark.asyncio
    async def test_non_streaming_error_invalidates_cache(self, mock_manager):
        """If generation raises after cache setup, the store entry must be
        removed so a retry doesn't reuse a half-populated cache."""
        import mlx_lm

        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        # Pre-populate the store so we can observe its removal on failure.
        from applerum.engine.model_manager import CachedPromptState

        existing_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50],
                cache=existing_cache,
            ),
        )

        def boom(*_args, **_kwargs):
            raise RuntimeError("simulated mlx-lm failure")

        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch.object(mlx_lm, "stream_generate", boom),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            with pytest.raises(RuntimeError, match="simulated mlx-lm failure"):
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )

        # The finally block in _full_completion removes the cache entry
        # because generation_complete stayed False — guards against
        # subsequent requests reusing a half-populated cache.
        assert lm.prompt_cache_store.get("") is None


class TestStreamingSpeculativeCache:
    """Issue #346: streaming + speculative must not feed the speculative
    decoder a suffix-only prompt on a prompt-cache hit.

    ``async_speculative_stream`` does not consume ``gen_kwargs['prompt_cache']``,
    so if the cache layer rewrites ``prompt`` to the suffix tokens, the
    speculative decoder will prefill against an incomplete context and
    silently produce wrong output. The streaming gate must therefore
    disable prompt cache when the model is speculative — matching the
    existing non-streaming behavior."""

    @pytest.mark.asyncio
    async def test_streaming_speculative_bypasses_cache(self, mock_manager):
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.speculative_decoder = MagicMock()  # makes is_speculative True
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        # Pre-populate the cache so a hit would happen if the gate let it through.
        existing_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=existing_cache,
            ),
        )

        spec_response = _make_gen_response(
            "hi", 50, prompt_tokens=8, generation_tokens=1
        )
        spec_response.finish_reason = "stop"

        def fake_spec_stream(*args, **kwargs):
            yield spec_response

        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()
        mock_trim = MagicMock(return_value=0)

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.speculative_stream.speculative_stream_generate",
                fake_spec_stream,
            ),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.trim_prompt_cache", mock_trim),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for _ in gen:
                pass

        # Gate must short-circuit before the cache layer runs: no new cache
        # created, no trim attempted on the pre-populated entry, and the
        # pre-populated entry is left untouched (we did not consume or
        # rewrite it).
        mock_make_cache.assert_not_called()
        mock_trim.assert_not_called()
        stored = lm.prompt_cache_store.get("")
        assert stored is not None and stored.cache is existing_cache


class TestVlmUsesCache:
    def _setup_vlm(self, mock_manager):
        """Set up a VLM model for cache testing."""
        from applerum.engine.prompt_cache.vlm_state import VlmPromptCacheStore

        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        # Task 6: VLMs use vlm_prompt_cache_store (PromptCacheState), not the
        # text-path make_prompt_cache / prompt_cache_store machinery.
        lm.vlm_prompt_cache_store = VlmPromptCacheStore(capacity=2)
        lm.model.language_model = MagicMock()
        lm.model.language_model.layers = [None] * 32
        lm.tokenizer.tokenizer = MagicMock()
        lm.tokenizer.tokenizer.chat_template = "{{ messages }}{{ tools }}"
        lm.tokenizer.tokenizer.bos_token = None
        lm.tokenizer.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.model.config = {}
        return lm

    @pytest.mark.asyncio
    async def test_vlm_uses_cache(self, mock_manager):
        """VLM models route prompt caching through _setup_vlm_prompt_cache.

        Task 6 redirects VLMs away from make_prompt_cache / prompt_cache_store
        and into the mlx_vlm PromptCacheState path keyed on vlm_prompt_cache_store.
        Verify that a PromptCacheState is inserted into the VLM store and that
        the text-path make_prompt_cache is never called.
        """
        from applerum.engine.inference import generate_chat

        lm = self._setup_vlm(mock_manager)

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        # PromptCacheState must be importable from mlx_vlm.generate.
        mock_prompt_cache_state_cls = MagicMock(return_value=MagicMock())
        mock_mlx_vlm_generate = MagicMock()
        mock_mlx_vlm_generate.PromptCacheState = mock_prompt_cache_state_cls

        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch.dict(
                "sys.modules",
                {
                    "mlx_vlm": mock_mlx_vlm,
                    "mlx_vlm.generate": mock_mlx_vlm_generate,
                },
            ),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "describe"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # VLM path: make_prompt_cache (text path) must NOT be called.
        mock_make_cache.assert_not_called()
        # A new PromptCacheState was created and inserted into the VLM store.
        mock_prompt_cache_state_cls.assert_called_once()
        assert lm.vlm_prompt_cache_store.get("") is not None
        # Prompt cache store (text path) remains empty for VLMs.
        assert lm.prompt_cache_store.get("") is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_cache", [True, False])
    async def test_vlm_streaming_gets_kv_quant_cache(self, mock_manager, use_cache):
        """A VLM with ``kv_cache_quant`` must generate into the quantized cache.

        mlx-vlm builds a plain fp16 cache unless one is passed as
        ``prompt_cache``, so without this the setting is silently ignored —
        with or without the VLM prompt-cache store.
        """
        from applerum.engine.inference import generate_chat

        lm = self._setup_vlm(mock_manager)
        lm.kv_cache_quant = "kvarn:k4v2"
        quant_cache = [MagicMock()]

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_mlx_vlm_generate = MagicMock()
        mock_mlx_vlm_generate.PromptCacheState = MagicMock(return_value=MagicMock())
        mock_stream_fn = MagicMock(
            return_value=_make_mock_stream(_make_stream_tokens("Hi", prompt_tokens=5))
        )

        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch.dict(
                "sys.modules",
                {"mlx_vlm": mock_mlx_vlm, "mlx_vlm.generate": mock_mlx_vlm_generate},
            ),
            patch("applerum.engine.inference.async_mlx_stream", mock_stream_fn),
            patch(
                "applerum.engine.inference._make_prompt_cache_for_lm",
                return_value=quant_cache,
            ) as mock_make,
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = use_cache
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "describe"}],
                stream=True,
            )
            async for _ in gen:
                pass

        mock_make.assert_called_once_with(lm)
        assert mock_stream_fn.call_args.kwargs["prompt_cache"] is quant_cache

    @pytest.mark.asyncio
    async def test_vlm_non_streaming_gets_kv_quant_cache(self, mock_manager):
        """Non-streaming VLM generation passes the quantized cache to mlx-vlm and
        finalizes it on the worker, like the streaming path."""
        from applerum.engine.inference import generate_chat

        lm = self._setup_vlm(mock_manager)
        lm.kv_cache_quant = "kvarn:k4v2"
        materialized: list[int] = []

        class _Lazy:
            def ensure_state_materialized(self):
                materialized.append(1)

        quant_cache = [_Lazy()]

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_mlx_vlm.stream_generate = MagicMock(
            return_value=iter(
                [_make_gen_response("Hi", 100, prompt_tokens=5, generation_tokens=1)]
            )
        )
        mock_mlx_vlm_generate = MagicMock()
        mock_mlx_vlm_generate.PromptCacheState = MagicMock(return_value=MagicMock())

        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch.dict(
                "sys.modules",
                {"mlx_vlm": mock_mlx_vlm, "mlx_vlm.generate": mock_mlx_vlm_generate},
            ),
            patch(
                "applerum.engine.inference._make_prompt_cache_for_lm",
                return_value=quant_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "describe"}],
                stream=False,
            )

        assert mock_mlx_vlm.stream_generate.call_args.kwargs["prompt_cache"] is (
            quant_cache
        )
        assert materialized

    @pytest.mark.asyncio
    async def test_vlm_without_kv_quant_leaves_cache_to_mlx_vlm(self, mock_manager):
        """No ``kv_cache_quant``: mlx-vlm keeps building its own plain cache."""
        from applerum.engine.inference import generate_chat

        lm = self._setup_vlm(mock_manager)
        lm.kv_cache_quant = None

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_mlx_vlm_generate = MagicMock()
        mock_mlx_vlm_generate.PromptCacheState = MagicMock(return_value=MagicMock())
        mock_stream_fn = MagicMock(
            return_value=_make_mock_stream(_make_stream_tokens("Hi", prompt_tokens=5))
        )

        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch.dict(
                "sys.modules",
                {"mlx_vlm": mock_mlx_vlm, "mlx_vlm.generate": mock_mlx_vlm_generate},
            ),
            patch("applerum.engine.inference.async_mlx_stream", mock_stream_fn),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "describe"}],
                stream=True,
            )
            async for _ in gen:
                pass

        assert "prompt_cache" not in mock_stream_fn.call_args.kwargs

    @pytest.mark.asyncio
    async def test_streaming_quant_cache_failure_raises_before_response_starts(
        self, mock_manager
    ):
        """Building the quant cache can fail (bad head_dim, missing spectral /
        shard calibration). That must surface before the ``cache_info`` chunk
        — the chunk starts the HTTP response, after which the router can only
        send an in-stream error instead of a clean 4xx/5xx."""
        from applerum.engine.inference import generate_chat

        lm = self._setup_vlm(mock_manager)
        lm.kv_cache_quant = "spectral:4"

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_mlx_vlm_generate = MagicMock()
        mock_mlx_vlm_generate.PromptCacheState = MagicMock(return_value=MagicMock())
        chunks: list = []

        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch.dict(
                "sys.modules",
                {"mlx_vlm": mock_mlx_vlm, "mlx_vlm.generate": mock_mlx_vlm_generate},
            ),
            patch(
                "applerum.engine.inference._make_prompt_cache_for_lm",
                side_effect=ValueError("no spectral calibration"),
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "describe"}],
                stream=True,
            )
            with pytest.raises(ValueError, match="no spectral calibration"):
                async for chunk in gen:
                    chunks.append(chunk)

        # Only the prepended thinking_expected meta chunk may precede the error.
        assert not any(c.get("cache_info") for c in chunks), chunks

    @pytest.mark.asyncio
    async def test_vlm_non_streaming_error_still_finalizes_cache(self, mock_manager):
        """A mid-generation failure must still materialize (and shed) the
        quant cache on the worker: on a prefix hit mlx-vlm generates into the
        stored PromptCacheState's cache in place, which stays in the VLM store
        and would otherwise be a dead-thread-bound lazy graph for the next
        request on that cache_id."""
        from applerum.engine.inference import generate_chat

        lm = self._setup_vlm(mock_manager)
        lm.kv_cache_quant = "kvarn:k4v2"
        events: list[str] = []

        class _Quant:
            def ensure_state_materialized(self):
                events.append("materialize")

            def release_dequant_buffers(self):
                events.append("release")

        def _failing_stream(*args, **kwargs):
            yield _make_gen_response("Hi", 100, prompt_tokens=5, generation_tokens=1)
            raise RuntimeError("[metal::malloc] simulated OOM")

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_mlx_vlm.stream_generate = _failing_stream
        mock_mlx_vlm_generate = MagicMock()
        mock_mlx_vlm_generate.PromptCacheState = MagicMock(return_value=MagicMock())

        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch.dict(
                "sys.modules",
                {"mlx_vlm": mock_mlx_vlm, "mlx_vlm.generate": mock_mlx_vlm_generate},
            ),
            patch(
                "applerum.engine.inference._make_prompt_cache_for_lm",
                return_value=[_Quant()],
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            with pytest.raises(RuntimeError, match="simulated OOM"):
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "describe"}],
                    stream=False,
                )

        assert events == ["materialize", "release"]

    # test_vlm_passes_input_ids_not_token_list was removed in #429:
    # the input_ids workaround that passed text-only tokens (dropping images)
    # is gone.  Task 6 redirects VLMs to _setup_vlm_prompt_cache which never
    # overwrites the string prompt; end-to-end coverage lives in that PR.


class TestCacheTokenCountLogging:
    @pytest.mark.asyncio
    async def test_cache_hit_logged(self, mock_manager, caplog):
        """Cache hit logs the number of reused and new tokens."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt v2")
        lm.tokenizer.bos_token = None

        # Cached: 5 prompt + 2 generated = 7 tokens
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=[MagicMock()],
            ),
        )

        # New prompt: shares 5 token prefix, adds 3 new
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        tokens = _make_stream_tokens("out", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        mock_trim = MagicMock(return_value=2)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            caplog.at_level(logging.INFO, logger="applerum.engine.inference"),
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        assert any("cache hit" in r.message.lower() for r in caplog.records)
        # Should mention reused token count
        assert any(
            "5" in r.message and "reuse" in r.message.lower() for r in caplog.records
        )


class TestCacheStatsInCacheInfoChunk:
    @pytest.mark.asyncio
    async def test_cache_info_chunk_emitted_first(self, mock_manager):
        """A cache_info chunk with cache stats is yielded before streaming tokens."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt v2")
        lm.tokenizer.bos_token = None

        # Cached: 5 prompt + 2 generated
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=[MagicMock()],
            ),
        )

        # New prompt: shares 5 prefix, adds 3 new
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70, 80])

        tokens = _make_stream_tokens("out", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        mock_trim = MagicMock(return_value=2)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi again"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # cache_info must arrive before any text/done chunk; a leading
        # ``thinking_expected`` meta chunk (issue #307) may precede it.
        cache_info_idx = next(
            i for i, c in enumerate(chunks) if c.get("cache_info") is True
        )
        first_text_or_done_idx = next(
            i for i, c in enumerate(chunks) if "text" in c or c.get("done") is True
        )
        assert cache_info_idx < first_text_or_done_idx
        cache_info = chunks[cache_info_idx]
        assert cache_info["cache_read_tokens"] == 5
        assert cache_info["cache_creation_tokens"] == 3

        # Done chunk should not have cache stats
        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert "cache_read_tokens" not in done_chunk


class TestTokenizeForCacheEmptyBos:
    def test_empty_bos_matches_stream_generate(self):
        """When bos_token is empty string, match stream_generate: add_special_tokens=False.

        stream_generate uses `bos_token is None`, not `not bos_token`, so empty
        string falls through to `not prompt.startswith("")` which is always False.
        We must match exactly to avoid token sequence divergence and cache misses.
        """
        from applerum.engine.inference import tokenize_for_cache

        tokenizer = MagicMock()
        tokenizer.bos_token = ""
        tokenizer.encode = MagicMock(return_value=[1, 2, 3])
        result = tokenize_for_cache(tokenizer, "hello")
        tokenizer.encode.assert_called_once_with("hello", add_special_tokens=False)
        assert result == [1, 2, 3]


class TestCacheExactMatchTrimAlignment:
    @pytest.mark.asyncio
    async def test_exact_match_trims_to_suffix_start(self, mock_manager):
        """When prompt is exact prefix of cached tokens, trim aligns with suffix_start."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="same prompt")
        lm.tokenizer.bos_token = None

        # Previously cached: 3 prompt tokens + 2 generated
        existing_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 20, 30, 100, 101],
                cache=existing_cache,
            ),
        )

        # New prompt: exact same 3 tokens (prefix_len == len(prompt_tokens))
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        tokens = _make_stream_tokens("out", prompt_tokens=1)
        mock_stream = _make_mock_stream(tokens)

        # Successful trim returns the requested amount; the check
        # `trimmed != trim_amount` would otherwise fire the non-trimmable
        # fallback and skip the suffix path under test.
        mock_trim = MagicMock(side_effect=lambda c, n: n)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "same"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # suffix_start = min(3, 3-1) = 2
        # Trim should leave 2 entries (not 3), so trim_amount = 5 - 2 = 3
        mock_trim.assert_called_once_with(existing_cache, 3)

        # Only the last token should be sent (suffix_tokens = [30])
        call_args = mock_async_stream.call_args
        prompt_arg = call_args[1].get("prompt") or call_args[0][2]
        assert prompt_arg == [30]

        # Cache stats: cache_read should be suffix_start (2) — the number of
        # tokens whose KV entries are actually reused from cache.  The token at
        # suffix_start is re-processed by stream_generate, so its KV is not
        # served from cache.
        cache_info = next(c for c in chunks if c.get("cache_info") is True)
        assert cache_info["cache_read_tokens"] == 2
        assert cache_info["cache_creation_tokens"] == 1


class TestPinReleasedAcrossStreamingHandoff:
    """The pin acquired by ensure_loaded(pin=True) must be released when the
    streaming generator exits, including the mid-stream client-disconnect
    case where the wrapper's aclose propagates to the inner generator."""

    @pytest.mark.asyncio
    async def test_pin_released_when_setup_raises_before_dispatch(self, mock_manager):
        """Regression for PR #394 aider review: an exception in the
        chat-template / kwargs setup code (between ensure_loaded(pin=True)
        and the dispatch try block) must release the pin so the model
        doesn't stay permanently pinned."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        # Apply chat template blows up before dispatch.
        lm.tokenizer.apply_chat_template = MagicMock(
            side_effect=RuntimeError("synthetic template failure")
        )
        assert lm.active_refs == 0

        with pytest.raises(RuntimeError, match="synthetic template failure"):
            await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=False,
            )

        # The pin must be released — not stuck at 1 — even though the
        # exception fired before the dispatch try block.
        assert lm.active_refs == 0

    @pytest.mark.asyncio
    async def test_pin_released_on_aclose_mid_stream(self, mock_manager):
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])
        assert lm.active_refs == 0

        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=_make_mock_stream(
                    _make_stream_tokens("hi", prompt_tokens=3)
                ),
            ),
            patch("applerum.engine.inference.make_prompt_cache", mock_make_cache),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            # Iterate to first cache_info, then close (mid-stream disconnect).
            while True:
                chunk = await gen.__anext__()
                if chunk.get("cache_info") is True:
                    break
            # The pin is held during streaming.
            assert lm.active_refs == 1, "pin must be held while the stream is in flight"
            await gen.aclose()

        # After aclose, the pin is released — even though _inference_ref's
        # finally and the lock/cache cleanup ran via GeneratorExit, the
        # _release_pin_after_gen wrapper's aclose-in-finally propagated and
        # its finally released exactly once.
        assert lm.active_refs == 0


class TestLockReleasedOnCacheInfoDisconnect:
    @pytest.mark.asyncio
    async def test_lock_released_when_generator_closed_at_cache_info(
        self, mock_manager
    ):
        """If client disconnects right after cache_info yield, the lock must still be released."""
        from applerum.engine.inference import _inference_lock, generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=_make_mock_stream(
                    _make_stream_tokens("hi", prompt_tokens=3)
                ),
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            # Read up to and including the cache_info chunk, then close
            # (simulates client disconnect).  The engine may prepend a
            # ``thinking_expected`` meta chunk (issue #307) before cache_info.
            while True:
                chunk = await gen.__anext__()
                if chunk.get("cache_info") is True:
                    break
            await gen.aclose()

        # Lock must be released — if not, this acquire would deadlock
        acquired = await asyncio.wait_for(_inference_lock.acquire(), timeout=1.0)
        assert acquired
        _inference_lock.release()


class TestNoneTokenWarning:
    @pytest.mark.asyncio
    async def test_none_token_logged_not_silently_dropped(self, mock_manager, caplog):
        """When token.token is None, a debug warning is logged."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        # Create tokens where one has token=None
        tokens_with_none = [
            StreamToken(
                text="Hello",
                token=100,
                prompt_tokens=3,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
            StreamToken(
                text=" world",
                token=None,  # EOS or missing token
                prompt_tokens=3,
                generation_tokens=2,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
        ]
        mock_stream = _make_mock_stream(tokens_with_none)

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            caplog.at_level(logging.DEBUG, logger="applerum.engine.inference"),
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # Should log a warning about the missing/None token ID
        assert any(
            "skipping token" in r.message.lower() or "token id" in r.message.lower()
            for r in caplog.records
        ), (
            f"Expected warning about None token ID, got: {[r.message for r in caplog.records]}"
        )


class TestSingleTokenPromptCacheEdgeCase:
    @pytest.mark.asyncio
    async def test_single_token_prompt_treated_as_miss(self, mock_manager):
        """Single-token prompt with cache hit should not wastefully trim entire cache."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="a")
        lm.tokenizer.bos_token = None

        # Previously cached: starts with same token
        existing_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "",
            CachedPromptState(
                tokens=[10, 100, 101],  # [prompt_token, gen1, gen2]
                cache=existing_cache,
            ),
        )

        # New prompt: single token that matches
        lm.tokenizer.encode = MagicMock(return_value=[10])

        tokens = _make_stream_tokens("out", prompt_tokens=1)
        mock_stream = _make_mock_stream(tokens)

        mock_make_cache = MagicMock(return_value=[MagicMock()])
        # Successful trim returns the requested amount; the
        # `trimmed != trim_amount` guard would otherwise treat the bare
        # MagicMock return as a non-trimmable failure.
        mock_trim = MagicMock(side_effect=lambda c, n: n)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "a"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # Should create fresh cache rather than wastefully trimming entire existing cache
        mock_make_cache.assert_called_once()
        # Should NOT have trimmed (fresh cache instead)
        mock_trim.assert_not_called()


class TestCacheTrimmedWhenExceedsTokenLimit:
    @pytest.mark.asyncio
    async def test_cache_trimmed_when_over_limit(self, mock_manager):
        """When stored tokens exceed prompt_cache_max_tokens, cache is trimmed to the limit."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        # 5 prompt tokens + 2 generated = 7, but limit is 6
        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_cache_obj = [MagicMock()]
        mock_make_cache = MagicMock(return_value=mock_cache_obj)
        # Successful trim returns the requested amount; the
        # `trimmed != trim_amount` guard would otherwise treat the bare
        # MagicMock return as a non-trimmable failure.
        mock_trim = MagicMock(side_effect=lambda c, n: n)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 6
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # 5 prompt + 2 generated = 7 > limit of 6 → cache should be trimmed, not invalidated
        assert lm.prompt_cache_store.get("") is not None
        assert isinstance(lm.prompt_cache_store.get(""), CachedPromptState)
        assert len(lm.prompt_cache_store.get("").tokens) == 6
        # trim_prompt_cache called with trim_amount = 7 - 6 = 1
        mock_trim.assert_called_once_with(mock_cache_obj, 1)

    @pytest.mark.asyncio
    async def test_trimmed_tokens_are_prefix(self, mock_manager):
        """After trimming, stored tokens contain exactly the first max_cache_tokens tokens."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        # 5 prompt tokens + 2 generated (token ids 100, 101) = 7 total
        # stored_tokens = [10, 20, 30, 40, 50, 100, 101]
        # After trim to limit=4: [10, 20, 30, 40]
        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_cache_obj = [MagicMock()]
        mock_make_cache = MagicMock(return_value=mock_cache_obj)
        # Successful trim returns the requested amount; the
        # `trimmed != trim_amount` guard would otherwise treat the bare
        # MagicMock return as a non-trimmable failure.
        mock_trim = MagicMock(side_effect=lambda c, n: n)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 4
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # Stored tokens should be first 4 of [10, 20, 30, 40, 50, 100, 101]
        assert lm.prompt_cache_store.get("").tokens == [10, 20, 30, 40]
        # trim_amount = 7 - 4 = 3
        mock_trim.assert_called_once_with(mock_cache_obj, 3)

    @pytest.mark.asyncio
    async def test_trimmed_cache_reusable_as_prefix(self, mock_manager):
        """After trimming, a longer prompt sharing the trimmed prefix reuses the cache."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        # First request: 5 prompt tokens
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        mock_cache_obj = [MagicMock()]
        mock_make_cache = MagicMock(return_value=mock_cache_obj)
        # Successful trim returns the requested amount; the
        # `trimmed != trim_amount` guard would otherwise treat the bare
        # MagicMock return as a non-trimmable failure.
        mock_trim = MagicMock(side_effect=lambda c, n: n)

        # First request: 5 prompt + 2 generated = 7 > limit of 5 → trimmed to 5
        tokens1 = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream1 = _make_mock_stream(tokens1)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream1,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 5
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # After first request: cache trimmed to 5 tokens [10, 20, 30, 40, 50]
        assert lm.prompt_cache_store.get("") is not None
        assert lm.prompt_cache_store.get("").tokens == [10, 20, 30, 40, 50]

        # Second request: longer prompt that shares the trimmed prefix
        # [10, 20, 30, 40, 50, 60, 70] — first 5 tokens match the trimmed cache
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50, 60, 70])
        tokens2 = _make_stream_tokens("Again", prompt_tokens=7)
        mock_stream2 = _make_mock_stream(tokens2)
        mock_make_cache.reset_mock()
        mock_trim.reset_mock()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream2,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 20
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi there"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # Should NOT have created a fresh cache — reused trimmed prefix
        mock_make_cache.assert_not_called()

    @pytest.mark.asyncio
    async def test_trim_uses_actual_generation_steps(self, mock_manager):
        """Trim amount accounts for None-ID tokens in KV cache depth."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        # 3 generation steps, but token at step 2 is None
        # KV cache depth = 3 prompt + 3 steps = 6
        # stored_tokens = [10, 20, 30] + [100, 102] = 5 (skips None)
        stream_tokens = [
            StreamToken(
                text="Hello",
                token=100,
                prompt_tokens=3,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
            StreamToken(
                text="",
                token=None,
                prompt_tokens=3,
                generation_tokens=2,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
            StreamToken(
                text=" world",
                token=102,
                prompt_tokens=3,
                generation_tokens=3,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
        ]
        mock_stream = _make_mock_stream(stream_tokens)

        mock_cache_obj = [MagicMock()]
        mock_make_cache = MagicMock(return_value=mock_cache_obj)
        # Successful trim returns the requested amount; the
        # `trimmed != trim_amount` guard would otherwise treat the bare
        # MagicMock return as a non-trimmable failure.
        mock_trim = MagicMock(side_effect=lambda c, n: n)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 4
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # actual_total = 3 prompt + 3 generation steps = 6 > limit 4
        # First trim: trim_amount = 6 - 4 = 2, KV depth → 4
        # Second trim: None-ID detected, trim extra 1 gen step KV entry
        # to align KV depth with stored prompt tokens (3)
        from unittest.mock import call

        assert mock_trim.call_count == 2
        assert mock_trim.call_args_list[0] == call(mock_cache_obj, 2)
        # extra = max_cache_tokens(4) - len(prompt)(3) = 1
        assert mock_trim.call_args_list[1] == call(mock_cache_obj, 1)
        assert lm.prompt_cache_store.get("") is not None
        assert isinstance(lm.prompt_cache_store.get(""), CachedPromptState)
        # Only prompt tokens stored — KV depth matches len(stored_tokens)
        assert lm.prompt_cache_store.get("").tokens == [10, 20, 30]

    @pytest.mark.asyncio
    async def test_trim_none_id_limit_smaller_than_prompt(self, mock_manager):
        """When max_cache_tokens < len(prompt), only a prefix of prompt is stored."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        # 5 prompt + 3 gen steps (all None-ID) = 8, limit = 3
        stream_tokens = [
            StreamToken(
                text="",
                token=None,
                prompt_tokens=5,
                generation_tokens=i + 1,
                prompt_tps=100.0,
                generation_tps=50.0,
            )
            for i in range(3)
        ]
        # Need at least one non-None token for text output
        stream_tokens[-1] = StreamToken(
            text="x",
            token=200,
            prompt_tokens=5,
            generation_tokens=3,
            prompt_tps=100.0,
            generation_tps=50.0,
        )
        mock_stream = _make_mock_stream(stream_tokens)

        mock_cache_obj = [MagicMock()]
        mock_make_cache = MagicMock(return_value=mock_cache_obj)
        # Successful trim returns the requested amount; the
        # `trimmed != trim_amount` guard would otherwise treat the bare
        # MagicMock return as a non-trimmable failure.
        mock_trim = MagicMock(side_effect=lambda c, n: n)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 3
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # actual_total = 5 + 3 = 8 > limit 3
        # trim_amount = 8 - 3 = 5 → KV depth = 3 (pure prompt prefix)
        # extra = 3 - 5 = -2 → no second trim needed
        # stored_tokens = [10, 20, 30, 40, 50][:3] = [10, 20, 30]
        mock_trim.assert_called_once_with(mock_cache_obj, 5)
        assert lm.prompt_cache_store.get("") is not None
        assert isinstance(lm.prompt_cache_store.get(""), CachedPromptState)
        assert lm.prompt_cache_store.get("").tokens == [10, 20, 30]

    @pytest.mark.asyncio
    async def test_cache_invalidated_on_trim_exception(self, mock_manager):
        """If trim_prompt_cache raises, cache is invalidated but response completes."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_cache_obj = [MagicMock()]
        mock_make_cache = MagicMock(return_value=mock_cache_obj)
        mock_trim = MagicMock(side_effect=RuntimeError("trim failed"))

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 6
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            # Trim failure is post-generation bookkeeping — should not kill
            # the response. Generation completes, final done chunk emitted.
            chunks = []
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                chunks.append(chunk)

        # Response should complete with a final done chunk
        assert chunks[-1]["done"] is True
        # Cache should be invalidated, not left in corrupted state
        assert lm.prompt_cache_store.get("") is None

    @pytest.mark.asyncio
    async def test_cache_invalidated_on_non_trimmable_storage(self, mock_manager):
        """Storage path: non-trimmable cache (trim returns wrong amount) is invalidated.

        Regression test for the post-generation storage path mirror of the
        pre-generation non-trimmable fix: for hybrid caches like Qwen3-Next,
        `trim_prompt_cache` silently returns 0 instead of the requested
        amount, leaving the stored cache misaligned with `stored_tokens`
        metadata.  The storage path must invalidate in that case rather
        than store a broken cache.
        """
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_cache_obj = [MagicMock()]
        mock_make_cache = MagicMock(return_value=mock_cache_obj)
        # Simulates a non-trimmable hybrid cache: returns 0 regardless of
        # the requested trim_amount.
        mock_trim = MagicMock(return_value=0)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 6
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            chunks = []
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                chunks.append(chunk)

        # Response should complete normally
        assert chunks[-1]["done"] is True
        # Cache must NOT be stored — it would be misaligned
        assert lm.prompt_cache_store.get("") is None


class TestCacheStoredWhenWithinTokenLimit:
    @pytest.mark.asyncio
    async def test_cache_stored_when_under_limit(self, mock_manager):
        """When stored tokens are within prompt_cache_max_tokens, cache is stored normally."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        # 5 prompt + 2 generated = 7, limit is 20
        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 20
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # 7 tokens <= 20 limit → cache should be stored
        assert lm.prompt_cache_store.get("") is not None
        assert isinstance(lm.prompt_cache_store.get(""), CachedPromptState)
        assert len(lm.prompt_cache_store.get("").tokens) == 7


class TestCacheStoredWhenLimitDisabled:
    @pytest.mark.asyncio
    async def test_cache_stored_when_limit_is_none(self, mock_manager):
        """When prompt_cache_max_tokens is None, cache is stored regardless of size."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=list(range(100)))

        # 100 prompt + 2 generated = 102 tokens, but no limit
        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=100)
        mock_stream = _make_mock_stream(tokens)

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = None
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                pass

        # No limit → cache stored regardless
        assert lm.prompt_cache_store.get("") is not None
        assert isinstance(lm.prompt_cache_store.get(""), CachedPromptState)
        assert len(lm.prompt_cache_store.get("").tokens) == 102


class TestCacheSkippedOnMemoryPressure:
    @pytest.mark.asyncio
    async def test_cache_invalidated_on_high_memory(self, mock_manager):
        """When memory pressure is high, cache is invalidated and no prompt_cache kwarg passed."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        # Set up existing cache that should be invalidated
        from applerum.engine.model_manager import CachedPromptState

        lm.prompt_cache_store.set(
            "", CachedPromptState(tokens=[10, 20, 30], cache=[MagicMock()])
        )

        tokens = _make_stream_tokens("Hello", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch(
                "applerum.engine.inference.make_prompt_cache",
                MagicMock(return_value=[MagicMock()]),
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.utils.memory.is_memory_pressure_high",
                return_value=True,
            ),
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # No prompt_cache should be passed to async_mlx_stream
        call_args = mock_async_stream.call_args
        assert "prompt_cache" not in call_args[1]
        # No cache_info chunk should be emitted
        assert not any(c.get("cache_info") for c in chunks)
        # Cache should be invalidated
        assert lm.prompt_cache_store.get("") is None


class TestCacheRebuiltAfterPressureResolves:
    @pytest.mark.asyncio
    async def test_fresh_cache_built_when_pressure_clears(self, mock_manager):
        """When memory pressure resolves after clearing, a fresh cache is built."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        from applerum.engine.model_manager import CachedPromptState

        lm.prompt_cache_store.set(
            "", CachedPromptState(tokens=[10, 20, 30], cache=[MagicMock()])
        )

        tokens = _make_stream_tokens("Hello", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)

        mock_make_cache = MagicMock(return_value=[MagicMock()])

        # First call returns True (pressure high), second returns False (resolved)
        pressure_returns = iter([True, False])

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ) as mock_async_stream,
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.utils.memory.is_memory_pressure_high",
                side_effect=pressure_returns,
            ),
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # After clearing resolved pressure, a fresh cache should be built
        mock_make_cache.assert_called_once()
        call_args = mock_async_stream.call_args
        assert "prompt_cache" in call_args[1]
        # Cache info chunk should be emitted
        assert any(c.get("cache_info") for c in chunks)
        # Cache should be stored after generation
        assert lm.prompt_cache_store.get("") is not None


class TestConfigPromptCacheSetting:
    def test_default_enabled(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_PROMPT_CACHE", raising=False)
        from applerum.config import Settings

        s = Settings()
        assert s.prompt_cache is True

    def test_disabled_via_env(self, monkeypatch):
        monkeypatch.setenv("APPLERUM_PROMPT_CACHE", "false")
        from applerum.config import Settings

        s = Settings()
        assert s.prompt_cache is False


class TestConfigPromptCacheMaxTokensSetting:
    def test_default_is_32768(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_PROMPT_CACHE_MAX_TOKENS", raising=False)
        from applerum.config import Settings

        s = Settings()
        assert s.prompt_cache_max_tokens == 32768

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("APPLERUM_PROMPT_CACHE_MAX_TOKENS", "8192")
        from applerum.config import Settings

        s = Settings()
        assert s.prompt_cache_max_tokens == 8192

    def test_none_disables_limit(self):
        """Setting prompt_cache_max_tokens=None in code disables the limit."""
        from applerum.config import Settings

        s = Settings(prompt_cache_max_tokens=None)
        assert s.prompt_cache_max_tokens is None


class TestConfigPromptCacheMaxSlotsSetting:
    def test_default_is_4(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_PROMPT_CACHE_MAX_SLOTS", raising=False)
        from applerum.config import Settings

        s = Settings()
        assert s.prompt_cache_max_slots == 4

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("APPLERUM_PROMPT_CACHE_MAX_SLOTS", "8")
        from applerum.config import Settings

        s = Settings()
        assert s.prompt_cache_max_slots == 8


class TestMultiCacheBehavior:
    @pytest.mark.asyncio
    async def test_different_cache_ids_get_separate_caches(self, mock_manager):
        """Two requests with different cache_id values get independent caches."""
        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
                cache_id="agent-a",
            )
            async for _ in gen:
                pass

        # Agent-a should have a cache
        assert lm.prompt_cache_store.get("agent-a") is not None
        # Default and agent-b should not
        assert lm.prompt_cache_store.get("") is None
        assert lm.prompt_cache_store.get("agent-b") is None

    @pytest.mark.asyncio
    async def test_cache_id_reuse_hits_correct_cache(self, mock_manager):
        """Second request with same cache_id reuses the stored cache."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        # Pre-populate cache for agent-a
        existing_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "agent-a",
            CachedPromptState(
                tokens=[10, 20, 30, 40, 50, 100, 101],
                cache=existing_cache,
            ),
        )

        tokens = _make_stream_tokens("Hello", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)

        # Successful trim returns the requested amount; the check
        # `trimmed != trim_amount` would otherwise fire the non-trimmable
        # fallback and zero-out cache_read_tokens.
        mock_trim = MagicMock(side_effect=lambda c, n: n)
        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                MagicMock(return_value=[MagicMock()]),
            ),
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                mock_trim,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
                cache_id="agent-a",
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        # Should have found cache hit — trim_prompt_cache called to align
        mock_trim.assert_called()
        # Cache info should show cache read
        cache_info = [c for c in chunks if c.get("cache_info")]
        assert cache_info
        assert cache_info[0]["cache_read_tokens"] > 0

    @pytest.mark.asyncio
    async def test_cache_id_miss_does_not_affect_other_caches(self, mock_manager):
        """A miss on one cache_id doesn't invalidate caches for other IDs."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30, 40, 50])

        # Pre-populate cache for agent-a
        agent_a_state = CachedPromptState(
            tokens=[10, 20, 30, 40, 50], cache=[MagicMock()]
        )
        lm.prompt_cache_store.set("agent-a", agent_a_state)

        tokens = _make_stream_tokens("Hello", " world", prompt_tokens=5)
        mock_stream = _make_mock_stream(tokens)
        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            # Disable radix fallback so a miss on agent-b does not steal
            # agent-a's cache entry — this test verifies isolation semantics.
            mock_settings.prompt_cache_radix = False
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
                cache_id="agent-b",
            )
            async for _ in gen:
                pass

        # agent-b should now have a cache
        assert lm.prompt_cache_store.get("agent-b") is not None
        # agent-a's cache should be untouched
        assert lm.prompt_cache_store.get("agent-a") is agent_a_state

    @pytest.mark.asyncio
    async def test_memory_pressure_clears_all_caches(self, mock_manager):
        """Memory pressure clears all cache slots, not just the active one."""
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        # Pre-populate caches for multiple agents
        lm.prompt_cache_store.set(
            "agent-a", CachedPromptState(tokens=[10, 20], cache=[MagicMock()])
        )
        lm.prompt_cache_store.set(
            "agent-b", CachedPromptState(tokens=[10, 20], cache=[MagicMock()])
        )

        tokens = _make_stream_tokens("Hello", prompt_tokens=3)
        mock_stream = _make_mock_stream(tokens)
        mock_make_cache = MagicMock(return_value=[MagicMock()])
        mock_mx = MagicMock()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                mock_make_cache,
            ),
            patch(
                "applerum.utils.memory.is_memory_pressure_high",
                side_effect=[True, False],
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
                cache_id="agent-a",
            )
            async for _ in gen:
                pass

        # Both caches cleared, but agent-a gets a new one from this request
        assert lm.prompt_cache_store.get("agent-a") is not None
        assert lm.prompt_cache_store.get("agent-b") is None


class TestCacheListContainsLazyState:
    """`_cache_list_contains_lazy_state` gates eager-eval / deferred-trim for
    caches that hold thread-bound lazy state (ArraysCache + quantized caches).

    Quantized caches (TurboQuant/Spectral/Shard) must be flagged: reusing or
    trimming them on a different worker-pool thread than the one that built
    them crashes under mlx thread-local streams (#499) with "There is no
    Stream(gpu, N) in current thread". Matched by class name (not hasattr) so a
    MagicMock does not spuriously match.
    """

    def test_flags_turboquant_not_plain_kvcache(self):
        from mlx_lm.models.cache import KVCache

        from applerum.engine.inference import _cache_list_contains_lazy_state
        from applerum.engine.turboquant import TurboQuantRotation
        from applerum.engine.turboquant_cache import TurboQuantKVCache

        tq = TurboQuantKVCache(
            bits=4,
            rotation_key=TurboQuantRotation(head_dim=64, seed=0),
            rotation_value=TurboQuantRotation(head_dim=64, seed=1),
        )
        assert _cache_list_contains_lazy_state([tq]) is True
        assert _cache_list_contains_lazy_state([KVCache()]) is False
        # A mixed list is flagged if any layer is lazy-state.
        assert _cache_list_contains_lazy_state([KVCache(), tq]) is True
        assert _cache_list_contains_lazy_state([]) is False

    def test_magicmock_layer_does_not_spuriously_match(self):
        from unittest.mock import MagicMock

        from applerum.engine.inference import _cache_list_contains_lazy_state

        # MagicMock answers True to any hasattr; the class-name match must not
        # be fooled (guards the prompt-cache flat-path tests that use mocks).
        assert _cache_list_contains_lazy_state([MagicMock()]) is False


class TestKvCacheAttach:
    """``kv_cache_quant``/``kv_eviction`` must reach generation even when no
    prompt cache was set up: mlx-lm / mlx-vlm otherwise build a plain fp16
    cache, silently ignoring the setting (VLMs always; text models with the
    prompt cache off) — #754 for quant, #755 for eviction.
    """

    @staticmethod
    def _lm(**overrides):
        lm = MagicMock()
        lm.kv_cache_quant = "turboquant:4"
        lm.is_distributed = False
        for k, v in overrides.items():
            setattr(lm, k, v)
        return lm

    def test_quant_attaches_when_no_cache_was_set_up(self):
        from applerum.engine.inference import _attach_kv_cache

        lm = self._lm()
        gen_kwargs: dict = {}
        with patch(
            "applerum.engine.inference._make_prompt_cache_for_lm", return_value=["q"]
        ) as make:
            _attach_kv_cache(lm, gen_kwargs, will_speculate=False)
        make.assert_called_once_with(lm)
        assert gen_kwargs["prompt_cache"] == ["q"]

    def test_eviction_attaches_when_bounds_cache_holds(self):
        from applerum.engine.inference import _attach_kv_cache

        lm = self._lm(
            kv_cache_quant=None, kv_eviction="4:64", kv_eviction_effective=True
        )
        gen_kwargs: dict = {}
        with (
            patch(
                "applerum.engine.inference._make_prompt_cache_for_lm",
                return_value=["evict"],
            ) as make,
            patch(
                "applerum.engine.inference._kv_eviction_bounds_cache", return_value=True
            ) as bounds,
        ):
            _attach_kv_cache(lm, gen_kwargs, will_speculate=False)
        bounds.assert_called_once_with(lm)
        make.assert_called_once_with(lm)
        assert gen_kwargs["prompt_cache"] == ["evict"]

    def test_eviction_not_bounded_never_attaches(self):
        # VLM / hybrid / no-eviction models: an mlx-lm RotatingKVCache would
        # mask wrongly or silently do nothing — window logic stays intact.
        from applerum.engine.inference import _attach_kv_cache

        for kwargs in (
            {"kv_cache_quant": None, "kv_eviction": None},
            {"kv_cache_quant": None, "kv_eviction": "4:64", "is_vlm": True},
        ):
            gen_kwargs: dict = {}
            with (
                patch("applerum.engine.inference._make_prompt_cache_for_lm") as make,
                patch(
                    "applerum.engine.inference._kv_eviction_bounds_cache",
                    return_value=False,
                ),
            ):
                _attach_kv_cache(self._lm(**kwargs), gen_kwargs, will_speculate=False)
            make.assert_not_called()
            assert "prompt_cache" not in gen_kwargs

    def test_keeps_cache_from_prompt_cache_setup(self):
        from applerum.engine.inference import _attach_kv_cache

        existing = ["existing"]
        gen_kwargs = {"prompt_cache": existing}
        with patch("applerum.engine.inference._make_prompt_cache_for_lm") as make:
            _attach_kv_cache(self._lm(), gen_kwargs, will_speculate=False)
        make.assert_not_called()
        assert gen_kwargs["prompt_cache"] is existing

    @pytest.mark.parametrize(
        "overrides,will_speculate",
        [
            # Speculative decoders never read gen_kwargs["prompt_cache"].
            ({}, True),
            # Workers build their own caches; a mismatched layout across ranks
            # would diverge (prompt_cache is never broadcast).
            ({"is_distributed": True}, False),
            ({"kv_cache_quant": None}, False),
            # Eviction set but the layout probe says the default would not be
            # pure plain KVCache — a silent quant-cache regression would hide
            # behind a MagicMock lm here.
            (
                {
                    "kv_cache_quant": None,
                    "kv_eviction": "4:64",
                    "kv_eviction_effective": False,
                },
                False,
            ),
            # MagicMock-safe: a non-str setting must not reach the parser.
            ({"kv_cache_quant": MagicMock()}, False),
            ({"kv_cache_quant": None, "kv_eviction": MagicMock()}, False),
        ],
    )
    def test_skips(self, overrides, will_speculate):
        from applerum.engine.inference import _attach_kv_cache

        gen_kwargs: dict = {}
        with (
            patch("applerum.engine.inference._make_prompt_cache_for_lm") as make,
            # return False (not a truthy MagicMock): a MagicMock probe would
            # claim the eviction layout is bounded.
            patch(
                "applerum.engine.inference._kv_eviction_bounds_cache",
                MagicMock(return_value=False),
            ),
        ):
            _attach_kv_cache(
                self._lm(**overrides), gen_kwargs, will_speculate=will_speculate
            )
        make.assert_not_called()
        assert "prompt_cache" not in gen_kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [True, False])
    async def test_text_model_with_prompt_cache_off_gets_quant_cache(
        self, mock_manager, stream
    ):
        import mlx_lm

        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.kv_cache_quant = "turboquant:4"
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        quant_cache = [MagicMock(spec=[])]

        mock_stream_fn = MagicMock(
            return_value=_make_mock_stream(_make_stream_tokens("Hi", prompt_tokens=5))
        )
        mock_stream_generate = MagicMock(
            return_value=iter(
                [_make_gen_response("Hi", 100, prompt_tokens=5, generation_tokens=1)]
            )
        )
        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch("applerum.engine.inference.async_mlx_stream", mock_stream_fn),
            patch.object(mlx_lm, "stream_generate", mock_stream_generate),
            patch(
                "applerum.engine.inference._make_prompt_cache_for_lm",
                return_value=quant_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = False
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            result = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=stream,
            )
            if stream:
                async for _ in result:
                    pass

        used = mock_stream_fn if stream else mock_stream_generate
        assert used.call_args.kwargs["prompt_cache"] is quant_cache

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [True, False])
    async def test_text_model_with_prompt_cache_off_gets_eviction_cache(
        self, mock_manager, stream
    ):
        """#755: kv_eviction reaches generation on the prompt-cache-off path.

        Mirrors the quant test above: with ``APPLERUM_PROMPT_CACHE=false`` (or the
        per-model toggle), `_setup_prompt_cache` never runs, and before #755
        mlx-lm silently built an unbounded fp16 cache instead.
        """
        import mlx_lm

        from applerum.engine.inference import generate_chat

        lm = mock_manager._loaded["qwen3:latest"]
        lm.kv_cache_quant = None
        lm.kv_eviction = "4:64"
        lm.kv_eviction_effective = True
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        evict_cache = [MagicMock(spec=[])]
        # The eviction attach rides on the #715 exemption gate too: an
        # over-window prompt must be exempt exactly when this attaches.

        mock_stream_fn = MagicMock(
            return_value=_make_mock_stream(_make_stream_tokens("Hi", prompt_tokens=5))
        )
        mock_stream_generate = MagicMock(
            return_value=iter(
                [_make_gen_response("Hi", 100, prompt_tokens=5, generation_tokens=1)]
            )
        )
        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch("applerum.engine.inference.async_mlx_stream", mock_stream_fn),
            patch.object(mlx_lm, "stream_generate", mock_stream_generate),
            patch(
                "applerum.engine.inference._make_prompt_cache_for_lm",
                return_value=evict_cache,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = False
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            result = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=stream,
            )
            if stream:
                async for _ in result:
                    pass

        used = mock_stream_fn if stream else mock_stream_generate
        assert used.call_args.kwargs["prompt_cache"] is evict_cache


class TestSpeculativeSnapshotStorePlumbing:
    """A classic/PLD decoder with an enabled snapshot store reuses a stored
    prefix across requests only if it receives the prompt's message
    segmentation (#421). Both the streaming and the non-streaming path must
    pass it; the non-streaming one used to drop it, so non-streaming agent
    turns (e.g. Anthropic /v1/messages without ``stream``) re-prefilled the
    whole conversation every turn."""

    def _setup(self, mock_manager):
        from applerum.engine.speculative import _SpecCacheStore

        lm = mock_manager._loaded["qwen3:latest"]
        lm.speculative_decoder = MagicMock()
        lm.speculative_decoder._cache_store = _SpecCacheStore(2)
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])
        return lm

    async def _run(self, mock_manager, *, stream: bool):
        from applerum.engine.inference import generate_chat

        spec_response = _make_gen_response(
            "hi", 50, prompt_tokens=3, generation_tokens=1
        )
        spec_response.finish_reason = "stop"
        calls = []

        def fake_spec_stream(*args, **kwargs):
            calls.append((args, kwargs))
            yield spec_response

        segmented = MagicMock(name="segmented")
        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch(
                "applerum.engine.speculative_stream.speculative_stream_generate",
                fake_spec_stream,
            ),
            patch(
                "applerum.engine.inference.tokenize_segmented_chat",
                MagicMock(return_value=segmented),
            ) as seg_mock,
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.sync_mode = "full"
            result = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=stream,
            )
            if stream:
                async for _ in result:
                    pass
        return calls, segmented, seg_mock

    @pytest.mark.asyncio
    async def test_non_streaming_passes_segmented_prompt(self, mock_manager):
        self._setup(mock_manager)
        calls, segmented, seg_mock = await self._run(mock_manager, stream=False)
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert kwargs.get("segmented") is segmented
        # Segmented from the exact tokens prefill sees.
        assert seg_mock.call_args.kwargs["full_tokens"] == [10, 20, 30]
        assert list(args[1]) == [10, 20, 30]

    @pytest.mark.asyncio
    async def test_streaming_passes_segmented_prompt(self, mock_manager):
        self._setup(mock_manager)
        calls, segmented, _ = await self._run(mock_manager, stream=True)
        assert len(calls) == 1
        assert calls[0][1].get("segmented") is segmented

    @pytest.mark.asyncio
    async def test_disabled_store_skips_segmentation(self, mock_manager):
        from applerum.engine.speculative import _SpecCacheStore

        lm = self._setup(mock_manager)
        lm.speculative_decoder._cache_store = _SpecCacheStore(0)
        calls, _, seg_mock = await self._run(mock_manager, stream=False)
        seg_mock.assert_not_called()
        assert calls[0][1].get("segmented") is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_decoder_without_a_real_store_skips_segmentation(
        self, mock_manager, stream
    ):
        # A duck-typed decoder (here a MagicMock, whose missing attribute is
        # a truthy mock) must not be mistaken for one with a snapshot store.
        lm = self._setup(mock_manager)
        lm.speculative_decoder = MagicMock()
        calls, _, seg_mock = await self._run(mock_manager, stream=stream)
        seg_mock.assert_not_called()
        assert calls[0][1].get("segmented") is None
