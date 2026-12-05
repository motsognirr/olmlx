"""The VLM prompt-cache estimate must match what mlx-vlm will actually reuse.

mlx-vlm cold-prefills when the cached state holds tokens past the shared
prefix and some layer can't be rolled back (a sliding-window RotatingKVCache
that has wrapped, e.g. Gemma 4 after a few thousand tokens). applerum used to
log "~19090 prefix tokens reusable" and report them as cache reads anyway.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from mlx_vlm.generate import PromptCacheState

from applerum.engine import inference
from applerum.engine.prompt_cache.vlm_state import VlmPromptCacheStore


class _Rotating:
    """Stands in for a wrapped RotatingKVCache (window 1024)."""

    def __init__(self, offset):
        self.offset = offset
        self.max_size = 1024

    def is_trimmable(self):
        return self.offset < self.max_size

    def trim(self, n):  # pragma: no cover - must not be reached
        raise AssertionError("trim on a wrapped rotating cache")


class _Flat:
    """Stands in for a plain, trimmable KVCache."""

    def __init__(self, offset):
        self.offset = offset

    def is_trimmable(self):
        return True


async def _setup(cache, cached_ids, prompt_ids, store=None):
    store = store if store is not None else VlmPromptCacheStore(capacity=2)
    state = PromptCacheState()
    state.update(cached_ids, cache)
    await store.async_insert("", state)
    lm = SimpleNamespace(vlm_prompt_cache_store=store)
    gen_kwargs: dict = {}
    with patch.object(
        inference.memory_utils, "is_memory_pressure_high", return_value=False
    ):
        read, creation = await inference._setup_vlm_prompt_cache(
            lm, prompt_ids, gen_kwargs, cache_id=""
        )
    return read, creation, gen_kwargs


N = 2000  # cached tokens: prompt + generated; past the 1024-token window


@pytest.mark.asyncio
async def test_wrapped_window_needing_trim_reports_no_reuse(caplog):
    # The next prompt diverges 10 tokens before the end of the cached
    # sequence (the template re-renders the assistant turn), so a 10-token
    # rollback is needed, which a wrapped window can't do.
    cached = list(range(N))
    prompt = list(range(N - 10)) + [90000, 90001, 90002]
    with caplog.at_level("INFO"):
        read, creation, gen_kwargs = await _setup(
            [_Flat(N), _Rotating(N)], cached, prompt
        )
    assert read == 0
    assert creation == len(prompt)
    assert "full prefill" in caplog.text
    assert "prompt_cache_state" in gen_kwargs  # mlx-vlm still refreshes it


@pytest.mark.asyncio
async def test_unrollable_cache_counts_as_a_miss():
    # Counting it as a hit (with 0 tokens reused) would show the cache as
    # effective while every Gemma 4 agent turn cold-prefills.
    store = VlmPromptCacheStore(capacity=2)
    cached = list(range(N))
    prompt = list(range(N - 10)) + [90000, 90001, 90002]
    await _setup([_Flat(N), _Rotating(N)], cached, prompt, store=store)
    assert store.metrics() == {
        "vlm_cache_hits": 0,
        "vlm_cache_misses": 1,
        "vlm_cache_tokens_reused": 0,
    }


@pytest.mark.asyncio
async def test_stored_state_sharing_no_prefix_counts_as_a_miss():
    store = VlmPromptCacheStore(capacity=2)
    cached = list(range(N))
    prompt = [90000 + i for i in range(20)]
    read, _, _ = await _setup([_Flat(N), _Flat(N)], cached, prompt, store=store)
    assert read == 0
    assert store.metrics()["vlm_cache_hits"] == 0
    assert store.metrics()["vlm_cache_misses"] == 1


@pytest.mark.asyncio
async def test_exact_extension_of_a_wrapped_window_is_reused():
    # The new prompt starts with the whole cached sequence: no rollback, so
    # even a wrapped window is reusable.
    cached = list(range(N))
    prompt = list(range(N)) + [90000, 90001]
    read, creation, _ = await _setup([_Flat(N), _Rotating(N)], cached, prompt)
    assert read == N
    assert creation == 2


@pytest.mark.asyncio
async def test_trimmable_layout_is_reused_after_rollback():
    cached = list(range(N))
    prompt = list(range(N - 10)) + [90000, 90001]
    read, _, _ = await _setup([_Flat(N), _Flat(N)], cached, prompt)
    assert read == N - 10


def test_rollback_check_failure_assumes_reuse_and_warns(monkeypatch, caplog):
    # mlx-vlm drift (helper renamed / signature changed) must not fail the
    # request, but the fallback to the optimistic estimate must be visible.
    monkeypatch.setattr(inference, "_vlm_rollback_check_warned", False)

    def _broken(*args, **kwargs):
        raise TypeError("signature changed")

    # ``mlx_vlm.generate.dispatch`` is shadowed by a function of that name in
    # the package namespace, so patch the module object itself.
    dispatch = importlib.import_module("mlx_vlm.generate.dispatch")
    monkeypatch.setattr(dispatch, "_prefix_cache_trim_amount", _broken)
    state = SimpleNamespace(cache=[_Flat(N)])
    with caplog.at_level("WARNING"):
        assert inference._vlm_cache_can_roll_back(state, N - 10) is True
        assert inference._vlm_cache_can_roll_back(state, N - 10) is True
    assert caplog.text.count("_prefix_cache_trim_amount") == 1
