"""Tests for applerum.engine.registry."""

import json
import os
import stat
from unittest.mock import patch

import pytest

from applerum.engine.registry import (
    ModelConfig,
    ModelRegistry,
    ModelsConfigError,
    _atomic_write_json,
)


class TestModelRegistry:
    def test_load(self, registry):
        assert "qwen3:latest" in registry._mappings
        assert registry._mappings["qwen3:latest"].hf_path == "Qwen/Qwen3-8B-MLX"

    def test_normalize_name_no_tag(self):
        assert ModelRegistry.normalize_name("qwen3") == "qwen3:latest"

    def test_normalize_name_with_tag(self):
        assert ModelRegistry.normalize_name("qwen3:8b") == "qwen3:8b"

    def test_resolve_found(self, registry):
        assert registry.resolve("qwen3:latest").hf_path == "Qwen/Qwen3-8B-MLX"

    def test_resolve_without_tag(self, registry):
        assert registry.resolve("qwen3").hf_path == "Qwen/Qwen3-8B-MLX"

    def test_resolve_not_found(self, registry):
        assert registry.resolve("nonexistent") is None

    def test_resolve_hf_path_passthrough(self, registry):
        assert registry.resolve("org/model-name").hf_path == "org/model-name"

    def test_list_models(self, registry):
        models = registry.list_models()
        assert "qwen3:latest" in models
        assert "llama3:8b" in models

    def test_add_alias(self, registry, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config",
            tmp_path / "models.json",
        )
        registry._aliases_path = tmp_path / "aliases.json"
        registry.add_alias("my-model", "qwen3:latest")
        assert registry.resolve("my-model").hf_path == "Qwen/Qwen3-8B-MLX"
        # Alias should be persisted
        assert (tmp_path / "aliases.json").exists()

    def test_add_alias_source_not_found(self, registry):
        with pytest.raises(ValueError, match="not found"):
            registry.add_alias("my-model", "nonexistent")

    def test_remove(self, registry, tmp_path):
        registry._aliases_path = tmp_path / "aliases.json"
        registry._aliases["test:latest"] = "some/path"
        registry.remove("test")
        assert "test:latest" not in registry._aliases

    def test_remove_mapping(self, registry, tmp_path, monkeypatch):
        models_json = tmp_path / "models_rm.json"
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", models_json
        )
        registry._aliases_path = tmp_path / "aliases.json"
        registry.add_mapping("removable", "org/removable-model")
        assert registry.resolve("removable").hf_path == "org/removable-model"
        registry.remove("removable")
        assert registry.resolve("removable") is None

    def test_load_normalizes_untagged_mapping_key(self, tmp_path, monkeypatch):
        """Issue #619: a hand-edited untagged models.json key is normalized
        to `<name>:latest` in-memory so mutators (which normalize) can find it."""
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps({"foo": "org/foo-model"}))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert "foo:latest" in reg._mappings
        assert "foo" not in reg._mappings

    def test_remove_untagged_mapping_deletes_from_disk(self, tmp_path, monkeypatch):
        """Issue #619: removing a hand-edited untagged entry must drop it from
        disk, not leave a dangling entry pointing at a deleted directory."""
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps({"foo": "org/foo-model"}))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        reg._aliases_path = tmp_path / "aliases.json"

        reg.remove("foo")

        assert reg.resolve("foo") is None
        # And it must be gone on disk, so it doesn't reload on restart.
        saved = json.loads(config_path.read_text())
        assert "foo" not in saved
        assert "foo:latest" not in saved

    def test_readd_untagged_mapping_no_duplicate(self, tmp_path, monkeypatch):
        """Issue #619: re-adding an untagged entry must overwrite the disk key
        rather than create a duplicate `foo` + `foo:latest` pair."""
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps({"foo": "org/foo-old"}))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        reg._aliases_path = tmp_path / "aliases.json"

        reg.add_mapping("foo", "org/foo-new")

        saved = json.loads(config_path.read_text())
        model_keys = [k for k in saved if k != "adapters"]
        assert model_keys == ["foo:latest"]
        assert saved["foo:latest"] == "org/foo-new"

    def test_save_preserves_adapters_section(self, tmp_path, monkeypatch):
        """Issue #619 guard: normalizing disk keys must not mangle the reserved
        `adapters` section into `adapters:latest`."""
        config_path = tmp_path / "models.json"
        config_path.write_text(
            json.dumps(
                {
                    "foo": "org/foo-model",
                    "adapters": {"base:adp": {"base": "foo", "adapter": "org/adp"}},
                }
            )
        )
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        reg._aliases_path = tmp_path / "aliases.json"

        reg.add_mapping("bar", "org/bar-model")

        saved = json.loads(config_path.read_text())
        assert "adapters" in saved
        assert "adapters:latest" not in saved
        assert saved["adapters"] == {"base:adp": {"base": "foo", "adapter": "org/adp"}}

    def test_adapter_save_also_normalizes_untagged_mapping_key(
        self, tmp_path, monkeypatch
    ):
        """Issue #619: the adapter save path (_save_adapters) shares the same
        disk-key normalization, so an untagged model key is not left raw on
        disk depending on which save ran last."""
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps({"foo": "org/foo-model"}))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        reg.add_adapter_mapping("myadp", base="foo", hf_path="org/adapter")

        saved = json.loads(config_path.read_text())
        assert "foo:latest" in saved
        assert "foo" not in saved
        assert "adapters" in saved
        assert "adapters:latest" not in saved

    @pytest.mark.parametrize(
        "entries",
        [
            {"foo": "org/foo-bare", "foo:latest": "org/foo-tagged"},
            {"foo:latest": "org/foo-tagged", "foo": "org/foo-bare"},
        ],
    )
    def test_duplicate_bare_and_tagged_key_tagged_wins(
        self, tmp_path, monkeypatch, entries
    ):
        """Issue #619 review: a file holding both `foo` and `foo:latest`
        collapses to one entry — the explicitly-tagged one wins regardless of
        file order (matching resolve()), not whichever iterates last."""
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(entries))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        reg._aliases_path = tmp_path / "aliases.json"

        # In-memory resolve is deterministic.
        assert reg.resolve("foo").hf_path == "org/foo-tagged"

        # And a save collapses the disk to the single tagged entry.
        reg.add_mapping("other", "org/other")
        saved = json.loads(config_path.read_text())
        assert saved["foo:latest"] == "org/foo-tagged"
        assert "foo" not in saved

    def test_alias_priority_over_mapping(self, registry, tmp_path):
        registry._aliases_path = tmp_path / "aliases.json"
        registry._aliases["qwen3:latest"] = "custom/override"
        assert registry.resolve("qwen3").hf_path == "custom/override"

    def test_load_empty_config(self, tmp_path, monkeypatch):
        config_path = tmp_path / "models.json"
        # No file exists
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert reg._mappings == {}

    def test_add_mapping(self, registry, tmp_path, monkeypatch):
        models_json = tmp_path / "models2.json"
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", models_json
        )
        registry.add_mapping("new-model", "org/new-model-MLX")
        assert registry.resolve("new-model").hf_path == "org/new-model-MLX"
        # Should be persisted
        assert models_json.exists()

        saved = json.loads(models_json.read_text())
        assert saved["new-model:latest"] == "org/new-model-MLX"

    def test_add_mapping_idempotent(self, registry, tmp_path, monkeypatch):
        models_json = tmp_path / "models2.json"
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", models_json
        )
        registry.add_mapping("qwen3", "Qwen/Qwen3-8B-MLX")
        # Should not raise, mapping already exists

    def test_validate_model_name_rejects_empty(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="empty"):
            validate_model_name("")

    def test_validate_model_name_rejects_whitespace_only(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="empty"):
            validate_model_name("   ")

    def test_validate_model_name_rejects_path_traversal(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="path traversal"):
            validate_model_name("../etc/passwd")

    def test_validate_model_name_rejects_embedded_path_traversal(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="path traversal"):
            validate_model_name("model/../secret")

    def test_validate_model_name_rejects_too_long(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="256"):
            validate_model_name("a" * 257)

    def test_validate_model_name_accepts_ollama_style(self):
        from applerum.engine.registry import validate_model_name

        validate_model_name("qwen3:8b")  # should not raise

    def test_validate_model_name_accepts_hf_style(self):
        from applerum.engine.registry import validate_model_name

        validate_model_name("Qwen/Qwen3-8B")  # should not raise

    def test_validate_model_name_accepts_256_chars(self):
        from applerum.engine.registry import validate_model_name

        validate_model_name("a" * 256)  # should not raise

    def test_resolve_rejects_empty_name(self, registry):
        with pytest.raises(ValueError, match="empty"):
            registry.resolve("")

    def test_resolve_rejects_path_traversal(self, registry):
        with pytest.raises(ValueError, match="path traversal"):
            registry.resolve("../etc/passwd")

    def test_add_mapping_rejects_empty_name(self, registry):
        with pytest.raises(ValueError, match="empty"):
            registry.add_mapping("", "org/model")

    def test_validate_model_name_rejects_absolute_path(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="path traversal"):
            validate_model_name("/etc/passwd")

    def test_resolve_rejects_absolute_path(self, registry):
        with pytest.raises(ValueError, match="path traversal"):
            registry.resolve("/etc/passwd")

    def test_add_alias_rejects_empty_alias(self, registry):
        with pytest.raises(ValueError, match="empty"):
            registry.add_alias("", "qwen3:latest")

    def test_add_mapping_rejects_empty_hf_path(self, registry):
        with pytest.raises(ValueError, match="HuggingFace path must not be empty"):
            registry.add_mapping("my-model", "")

    def test_add_mapping_rejects_long_hf_path(self, registry):
        with pytest.raises(ValueError, match="512"):
            registry.add_mapping("my-model", "org/" + "a" * 510)

    def test_add_mapping_rejects_hf_path_no_slash(self, registry):
        with pytest.raises(ValueError, match="owner/repo"):
            registry.add_mapping("my-model", "localmodel")

    def test_remove_rejects_empty_name(self, registry):
        with pytest.raises(ValueError, match="empty"):
            registry.remove("")

    def test_add_mapping_rejects_hf_path_extra_slashes(self, registry):
        with pytest.raises(ValueError, match="owner/repo"):
            registry.add_mapping("my-model", "org/model/extra")

    def test_resolve_rejects_hf_path_extra_slashes(self, registry):
        with pytest.raises(ValueError, match="owner/repo"):
            registry.resolve("org/model/extra")

    def test_add_mapping_rejects_hf_path_traversal(self, registry):
        with pytest.raises(ValueError, match="HuggingFace path.*path traversal"):
            registry.add_mapping("my-model", "../evil/path")

    def test_validate_model_name_rejects_null_bytes(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="null bytes"):
            validate_model_name("legit\x00evil")

    def test_validate_hf_path_rejects_null_bytes(self):
        from applerum.engine.registry import validate_hf_path

        with pytest.raises(ValueError, match="null bytes"):
            validate_hf_path("org/model\x00evil")

    def test_validate_model_name_rejects_bare_dotdot(self):
        from applerum.engine.registry import validate_model_name

        with pytest.raises(ValueError, match="path traversal"):
            validate_model_name("..")

    def test_validate_model_name_allows_double_dots_in_name(self):
        from applerum.engine.registry import validate_model_name

        validate_model_name("gpt2..medium")  # should not raise

    def test_list_models_combines_aliases(self, registry, tmp_path):
        registry._aliases_path = tmp_path / "aliases.json"
        registry._aliases["custom:latest"] = "custom/path"
        models = registry.list_models()
        assert "custom:latest" in models
        assert "qwen3:latest" in models


class TestModelRegistrySearch:
    def test_search_exact_match(self, registry):
        """Searching 'qwen3' should return the qwen3 entry."""
        results = registry.search("qwen3")
        assert len(results) >= 1
        names = [r[0] for r in results]
        assert "qwen3:latest" in names

    def test_search_close_match(self, registry):
        """Searching 'qwem3' (typo) should still return qwen3."""
        results = registry.search("qwem3")
        assert len(results) >= 1
        names = [r[0] for r in results]
        assert "qwen3:latest" in names

    def test_search_no_match(self, registry):
        """Searching 'zzzzzzz' should return empty list."""
        results = registry.search("zzzzzzz")
        assert results == []

    def test_search_max_results(self, tmp_path, monkeypatch):
        """With many models, search respects the max_results limit."""
        config = {f"model{i}:latest": f"org/model{i}" for i in range(20)}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        results = reg.search("model", max_results=3)
        assert len(results) <= 3

    def test_search_base_name_without_tag(self, registry):
        """Searching 'llama3' should match 'llama3:8b'."""
        results = registry.search("llama3")
        assert len(results) >= 1
        names = [r[0] for r in results]
        assert "llama3:8b" in names


class TestAtomicWriteJson:
    def test_atomic_write_json_creates_valid_file(self, tmp_path):
        target = tmp_path / "data.json"
        data = {"key": "value", "nested": {"a": 1}}
        _atomic_write_json(data, target)
        assert json.loads(target.read_text()) == data

    def test_atomic_write_json_no_leftover_tmp_files(self, tmp_path):
        target = tmp_path / "data.json"
        _atomic_write_json({"a": 1}, target)
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert tmp_files == []

    def test_atomic_write_json_cleans_up_on_failure(self, tmp_path):
        target = tmp_path / "data.json"
        with patch(
            "applerum.engine.registry.json.dump", side_effect=IOError("disk full")
        ):
            with pytest.raises(IOError, match="disk full"):
                _atomic_write_json({"a": 1}, target)
        assert not target.exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_atomic_write_json_preserves_original_on_failure(self, tmp_path):
        target = tmp_path / "data.json"
        original = {"original": True}
        target.write_text(json.dumps(original))
        with patch(
            "applerum.engine.registry.json.dump", side_effect=IOError("disk full")
        ):
            with pytest.raises(IOError, match="disk full"):
                _atomic_write_json({"new": True}, target)
        assert json.loads(target.read_text()) == original

    def test_atomic_write_json_file_permissions(self, tmp_path):
        target = tmp_path / "data.json"
        _atomic_write_json({"a": 1}, target)
        mode = stat.S_IMODE(os.stat(target).st_mode)
        assert mode == 0o644


class TestModelConfig:
    def test_from_string(self):
        """String entries in models.json become ModelConfig with just hf_path."""
        mc = ModelConfig.from_entry("mlx-community/Llama-3.2-3B-Instruct-4bit")
        assert mc.hf_path == "mlx-community/Llama-3.2-3B-Instruct-4bit"
        assert mc.experimental == {}
        assert mc.options == {}
        assert mc.keep_alive is None

    def test_from_dict(self):
        """Dict entries in models.json become ModelConfig with full config."""
        entry = {
            "hf_path": "Qwen/Qwen3-8B-MLX",
            "experimental": {"flash_window_size": 10},
            "kv_cache_quant": "turboquant:4",
            "options": {"temperature": 0.7, "num_predict": 2048},
            "keep_alive": "30m",
        }
        mc = ModelConfig.from_entry(entry)
        assert mc.hf_path == "Qwen/Qwen3-8B-MLX"
        assert mc.experimental == {"flash_window_size": 10}
        assert mc.kv_cache_quant == "turboquant:4"
        assert mc.options == {"temperature": 0.7, "num_predict": 2048}
        assert mc.keep_alive == "30m"

    def test_from_dict_minimal(self):
        """Dict entry with only hf_path works."""
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.hf_path == "org/model"
        assert mc.experimental == {}
        assert mc.options == {}

    def test_from_dict_missing_hf_path_raises(self):
        with pytest.raises(ValueError, match="hf_path"):
            ModelConfig.from_entry({"experimental": {"flash_window_size": 10}})

    def test_from_string_timeouts_default_none(self):
        """String entries default timeout fields to None."""
        mc = ModelConfig.from_entry("org/model")
        assert mc.inference_queue_timeout is None
        assert mc.inference_timeout is None

    def test_from_dict_with_timeouts(self):
        """Dict entries parse inference timeout fields."""
        mc = ModelConfig.from_entry(
            {
                "hf_path": "org/model",
                "inference_queue_timeout": 600,
                "inference_timeout": 120.5,
            }
        )
        assert mc.inference_queue_timeout == 600
        assert mc.inference_timeout == 120.5

    def test_from_dict_timeout_int_and_float(self):
        """Both int and float timeout values are accepted."""
        mc = ModelConfig.from_entry(
            {
                "hf_path": "org/model",
                "inference_queue_timeout": 300,
                "inference_timeout": 60.0,
            }
        )
        assert mc.inference_queue_timeout == 300
        assert mc.inference_timeout == 60.0

    def test_from_dict_timeout_zero_rejected(self):
        """Zero timeout is rejected (must be positive)."""
        with pytest.raises(ValueError, match="inference_timeout"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "inference_timeout": 0,
                }
            )

    def test_from_dict_timeout_negative_rejected(self):
        """Negative timeout is rejected."""
        with pytest.raises(ValueError, match="inference_queue_timeout"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "inference_queue_timeout": -1,
                }
            )

    def test_from_dict_timeout_bool_rejected(self):
        """Bool timeout is rejected (even though bool is subclass of int)."""
        with pytest.raises(ValueError, match="inference_timeout"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "inference_timeout": True,
                }
            )

    def test_from_dict_timeout_string_rejected(self):
        """String timeout is rejected."""
        with pytest.raises(ValueError, match="inference_queue_timeout"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "inference_queue_timeout": "300s",
                }
            )

    def test_from_invalid_type_raises(self):
        with pytest.raises(TypeError, match="str or dict"):
            ModelConfig.from_entry(42)

    def test_from_string_sync_mode_default_none(self):
        """String entries default sync_mode to None (inherit global)."""
        mc = ModelConfig.from_entry("org/model")
        assert mc.sync_mode is None

    def test_from_dict_with_sync_mode(self):
        """sync_mode is parsed from dict entries."""
        for value in ("full", "minimal", "none"):
            mc = ModelConfig.from_entry({"hf_path": "org/model", "sync_mode": value})
            assert mc.sync_mode == value

    def test_from_dict_invalid_sync_mode_rejected(self):
        """Unknown sync_mode values are rejected."""
        with pytest.raises(ValueError, match="sync_mode"):
            ModelConfig.from_entry({"hf_path": "org/model", "sync_mode": "sometimes"})

    def test_from_dict_non_string_sync_mode_rejected(self):
        """Non-string sync_mode values are rejected."""
        with pytest.raises(ValueError, match="sync_mode"):
            ModelConfig.from_entry({"hf_path": "org/model", "sync_mode": 1})

    def test_to_entry_with_sync_mode(self):
        """sync_mode is serialized when set."""
        mc = ModelConfig(hf_path="org/model", sync_mode="minimal")
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["sync_mode"] == "minimal"

    def test_to_entry_omits_none_sync_mode(self):
        """sync_mode=None and no other overrides → plain string."""
        mc = ModelConfig(hf_path="org/model")
        assert mc.to_entry() == "org/model"

    def test_sync_mode_round_trip(self):
        """from_entry → to_entry → from_entry preserves sync_mode."""
        entry_in = {"hf_path": "org/model", "sync_mode": "none"}
        mc1 = ModelConfig.from_entry(entry_in)
        mc2 = ModelConfig.from_entry(mc1.to_entry())
        assert mc2.sync_mode == "none"

    def test_to_entry_plain(self):
        """ModelConfig with no overrides serializes to plain string."""
        mc = ModelConfig(hf_path="org/model")
        assert mc.to_entry() == "org/model"

    def test_to_entry_rich(self):
        """ModelConfig with overrides serializes to dict."""
        mc = ModelConfig(
            hf_path="org/model",
            experimental={"flash_window_size": 10},
            options={"temperature": 0.5},
            keep_alive="10m",
        )
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["hf_path"] == "org/model"
        assert entry["experimental"] == {"flash_window_size": 10}
        assert entry["options"] == {"temperature": 0.5}
        assert entry["keep_alive"] == "10m"

    def test_to_entry_with_timeouts(self):
        """ModelConfig with timeouts serializes them."""
        mc = ModelConfig(
            hf_path="org/model",
            inference_queue_timeout=600,
            inference_timeout=120.5,
        )
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["inference_queue_timeout"] == 600
        assert entry["inference_timeout"] == 120.5

    def test_to_entry_plain_with_none_timeouts(self):
        """ModelConfig with None timeouts and no other overrides is plain string."""
        mc = ModelConfig(hf_path="org/model")
        assert mc.to_entry() == "org/model"

    def test_to_entry_omits_none_timeouts(self):
        """None timeout fields are omitted from dict serialization."""
        mc = ModelConfig(hf_path="org/model", keep_alive="10m")
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert "inference_queue_timeout" not in entry
        assert "inference_timeout" not in entry

    def test_to_entry_omits_empty_sections(self):
        """Only non-empty sections are included in dict serialization."""
        mc = ModelConfig(hf_path="org/model", experimental={"flash_window_size": 10})
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert "options" not in entry
        assert "keep_alive" not in entry

    def test_invalid_experimental_key_rejected(self):
        """Unknown keys in experimental dict are rejected."""
        with pytest.raises(ValueError, match="Unknown experimental"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "experimental": {"nonexistent_setting": True},
                }
            )

    def test_pld_lookup_window_below_max_ngram_rejected(self):
        """Per-model entry where lookup_window < max_ngram is rejected
        at config load (rather than mid-request when the decoder
        actually instantiates). Matches the symmetric min/max ngram check."""
        with pytest.raises(ValueError, match="speculative_pld_lookup_window"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "speculative_pld_max_ngram": 3,
                    "speculative_pld_lookup_window": 2,
                }
            )

    def test_pld_min_ngram_above_max_ngram_rejected(self):
        """Per-model entry with min > max for PLD ngrams is rejected
        at config load (within-layer check, doesn't need PLD enabled)."""
        with pytest.raises(ValueError, match="speculative_pld_min_ngram"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "speculative_pld_min_ngram": 5,
                    "speculative_pld_max_ngram": 3,
                }
            )

    def test_kv_cache_quant_in_experimental_rejected(self):
        """kv_cache_quant in the experimental block is rejected as a promoted key."""
        with pytest.raises(ValueError, match="promoted out of 'experimental'"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "experimental": {"kv_cache_quant": "bad_value"},
                }
            )

    @pytest.mark.parametrize(
        "key,value",
        [
            ("flash", True),
            ("flash_sparsity_threshold", 0.3),
            ("flash_min_active_neurons", 64),
            ("flash_max_active_neurons", 512),
            ("flash_memory_budget_fraction", 0.5),
        ],
    )
    def test_flash_primary_keys_in_experimental_rejected(self, key, value):
        """Each Flash primary knob in the experimental block raises the
        migration error from PROMOTED_EXPERIMENTAL_KEYS."""
        with pytest.raises(ValueError, match="promoted out of 'experimental'"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "experimental": {key: value},
                }
            )

    def test_flash_moe_in_experimental_raises_migration_error(self):
        """flash_moe in the experimental block should raise a clear migration error."""
        with pytest.raises(ValueError, match="'flash_moe' to the top level"):
            ModelConfig.from_entry(
                {
                    "hf_path": "mo/non-existent",
                    "experimental": {"flash_moe": True},
                }
            )

    def test_flash_min_greater_than_max_rejected_per_model(self):
        """Inverted min/max active neurons in a single ModelConfig is rejected."""
        with pytest.raises(ValueError, match="must be <="):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "flash_min_active_neurons": 1000,
                    "flash_max_active_neurons": 100,
                }
            )

    def test_resolved_flash_rejects_inverted_global_per_model_combo(self, monkeypatch):
        """resolved_flash() catches the cross-layer case: per-model min
        combined with global max produces an inverted range."""
        from applerum.config import settings as _settings
        from applerum.engine.registry import ModelConfig

        # Set the global min below the global max first so the Settings
        # cross-field validator stays happy — the test exercises the
        # ``resolved_flash()`` check that fires when a *per-model*
        # override crosses over the *global* bound.
        monkeypatch.setattr(_settings, "flash_min_active_neurons", 32)
        monkeypatch.setattr(_settings, "flash_max_active_neurons", 100)
        mc = ModelConfig(hf_path="org/model", flash_min_active_neurons=1000)
        with pytest.raises(ValueError, match="inverted range"):
            mc.resolved_flash()

    def test_resolved_flash_falls_back_to_global(self, monkeypatch):
        """When per-model Flash fields are None, the global Settings are used."""
        from applerum.config import settings as _settings
        from applerum.engine.registry import ModelConfig

        monkeypatch.setattr(_settings, "flash", True)
        monkeypatch.setattr(_settings, "flash_sparsity_threshold", 0.4)
        monkeypatch.setattr(_settings, "flash_min_active_neurons", 256)
        mc = ModelConfig(hf_path="org/model")
        resolved = mc.resolved_flash()
        assert resolved.enabled is True
        assert resolved.sparsity_threshold == 0.4
        assert resolved.min_active_neurons == 256

    def test_resolved_flash_per_model_overrides_global(self, monkeypatch):
        """Per-model Flash fields take precedence over the global Settings."""
        from applerum.config import settings as _settings
        from applerum.engine.registry import ModelConfig

        monkeypatch.setattr(_settings, "flash", False)
        monkeypatch.setattr(_settings, "flash_sparsity_threshold", 0.5)
        mc = ModelConfig(
            hf_path="org/model",
            flash=True,
            flash_sparsity_threshold=0.2,
        )
        resolved = mc.resolved_flash()
        assert resolved.enabled is True
        assert resolved.sparsity_threshold == 0.2

    def test_resolved_kv_cache_quant_falls_back_to_global(self, monkeypatch):
        """When per-model kv_cache_quant is None, the global setting is used."""
        from applerum.config import settings as _settings
        from applerum.engine.registry import ModelConfig

        monkeypatch.setattr(_settings, "kv_cache_quant", "turboquant:4")
        mc = ModelConfig(hf_path="org/model", kv_cache_quant=None)
        assert mc.resolved_kv_cache_quant() == "turboquant:4"

    def test_resolved_kv_cache_quant_per_model_overrides_global(self, monkeypatch):
        """Per-model kv_cache_quant takes precedence over the global setting."""
        from applerum.config import settings as _settings
        from applerum.engine.registry import ModelConfig

        monkeypatch.setattr(_settings, "kv_cache_quant", "turboquant:4")
        mc = ModelConfig(hf_path="org/model", kv_cache_quant="turboquant:2")
        assert mc.resolved_kv_cache_quant() == "turboquant:2"

    def test_resolved_weight_quant_falls_back_to_global(self, monkeypatch):
        """When per-model weight_quant is None, the global setting is used."""
        from applerum.config import settings as _settings
        from applerum.engine.registry import ModelConfig

        monkeypatch.setattr(_settings, "weight_quant", "hqq:4")
        mc = ModelConfig(hf_path="org/model", weight_quant=None)
        assert mc.resolved_weight_quant() == "hqq:4"

    def test_resolved_weight_quant_per_model_overrides_global(self, monkeypatch):
        """Per-model weight_quant takes precedence over the global setting."""
        from applerum.config import settings as _settings
        from applerum.engine.registry import ModelConfig

        monkeypatch.setattr(_settings, "weight_quant", "hqq:4")
        mc = ModelConfig(hf_path="org/model", weight_quant="hqq:8")
        assert mc.resolved_weight_quant() == "hqq:8"

    def test_enable_thinking_default_none(self):
        """``enable_thinking`` defaults to None (engine default applies)."""
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.enable_thinking is None

    @pytest.mark.parametrize("value", [True, False])
    def test_enable_thinking_parsed(self, value):
        """``enable_thinking`` parses bool from a dict entry."""
        mc = ModelConfig.from_entry({"hf_path": "org/model", "enable_thinking": value})
        assert mc.enable_thinking is value

    def test_enable_thinking_non_bool_rejected(self):
        """Non-bool enable_thinking raises ValueError."""
        with pytest.raises(ValueError, match="enable_thinking"):
            ModelConfig.from_entry({"hf_path": "org/model", "enable_thinking": "yes"})

    def test_reasoning_effort_default_none(self):
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.reasoning_effort is None

    @pytest.mark.parametrize(
        "value", ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    )
    def test_reasoning_effort_parsed(self, value):
        mc = ModelConfig.from_entry({"hf_path": "org/model", "reasoning_effort": value})
        assert mc.reasoning_effort == value

    def test_reasoning_effort_invalid_rejected(self):
        with pytest.raises(ValueError, match="reasoning_effort"):
            ModelConfig.from_entry(
                {"hf_path": "org/model", "reasoning_effort": "turbo"}
            )

    def test_reasoning_effort_round_trip(self):
        mc = ModelConfig(hf_path="org/model", reasoning_effort="low")
        entry = mc.to_entry()
        assert entry["reasoning_effort"] == "low"
        assert ModelConfig.from_entry(entry).reasoning_effort == "low"

    def test_enable_thinking_round_trip(self):
        """``enable_thinking`` survives to_entry → from_entry."""
        mc = ModelConfig(hf_path="org/model", enable_thinking=False)
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["enable_thinking"] is False
        round_trip = ModelConfig.from_entry(entry)
        assert round_trip.enable_thinking is False

    def test_enable_thinking_compacts_when_none(self):
        """A plain model with no overrides still serializes to a string."""
        mc = ModelConfig(hf_path="org/model")
        assert mc.to_entry() == "org/model"

    def test_prompt_cache_default_none(self):
        """``prompt_cache`` defaults to None (global setting applies)."""
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.prompt_cache is None

    @pytest.mark.parametrize("value", [True, False])
    def test_prompt_cache_parsed(self, value):
        """``prompt_cache`` parses bool from a dict entry."""
        mc = ModelConfig.from_entry({"hf_path": "org/model", "prompt_cache": value})
        assert mc.prompt_cache is value

    def test_prompt_cache_non_bool_rejected(self):
        """Non-bool prompt_cache raises ValueError."""
        with pytest.raises(ValueError, match="prompt_cache"):
            ModelConfig.from_entry({"hf_path": "org/model", "prompt_cache": "no"})

    def test_prompt_cache_round_trip(self):
        """``prompt_cache`` survives to_entry → from_entry."""
        mc = ModelConfig(hf_path="org/model", prompt_cache=False)
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["prompt_cache"] is False
        round_trip = ModelConfig.from_entry(entry)
        assert round_trip.prompt_cache is False

    def test_batching_default_none(self):
        """``batching`` defaults to None (global APPLERUM_BATCHING applies)."""
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.batching is None

    @pytest.mark.parametrize("value", [True, False])
    def test_batching_parsed(self, value):
        """``batching`` parses bool from a dict entry."""
        mc = ModelConfig.from_entry({"hf_path": "org/model", "batching": value})
        assert mc.batching is value

    def test_batching_non_bool_rejected(self):
        """Non-bool batching raises ValueError."""
        with pytest.raises(ValueError, match="batching"):
            ModelConfig.from_entry({"hf_path": "org/model", "batching": "on"})

    def test_batching_round_trip(self):
        """``batching`` survives to_entry → from_entry."""
        mc = ModelConfig(hf_path="org/model", batching=True)
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["batching"] is True
        round_trip = ModelConfig.from_entry(entry)
        assert round_trip.batching is True

    def test_batching_compacts_when_none(self):
        """A model with only batching=None still serializes to a string."""
        mc = ModelConfig(hf_path="org/model")
        assert mc.to_entry() == "org/model"

    def test_moe_gate_up_fusion_default_none(self):
        """Unset means the global APPLERUM_MOE_GATE_UP_FUSION applies."""
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.moe_gate_up_fusion is None

    @pytest.mark.parametrize("value", [True, False])
    def test_moe_gate_up_fusion_parsed(self, value):
        mc = ModelConfig.from_entry(
            {"hf_path": "org/model", "moe_gate_up_fusion": value}
        )
        assert mc.moe_gate_up_fusion is value

    def test_moe_gate_up_fusion_non_bool_rejected(self):
        with pytest.raises(ValueError, match="moe_gate_up_fusion"):
            ModelConfig.from_entry(
                {"hf_path": "org/model", "moe_gate_up_fusion": "off"}
            )

    def test_moe_gate_up_fusion_round_trip(self):
        mc = ModelConfig(hf_path="org/model", moe_gate_up_fusion=False)
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["moe_gate_up_fusion"] is False
        assert ModelConfig.from_entry(entry).moe_gate_up_fusion is False

    @pytest.mark.parametrize("global_value", [True, False])
    def test_resolved_moe_gate_up_fusion_falls_back_to_global(
        self, monkeypatch, global_value
    ):
        from applerum.config import settings as _settings

        monkeypatch.setattr(_settings, "moe_gate_up_fusion", global_value)
        mc = ModelConfig(hf_path="org/model")
        assert mc.resolved_moe_gate_up_fusion() is global_value

    @pytest.mark.parametrize("value", [True, False])
    def test_resolved_moe_gate_up_fusion_per_model_overrides_global(
        self, monkeypatch, value
    ):
        from applerum.config import settings as _settings

        monkeypatch.setattr(_settings, "moe_gate_up_fusion", not value)
        mc = ModelConfig(hf_path="org/model", moe_gate_up_fusion=value)
        assert mc.resolved_moe_gate_up_fusion() is value

    def test_text_only_default_none(self):
        assert ModelConfig.from_entry({"hf_path": "org/model"}).text_only is None

    @pytest.mark.parametrize("value", [True, False])
    def test_text_only_parsed(self, value):
        mc = ModelConfig.from_entry({"hf_path": "org/model", "text_only": value})
        assert mc.text_only is value

    def test_text_only_non_bool_rejected(self):
        with pytest.raises(ValueError, match="text_only"):
            ModelConfig.from_entry({"hf_path": "org/model", "text_only": "yes"})

    def test_text_only_round_trip(self):
        mc = ModelConfig(hf_path="org/model", text_only=True)
        entry = mc.to_entry()
        assert isinstance(entry, dict) and entry["text_only"] is True
        assert ModelConfig.from_entry(entry).text_only is True

    def test_batch_sizes_default_none(self):
        """The per-model batch-size knobs default to None (globals apply)."""
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.batch_completion_size is None
        assert mc.batch_prefill_size is None
        assert mc.batch_prefill_step is None

    @pytest.mark.parametrize(
        "key", ["batch_completion_size", "batch_prefill_size", "batch_prefill_step"]
    )
    def test_batch_sizes_parsed(self, key):
        """The batch-size knobs parse a positive int from a dict entry."""
        mc = ModelConfig.from_entry({"hf_path": "org/model", key: 16})
        assert getattr(mc, key) == 16

    @pytest.mark.parametrize(
        "key", ["batch_completion_size", "batch_prefill_size", "batch_prefill_step"]
    )
    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, "8"])
    def test_batch_sizes_reject_non_positive_int(self, key, bad):
        """The batch-size knobs reject zero/negative/non-int (mirrors the
        ``Field(ge=1)`` constraint on the global settings)."""
        with pytest.raises(ValueError, match=key):
            ModelConfig.from_entry({"hf_path": "org/model", key: bad})

    def test_batch_sizes_round_trip(self):
        """The batch-size knobs survive to_entry → from_entry."""
        mc = ModelConfig(
            hf_path="org/model",
            batch_completion_size=16,
            batch_prefill_size=2,
            batch_prefill_step=1024,
        )
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["batch_completion_size"] == 16
        assert entry["batch_prefill_size"] == 2
        assert entry["batch_prefill_step"] == 1024
        round_trip = ModelConfig.from_entry(entry)
        assert round_trip.batch_completion_size == 16
        assert round_trip.batch_prefill_size == 2
        assert round_trip.batch_prefill_step == 1024

    def test_batch_fairness_quantum_default_none(self):
        mc = ModelConfig.from_entry({"hf_path": "org/model"})
        assert mc.batch_fairness_quantum is None

    @pytest.mark.parametrize("value", [0, 0.5, 2, 3.0])
    def test_batch_fairness_quantum_parsed(self, value):
        """A non-negative number (int or float) parses."""
        mc = ModelConfig.from_entry(
            {"hf_path": "org/model", "batch_fairness_quantum": value}
        )
        assert mc.batch_fairness_quantum == value

    @pytest.mark.parametrize("bad", [-0.1, -1, "2", True])
    def test_batch_fairness_quantum_rejects_invalid(self, bad):
        with pytest.raises(ValueError, match="batch_fairness_quantum"):
            ModelConfig.from_entry(
                {"hf_path": "org/model", "batch_fairness_quantum": bad}
            )

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_batch_fairness_quantum_rejects_non_finite(self, bad):
        """NaN/Infinity (json.loads accepts those literals) must be rejected:
        a non-finite quantum makes ``held >= quantum`` never true, silently
        disabling the fairness latch and starving exclusive requests."""
        with pytest.raises(ValueError, match="batch_fairness_quantum"):
            ModelConfig.from_entry(
                {"hf_path": "org/model", "batch_fairness_quantum": bad}
            )

    def test_batch_fairness_quantum_round_trip(self):
        mc = ModelConfig(hf_path="org/model", batch_fairness_quantum=2.5)
        entry = mc.to_entry()
        assert isinstance(entry, dict)
        assert entry["batch_fairness_quantum"] == 2.5
        round_trip = ModelConfig.from_entry(entry)
        assert round_trip.batch_fairness_quantum == 2.5


class TestRegistryModelConfig:
    def test_load_mixed_format(self, tmp_path, monkeypatch):
        """models.json with both string and dict entries loads correctly."""
        config = {
            "llama3:latest": "mlx-community/Llama-3.2-3B-Instruct-4bit",
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "experimental": {"flash_window_size": 10},
                "options": {"temperature": 0.3},
            },
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert isinstance(reg._mappings["llama3:latest"], ModelConfig)
        assert (
            reg._mappings["llama3:latest"].hf_path
            == "mlx-community/Llama-3.2-3B-Instruct-4bit"
        )
        assert isinstance(reg._mappings["qwen3:latest"], ModelConfig)
        assert reg._mappings["qwen3:latest"].experimental == {"flash_window_size": 10}

    def test_resolve_returns_model_config(self, tmp_path, monkeypatch):
        """resolve() returns ModelConfig instead of plain string."""
        config = {"qwen3:latest": "Qwen/Qwen3-8B-MLX"}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        result = reg.resolve("qwen3")
        assert isinstance(result, ModelConfig)
        assert result.hf_path == "Qwen/Qwen3-8B-MLX"

    def test_resolve_rich_entry_returns_config(self, tmp_path, monkeypatch):
        """resolve() returns full ModelConfig for rich entries."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "kv_cache_quant": "turboquant:4",
                "keep_alive": "30m",
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        result = reg.resolve("qwen3")
        assert result.hf_path == "Qwen/Qwen3-8B-MLX"
        assert result.kv_cache_quant == "turboquant:4"
        assert result.keep_alive == "30m"

    def test_resolve_weight_quant_entry(self, tmp_path, monkeypatch):
        """weight_quant is parsed from models.json and round-trips."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "weight_quant": "hqq:4:64",
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        result = reg.resolve("qwen3")
        assert result.weight_quant == "hqq:4:64"
        assert result.resolved_weight_quant() == "hqq:4:64"
        entry = result.to_entry()
        assert isinstance(entry, dict)
        assert entry["weight_quant"] == "hqq:4:64"
        assert "weight_quant" not in result._extra

    def test_weight_quant_invalid_rejected(self, tmp_path, monkeypatch):
        """Invalid weight_quant format is caught at parse time; entry skipped."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "weight_quant": "bogus:16",
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert "qwen3:latest" not in reg._mappings

    def test_resolve_hf_path_passthrough_returns_model_config(
        self, tmp_path, monkeypatch
    ):
        """Direct HF paths return a ModelConfig with just hf_path."""
        config_path = tmp_path / "models.json"
        config_path.write_text("{}")
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        result = reg.resolve("org/model-name")
        assert isinstance(result, ModelConfig)
        assert result.hf_path == "org/model-name"
        assert result.experimental == {}

    def test_resolve_hf_path_with_tag_in_registry(self, tmp_path, monkeypatch):
        """Direct HF path resolves rich config when stored with :latest tag."""
        config = {
            "mlx-community/DeepSeek-V3.2-4bit:latest": {
                "hf_path": "mlx-community/DeepSeek-V3.2-4bit",
                "flash_moe": True,
                "flash_moe_cache_budget_experts": 6,
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        # Request without :latest tag — must still find the rich config
        result = reg.resolve("mlx-community/DeepSeek-V3.2-4bit")
        assert result.hf_path == "mlx-community/DeepSeek-V3.2-4bit"
        assert result.resolved_flash_moe().enabled is True
        assert result.resolved_flash_moe().cache_budget_experts == 6

    def test_save_preserves_rich_config(self, tmp_path, monkeypatch):
        """Round-trip: load → save → load preserves config including promoted fields."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "experimental": {"flash_window_size": 10},
                "kv_cache_quant": "turboquant:4",
                "options": {"temperature": 0.7},
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        # Trigger save by adding a new mapping
        reg.add_mapping("new-model", "org/new-model")
        # Reload and verify rich config preserved
        reg2 = ModelRegistry()
        reg2.load()
        qwen = reg2._mappings["qwen3:latest"]
        assert qwen.experimental == {"flash_window_size": 10}
        assert qwen.kv_cache_quant == "turboquant:4"
        assert qwen.options == {"temperature": 0.7}

    def test_save_compacts_plain_models(self, tmp_path, monkeypatch):
        """Models with no overrides are saved as plain strings for readability."""
        config_path = tmp_path / "models.json"
        config_path.write_text("{}")
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        reg.add_mapping("simple", "org/simple-model")
        saved = json.loads(config_path.read_text())
        assert saved["simple:latest"] == "org/simple-model"

    def test_list_models_returns_model_configs(self, tmp_path, monkeypatch):
        """list_models() returns dict of ModelConfig values."""
        config = {
            "llama3:latest": "mlx-community/Llama-3.2-3B-Instruct-4bit",
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "experimental": {"flash_window_size": 10},
            },
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        models = reg.list_models()
        assert all(isinstance(v, ModelConfig) for v in models.values())

    def test_add_mapping_with_model_config(self, tmp_path, monkeypatch):
        """add_mapping() can accept a ModelConfig to store rich config."""
        config_path = tmp_path / "models.json"
        config_path.write_text("{}")
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        mc = ModelConfig(
            hf_path="org/model",
            experimental={"flash_window_size": 10},
            options={"temperature": 0.5},
        )
        reg.add_mapping("my-model", "org/model", model_config=mc)
        result = reg.resolve("my-model")
        assert result.experimental == {"flash_window_size": 10}
        assert result.options == {"temperature": 0.5}

    def test_alias_resolves_to_model_config(self, tmp_path, monkeypatch):
        """Aliases resolve to the full ModelConfig of their source."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "experimental": {"flash_window_size": 10},
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg._aliases_path = tmp_path / "aliases.json"
        reg.load()
        reg.add_alias("my-qwen", "qwen3")
        result = reg.resolve("my-qwen")
        assert isinstance(result, ModelConfig)
        assert result.hf_path == "Qwen/Qwen3-8B-MLX"
        assert result.experimental == {"flash_window_size": 10}

    def test_alias_stores_canonical_name(self, tmp_path, monkeypatch):
        """add_alias stores the canonical model name, not the hf_path."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "experimental": {"flash_window_size": 10},
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg._aliases_path = tmp_path / "aliases.json"
        reg.load()
        reg.add_alias("my-qwen", "qwen3")
        assert reg._aliases["my-qwen:latest"] == "qwen3:latest"

    def test_alias_deterministic_with_shared_hf_path(self, tmp_path, monkeypatch):
        """Alias to a specific model name returns that model's config, not another
        model that happens to share the same hf_path."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "options": {"temperature": 0.3},
            },
            "qwen3:8b": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "options": {"temperature": 0.9},
            },
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg._aliases_path = tmp_path / "aliases.json"
        reg.load()
        reg.add_alias("cold-qwen", "qwen3:latest")
        reg.add_alias("hot-qwen", "qwen3:8b")
        cold = reg.resolve("cold-qwen")
        hot = reg.resolve("hot-qwen")
        assert cold.options == {"temperature": 0.3}
        assert hot.options == {"temperature": 0.9}

    def test_list_models_alias_inherits_config(self, tmp_path, monkeypatch):
        """list_models returns full ModelConfig for aliases, same as resolve."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "experimental": {"flash_window_size": 10},
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg._aliases_path = tmp_path / "aliases.json"
        reg.load()
        reg.add_alias("my-qwen", "qwen3")
        models = reg.list_models()
        assert models["my-qwen:latest"].experimental == {"flash_window_size": 10}

    def test_invalid_option_key_rejected(self):
        """Unknown keys in options dict are rejected at parse time."""
        with pytest.raises(ValueError, match="Unknown option"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "options": {"tempretaure": 0.7},
                }
            )

    def test_invalid_option_value_type_rejected(self):
        """Wrong value types in options are rejected at parse time."""
        with pytest.raises(ValueError, match="temperature"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "options": {"temperature": "hot"},
                }
            )

    @pytest.mark.parametrize("value", [0, -3])
    def test_option_num_predict_out_of_range_rejected(self, value):
        """#709: models.json ``num_predict`` defaults are merged in after
        request validation, so the request-side range (>= 1, -1, -2) must be
        enforced at config-parse time."""
        with pytest.raises(ValueError, match="num_predict"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "options": {"num_predict": value},
                }
            )

    def test_option_num_predict_above_token_limit_accepted(self, monkeypatch):
        """``max_tokens_limit`` caps client-supplied lengths only; an
        operator-set per-model default above it must not drop the entry."""
        monkeypatch.setattr("applerum.config.settings.max_tokens_limit", 1000)
        cfg = ModelConfig.from_entry(
            {"hf_path": "org/model", "options": {"num_predict": 1001}}
        )
        assert cfg.options["num_predict"] == 1001

    def test_request_num_predict_above_token_limit_still_rejected(self, monkeypatch):
        from pydantic import ValidationError

        from applerum.schemas.common import ModelOptions

        monkeypatch.setattr("applerum.config.settings.max_tokens_limit", 1000)
        with pytest.raises(ValidationError, match="exceeds configured limit"):
            ModelOptions(num_predict=1001)

    @pytest.mark.parametrize(
        "options",
        [
            {"top_p": 2.0},
            {"top_k": -1},
            {"temperature": -1.0},
            {"repeat_last_n": -5},
            {"min_p": 1.5},
        ],
    )
    def test_option_out_of_range_rejected(self, options):
        """Per-model options are merged after request validation, so they get
        the same ModelOptions range checks as request options."""
        (key,) = options
        with pytest.raises(ValueError, match=key):
            ModelConfig.from_entry({"hf_path": "org/model", "options": options})

    def test_valid_option_keys_are_declared_model_options_fields(self):
        """``ModelOptions`` allows extras, which it never range-checks — every
        per-model option key must be a declared field or its bounds are
        silently skipped by ``_validate_options``."""
        from applerum.engine.registry import VALID_OPTION_KEYS
        from applerum.schemas.common import ModelOptions

        assert VALID_OPTION_KEYS <= set(ModelOptions.model_fields)

    @pytest.mark.parametrize("value", [-2, -1, 1, 128])
    def test_option_num_predict_valid_values_accepted(self, value):
        cfg = ModelConfig.from_entry(
            {"hf_path": "org/model", "options": {"num_predict": value}}
        )
        assert cfg.options["num_predict"] == value

    def test_option_num_predict_zero_rejected_on_direct_construction(self):
        """#709: direct construction (e.g. ``add_mapping(model_config=...)``)
        bypasses ``from_entry``, so ``__post_init__`` validates options too —
        otherwise 0 reaches the engine and the persisted entry is dropped
        on the next ``load()``."""
        with pytest.raises(ValueError, match="num_predict"):
            ModelConfig(hf_path="org/model", options={"num_predict": 0})

    def test_invalid_hf_path_in_dict_rejected(self):
        """Invalid hf_path in dict entry is rejected at parse time."""
        with pytest.raises(ValueError, match="owner/repo"):
            ModelConfig.from_entry(
                {
                    "hf_path": "no-slash-here",
                }
            )

    def test_invalid_keep_alive_format_rejected(self):
        """Invalid keep_alive format is rejected at parse time."""
        with pytest.raises(ValueError, match="keep_alive"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "keep_alive": "30x",
                }
            )

    def test_valid_keep_alive_formats_accepted(self):
        """Valid keep_alive formats are accepted."""
        for val in ["5m", "1h", "300s", "0", "-1"]:
            mc = ModelConfig.from_entry({"hf_path": "org/model", "keep_alive": val})
            assert mc.keep_alive == val

    def test_invalid_experimental_value_rejected(self):
        """Invalid experimental values (e.g. negative threshold) are rejected."""
        with pytest.raises(ValueError, match="experimental"):
            ModelConfig.from_entry(
                {
                    "hf_path": "org/model",
                    "experimental": {"flash_window_size": -1},
                }
            )

    def test_add_mapping_hf_path_mismatch_rejected(self, tmp_path, monkeypatch):
        """add_mapping rejects model_config with mismatched hf_path."""
        config_path = tmp_path / "models.json"
        config_path.write_text("{}")
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        mc = ModelConfig(hf_path="org/other-model")
        with pytest.raises(ValueError, match="mismatch"):
            reg.add_mapping("my-model", "org/model", model_config=mc)

    # ------------------------------------------------------------------
    # Review round 4 — fixes for remaining PR comments
    # ------------------------------------------------------------------

    def test_bare_numeric_keep_alive_accepted(self):
        """Bare numeric string like '1800' should be accepted as seconds."""
        mc = ModelConfig.from_entry({"hf_path": "org/model", "keep_alive": "1800"})
        assert mc.keep_alive == "1800"

    def test_integer_keep_alive_coerced_to_string(self):
        """Integer keep_alive from JSON should be coerced to string."""
        mc = ModelConfig.from_entry({"hf_path": "org/model", "keep_alive": 1800})
        assert mc.keep_alive == "1800"
        assert isinstance(mc.keep_alive, str)

    def test_string_entry_validates_hf_path(self):
        """String entries in models.json must be valid HF paths."""
        with pytest.raises(ValueError, match="owner/repo"):
            ModelConfig.from_entry("no-slash-here")

    def test_bad_entry_skipped_during_load(self, tmp_path, monkeypatch):
        """A single bad entry should not crash the entire registry load."""
        config = {
            "good-model:latest": "Qwen/Qwen3-8B-MLX",
            "bad-model:latest": {"missing_hf_path": True},
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert "good-model:latest" in reg._mappings
        assert "bad-model:latest" not in reg._mappings

    def test_resolve_hf_path_key_with_config(self, tmp_path, monkeypatch):
        """HF path used as a key in models.json should return its full config."""
        config = {
            "Qwen/Qwen3-8B": {
                "hf_path": "Qwen/Qwen3-8B",
                "options": {"temperature": 0.5},
            },
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        mc = reg.resolve("Qwen/Qwen3-8B")
        assert mc is not None
        assert mc.options == {"temperature": 0.5}

    def test_list_models_alias_priority_matches_resolve(self, tmp_path, monkeypatch):
        """list_models() should use alias-first priority, matching resolve()."""
        config = {
            "my-model:latest": "org/model-a",
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        # Add an alias "my-model:latest" → some other model
        reg._mappings["other:latest"] = ModelConfig(hf_path="org/model-b")
        reg._aliases["my-model:latest"] = "other:latest"
        # resolve() checks aliases first → should get model-b
        resolved = reg.resolve("my-model:latest")
        assert resolved.hf_path == "org/model-b"
        # list_models() should agree
        listed = reg.list_models()
        assert listed["my-model:latest"].hf_path == "org/model-b"

    def test_alias_of_alias_preserves_config(self, tmp_path, monkeypatch):
        """Alias-of-alias should preserve per-model config from the source."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "options": {"temperature": 0.7},
            },
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        reg._aliases_path = tmp_path / "aliases.json"
        # First alias: my-qwen → qwen3
        reg.add_alias("my-qwen", "qwen3")
        # Second alias: q3 → my-qwen (alias-of-alias)
        reg.add_alias("q3", "my-qwen")
        # q3 should resolve to full config with options
        mc = reg.resolve("q3")
        assert mc is not None
        assert mc.hf_path == "Qwen/Qwen3-8B-MLX"
        assert mc.options == {"temperature": 0.7}

    # ------------------------------------------------------------------
    # Review round 5 — bool rejection, bare int keep_alive at runtime
    # ------------------------------------------------------------------

    def test_boolean_option_value_rejected(self):
        """Boolean values should be rejected for int/float options."""
        with pytest.raises(ValueError, match="top_k"):
            ModelConfig.from_entry({"hf_path": "org/model", "options": {"top_k": True}})

    def test_boolean_seed_rejected(self):
        """Boolean seed should be rejected (bool is subclass of int)."""
        with pytest.raises(ValueError, match="seed"):
            ModelConfig.from_entry({"hf_path": "org/model", "options": {"seed": False}})

    def test_add_mapping_without_config_preserves_existing(self, tmp_path, monkeypatch):
        """add_mapping with model_config=None should not erase existing rich config."""
        config = {
            "qwen3:latest": {
                "hf_path": "Qwen/Qwen3-8B-MLX",
                "experimental": {"flash_window_size": 10},
                "options": {"temperature": 0.7},
                "keep_alive": "30m",
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        # Call add_mapping without model_config (as store.py pull does)
        reg.add_mapping("qwen3", "Qwen/Qwen3-8B-MLX")
        # Rich config should be preserved
        mc = reg._mappings["qwen3:latest"]
        assert mc.experimental == {"flash_window_size": 10}
        assert mc.options == {"temperature": 0.7}
        assert mc.keep_alive == "30m"

    def test_unrecognized_entries_survive_save(self, tmp_path, monkeypatch):
        """Entries that fail parsing should be preserved on disk through saves."""
        config = {
            "good:latest": "Qwen/Qwen3-8B-MLX",
            "future-format:latest": {"hf_path": "org/model", "new_field": "value"},
            "broken:latest": {"weird": True},  # no hf_path — fails from_entry
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert "broken:latest" in reg._raw_unrecognized
        # Trigger a save
        reg.add_mapping("new-model", "org/new-model")
        # The broken entry is on disk, so re-reading preserves it
        saved = json.loads(config_path.read_text())
        assert "broken:latest" in saved
        assert saved["broken:latest"] == {"weird": True}


class TestCorruptedJsonFiles:
    """Regression tests for corrupted JSON config files.

    ``models.json`` is treated as authoritative user state: a corrupt file
    is a startup-blocking error (refusing to silently clobber it later),
    while ``aliases.json`` is rebuildable and tolerates a warn-and-skip.
    """

    def test_load_corrupted_models_json_raises(self, tmp_path, monkeypatch):
        """Corrupted models.json must raise — never silently clear the file."""
        config_path = tmp_path / "models.json"
        config_path.write_text("{invalid json content!!!")
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        with pytest.raises(ModelsConfigError, match="Could not parse"):
            reg.load()
        # On-disk contents must be untouched.
        assert config_path.read_text() == "{invalid json content!!!"

    def test_load_non_object_models_json_raises(self, tmp_path, monkeypatch):
        """models.json that isn't a JSON object must raise without clobbering."""
        config_path = tmp_path / "models.json"
        config_path.write_text("[1, 2, 3]")
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        with pytest.raises(ModelsConfigError, match="JSON object"):
            reg.load()
        assert config_path.read_text() == "[1, 2, 3]"

    def test_load_corrupted_aliases_json(self, tmp_path, monkeypatch):
        """Corrupted aliases.json should log a warning, not crash."""
        config_path = tmp_path / "models.json"
        config_path.write_text("{}")
        aliases_path = tmp_path / "aliases.json"
        aliases_path.write_text("not valid json [[[")
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert reg._aliases == {}

    def test_load_non_dict_aliases_json_ignored(self, tmp_path, monkeypatch):
        """Valid-JSON-but-non-dict aliases.json must not be assigned raw.

        A list of names is valid JSON, so ``json.load`` succeeds — but the
        old code assigned it straight to ``self._aliases``, so ``resolve()``
        would raise ``TypeError`` (``self._aliases[normalized]`` on a list)
        on the *next request*, a 500 instead of a startup warning (#635).
        """
        config_path = tmp_path / "models.json"
        config_path.write_text("{}")
        aliases_path = tmp_path / "aliases.json"
        aliases_path.write_text('["foo", "bar"]')
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        assert reg._aliases == {}
        # resolve() must not raise TypeError for a plain name lookup.
        assert reg.resolve("foo") is None

    def test_load_unreadable_aliases_json_ignored(self, tmp_path, monkeypatch):
        """An OSError reading aliases.json must warn-and-skip, not propagate.

        aliases.json is rebuildable, so a permissions error should degrade to
        an empty alias table rather than a raw traceback out of ``load()``
        (#635).
        """
        config_path = tmp_path / "models.json"
        config_path.write_text("{}")
        aliases_path = tmp_path / "aliases.json"
        aliases_path.write_text('{"a:latest": "b:latest"}')
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()

        real_open = open

        def _raise_on_aliases(path, *args, **kwargs):
            if str(path) == str(aliases_path):
                raise PermissionError("denied")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _raise_on_aliases)
        reg.load()  # must not raise
        assert reg._aliases == {}


class TestExtraKeysPreserved:
    """Unknown JSON keys in model config dicts must survive round-trips."""

    def test_extra_keys_preserved_on_round_trip(self, tmp_path, monkeypatch):
        """Extra keys like num_ctx should survive load → save → reload."""
        config = {
            "mymodel:latest": {
                "hf_path": "org/my-model",
                "num_ctx": 8192,
                "system_prompt": "You are helpful",
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        # Trigger save by adding a new mapping
        reg.add_mapping("other-model", "org/other-model")
        # Reload and verify extra keys survived
        saved = json.loads(config_path.read_text())
        entry = saved["mymodel:latest"]
        assert isinstance(entry, dict)
        assert entry["hf_path"] == "org/my-model"
        assert entry["num_ctx"] == 8192
        assert entry["system_prompt"] == "You are helpful"

    def test_extra_keys_preserved_when_hf_path_changes(self, tmp_path, monkeypatch):
        """Extra keys must survive when add_mapping re-points to a new hf_path."""
        config = {
            "mymodel:latest": {
                "hf_path": "org/my-model-4bit",
                "num_ctx": 8192,
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        # Re-point to a different quantization (no model_config supplied)
        reg.add_mapping("mymodel", "org/my-model-8bit")
        saved = json.loads(config_path.read_text())
        entry = saved["mymodel:latest"]
        assert isinstance(entry, dict)
        assert entry["hf_path"] == "org/my-model-8bit"
        assert entry["num_ctx"] == 8192

    def test_extra_keys_preserved_when_model_config_provided(
        self, tmp_path, monkeypatch
    ):
        """_extra keys must survive when add_mapping is called with explicit model_config."""
        config = {
            "mymodel:latest": {
                "hf_path": "org/my-model",
                "num_ctx": 8192,
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        mc = ModelConfig(hf_path="org/my-model", keep_alive="30m")
        reg.add_mapping("mymodel", "org/my-model", model_config=mc)

        saved = json.loads(config_path.read_text())
        entry = saved["mymodel:latest"]
        assert isinstance(entry, dict)
        assert entry["num_ctx"] == 8192
        assert entry["keep_alive"] == "30m"

    def test_extra_keys_prevent_string_compaction(self, tmp_path, monkeypatch):
        """A dict entry with hf_path + extra keys must not compact to a string."""
        config = {
            "mymodel:latest": {
                "hf_path": "org/my-model",
                "custom_flag": True,
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()
        reg.add_mapping("trigger", "org/trigger-model")
        saved = json.loads(config_path.read_text())
        # Must remain a dict, not be compacted to "org/my-model"
        assert isinstance(saved["mymodel:latest"], dict)
        assert saved["mymodel:latest"]["custom_flag"] is True


class TestDiskMergeOnSave:
    """_save_mappings() must re-read disk and merge, not blindly overwrite."""

    def test_save_preserves_entries_added_to_disk_externally(
        self, tmp_path, monkeypatch
    ):
        """Entries added to models.json while server is running must survive."""
        config = {"modelA:latest": "org/model-a", "modelB:latest": "org/model-b"}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        # Simulate user editing the file externally
        disk = json.loads(config_path.read_text())
        disk["modelC:latest"] = "org/model-c"
        config_path.write_text(json.dumps(disk))

        # Trigger save by adding a new mapping
        reg.add_mapping("modelD", "org/model-d")

        saved = json.loads(config_path.read_text())
        assert saved["modelA:latest"] == "org/model-a"
        assert saved["modelB:latest"] == "org/model-b"
        assert saved["modelC:latest"] == "org/model-c"
        assert saved["modelD:latest"] == "org/model-d"

    def test_save_merges_disk_extras_for_dirty_keys(self, tmp_path, monkeypatch):
        """Extra keys added on disk for a server-touched model must survive."""
        config = {"mymodel:latest": {"hf_path": "org/my-model"}}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        # User externally adds extra keys to the same model
        disk = {
            "mymodel:latest": {
                "hf_path": "org/my-model",
                "num_ctx": 8192,
            }
        }
        config_path.write_text(json.dumps(disk))

        # Server touches the same model (e.g. auto-registration with keep_alive)
        mc = ModelConfig(hf_path="org/my-model", keep_alive="10m")
        reg.add_mapping("mymodel", "org/my-model", model_config=mc)

        saved = json.loads(config_path.read_text())
        entry = saved["mymodel:latest"]
        assert isinstance(entry, dict)
        assert entry["hf_path"] == "org/my-model"
        assert entry["keep_alive"] == "10m"
        # User's externally-added extra key must survive
        assert entry["num_ctx"] == 8192

    def test_save_preserves_externally_modified_extra_keys(self, tmp_path, monkeypatch):
        """External edits to existing extra keys must be picked up from disk."""
        config = {
            "mymodel:latest": {
                "hf_path": "org/my-model",
                "num_ctx": 4096,
            }
        }
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        # User externally changes num_ctx
        disk = {
            "mymodel:latest": {
                "hf_path": "org/my-model",
                "num_ctx": 8192,
            }
        }
        config_path.write_text(json.dumps(disk))

        # Server touches the same model
        mc = ModelConfig(hf_path="org/my-model", keep_alive="5m")
        reg.add_mapping("mymodel", "org/my-model", model_config=mc)

        saved = json.loads(config_path.read_text())
        entry = saved["mymodel:latest"]
        assert entry["keep_alive"] == "5m"
        # Disk value (8192) must win over load-time snapshot (4096)
        assert entry["num_ctx"] == 8192

    def test_save_preserves_disk_config_modifications(self, tmp_path, monkeypatch):
        """Config edits made on disk while server runs must not be overwritten."""
        config = {"mymodel:latest": "org/my-model"}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        # User edits the file to add rich config
        disk = {
            "mymodel:latest": {
                "hf_path": "org/my-model",
                "options": {"temperature": 0.5},
            }
        }
        config_path.write_text(json.dumps(disk))

        # Trigger save (mymodel was not modified in-memory)
        reg.add_mapping("other", "org/other-model")

        saved = json.loads(config_path.read_text())
        # Disk edit should be preserved since we didn't touch mymodel in-memory
        assert isinstance(saved["mymodel:latest"], dict)
        assert saved["mymodel:latest"]["options"] == {"temperature": 0.5}

    def test_remove_deletes_from_disk(self, tmp_path, monkeypatch):
        """remove() should delete entries even if they were re-added to disk."""
        config = {"modelA:latest": "org/model-a", "modelB:latest": "org/model-b"}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg._aliases_path = tmp_path / "aliases.json"
        reg.load()

        reg.remove("modelA")

        saved = json.loads(config_path.read_text())
        assert "modelA:latest" not in saved
        assert saved["modelB:latest"] == "org/model-b"

    def test_save_with_missing_file(self, tmp_path, monkeypatch):
        """If models.json is deleted while running, full in-memory state is restored."""
        config = {"modelA:latest": "org/model-a"}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        # Delete the file
        config_path.unlink()

        # Add a new mapping — should recreate the file with all entries
        reg.add_mapping("modelB", "org/model-b")

        saved = json.loads(config_path.read_text())
        assert saved["modelB:latest"] == "org/model-b"
        # When the file is missing, all in-memory entries are written to
        # prevent silent data loss.
        assert saved["modelA:latest"] == "org/model-a"

    def test_save_with_corrupt_file_refuses_to_clobber(self, tmp_path, monkeypatch):
        """If models.json is corrupted mid-run, the save must refuse to clobber."""
        config = {"modelA:latest": "org/model-a"}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg.load()

        # External corruption after load — e.g. user editing the file.
        corrupt = "{broken json!!!"
        config_path.write_text(corrupt)

        with pytest.raises(ModelsConfigError, match="unreadable"):
            reg.add_mapping("modelB", "org/model-b")

        # File contents must be untouched.
        assert config_path.read_text() == corrupt

    def test_save_with_externally_emptied_file(self, tmp_path, monkeypatch):
        """An intentionally emptied {} file should not restore in-memory entries."""
        config = {"modelA:latest": "org/model-a", "modelB:latest": "org/model-b"}
        config_path = tmp_path / "models.json"
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(
            "applerum.engine.registry.settings.models_config", config_path
        )
        reg = ModelRegistry()
        reg._aliases_path = tmp_path / "aliases.json"
        reg.load()

        # User externally clears the file
        config_path.write_text("{}")

        # Add a new model
        reg.add_mapping("modelC", "org/model-c")

        saved = json.loads(config_path.read_text())
        # Only the new model should be present — the user intentionally
        # emptied the file, so old entries must not be restored.
        assert saved["modelC:latest"] == "org/model-c"
        assert "modelA:latest" not in saved
        assert "modelB:latest" not in saved


class TestFlashPrefetchSpeculativePromotionRegistry:
    def test_promoted_keys_in_experimental_raise(self):
        import pytest
        from applerum.engine.registry import ModelConfig

        for key in (
            "flash_prefetch",
            "flash_speculative",
            "flash_speculative_draft_model",
            "flash_speculative_tokens",
        ):
            with pytest.raises(ValueError, match="promoted out of 'experimental'"):
                ModelConfig.from_entry(
                    {
                        "hf_path": "Qwen/Qwen3-8B",
                        "experimental": {
                            key: True
                            if key in ("flash_prefetch", "flash_speculative")
                            else ("x" if "draft" in key else 4)
                        },
                    }
                )

    def test_prefetch_tuning_keys_still_allowed_in_experimental(self):
        from applerum.engine.registry import ModelConfig

        mc = ModelConfig.from_entry(
            {
                "hf_path": "Qwen/Qwen3-8B",
                "experimental": {"flash_prefetch_io_threads": 8},
            }
        )
        assert mc.experimental == {"flash_prefetch_io_threads": 8}

    def test_promoted_fields_top_level_resolve(self):
        from applerum.engine.registry import ModelConfig

        mc = ModelConfig.from_entry(
            {
                "hf_path": "Qwen/Qwen3-8B",
                "flash_prefetch": True,
                "flash_speculative": True,
                "flash_speculative_draft_model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
                "flash_speculative_tokens": 5,
            }
        )
        rf = mc.resolved_flash()
        assert rf.prefetch is True
        assert rf.flash_speculative is True
        assert (
            rf.flash_speculative_draft_model
            == "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
        )
        assert rf.flash_speculative_tokens == 5

    def test_to_entry_round_trips_promoted_fields(self):
        from applerum.engine.registry import ModelConfig

        entry = {
            "hf_path": "Qwen/Qwen3-8B",
            "flash_speculative": True,
            "flash_speculative_draft_model": "d/m",
            "flash_speculative_tokens": 3,
            "flash_prefetch": True,
        }
        assert ModelConfig.from_entry(entry).to_entry() == entry

    def test_flash_speculative_tokens_rejects_bool(self):
        import pytest
        from applerum.engine.registry import ModelConfig

        with pytest.raises(ValueError, match="flash_speculative_tokens"):
            ModelConfig(hf_path="Qwen/Qwen3-8B", flash_speculative_tokens=True)

    def test_flash_speculative_tokens_rejects_nonpositive(self):
        import pytest
        from applerum.engine.registry import ModelConfig

        with pytest.raises(ValueError, match="flash_speculative_tokens"):
            ModelConfig(hf_path="Qwen/Qwen3-8B", flash_speculative_tokens=0)

    def test_flash_speculative_draft_model_strips_whitespace(self):
        """ModelConfig.__post_init__ must store the stripped value, not the original."""
        from applerum.engine.registry import ModelConfig

        mc = ModelConfig(
            hf_path="Qwen/Qwen3-8B",
            flash_speculative_draft_model="  org/model  ",
        )
        assert mc.flash_speculative_draft_model == "org/model"

    def test_flash_speculative_draft_model_from_entry_strips_whitespace(self):
        """from_entry round-trip preserves the stripped value."""
        from applerum.engine.registry import ModelConfig

        mc = ModelConfig.from_entry(
            {
                "hf_path": "Qwen/Qwen3-8B",
                "flash_speculative_draft_model": "  org/model  ",
            }
        )
        assert mc.flash_speculative_draft_model == "org/model"


class TestModelConfigSystem:
    """Per-model default system prompt (Modelfile SYSTEM, #760)."""

    def test_default_none(self):
        assert ModelConfig.from_entry({"hf_path": "org/model"}).system is None

    def test_round_trip(self):
        mc = ModelConfig(hf_path="org/model", system="Be terse.")
        entry = mc.to_entry()
        assert entry["system"] == "Be terse."
        assert ModelConfig.from_entry(entry).system == "Be terse."

    def test_non_str_rejected(self):
        with pytest.raises(ValueError, match="system"):
            ModelConfig.from_entry({"hf_path": "org/model", "system": 3})


class TestPromoteAliasesSaveOrder:
    """#760 follow-up: promote_aliases_of persists models.json before
    aliases.json, so a failed second write can't orphan the names."""

    def test_mappings_saved_before_aliases(self, registry):
        from unittest.mock import patch

        registry.add_alias("a", "qwen3")
        calls: list[str] = []
        with (
            patch.object(
                registry, "_save_mappings", side_effect=lambda: calls.append("m")
            ),
            patch.object(
                registry, "_save_aliases", side_effect=lambda: calls.append("a")
            ),
        ):
            assert registry.promote_aliases_of("qwen3") == ["a:latest"]
        assert calls == ["m", "a"]

    def test_failed_alias_save_restores_aliases_and_raises(self, registry):
        from unittest.mock import patch

        registry.add_alias("a", "qwen3")
        with (
            patch.object(registry, "_save_mappings"),
            patch.object(registry, "_save_aliases", side_effect=OSError("disk")),
        ):
            with pytest.raises(OSError):
                registry.promote_aliases_of("qwen3")
        # Memory matches the unchanged aliases.json: still an alias of qwen3.
        assert registry._aliases["a:latest"] == "qwen3:latest"

    def test_failed_mappings_save_undoes_promotion(self, registry):
        from unittest.mock import patch

        registry.add_alias("a", "qwen3")
        with patch.object(registry, "_save_mappings", side_effect=OSError("disk")):
            with pytest.raises(OSError):
                registry.promote_aliases_of("qwen3")
        assert registry._aliases["a:latest"] == "qwen3:latest"
        assert "a:latest" not in registry._mappings
        assert "a:latest" not in registry._dirty_keys
        # A retry still finds the alias to promote.
        assert registry.promote_aliases_of("qwen3") == ["a:latest"]
