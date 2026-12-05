"""Tests for flash inference integration with applerum config and ModelManager."""

from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from applerum.config import ExperimentalSettings, Settings


class TestFlashSettings:
    def test_defaults(self):
        with patch.dict("os.environ", {}, clear=False):
            # Primary knobs were promoted to Settings.
            s = Settings()
            assert s.flash is False
            assert s.flash_sparsity_threshold == 0.5
            assert s.flash_min_active_neurons == 128
            assert s.flash_max_active_neurons is None
            assert s.flash_memory_budget_fraction is None
            # Advanced tuning remains under ExperimentalSettings.
            e = ExperimentalSettings()
            assert e.flash_window_size == 5
            assert e.flash_io_threads == 32
            assert e.flash_cache_budget_neurons == 1024
            assert e.flash_predictor_rank == 128

    def test_env_override(self):
        env = {
            "APPLERUM_FLASH": "true",
            "APPLERUM_FLASH_SPARSITY_THRESHOLD": "0.3",
            "APPLERUM_FLASH_MIN_ACTIVE_NEURONS": "64",
            "APPLERUM_EXPERIMENTAL_FLASH_WINDOW_SIZE": "10",
        }
        with patch.dict("os.environ", env, clear=False):
            s = Settings()
            assert s.flash is True
            assert s.flash_sparsity_threshold == 0.3
            assert s.flash_min_active_neurons == 64
            e = ExperimentalSettings()
            assert e.flash_window_size == 10

    def test_min_greater_than_max_rejected(self):
        """Inverted neuron range at the Settings level is caught at parse time."""
        env = {
            "APPLERUM_FLASH_MIN_ACTIVE_NEURONS": "1000",
            "APPLERUM_FLASH_MAX_ACTIVE_NEURONS": "100",
        }
        with patch.dict("os.environ", env, clear=False):
            with pytest.raises(ValidationError, match="must be <="):
                Settings()

    def test_min_equals_max_accepted(self):
        """Boundary: min == max is valid (a fixed-neuron-count regime)."""
        env = {
            "APPLERUM_FLASH_MIN_ACTIVE_NEURONS": "256",
            "APPLERUM_FLASH_MAX_ACTIVE_NEURONS": "256",
        }
        with patch.dict("os.environ", env, clear=False):
            s = Settings()
            assert s.flash_min_active_neurons == 256
            assert s.flash_max_active_neurons == 256


class TestModelManagerFlashDetection:
    """These tests import ModelManager which pulls in mlx_lm → transformers.

    They may be slow on first import. Mark with slow marker if needed.
    """

    @pytest.fixture(autouse=True)
    def _import_mm(self):
        """Lazy import to avoid import-time hang when running other tests."""
        from applerum.engine.model_manager import LoadedModel, ModelManager

        self.ModelManager = ModelManager
        self.LoadedModel = LoadedModel

    def test_flash_dir_returns_none_without_store(self):
        registry = MagicMock()
        manager = self.ModelManager(registry, store=None)
        assert manager._flash_dir("some/model") is None

    def test_flash_dir_returns_none_when_not_prepared(self, tmp_path):
        registry = MagicMock()
        store = MagicMock()
        store.model_dir.return_value = store.local_path.return_value = (
            tmp_path / "model"
        )
        (tmp_path / "model").mkdir()

        manager = self.ModelManager(registry, store)
        assert manager._flash_dir("some/model") is None

    def test_flash_dir_returns_path_when_prepared(self, tmp_path):
        registry = MagicMock()
        store = MagicMock()
        model_path = tmp_path / "model"
        model_path.mkdir()
        flash_path = model_path / "flash"
        flash_path.mkdir()
        (flash_path / "flash_layout.json").write_text("{}")

        store.model_dir.return_value = store.local_path.return_value = model_path
        manager = self.ModelManager(registry, store)
        assert manager._flash_dir("some/model") == flash_path

    def test_is_flash_enabled_reads_resolved_flash_config(self):
        registry = MagicMock()
        manager = self.ModelManager(registry, store=None)

        mock_flash = MagicMock()
        mock_flash.enabled = True
        assert manager._is_flash_enabled(mock_flash) is True

    def test_loaded_model_is_flash_field(self):
        lm = self.LoadedModel(
            name="test",
            hf_path="test/model",
            model=MagicMock(),
            tokenizer=MagicMock(),
            is_flash=True,
        )
        assert lm.is_flash is True

    def test_loaded_model_is_flash_defaults_false(self):
        lm = self.LoadedModel(
            name="test",
            hf_path="test/model",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        assert lm.is_flash is False
