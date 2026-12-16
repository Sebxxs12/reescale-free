"""Unit tests for TOML configuration and profile precedence."""

from pathlib import Path

import pytest

from reescale_free.config.profiles import ConfigError, load_config, resolve_settings

pytestmark = pytest.mark.unit


def test_named_profile_is_loaded() -> None:
    settings = resolve_settings({}, profile="fast")

    assert settings.engine == "lanczos"
    assert settings.target_height == 720
    assert settings.codec == "libx264"
    assert settings.crf == 24


def test_cli_overrides_profile(tmp_path: Path) -> None:
    config = tmp_path / "reescale_free.toml"
    config.write_text(
        """
[defaults]
target_height = 900
crf = 27

[profiles.quality]
target_height = 1080
crf = 16
""",
        encoding="utf-8",
    )

    settings = resolve_settings(
        {"target_height": 720, "crf": 22},
        config_path=config,
        profile="quality",
    )

    assert settings.target_height == 720
    assert settings.crf == 22


def test_profile_overrides_config_defaults(tmp_path: Path) -> None:
    config = tmp_path / "reescale_free.toml"
    config.write_text(
        """
[defaults]
engine = "lanczos"
target_height = 720

[profiles.quality]
engine = "realesrgan"
target_height = 1080
scale = 4
""",
        encoding="utf-8",
    )

    settings = resolve_settings({}, config_path=config, profile="quality")

    assert settings.engine == "realesrgan"
    assert settings.target_height == 1080
    assert settings.scale == 4


def test_missing_config_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        resolve_settings({}, config_path=tmp_path / "missing.toml")


def test_unknown_profile_is_reported(tmp_path: Path) -> None:
    config = tmp_path / "reescale_free.toml"
    config.write_text("[defaults]\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="unknown profile"):
        resolve_settings({}, config_path=config, profile="unknown")


def test_load_config_reports_invalid_toml(tmp_path: Path) -> None:
    config = tmp_path / "bad.toml"
    config.write_text("[defaults\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="could not load config"):
        load_config(config)
