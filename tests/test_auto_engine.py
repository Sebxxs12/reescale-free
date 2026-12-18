"""Automatic engine and scale selection (the defaults that make the AI actually run)."""

from __future__ import annotations

import pytest

from fakes import FakeLocator
from reescale_free.app.engine import resolve_engine
from reescale_free.config.profiles import DEFAULT_PROFILES, ConfigError, resolve_settings
from reescale_free.domain.aspect import auto_model_scale
from reescale_free.domain.models import ENGINE_AUTO, SCALE_AUTO

pytestmark = pytest.mark.unit

BINARY = "realesrgan-ncnn-vulkan"
ENV = "REESCALE_REALESRGAN"


def resolve(requested: str, tools: dict[str, str], **kwargs: str | None):  # type: ignore[no-untyped-def]
    return resolve_engine(requested, FakeLocator(tools), binary_name=BINARY, env_var=ENV, **kwargs)


# --- auto_model_scale -------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (360, 1080, 3),  # exact fit: 360 x 3 = 1080
        (480, 1080, 3),  # 480 x 2 = 960 is short of 1080, so 3
        (540, 1080, 2),  # exact fit
        (720, 1080, 2),  # 720 x 2 = 1440 >= 1080
        (1080, 1080, 2),  # never below the smallest supported factor
        (240, 1080, 4),  # 240 x 4 = 960 still short: use the largest
        (144, 1080, 4),
    ],
)
def test_auto_model_scale(source: int, target: int, expected: int) -> None:
    assert auto_model_scale(source, target) == expected


def test_auto_model_scale_respects_supported_factors() -> None:
    assert auto_model_scale(360, 1080, supported=(4,)) == 4
    assert auto_model_scale(720, 1080, supported=(4, 2)) == 2  # order does not matter


@pytest.mark.parametrize("args", [(0, 1080), (360, 0), (-1, 1080)])
def test_auto_model_scale_rejects_bad_heights(args: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="positive"):
        auto_model_scale(*args)


def test_auto_model_scale_requires_a_supported_factor() -> None:
    with pytest.raises(ValueError, match="supported"):
        auto_model_scale(360, 1080, supported=())


# --- resolve_engine ---------------------------------------------------------


def test_auto_uses_realesrgan_when_the_binary_is_found() -> None:
    choice = resolve(ENGINE_AUTO, {BINARY: "/opt/rs/" + BINARY})
    assert choice.engine == "realesrgan"
    assert choice.realesrgan_path == "/opt/rs/" + BINARY
    assert not choice.fell_back


def test_auto_falls_back_to_lanczos_with_a_loud_warning() -> None:
    choice = resolve(ENGINE_AUTO, {})
    assert choice.engine == "lanczos"
    assert choice.fell_back
    assert choice.message.startswith("WARNING")
    assert "adds no detail" in choice.message
    assert ENV in choice.message


def test_auto_prefers_explicit_path_then_environment_over_path_lookup() -> None:
    tools = {"/explicit/rs": "/explicit/rs", "/env/rs": "/env/rs", BINARY: "/usr/bin/rs"}
    assert resolve(ENGINE_AUTO, tools, explicit_path="/explicit/rs", env_path="/env/rs").engine == (
        "realesrgan"
    )
    chosen = resolve(ENGINE_AUTO, tools, explicit_path="/explicit/rs", env_path="/env/rs")
    assert chosen.realesrgan_path == "/explicit/rs"
    assert resolve(ENGINE_AUTO, tools, env_path="/env/rs").realesrgan_path == "/env/rs"


def test_auto_falls_back_when_the_explicit_path_does_not_exist() -> None:
    choice = resolve(ENGINE_AUTO, {BINARY: "/usr/bin/rs"}, explicit_path="/typo/rs")
    assert choice.engine == "lanczos"
    assert "/typo/rs" in choice.message


def test_explicit_lanczos_never_looks_for_the_binary() -> None:
    choice = resolve("lanczos", {BINARY: "/usr/bin/rs"})
    assert choice.engine == "lanczos"
    assert not choice.fell_back
    assert choice.realesrgan_path is None


def test_explicit_realesrgan_is_kept_even_when_the_binary_is_missing() -> None:
    # The caller reports the missing binary as an error; it must not silently downgrade.
    choice = resolve("realesrgan", {})
    assert choice.engine == "realesrgan"
    assert choice.realesrgan_path is None


def test_unknown_engine_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown engine"):
        resolve("waifu", {})


# --- profiles ---------------------------------------------------------------


def test_builtin_defaults_use_auto_engine_and_scale() -> None:
    settings = resolve_settings({})
    assert settings.engine == ENGINE_AUTO
    assert settings.scale == SCALE_AUTO


@pytest.mark.parametrize("name", ["dvd-anime", "web-anime"])
def test_anime_profiles_are_automatic(name: str) -> None:
    assert DEFAULT_PROFILES[name]["engine"] == ENGINE_AUTO
    assert DEFAULT_PROFILES[name]["scale"] == SCALE_AUTO


def test_explicit_scale_still_validated() -> None:
    assert resolve_settings({"scale": 3}).scale == 3
    with pytest.raises(ConfigError, match="scale"):
        resolve_settings({"scale": 5})
