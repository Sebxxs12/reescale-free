"""Architecture tests: enforce the dependency rules from docs/ARCHITECTURE.md.

Layer rules (a layer may import only the layers listed for it):

    domain    -> domain
    ports     -> domain
    adapters  -> domain, ports
    app       -> domain, ports
    config    -> domain
    cli       -> anything (composition root)

Layers that must stay free of process/filesystem plumbing also may not import
``subprocess``, ``shutil`` or ``socket``; those belong in adapters.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PKG = "reescale_free"
SRC = Path(__file__).resolve().parents[1] / "src" / PKG

ALLOWED: dict[str, set[str]] = {
    "domain": {"domain"},
    "ports": {"domain", "ports"},
    "adapters": {"domain", "ports", "adapters"},
    "app": {"domain", "ports", "app"},
    "config": {"domain", "config"},
}
NO_PLUMBING = {"domain", "ports", "app", "config"}
PLUMBING_MODULES = {"subprocess", "shutil", "socket"}


def layer_of(path: Path) -> str:
    """Top-level folder or module name below the package (``cli`` for cli.py)."""
    first = path.relative_to(SRC).parts[0]
    return first.removesuffix(".py")


def module_parts(path: Path) -> list[str]:
    parts = [PKG, *path.relative_to(SRC).with_suffix("").parts]
    return parts[:-1] if parts[-1] == "__init__" else parts


def imported_modules(source: str, current: list[str], is_init: bool) -> Iterator[str]:
    """Yield the absolute dotted name of everything ``source`` imports."""
    package = current if is_init else current[:-1]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                yield node.module or ""
                continue
            base = package[: len(package) - (node.level - 1)]
            if node.module:
                yield ".".join([*base, node.module])
            else:
                for alias in node.names:
                    yield ".".join([*base, alias.name])


def find_violations(layer: str, imports: Iterator[str]) -> list[str]:
    allowed = ALLOWED.get(layer)
    if allowed is None:  # cli.py, __init__.py, __main__.py: unrestricted
        return []
    problems: list[str] = []
    for name in imports:
        root = name.split(".")[0]
        if layer in NO_PLUMBING and root in PLUMBING_MODULES:
            problems.append(f"{layer} must not import {name}")
        if root == PKG:
            target = name.split(".")[1] if "." in name else "<package root>"
            if target not in allowed:
                problems.append(f"{layer} must not import {name}")
    return problems


PY_FILES = sorted(SRC.rglob("*.py"))


@pytest.mark.parametrize("path", PY_FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_dependency_rules(path: Path) -> None:
    imports = imported_modules(
        path.read_text(encoding="utf-8"), module_parts(path), path.name == "__init__.py"
    )
    assert find_violations(layer_of(path), imports) == []


def test_checker_detects_violations() -> None:
    """The rule checker itself must flag bad imports (guards against a silent no-op)."""
    bad = "from ..adapters import runner\nimport subprocess\nfrom .. import cli\n"
    found = find_violations("domain", imported_modules(bad, [PKG, "domain", "x"], False))
    assert len(found) == 3


def test_checker_allows_good_imports() -> None:
    good = "from ..domain.models import JobSettings\nfrom ..ports import CommandRunner\n"
    assert find_violations("app", imported_modules(good, [PKG, "app", "x"], False)) == []


def test_all_layers_have_files() -> None:
    for layer in ALLOWED:
        assert (SRC / layer).exists() or (SRC / f"{layer}.py").exists(), layer
