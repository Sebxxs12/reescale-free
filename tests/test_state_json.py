"""Unit tests for JSON resumable state persistence."""

from pathlib import Path

import pytest

from reescale_free.adapters.state_json import JSONStateStore, StateStoreError

pytestmark = pytest.mark.unit


def test_state_round_trip(tmp_path: Path) -> None:
    path = tmp_path / ".reescale_state.json"
    store = JSONStateStore(path)
    state = {
        "version": 1,
        "settings_hash": "abc",
        "completed_chunks": [0, 1],
    }

    store.save(state)

    assert store.load() == state
    assert path.exists()


def test_state_clear_removes_file(tmp_path: Path) -> None:
    path = tmp_path / ".reescale_state.json"
    store = JSONStateStore(path)
    store.save({"completed_chunks": []})

    store.clear()

    assert store.load() is None
    assert not path.exists()


def test_invalid_state_json_is_reported(tmp_path: Path) -> None:
    path = tmp_path / ".reescale_state.json"
    path.write_text("{bad", encoding="utf-8")

    with pytest.raises(StateStoreError, match="could not read state file"):
        JSONStateStore(path).load()


def test_non_object_state_json_is_reported(tmp_path: Path) -> None:
    path = tmp_path / ".reescale_state.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(StateStoreError, match="JSON object"):
        JSONStateStore(path).load()
