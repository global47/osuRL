import json
from pathlib import Path

import pytest

import configPaths
from configPaths import portable_config, relative_path, resolve_beatmap_path, resolve_config_paths


def test_moved_beatmap_resolves_by_filename_and_from_old_config(tmp_path, monkeypatch):
    project = tmp_path / "project"
    maps = project / "beatmaps"
    maps.mkdir(parents=True)
    song = maps / "song with spaces.osu"
    song.touch()
    monkeypatch.setattr(configPaths, "BEATMAP_DIR", maps)
    monkeypatch.chdir(tmp_path)

    assert resolve_beatmap_path(song.name) == song
    config_path = project / "runs" / "model" / "config.json"
    old = {"path_base": "config_directory", "beatmap": "../../song with spaces.osu"}
    assert resolve_config_paths(old, config_path)["beatmap"] == str(song)

    local = tmp_path / song.name
    local.touch()
    assert resolve_beatmap_path(song.name) == local
    missing = Path("another folder") / song.name
    assert resolve_beatmap_path(missing) == tmp_path / missing


def test_saved_run_survives_relocation_and_unrelated_working_directory(tmp_path, monkeypatch):
    original = tmp_path / "original"
    run = original / "runs" / "example"
    run.mkdir(parents=True)
    beatmap = original / "map with spaces.osu"
    beatmap.write_text("fixture")
    config_path = run / "config.json"
    config = portable_config({"beatmap": beatmap, "output": run, "seed": 42}, config_path)
    assert config["beatmap"] == "../../map with spaces.osu"
    assert config["output"] == "."
    config_path.write_text(json.dumps(config))
    moved = tmp_path / "different computer"
    original.rename(moved)
    monkeypatch.chdir(tmp_path)
    moved_config = moved / "runs" / "example" / "config.json"
    loaded = resolve_config_paths(json.loads(moved_config.read_text()), moved_config)
    assert Path(loaded["beatmap"]).read_text() == "fixture"
    assert Path(loaded["output"]) == moved_config.parent
    assert loaded["seed"] == 42


def test_cli_relative_paths_are_saved_from_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = portable_config({"beatmap": Path("fixtures/map.osu"), "output": Path("runs/new")},
                             Path("runs/new/config.json"))
    assert config["beatmap"] == "../../fixtures/map.osu"
    assert config["output"] == "."


def test_conversion_is_idempotent_and_does_not_mutate_input(tmp_path, monkeypatch):
    config_path = tmp_path / "runs/test/config.json"
    old = {"beatmap": str(tmp_path / "map.osu"), "output": str(config_path.parent)}
    saved = portable_config(old, config_path)
    assert Path(old["beatmap"]).is_absolute()
    monkeypatch.chdir(tmp_path.parent)
    assert portable_config(saved, config_path) == saved


def test_synthetic_config_preserves_null_map(tmp_path):
    saved = portable_config({"beatmap": None, "output": tmp_path}, tmp_path / "config.json")
    assert saved["beatmap"] is None
    assert resolve_config_paths(saved, tmp_path / "config.json")["beatmap"] is None


def test_legacy_absolute_and_relative_paths_keep_original_meaning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "runs/example/config.json"
    for map_path in ["map.osu", str(tmp_path / "map.osu")]:
        resolved = resolve_config_paths({"beatmap": map_path}, config_path)
        assert resolved["beatmap"] == str(tmp_path / "map.osu")


def test_unknown_path_base_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="path_base"):
        resolve_config_paths({"path_base": "unknown"}, tmp_path / "config.json")


def test_report_references_are_relative_to_report_location(tmp_path):
    report_dir = tmp_path / "reports"
    assert relative_path(tmp_path / "runs/example/model.zip", report_dir) == "../runs/example/model.zip"
