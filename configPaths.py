# Saved runs use portable paths. Command-line paths are relative to the working directory.
import os
from pathlib import Path


PATH_FIELDS = ("beatmap", "output", "resume")
CONFIG_DIRECTORY = "config_directory"


def relative_path(path, directory):
    # Serialize a path using forward slashes relative to a known directory.
    try:
        return Path(os.path.relpath(Path(path).expanduser().resolve(),
                                   Path(directory).resolve())).as_posix()
    except ValueError as error:
        raise ValueError("Portable paths require the map and run directory on the same drive") from error


def resolve_config_paths(config, config_path):
    # Resolve new configs from their location, retaining legacy path semantics.
    base = config.get("path_base")
    if base not in (None, CONFIG_DIRECTORY):
        raise ValueError(f"Unsupported configuration path_base: {base!r}")
    directory = Path(config_path).resolve().parent if base else Path.cwd()
    resolved = dict(config)
    for key in PATH_FIELDS:
        if resolved.get(key) is not None:
            resolved[key] = str((directory / Path(resolved[key]).expanduser()).resolve())
    return resolved


def portable_config(config, config_path):
    # Convert runtime or legacy paths into relocatable saved configuration.
    resolved = resolve_config_paths(config, config_path)
    directory = Path(config_path).resolve().parent
    for key in PATH_FIELDS:
        if resolved.get(key) is not None:
            resolved[key] = relative_path(resolved[key], directory)
    resolved["path_base"] = CONFIG_DIRECTORY
    return resolved
