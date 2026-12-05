import os
from pathlib import Path


PATH_FIELDS = ("beatmap", "output", "resume")
CONFIG_DIRECTORY = "config_directory"
BEATMAP_DIR = Path(__file__).resolve().parent / "beatmaps"
DEFAULT_BEATMAP = BEATMAP_DIR / "FUNKIST - Snow fairy (TV Size) (Yumerios) [Easy].osu"


def resolve_beatmap_path(path):
    path = Path(path).expanduser()
    # Also recognize bare filenames and saved references to the former project-root maps.
    if not path.exists() and (path.parent == Path(".") or path.parent.resolve() == BEATMAP_DIR.parent):
        moved = BEATMAP_DIR / path.name
        if moved.is_file():
            return moved
    return path.resolve()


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
    resolved = dict(config)
    for key in PATH_FIELDS:
        if resolved.get(key) is not None:
            path = Path(resolved[key]).expanduser()
            if base == CONFIG_DIRECTORY:
                path = Path(config_path).resolve().parent / path
            resolved[key] = str(resolve_beatmap_path(path) if key == "beatmap" else path.resolve())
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
