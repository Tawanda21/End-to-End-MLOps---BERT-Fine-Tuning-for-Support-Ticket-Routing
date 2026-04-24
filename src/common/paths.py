"""Path utilities for resolving data and model directories."""

from pathlib import Path


def get_project_root() -> Path:
    """Get the project root directory."""
    current = Path(__file__).resolve().parent
    # Go up from src/common/paths.py -> src -> project_root
    return current.parent.parent


def get_data_dir() -> Path:
    """Get the data directory."""
    data_dir = get_project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_dataset_path(filename: str = "tickets.csv") -> Path:
    """Get the full path to a dataset file."""
    return get_data_dir() / filename


def get_artifacts_dir() -> Path:
    """Get the artifacts directory."""
    artifacts_dir = get_project_root() / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir


def resolve_path(path_str: str) -> Path:
    """
    Resolve a path string to absolute path.
    If relative, resolves from project root.
    """
    path = Path(path_str)
    if path.is_absolute():
        return path
    return get_project_root() / path
