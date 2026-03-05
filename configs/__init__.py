"""configs package — configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return its contents as a dict.

    Parameters
    ----------
    config_path:
        Absolute or relative path to the YAML config file.

    Returns
    -------
    dict[str, Any]
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist at ``config_path``.
    ValueError
        If the file is not valid YAML or is empty.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")

    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] | None = yaml.safe_load(fh)

    if not cfg:
        raise ValueError(f"Config file is empty or invalid YAML: {path.resolve()}")

    return cfg
