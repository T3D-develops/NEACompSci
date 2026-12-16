"""Program settings (Design 6.3 Config, 8 config.json).

Passwords are not stored. Usernames are saved; each password is read from an
environment variable at run time.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

import validation


def _default_cache_dir() -> str:
    return str(Path.home() / "BurnAnalysis" / "images")


def _default_output_dir() -> str:
    return str(Path.home() / "BurnAnalysis" / "reports")


# USGS dNBR class boundaries (Design 8).
DEFAULT_CLASS_BOUNDS = [-0.5, -0.25, -0.1, 0.1, 0.27, 0.44, 0.66, 1.3]


@dataclass
class Config:
    """Editable settings, pre-filled with defaults."""

    cloud_max: float = 20.0
    class_bounds: list[float] = field(default_factory=lambda: list(DEFAULT_CLASS_BOUNDS))
    mmu_ha: float = 0.5
    resample_order: str = "aggregate_20m"  # or "upsample_10m"
    cache_dir: str = field(default_factory=_default_cache_dir)
    cache_cap_gb: float = 100.0
    output_dir: str = field(default_factory=_default_output_dir)
    copernicus_user: str = ""  # Sentinel-2
    usgs_user: str = ""  # Landsat

    def save(self, path: str | os.PathLike = "config.json") -> None:
        """Write the settings to a JSON file."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike = "config.json") -> "Config":
        """Load settings, using defaults for anything missing."""
        if not Path(path).exists():
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {k: data[k] for k in data if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def restore_defaults(cls) -> "Config":
        """Return a fresh Config with the defaults."""
        return cls()

    def validate(self) -> None:
        """Check every setting against Design section 9."""
        self.cloud_max = validation.clean_cloud(self.cloud_max)
        self.class_bounds = validation.validate_class_bounds(self.class_bounds)
        self.mmu_ha = validation.validate_mmu(self.mmu_ha)
        if self.resample_order not in ("aggregate_20m", "upsample_10m"):
            raise validation.ValidationError(
                "Map detail must be 'aggregate_20m' (20 m) or 'upsample_10m' (10 m)."
            )
        if self.cache_cap_gb <= 0:
            raise validation.ValidationError("The storage size limit must be above 0 GB.")

    def copernicus_password(self) -> str | None:
        """Password from the environment, never stored."""
        return os.environ.get("COPERNICUS_PASSWORD")

    def usgs_password(self) -> str | None:
        """Password from the environment, never stored."""
        return os.environ.get("USGS_PASSWORD")
