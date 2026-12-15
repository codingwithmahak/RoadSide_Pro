"""Atomic backup and rollback utilities for active datasets and model bundles."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from backend.logger import get_logger

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKUP_DIR = ROOT_DIR / "backups"
logger = get_logger("roadside_pro.backup")


def create_backup(file_path: Path, keep_last: int = 5) -> Optional[Path]:
    """Create a timestamped backup copy of file_path and prune older backups."""
    if not file_path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = BACKUP_DIR / f"{file_path.stem}_{ts}{file_path.suffix}"
    shutil.copy2(file_path, dest)

    # Prune old backups for this stem
    pattern = f"{file_path.stem}_*{file_path.suffix}"
    existing = sorted(BACKUP_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in existing[keep_last:]:
        try:
            old.unlink()
        except OSError:
            pass

    logger.info("Created backup %s", dest.name)
    return dest


def list_backups(stem: str, suffix: str) -> List[Path]:
    if not BACKUP_DIR.exists():
        return []
    return sorted(BACKUP_DIR.glob(f"{stem}_*{suffix}"), key=lambda p: p.stat().st_mtime, reverse=True)


def restore_latest_backup(target_path: Path) -> bool:
    """Restore the most recent backup for target_path."""
    backups = list_backups(target_path.stem, target_path.suffix)
    if not backups:
        return False
    latest = backups[0]
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest, target_path)
    logger.warning("Restored %s from backup %s", target_path.name, latest.name)
    return True
