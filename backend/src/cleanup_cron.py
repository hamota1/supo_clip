import asyncio
import json
import os
import time
from pathlib import Path
from typing import Iterable

from sqlalchemy import text

from src.database import AsyncSessionLocal


def _resolved_paths(paths: Iterable[str | Path]) -> set[Path]:
    return {Path(path).resolve(strict=False) for path in paths}


async def get_caption_review_protected_paths() -> set[Path]:
    """Keep source videos available until their reviewed captions are rendered."""
    try:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                text(
                    """
                    SELECT caption_review_json
                    FROM tasks
                    WHERE caption_review_json IS NOT NULL
                    """
                )
            )
            protected_paths: set[Path] = set()
            for raw_payload in result.scalars():
                try:
                    payload = json.loads(raw_payload)
                    video_path = payload.get("video_path")
                    if video_path:
                        protected_paths.add(Path(video_path).resolve(strict=False))
                    for segment in payload.get("segments") or []:
                        preview_path = segment.get("preview_path")
                        if preview_path:
                            protected_paths.add(
                                Path(preview_path).resolve(strict=False)
                            )
                except (TypeError, ValueError):
                    continue
            return protected_paths
    except Exception as exc:
        print(f"Unable to load caption review protected files: {exc}")
        return set()


def cleanup_old_files(
    directory: str,
    max_age_days: int = 3,
    protected_paths: Iterable[str | Path] = (),
):
    now = time.time()
    count = 0
    size_freed = 0
    dir_path = Path(directory)
    resolved_protected_paths = _resolved_paths(protected_paths)
    
    if not dir_path.exists():
        print(f"Directory {directory} does not exist.")
        return

    for item in dir_path.rglob("*"):
        if item.is_file():
            try:
                if item.resolve(strict=False) in resolved_protected_paths:
                    print(f"Protected caption review file: {item}")
                    continue
                # Check if file is older than max_age_days
                if os.stat(item).st_mtime < now - (max_age_days * 86400):
                    size = item.stat().st_size
                    item.unlink()
                    count += 1
                    size_freed += size
                    print(f"Deleted old file: {item}")
            except Exception as e:
                print(f"Error deleting {item}: {e}")

    print(f"Cleanup complete for {directory}. Deleted {count} files. Freed {size_freed / (1024 * 1024):.2f} MB.")

if __name__ == "__main__":
    import sys
    days = 3
    if len(sys.argv) > 1:
        days = int(sys.argv[1])
        
    print(f"Running cleanup for files older than {days} days...")
    protected_paths = asyncio.run(get_caption_review_protected_paths())
    cleanup_old_files("/app/uploads", days, protected_paths)
    cleanup_old_files("/app/clips", days, protected_paths)
    cleanup_old_files("/tmp/clips", days, protected_paths)
    print("Done.")
