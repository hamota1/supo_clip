from pathlib import Path
from typing import Any
import hashlib
import re
import struct

SUPPORTED_FONT_EXTENSIONS = (".ttf", ".otf")
FONTS_DIR = Path(__file__).parent.parent / "fonts"
USER_FONTS_DIR = FONTS_DIR / "users"
TTF_NAME_ID_FONT_FAMILY = 1
TTF_NAME_ID_FONT_SUBFAMILY = 2
TTF_NAME_ID_FULL_NAME = 4
TTF_NAME_ID_POSTSCRIPT_NAME = 6


def _display_name(font_stem: str) -> str:
    return font_stem.replace("-", " ").replace("_", " ").strip().title()


def sanitize_user_id_for_path(user_id: str) -> str:
    safe_value = re.sub(r"[^A-Za-z0-9_-]", "-", user_id).strip("-")
    return safe_value or "user"


def get_user_fonts_dir(user_id: str) -> Path:
    return USER_FONTS_DIR / sanitize_user_id_for_path(user_id)


def font_content_hash(font_path: Path) -> str:
    digest = hashlib.sha256()
    with Path(font_path).open("rb") as font_file:
        for chunk in iter(lambda: font_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_font_identity(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (value or "").lower())


def font_identity(font_path: Path) -> str | None:
    """Return the internal face identity without collapsing separate weights."""
    metadata = get_font_metadata(font_path)
    postscript_name = _normalized_font_identity(metadata.get("postscript_name"))
    if postscript_name:
        return f"postscript:{postscript_name}"
    full_name = _normalized_font_identity(metadata.get("full_name"))
    if full_name:
        return f"full:{full_name}"
    family = _normalized_font_identity(metadata.get("family"))
    subfamily = _normalized_font_identity(metadata.get("subfamily"))
    if family and subfamily:
        return f"family:{family}:{subfamily}"
    return None


def font_record_for_path(font_path: Path, scope: str) -> dict[str, Any]:
    metadata = get_font_metadata(font_path)
    display_name = (
        metadata.get("full_name")
        or metadata.get("family")
        or _display_name(font_path.stem)
    )
    return {
        "name": font_path.stem,
        "display_name": display_name,
        "filename": font_path.name,
        "format": font_path.suffix.lower().lstrip("."),
        "file_path": str(font_path),
        "scope": scope,
    }


def _collect_fonts_from_dir(font_dir: Path, scope: str) -> list[dict[str, Any]]:
    if not font_dir.exists():
        return []

    fonts: list[dict[str, Any]] = []
    for extension in SUPPORTED_FONT_EXTENSIONS:
        for font_path in sorted(font_dir.glob(f"*{extension}")):
            fonts.append(font_record_for_path(font_path, scope))

    return fonts


def get_available_fonts(user_id: str | None = None) -> list[dict[str, Any]]:
    fonts: list[dict[str, Any]] = _collect_fonts_from_dir(FONTS_DIR, scope="system")

    if user_id:
        fonts.extend(_collect_fonts_from_dir(get_user_fonts_dir(user_id), scope="user"))

    unique: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_identities: set[str] = set()
    for font in sorted(
        fonts,
        key=lambda item: (
            0 if item["scope"] == "system" else 1,
            len(item["name"]),
            item["display_name"].lower(),
        ),
    ):
        font_path = Path(font["file_path"])
        try:
            content_hash = font_content_hash(font_path)
            identity = font_identity(font_path)
        except OSError:
            continue
        if content_hash in seen_hashes or (identity and identity in seen_identities):
            continue
        seen_hashes.add(content_hash)
        if identity:
            seen_identities.add(identity)
        unique.append(font)

    return sorted(unique, key=lambda font: font["display_name"].lower())


def find_duplicate_font(font_path: Path, user_id: str | None = None) -> Path | None:
    """Find the same uploaded face by bytes or its internal font identity."""
    candidate_hash = font_content_hash(font_path)
    candidate_identity = font_identity(font_path)
    search_dirs = [FONTS_DIR]
    if user_id:
        search_dirs.append(get_user_fonts_dir(user_id))
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for extension in SUPPORTED_FONT_EXTENSIONS:
            for existing in search_dir.glob(f"*{extension}"):
                if existing.resolve() == Path(font_path).resolve():
                    continue
                try:
                    if font_content_hash(existing) == candidate_hash:
                        return existing
                    if candidate_identity and font_identity(existing) == candidate_identity:
                        return existing
                except OSError:
                    continue
    return None


def find_font_path(
    font_name: str,
    user_id: str | None = None,
    allow_all_user_fonts: bool = False,
) -> Path | None:
    requested = font_name.strip()
    if not requested:
        return None

    search_dirs = [FONTS_DIR]
    if user_id:
        search_dirs.insert(0, get_user_fonts_dir(user_id))

    for search_dir in search_dirs:
        exact_file = search_dir / requested
        if (
            exact_file.exists()
            and exact_file.suffix.lower() in SUPPORTED_FONT_EXTENSIONS
        ):
            return exact_file

        for extension in SUPPORTED_FONT_EXTENSIONS:
            candidate = search_dir / f"{requested}{extension}"
            if candidate.exists():
                return candidate

    normalized_requested = re.sub(r"[^a-z0-9]", "", requested.lower())
    for font in get_available_fonts(user_id):
        normalized_name = re.sub(r"[^a-z0-9]", "", font["name"].lower())
        if normalized_requested == normalized_name:
            return Path(font["file_path"])

    if allow_all_user_fonts:
        for font_path in USER_FONTS_DIR.glob(f"**/{requested}.*"):
            if font_path.suffix.lower() in SUPPORTED_FONT_EXTENSIONS:
                return font_path

    return None


def _decode_ttf_name(raw_value: bytes, platform_id: int) -> str:
    encodings = ["utf-16-be"] if platform_id in {0, 3} else ["mac_roman", "utf-8"]
    for encoding in encodings:
        try:
            decoded = raw_value.decode(encoding).strip("\x00").strip()
        except UnicodeDecodeError:
            continue
        if decoded:
            return decoded
    return ""


def _read_ttf_names(font_path: Path) -> dict[int, list[str]]:
    try:
        data = Path(font_path).read_bytes()
        if len(data) < 12:
            return {}

        num_tables = struct.unpack_from(">H", data, 4)[0]
        name_table_offset = None
        name_table_length = None
        table_record_offset = 12
        for table_index in range(num_tables):
            record_offset = table_record_offset + table_index * 16
            if record_offset + 16 > len(data):
                return {}
            tag, _checksum, table_offset, table_length = struct.unpack_from(
                ">4sIII", data, record_offset
            )
            if tag == b"name":
                name_table_offset = table_offset
                name_table_length = table_length
                break

        if name_table_offset is None or name_table_length is None:
            return {}
        if name_table_offset + min(name_table_length, 6) > len(data):
            return {}

        _format_selector, record_count, string_offset = struct.unpack_from(
            ">HHH", data, name_table_offset
        )
        storage_start = name_table_offset + string_offset
        candidates: dict[int, list[str]] = {
            TTF_NAME_ID_FONT_FAMILY: [],
            TTF_NAME_ID_FONT_SUBFAMILY: [],
            TTF_NAME_ID_FULL_NAME: [],
            TTF_NAME_ID_POSTSCRIPT_NAME: [],
        }

        for record_index in range(record_count):
            record_offset = name_table_offset + 6 + record_index * 12
            if record_offset + 12 > len(data):
                break
            (
                platform_id,
                _encoding_id,
                language_id,
                name_id,
                value_length,
                value_offset,
            ) = struct.unpack_from(">HHHHHH", data, record_offset)
            if name_id not in candidates:
                continue
            value_start = storage_start + value_offset
            value_end = value_start + value_length
            if value_start < storage_start or value_end > len(data):
                continue
            decoded = _decode_ttf_name(data[value_start:value_end], platform_id)
            if not decoded:
                continue
            # Prefer English records when present, but keep every valid name as fallback.
            if language_id in {0x0409, 0x0000}:
                candidates[name_id].insert(0, decoded)
            else:
                candidates[name_id].append(decoded)

        return {
            name_id: list(dict.fromkeys(values))
            for name_id, values in candidates.items()
        }
    except Exception:
        return {}

    return {}


def get_font_metadata(font_path: Path) -> dict[str, str]:
    names = _read_ttf_names(font_path)

    def preferred(name_id: int) -> str:
        values = names.get(name_id, [])
        return min(values, key=len) if values else ""

    return {
        "family": preferred(TTF_NAME_ID_FONT_FAMILY),
        "subfamily": preferred(TTF_NAME_ID_FONT_SUBFAMILY),
        "full_name": preferred(TTF_NAME_ID_FULL_NAME),
        "postscript_name": preferred(TTF_NAME_ID_POSTSCRIPT_NAME),
    }


def get_font_family_name(font_path: Path) -> str | None:
    """Read a font's internal family name for renderers that match by metadata."""
    metadata = get_font_metadata(font_path)
    return metadata.get("family") or metadata.get("full_name") or None


def sanitize_font_stem(file_name: str) -> str:
    raw_stem = Path(file_name).stem
    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "-", raw_stem).strip("-")
    if not safe_stem:
        raise ValueError("Invalid font file name")
    return safe_stem


def build_user_font_stem(user_id: str, original_stem: str) -> str:
    safe_stem = sanitize_font_stem(original_stem)
    safe_user = sanitize_user_id_for_path(user_id)
    return f"usr-{safe_user}-{safe_stem}".lower()


def is_font_accessible(font_name: str, user_id: str) -> bool:
    return find_font_path(font_name, user_id=user_id) is not None
