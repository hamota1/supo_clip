"""
Utility functions for video-related operations.
Optimized for ffmpeg, AssemblyAI integration, and high-quality output.
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Sequence
from difflib import SequenceMatcher
import logging
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import uuid
import shutil
import subprocess
import tempfile
import time
import unicodedata

import cv2

import assemblyai as aai
import httpx

from .config import get_config
from .clip_cleanup import DEFAULT_FILTERED_WORDS, clip_cleanup_enabled
from .clip_source_map import (
    normalize_source_ranges,
    save_clip_source_ranges,
)
from .caption_templates import get_template, CAPTION_TEMPLATES
from .font_registry import FONTS_DIR, find_font_path, get_font_family_name
from .smart_framing import (
    FaceSample,
    FaceTrack,
    apply_editorial_transition_variety,
    build_face_tracks,
    build_layout_timeline,
    build_stabilized_camera_path,
    coalesce_nearby_fixed_single_segments,
    filter_reliable_tracks,
    non_max_suppression,
    portrait_crop_for_box,
    reconnect_fragmented_tracks,
    split_crop_for_box,
    track_box_for_segment,
)

logger = logging.getLogger(__name__)
TRANSCRIPT_CACHE_SCHEMA_VERSION = 3
VALID_OUTPUT_FORMATS = {"vertical", "vertical_pan", "vertical_split", "original"}
CLIP_END_SENTENCE_EXTENSION_SECONDS = 3.0
CLIP_END_PADDING_SECONDS = 0.35
SENTENCE_END_RE = re.compile(r"""[.!?]["')\]}]*$""")
ARABIC_TEXT_RE = re.compile(r"[\u0600-\u06FF]")
ARABIC_LIBASS_WIDTH_SCALE = 0.53
KARAOKE_HIGHLIGHT_LAG_SECONDS = 0.14
KARAOKE_MAX_VISUAL_LAG_SECONDS = 0.30
KARAOKE_MAX_END_HOLD_SECONDS = 0.14
KARAOKE_SPACE_COVERAGE = 0.45
KARAOKE_SILENCE_NOISE_DB = -38
KARAOKE_SILENCE_MIN_SECONDS = 0.08
KARAOKE_SILENCE_MERGE_GAP_SECONDS = 0.08
KARAOKE_SPEECH_ONSET_PAD_SECONDS = 0.025
ARABIC_FONT_HINTS = (
    "arabic",
    "cairo",
    "noto",
    "amiri",
    "tajawal",
    "almarai",
    "ibmplexsansarabic",
)
_NVENC_AVAILABLE: Optional[bool] = None
_VIDEO_CODEC_CACHE: Dict[str, str] = {}
_LIBASS_WORD_CELLS_CACHE: Dict[tuple[Any, ...], List[tuple[int, int]]] = {}


def nvenc_available() -> bool:
    """Probe the real NVENC path once; encoder listing alone is not sufficient."""
    global _NVENC_AVAILABLE
    configured = os.getenv("VIDEO_ENCODER", "auto").strip().lower()
    if configured in {"cpu", "libx264", "x264"}:
        return False
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE

    probe = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.05",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    _NVENC_AVAILABLE = probe.returncode == 0
    if _NVENC_AVAILABLE:
        logger.info("NVIDIA NVENC is available; video encoding will use the GPU")
    else:
        logger.warning("NVIDIA NVENC is unavailable; falling back to libx264")
    return _NVENC_AVAILABLE


def ffmpeg_h264_encode_args(
    *,
    cpu_preset: str = "fast",
    quality: int = 20,
) -> List[str]:
    if nvenc_available():
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            os.getenv("NVENC_PRESET", "p4"),
            "-cq",
            str(quality),
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
        ]
    return [
        "-c:v",
        "libx264",
        "-preset",
        cpu_preset,
        "-crf",
        str(quality),
        "-pix_fmt",
        "yuv420p",
    ]


def ffprobe_video_codec(video_path: Path) -> str:
    """Return the primary video codec, caching the stable result per file path."""
    cache_key = str(video_path.resolve())
    cached = _VIDEO_CODEC_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    codec = result.stdout.strip().lower() if result.returncode == 0 else ""
    _VIDEO_CODEC_CACHE[cache_key] = codec
    return codec


def ffmpeg_hw_decode_input_args(video_path: Path) -> List[str]:
    """Use NVDEC for codecs supported by the Quadro path, with CPU fallback."""
    configured = os.getenv("VIDEO_DECODER", "auto").strip().lower()
    if configured in {"cpu", "software", "none", "off"}:
        return []
    if not nvenc_available():
        return []

    codec = ffprobe_video_codec(video_path)
    if codec not in {"h264", "hevc"}:
        if codec:
            logger.info(
                "Video codec %s is not enabled for NVDEC; using software decode",
                codec,
            )
        return []
    return ["-hwaccel", "cuda"]


class VideoProcessor:
    """Handles video processing operations with optimized settings."""

    def __init__(
        self,
        font_family: str = "THEBOLDFONT",
        font_size: int = 24,
        font_color: str = "#FFFFFF",
    ):
        self.font_family = font_family
        self.font_size = font_size
        self.font_color = font_color
        resolved_font = find_font_path(font_family, allow_all_user_fonts=True)
        if not resolved_font:
            resolved_font = find_font_path("TikTokSans-Regular")
        if not resolved_font:
            resolved_font = find_font_path("THEBOLDFONT")
        self.font_path = str(resolved_font) if resolved_font else ""

    def get_optimal_encoding_settings(
        self, target_quality: str = "high"
    ) -> Dict[str, Any]:
        """Get optimal encoding settings for different quality levels."""
        settings = {
            "high": {
                "codec": "libx264",
                "audio_codec": "aac",
                "audio_bitrate": "256k",
                "preset": "slow",
                "ffmpeg_params": [
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-profile:v",
                    "high",
                    "-movflags",
                    "+faststart",
                    "-sws_flags",
                    "lanczos",
                ],
            },
            "medium": {
                "codec": "libx264",
                "audio_codec": "aac",
                "bitrate": "4000k",
                "audio_bitrate": "192k",
                "preset": "fast",
                "ffmpeg_params": ["-crf", "23", "-pix_fmt", "yuv420p"],
            },
        }
        return settings.get(target_quality, settings["high"])


def _prepare_audio_for_transcription(video_path: Path) -> Path:
    """Extract a compact audio-only file before uploading to AssemblyAI."""
    audio_path = video_path.with_name(f"{video_path.stem}.assemblyai.mp3")
    if audio_path.exists() and audio_path.stat().st_size > 0:
        return audio_path

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(audio_path),
    ]
    result = run_ffmpeg_command(command, timeout=900)
    if result.returncode != 0 or not audio_path.exists() or audio_path.stat().st_size == 0:
        logger.warning(
            "Failed to extract transcription audio with ffmpeg; falling back to source video"
        )
        return video_path

    logger.info(
        "Prepared transcription audio: %s (%.2f MB)",
        audio_path,
        audio_path.stat().st_size / (1024 * 1024),
    )
    return audio_path


def _submit_and_wait_for_assemblyai_transcript(
    transcriber,
    media_path: Path,
    config_obj,
    timeout_seconds: int,
):
    """Submit a transcript job and poll with a total timeout."""
    submitted = transcriber.submit(str(media_path), config=config_obj)
    if not submitted.id:
        raise RuntimeError("AssemblyAI did not return a transcript ID")

    logger.info("AssemblyAI transcript submitted: %s", submitted.id)
    deadline = time.monotonic() + timeout_seconds
    next_log_at = 0.0

    while True:
        response = aai.api.get_transcript(
            submitted._client.http_client,  # noqa: SLF001 - AssemblyAI exposes no timeout-aware poller.
            submitted.id,
        )
        transcript = aai.Transcript.from_response(
            client=submitted._client,  # noqa: SLF001
            response=response,
        )

        if transcript.status in (
            aai.TranscriptStatus.completed,
            aai.TranscriptStatus.error,
        ):
            return transcript

        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(
                f"AssemblyAI transcript {submitted.id} did not complete within {timeout_seconds}s"
            )

        if now >= next_log_at:
            logger.info(
                "AssemblyAI transcript %s still %s",
                submitted.id,
                transcript.status,
            )
            next_log_at = now + 30

        time.sleep(aai.settings.polling_interval)


def get_video_transcript(video_path: Path, speech_model: str = "best") -> str:
    """Get transcript using AssemblyAI with word-level timing for precise subtitles."""
    logger.info(f"Getting transcript for: {video_path}")

    # Configure AssemblyAI
    runtime_config = get_config()
    aai.settings.api_key = runtime_config.assembly_ai_api_key
    aai.settings.http_timeout = runtime_config.assembly_ai_http_timeout_seconds
    transcriber = aai.Transcriber()

    # Request word-level timestamps for precise subtitle sync
    speech_models_list = ["universal-3-pro"]
    if speech_model == "nano":
        speech_models_list = ["universal-2"]

    config_obj = aai.TranscriptionConfig(
        speaker_labels=True,
        punctuate=True,
        format_text=True,
        speech_models=speech_models_list,
    )

    try:
        logger.info("Starting AssemblyAI transcription")
        transcription_media_path = _prepare_audio_for_transcription(video_path)
        transcript = None
        for attempt in range(1, 4):
            try:
                transcript = _submit_and_wait_for_assemblyai_transcript(
                    transcriber,
                    transcription_media_path,
                    config_obj,
                    runtime_config.assembly_ai_http_timeout_seconds,
                )
                break
            except (httpx.TimeoutException, TimeoutError):
                logger.warning(
                    "AssemblyAI transcription timed out on attempt %s/3",
                    attempt,
                )
                if attempt == 3:
                    raise

        if transcript is None:
            raise RuntimeError("AssemblyAI transcription did not return a transcript")

        if transcript.status == aai.TranscriptStatus.error:
            logger.error(f"AssemblyAI transcription failed: {transcript.error}")
            raise Exception(f"Transcription failed: {transcript.error}")

        formatted_lines = format_transcript_for_analysis(transcript)

        # Cache the raw transcript for subtitle generation
        cache_transcript_data(video_path, transcript)

        result = "\n".join(formatted_lines)
        logger.info(
            f"Transcript formatted: {len(formatted_lines)} segments, {len(result)} chars"
        )
        return result

    except Exception as e:
        logger.error(f"Error in transcription: {e}")
        raise


def cache_transcript_data(video_path: Path, transcript) -> None:
    """Cache AssemblyAI transcript data for subtitle generation."""
    cache_path = video_path.with_suffix(".transcript_cache.json")

    words_data = []
    if transcript.words:
        words_data = [_serialize_transcript_word(word) for word in transcript.words]

    utterances_data = []
    if getattr(transcript, "utterances", None):
        utterances_data = [
            {
                "text": utterance.text,
                "start": utterance.start,
                "end": utterance.end,
                "speaker": getattr(utterance, "speaker", None),
                "words": [
                    _serialize_transcript_word(word)
                    for word in getattr(utterance, "words", []) or []
                ],
            }
            for utterance in transcript.utterances
        ]

    cache_data = {
        "version": TRANSCRIPT_CACHE_SCHEMA_VERSION,
        "source_fingerprint": media_source_fingerprint(video_path),
        "words": words_data,
        "utterances": utterances_data,
        "text": transcript.text,
    }

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, ensure_ascii=False)

    logger.info(f"Cached {len(words_data)} words to {cache_path}")


def load_cached_transcript_data(video_path: Path) -> Optional[Dict]:
    """Load cached AssemblyAI transcript data."""
    cache_path = video_path.with_suffix(".transcript_cache.json")

    if not cache_path.exists():
        return None

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
            if "version" not in payload:
                payload["version"] = TRANSCRIPT_CACHE_SCHEMA_VERSION
                payload.setdefault("utterances", [])
            cached_fingerprint = payload.get("source_fingerprint")
            if not video_path.exists():
                return payload
            current_fingerprint = media_source_fingerprint(video_path)
            if cached_fingerprint:
                if current_fingerprint != cached_fingerprint:
                    logger.warning(
                        "Ignoring transcript cache for %s because its media fingerprint changed",
                        video_path,
                    )
                    return None
            else:
                # Upgrade legacy caches in place. They are accepted once, then
                # protected against accidentally being paired with new media.
                payload["version"] = TRANSCRIPT_CACHE_SCHEMA_VERSION
                payload["source_fingerprint"] = current_fingerprint
                payload.setdefault("utterances", [])
                cache_path.write_text(
                    json.dumps(payload, ensure_ascii=False),
                    encoding="utf-8",
                )
            return payload
    except Exception as e:
        logger.warning(f"Failed to load transcript cache: {e}")
        return None


def media_source_fingerprint(video_path: Path) -> str:
    """Return a cheap content fingerprint that detects replaced media files."""
    stat = video_path.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode("ascii"))
    sample_size = 1024 * 1024
    with video_path.open("rb") as media_file:
        digest.update(media_file.read(sample_size))
        if stat.st_size > sample_size:
            media_file.seek(max(0, stat.st_size - sample_size))
            digest.update(media_file.read(sample_size))
    return digest.hexdigest()


def write_projected_transcript_cache(
    source_video_path: Path,
    rendered_source_path: Path,
    keep_ranges: List[Tuple[float, float]],
) -> bool:
    """Attach transcript words retimed to the exact rendered source clip."""
    transcript_data = load_cached_transcript_data(source_video_path)
    if not transcript_data:
        return False

    projected_words = get_words_for_keep_ranges(transcript_data, keep_ranges)
    if not projected_words:
        return False

    payload = {
        "version": TRANSCRIPT_CACHE_SCHEMA_VERSION,
        "source_fingerprint": media_source_fingerprint(rendered_source_path),
        "words": [
            {
                **word,
                "start": int(round(float(word["start"]) * 1000)),
                "end": int(round(float(word["end"]) * 1000)),
            }
            for word in projected_words
        ],
        "utterances": [],
        "text": " ".join(str(word["text"]) for word in projected_words),
    }
    rendered_source_path.with_suffix(".transcript_cache.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return True


def write_caption_words_cache(
    rendered_source_path: Path,
    caption_words: List[Dict[str, Any]],
) -> bool:
    """Attach reviewed caption words to an already rendered source timeline."""
    normalized_words = []
    for word in caption_words:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        start = max(0.0, float(word.get("start", 0.0)))
        end = max(start + 0.01, float(word.get("end", start + 0.01)))
        normalized_words.append(
            {
                "text": text,
                "start": int(round(start * 1000)),
                "end": int(round(end * 1000)),
                "confidence": float(word.get("confidence", 1.0)),
                **(
                    {"caption_block": int(word["caption_block"])}
                    if word.get("caption_block") is not None
                    else {}
                ),
            }
        )
    if not normalized_words:
        return False

    payload = {
        "version": TRANSCRIPT_CACHE_SCHEMA_VERSION,
        "source_fingerprint": media_source_fingerprint(rendered_source_path),
        "words": normalized_words,
        "utterances": [],
        "text": " ".join(word["text"] for word in normalized_words),
    }
    rendered_source_path.with_suffix(".transcript_cache.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return True


def retime_edited_caption_words(
    original_words: List[Dict[str, Any]],
    edited_text: str,
) -> List[Dict[str, Any]]:
    """Apply edited text while preserving word timing wherever possible."""
    edited_tokens = re.findall(r"\S+", (edited_text or "").strip())
    originals = [
        word
        for word in original_words
        if str(word.get("text", "")).strip()
    ]
    if not originals or not edited_tokens:
        return []

    if len(originals) == len(edited_tokens):
        return [
            {
                **word,
                "text": edited_tokens[idx],
            }
            for idx, word in enumerate(originals)
        ]

    original_tokens = [
        _normalize_transcript_alignment_token(str(word["text"])) for word in originals
    ]
    edited_normalized = [
        _normalize_transcript_alignment_token(token) for token in edited_tokens
    ]
    matcher = SequenceMatcher(
        None,
        original_tokens,
        edited_normalized,
        autojunk=False,
    )
    retimed: List[Dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset, word in enumerate(originals[i1:i2]):
                retimed.append({**word, "text": edited_tokens[j1 + offset]})
            continue
        if tag == "delete":
            continue

        replacement_tokens = edited_tokens[j1:j2]
        if not replacement_tokens:
            continue

        if i1 < i2:
            span_start = float(originals[i1]["start"])
            span_end = float(originals[i2 - 1]["end"])
        else:
            previous_end = (
                float(originals[i1 - 1]["end"])
                if i1 > 0
                else float(originals[0]["start"])
            )
            next_start = (
                float(originals[i1]["start"])
                if i1 < len(originals)
                else float(originals[-1]["end"])
            )
            span_start, span_end = previous_end, next_start

        if span_end - span_start < 0.04 * len(replacement_tokens):
            left_index = max(0, i1 - 1)
            right_index = min(len(originals) - 1, max(i1, i2))
            span_start = float(originals[left_index]["start"])
            span_end = float(originals[right_index]["end"])

        duration = max(0.01 * len(replacement_tokens), span_end - span_start)
        weights = [max(1, len(token)) for token in replacement_tokens]
        total_weight = sum(weights)
        cursor = span_start
        for token, weight in zip(replacement_tokens, weights):
            word_end = cursor + duration * (weight / total_weight)
            retimed.append(
                {
                    "text": token,
                    "start": cursor,
                    "end": max(cursor + 0.01, word_end),
                    "confidence": 1.0,
                }
            )
            cursor = word_end

    retimed.sort(key=lambda word: (float(word["start"]), float(word["end"])))
    return retimed


def get_caption_chunk_size(caption_template: str) -> int:
    template = get_template(caption_template)
    animation = template.get("animation", "none")
    if caption_template == "minimal":
        return 6
    return 4 if animation in {"karaoke", "fade", "none"} else 3


def group_caption_words(
    caption_words: List[Dict[str, Any]],
    caption_template: str,
) -> List[List[Dict[str, Any]]]:
    """Group words exactly as they will appear together during rendering."""
    if not caption_words:
        return []

    if any(word.get("caption_block") is not None for word in caption_words):
        groups: List[List[Dict[str, Any]]] = []
        current_group: List[Dict[str, Any]] = []
        current_block: Any = object()
        for word in caption_words:
            block = word.get("caption_block")
            if current_group and block != current_block:
                groups.append(current_group)
                current_group = []
            current_block = block
            current_group.append(word)
        if current_group:
            groups.append(current_group)
        return groups

    chunk_size = get_caption_chunk_size(caption_template)
    return [
        caption_words[index : index + chunk_size]
        for index in range(0, len(caption_words), chunk_size)
    ]


def build_caption_review_segments(
    caption_words: List[Dict[str, Any]],
    caption_template: str,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Attach stable block IDs and return editable timestamped caption segments."""
    words_with_blocks: List[Dict[str, Any]] = []
    review_segments: List[Dict[str, Any]] = []
    for index, chunk in enumerate(group_caption_words(caption_words, caption_template)):
        block_words = [{**word, "caption_block": index} for word in chunk]
        words_with_blocks.extend(block_words)
        review_segments.append(
            {
                "index": index,
                "start": float(block_words[0]["start"]),
                "end": float(block_words[-1]["end"]),
                "text": " ".join(str(word["text"]) for word in block_words).strip(),
                "word_count": len(block_words),
                "words": [
                    {
                        "text": str(word["text"]),
                        "start": float(word["start"]),
                        "end": float(word["end"]),
                    }
                    for word in block_words
                ],
            }
        )
    return words_with_blocks, review_segments


def _serialize_transcript_word(word) -> Dict[str, Any]:
    return {
        "text": word.text,
        "start": word.start,
        "end": word.end,
        "confidence": word.confidence if hasattr(word, "confidence") else 1.0,
        "speaker": getattr(word, "speaker", None),
    }


def format_transcript_for_analysis(transcript) -> List[str]:
    """Format transcripts into readable timestamped segments for AI analysis."""
    utterances = getattr(transcript, "utterances", None) or []
    if utterances:
        formatted_lines = []
        for utterance in utterances:
            start_time = format_ms_to_timestamp(utterance.start)
            end_time = format_ms_to_timestamp(utterance.end)
            speaker = getattr(utterance, "speaker", None)
            speaker_prefix = f"Speaker {speaker}: " if speaker else ""
            formatted_lines.append(
                f"[{start_time} - {end_time}] {speaker_prefix}{utterance.text}"
            )
        return formatted_lines

    formatted_lines = []
    words = getattr(transcript, "words", None) or []
    if not words:
        return formatted_lines

    logger.info(f"Processing {len(words)} words with precise timing")

    current_segment = []
    current_start = None
    segment_word_count = 0
    max_words_per_segment = 8

    for word in words:
        if current_start is None:
            current_start = word.start

        current_segment.append(word.text)
        segment_word_count += 1

        if (
            segment_word_count >= max_words_per_segment
            or word.text.endswith(".")
            or word.text.endswith("!")
            or word.text.endswith("?")
        ):
            if current_segment:
                start_time = format_ms_to_timestamp(current_start)
                end_time = format_ms_to_timestamp(word.end)
                text = " ".join(current_segment)
                formatted_lines.append(f"[{start_time} - {end_time}] {text}")

            current_segment = []
            current_start = None
            segment_word_count = 0

    if current_segment and current_start is not None:
        start_time = format_ms_to_timestamp(current_start)
        end_time = format_ms_to_timestamp(words[-1].end)
        text = " ".join(current_segment)
        formatted_lines.append(f"[{start_time} - {end_time}] {text}")

    return formatted_lines


def format_ms_to_timestamp(ms: int) -> str:
    """Format milliseconds to MM:SS format."""
    seconds = ms // 1000
    minutes = seconds // 60
    seconds = seconds % 60
    return f"{minutes:02d}:{seconds:02d}"


def round_to_even(value: int) -> int:
    """Round integer to nearest even number for H.264 compatibility."""
    return value - (value % 2)


def clamp_even(value: int, minimum: int, maximum: int) -> int:
    """Clamp an integer to an even value within inclusive bounds."""
    if maximum < minimum:
        return round_to_even(minimum)
    return round_to_even(max(minimum, min(value, maximum)))


def get_scaled_font_size(
    base_font_size: int,
    video_width: int,
    video_height: Optional[int] = None,
) -> int:
    """Match the CSS preview's apparent caption size in the burned video."""
    short_edge = min(video_width, video_height) if video_height else video_width
    # The preview screen is 276 CSS pixels wide, but Cairo's libass glyphs are
    # noticeably smaller than the same CSS font-size. The 300px reference edge
    # includes that measured renderer compensation.
    scaled_size = round(base_font_size * (short_edge / 300))
    return max(24, min(192, scaled_size))


def get_subtitle_max_width(video_width: int) -> int:
    """Return max subtitle text width with horizontal safe margins."""
    horizontal_padding = max(40, int(video_width * 0.06))
    return max(200, video_width - (horizontal_padding * 2))


def get_safe_vertical_position(
    video_height: int, text_height: int, position_y: float
) -> int:
    """Return subtitle y position clamped inside a top/bottom safe area."""
    min_top_padding = max(40, int(video_height * 0.05))
    min_bottom_padding = max(120, int(video_height * 0.10))

    desired_y = int(video_height * position_y - text_height // 2)
    max_y = video_height - min_bottom_padding - text_height
    return max(min_top_padding, min(desired_y, max_y))


def detect_optimal_crop_region(
    video_path: Path,
    start_time: float,
    end_time: float,
    target_ratio: float = 9 / 16,
) -> Tuple[int, int, int, int]:
    """Detect optimal crop region using improved face detection."""
    try:
        original_width, original_height = ffprobe_video_size(video_path)

        # Calculate target dimensions and ensure they're even
        if original_width / original_height > target_ratio:
            new_width = round_to_even(int(original_height * target_ratio))
            new_height = round_to_even(original_height)
        else:
            new_width = round_to_even(original_width)
            new_height = round_to_even(int(original_width / target_ratio))

        # Try improved face detection
        face_centers = detect_faces_in_clip(video_path, start_time, end_time)

        # Calculate crop position
        if face_centers:
            # The median is robust when one person appears in different shot
            # sizes/positions. An area-weighted average can drift toward a
            # close-up or a false detection and place the speaker at an edge.
            face_x = float(np.median([face[0] for face in face_centers]))
            face_y = float(np.median([face[1] for face in face_centers]))
            face_y = max(0, face_y - new_height * 0.08)

            x_offset = max(
                0, min(int(face_x - new_width // 2), original_width - new_width)
            )
            y_offset = max(
                0,
                min(int(face_y - new_height // 2), original_height - new_height),
            )

            logger.info(
                "Face-centered crop: %d faces, median center=(%.0f, %.0f)",
                len(face_centers),
                face_x,
                face_y,
            )
        else:
            # Center crop
            x_offset = (
                (original_width - new_width) // 2 if original_width > new_width else 0
            )
            y_offset = (
                (original_height - new_height) // 2
                if original_height > new_height
                else 0
            )
            logger.info("Using center crop (no faces detected)")

        # Ensure offsets are even too
        x_offset = round_to_even(x_offset)
        y_offset = round_to_even(y_offset)

        logger.info(
            f"Crop dimensions: {new_width}x{new_height} at offset ({x_offset}, {y_offset})"
        )
        return (x_offset, y_offset, new_width, new_height)

    except Exception as e:
        logger.error(f"Error in crop detection: {e}")
        # Fallback to center crop
        original_width, original_height = ffprobe_video_size(video_path)
        if original_width / original_height > target_ratio:
            new_width = round_to_even(int(original_height * target_ratio))
            new_height = round_to_even(original_height)
        else:
            new_width = round_to_even(original_width)
            new_height = round_to_even(int(original_width / target_ratio))

        x_offset = (
            round_to_even((original_width - new_width) // 2)
            if original_width > new_width
            else 0
        )
        y_offset = (
            round_to_even((original_height - new_height) // 2)
            if original_height > new_height
            else 0
        )

        return (x_offset, y_offset, new_width, new_height)


def ensure_dnn_face_detector_models() -> tuple[Path, Path]:
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    prototxt_path = models_dir / "opencv_face_detector.pbtxt"
    model_path = models_dir / "opencv_face_detector_uint8.pb"

    prototxt_url = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/opencv_face_detector.pbtxt"
    model_url = "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/opencv_face_detector_uint8.pb"

    import urllib.request
    import urllib.error

    if not prototxt_path.exists():
        logger.info(f"Downloading DNN prototxt from {prototxt_url}...")
        try:
            urllib.request.urlretrieve(prototxt_url, str(prototxt_path))
            logger.info("DNN prototxt downloaded successfully.")
        except Exception as e:
            logger.error(f"Failed to download DNN prototxt: {e}")

    if not model_path.exists():
        logger.info(f"Downloading DNN model from {model_url}...")
        try:
            urllib.request.urlretrieve(model_url, str(model_path))
            logger.info("DNN model downloaded successfully.")
        except Exception as e:
            logger.error(f"Failed to download DNN model: {e}")

    return prototxt_path, model_path


def extract_face_sample_frames(
    video_path: Path,
    start_time: float,
    end_time: float,
    sample_interval: float,
    max_fps: float = 5.0,
) -> List[Tuple[float, np.ndarray]]:
    """Decode a short, downscaled sample once with FFmpeg for face analysis."""
    duration = max(0.0, end_time - start_time)
    if duration <= 0.05:
        return []

    fps = min(max_fps, max(0.5, 1.0 / max(sample_interval, 0.05)))
    with tempfile.TemporaryDirectory(prefix="supoclip_faces_") as temp_dir:
        frame_pattern = Path(temp_dir) / "frame_%04d.jpg"
        command = [
            "ffmpeg",
            "-y",
            *ffmpeg_hw_decode_input_args(video_path),
            "-ss",
            f"{start_time:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{duration:.3f}",
            "-vf",
            f"fps={fps:.6f},scale='min(960,iw)':-2:flags=bilinear",
            "-an",
            "-q:v",
            "3",
            str(frame_pattern),
        ]
        result = run_ffmpeg_command(command, timeout=300)
        if result.returncode != 0:
            return []

        sampled_frames: List[Tuple[float, np.ndarray]] = []
        for index, frame_path in enumerate(sorted(Path(temp_dir).glob("frame_*.jpg"))):
            frame = cv2.imread(str(frame_path))
            if frame is not None:
                sampled_frames.append((start_time + index / fps, frame))
        return sampled_frames


def refine_scene_cut_times(
    video_path: Path,
    analysis_start: float,
    duration: float,
    tracks: Sequence[FaceTrack],
) -> Dict[int, float]:
    """Refine sampled scene changes to the nearest source frame boundary."""
    candidates: Dict[int, float] = {}
    for track in tracks:
        for sample in track.samples:
            if sample.scene > 0:
                candidates[sample.scene] = min(
                    candidates.get(sample.scene, sample.time),
                    sample.time,
                )

    refined: Dict[int, float] = {}
    for scene, candidate in candidates.items():
        window_start = max(0.0, candidate - 0.35)
        window_end = min(duration, candidate + 0.15)
        frames = extract_face_sample_frames(
            video_path,
            analysis_start + window_start,
            analysis_start + window_end,
            1 / 30,
            max_fps=30.0,
        )
        if len(frames) < 2:
            refined[scene] = candidate
            continue

        previous = cv2.resize(
            cv2.cvtColor(frames[0][1], cv2.COLOR_BGR2GRAY),
            (160, 90),
            interpolation=cv2.INTER_AREA,
        )
        scored: List[Tuple[float, float]] = []
        for absolute_time, frame in frames[1:]:
            current = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                (160, 90),
                interpolation=cv2.INTER_AREA,
            )
            scored.append(
                (
                    float(np.mean(cv2.absdiff(previous, current))),
                    max(0.0, absolute_time - analysis_start),
                )
            )
            previous = current
        score, cut_time = max(scored, key=lambda item: item[0])
        refined[scene] = cut_time if score >= 24.0 else candidate
    return refined


def _mediapipe_face_detections(
    frame_rgb: np.ndarray,
    detectors: List[Any],
    width: int,
    height: int,
    timestamp_ms: int = 0,
    max_detectors: Optional[int] = None,
) -> List[Tuple[float, float, float, float, float]]:
    detections: List[Tuple[float, float, float, float, float]] = []
    active_detectors = (
        detectors[:max_detectors]
        if max_detectors is not None and max_detectors > 0
        else detectors
    )
    for detector in active_detectors:
        try:
            if hasattr(detector, "process"):
                results = detector.process(frame_rgb)
                raw_detections = results.detections or []
                for detection in raw_detections:
                    bbox = detection.location_data.relative_bounding_box
                    x = max(0.0, bbox.xmin * width)
                    y = max(0.0, bbox.ymin * height)
                    box_width = min(width - x, bbox.width * width)
                    box_height = min(height - y, bbox.height * height)
                    if box_width >= 24 and box_height >= 24:
                        detections.append(
                            (x, y, box_width, box_height, float(detection.score[0]))
                        )
                continue

            import mediapipe as mp

            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            if hasattr(detector, "detect_for_video"):
                results = detector.detect_for_video(image, timestamp_ms)
            else:
                results = detector.detect(image)
            for detection in results.detections or []:
                bbox = detection.bounding_box
                confidence = (
                    float(detection.categories[0].score)
                    if detection.categories
                    else 0.5
                )
                x = max(0.0, float(bbox.origin_x))
                y = max(0.0, float(bbox.origin_y))
                box_width = min(width - x, float(bbox.width))
                box_height = min(height - y, float(bbox.height))
                if box_width >= 24 and box_height >= 24:
                    detections.append((x, y, box_width, box_height, confidence))
        except Exception as exc:
            logger.debug("MediaPipe face detection failed: %s", exc)
    return detections


def ensure_mediapipe_face_detector_models() -> List[Path]:
    """Fetch Google's official short/full range BlazeFace models once."""
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_urls = {
        "blaze_face_short_range.tflite": (
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
        ),
        "blaze_face_full_range.tflite": (
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_full_range/float16/latest/blaze_face_full_range.tflite"
        ),
    }
    import urllib.request

    paths: List[Path] = []
    for filename, url in model_urls.items():
        path = models_dir / filename
        if not path.exists():
            try:
                urllib.request.urlretrieve(url, str(path))
            except Exception as exc:
                logger.warning("Unable to download MediaPipe model %s: %s", filename, exc)
                continue
        paths.append(path)
    return paths


def _opencv_dnn_face_detections(
    frame_bgr: np.ndarray,
    dnn_net: Any,
) -> List[Tuple[float, float, float, float, float]]:
    height, width = frame_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(frame_bgr, 1.0, (300, 300), [104, 117, 123])
    dnn_net.setInput(blob)
    results = dnn_net.forward()
    detections: List[Tuple[float, float, float, float, float]] = []
    for index in range(results.shape[2]):
        confidence = float(results[0, 0, index, 2])
        if confidence < 0.42:
            continue
        left = max(0, int(results[0, 0, index, 3] * width))
        top = max(0, int(results[0, 0, index, 4] * height))
        right = min(width, int(results[0, 0, index, 5] * width))
        bottom = min(height, int(results[0, 0, index, 6] * height))
        if right - left >= 24 and bottom - top >= 24:
            detections.append(
                (
                    float(left),
                    float(top),
                    float(right - left),
                    float(bottom - top),
                    confidence,
                )
            )
    return detections


def _profile_face_detections(
    frame_bgr: np.ndarray,
    profile_cascade: cv2.CascadeClassifier,
) -> List[Tuple[float, float, float, float, float]]:
    """Detect both profile directions to recover guests looking at each other."""
    if profile_cascade.empty():
        return []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    min_size = max(28, int(min(gray.shape[:2]) * 0.045))
    detections: List[Tuple[float, float, float, float, float]] = []
    for mirrored in (False, True):
        search_image = cv2.flip(gray, 1) if mirrored else gray
        faces = profile_cascade.detectMultiScale(
            search_image,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(min_size, min_size),
        )
        for x, y, width, height in faces:
            if mirrored:
                x = gray.shape[1] - x - width
            detections.append((float(x), float(y), float(width), float(height), 0.46))
    return detections


def _filter_profile_face_detections(
    profile_detections: List[Tuple[float, float, float, float, float]],
    neural_detections: List[Tuple[float, float, float, float, float]],
    frame_height: int,
) -> List[Tuple[float, float, float, float, float]]:
    """Reject common Haar profile false positives on hands, books and torsos."""
    if not neural_detections:
        return [
            detection
            for detection in profile_detections
            if detection[1] + detection[3] / 2 <= frame_height * 0.72
        ]
    median_area = float(
        np.median([detection[2] * detection[3] for detection in neural_detections])
    )
    median_y = float(
        np.median(
            [detection[1] + detection[3] / 2 for detection in neural_detections]
        )
    )
    return [
        detection
        for detection in profile_detections
        if median_area * 0.24 <= detection[2] * detection[3] <= median_area * 4.2
        and abs((detection[1] + detection[3] / 2) - median_y)
        <= frame_height * 0.24
    ]


def _face_motion_activity(
    previous_gray: Optional[np.ndarray],
    current_gray: np.ndarray,
    box: Tuple[float, float, float, float],
) -> float:
    """Estimate mouth motion while discounting global/head motion."""
    if previous_gray is None or previous_gray.shape != current_gray.shape:
        return 0.0
    x, y, width, height = box
    left = max(0, int(x + width * 0.12))
    right = min(current_gray.shape[1], int(x + width * 0.88))
    upper_top = max(0, int(y + height * 0.18))
    upper_bottom = min(current_gray.shape[0], int(y + height * 0.48))
    mouth_top = max(0, int(y + height * 0.52))
    mouth_bottom = min(current_gray.shape[0], int(y + height * 0.88))
    if right - left < 4 or mouth_bottom - mouth_top < 4:
        return 0.0
    mouth_delta = cv2.absdiff(
        previous_gray[mouth_top:mouth_bottom, left:right],
        current_gray[mouth_top:mouth_bottom, left:right],
    )
    upper_delta = cv2.absdiff(
        previous_gray[upper_top:upper_bottom, left:right],
        current_gray[upper_top:upper_bottom, left:right],
    )
    mouth_motion = float(np.mean(mouth_delta))
    upper_motion = float(np.mean(upper_delta)) if upper_delta.size else 0.0
    return max(0.0, mouth_motion - upper_motion * 0.55)


def detect_face_tracks_in_clip(
    video_path: Path,
    start_time: float,
    end_time: float,
) -> Tuple[List[FaceTrack], List[float], int, int]:
    """Detect and track every visible face, including left/right profiles."""
    source_width, source_height = ffprobe_video_size(video_path)
    sample_interval = max(
        0.12,
        min(0.35, float(os.getenv("SMART_FRAME_SAMPLE_INTERVAL", "0.20"))),
    )
    sampled_frames = extract_face_sample_frames(
        video_path, start_time, end_time, sample_interval
    )
    if not sampled_frames:
        return [], [], source_width, source_height

    detectors: List[Any] = []
    try:
        import mediapipe as mp

        if hasattr(mp, "tasks"):
            for model_path in ensure_mediapipe_face_detector_models():
                options = mp.tasks.vision.FaceDetectorOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(model_path)
                    ),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    min_detection_confidence=0.38,
                    min_suppression_threshold=0.30,
                )
                detectors.append(
                    mp.tasks.vision.FaceDetector.create_from_options(options)
                )
        elif hasattr(mp, "solutions"):
            for model_selection in (0, 1):
                detectors.append(
                    mp.solutions.face_detection.FaceDetection(
                        model_selection=model_selection,
                        min_detection_confidence=0.42,
                    )
                )
    except Exception as exc:
        logger.warning("Unable to initialize MediaPipe face detectors: %s", exc)

    dnn_net = None
    try:
        prototxt_path, model_path = ensure_dnn_face_detector_models()
        if prototxt_path.exists() and model_path.exists():
            dnn_net = cv2.dnn.readNetFromTensorflow(
                str(model_path), str(prototxt_path)
            )
    except Exception as exc:
        logger.warning("Unable to initialize OpenCV DNN face detector: %s", exc)

    profile_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_profileface.xml"
    )
    frame_samples: List[List[FaceSample]] = []
    frame_times: List[float] = []
    previous_gray: Optional[np.ndarray] = None
    previous_scene_gray: Optional[np.ndarray] = None
    scene = 0
    try:
        for frame_index, (absolute_time, frame_bgr) in enumerate(sampled_frames):
            frame_height, frame_width = frame_bgr.shape[:2]
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            scene_gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            if previous_scene_gray is not None:
                scene_delta = float(np.mean(cv2.absdiff(previous_scene_gray, scene_gray)))
                if scene_delta >= 46.0:
                    scene += 1
                    previous_gray = None
            previous_scene_gray = scene_gray

            neural_detections = _mediapipe_face_detections(
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                detectors,
                frame_width,
                frame_height,
                timestamp_ms=max(0, int(round(absolute_time * 1000))),
                # Run the complementary full-range detector at 2.5 fps. Face
                # tracks bridge the alternating frames, preserving small and
                # profile faces while avoiding two neural passes on every
                # sample.
                max_detectors=None if frame_index % 2 == 0 else 1,
            )
            if not neural_detections and dnn_net is not None:
                neural_detections.extend(
                    _opencv_dnn_face_detections(frame_bgr, dnn_net)
                )
            profile_detections = []
            if len(neural_detections) < 2 and frame_index % 2 == 0:
                profile_detections = _filter_profile_face_detections(
                    _profile_face_detections(frame_bgr, profile_cascade),
                    neural_detections,
                    frame_height,
                )
            detections = neural_detections + profile_detections
            detections = non_max_suppression(detections)
            scale_x = source_width / max(frame_width, 1)
            scale_y = source_height / max(frame_height, 1)
            relative_time = max(0.0, absolute_time - start_time)
            observations: List[FaceSample] = []
            for x, y, width, height, confidence in detections:
                area_ratio = width * height / max(1.0, frame_width * frame_height)
                if not 0.001 <= area_ratio <= 0.48:
                    continue
                observations.append(
                    FaceSample(
                        time=relative_time,
                        box=(
                            x * scale_x,
                            y * scale_y,
                            width * scale_x,
                            height * scale_y,
                        ),
                        confidence=confidence,
                        activity=_face_motion_activity(
                            previous_gray, gray, (x, y, width, height)
                        ),
                        scene=scene,
                    )
                )
            frame_samples.append(observations)
            frame_times.append(relative_time)
            previous_gray = gray
    finally:
        for detector in detectors:
            try:
                detector.close()
            except Exception:
                pass

    tracks = filter_reliable_tracks(
        build_face_tracks(frame_samples, source_width, source_height),
        source_width,
        source_height,
    )
    fragmented_count = len(tracks)
    tracks = reconnect_fragmented_tracks(tracks, source_width, source_height)
    logger.info(
        "Smart framing detected %d reliable face tracks (%d before reconnection) "
        "across %d sampled frames",
        len(tracks),
        fragmented_count,
        len(frame_times),
    )
    return tracks, frame_times, source_width, source_height


def detect_faces_in_clip(
    video_path: Path, start_time: float, end_time: float
) -> List[Tuple[int, int, int, float]]:
    """
    Improved face detection using multiple methods and temporal consistency.
    Returns list of (x, y, area, confidence) tuples.
    """
    face_centers = []

    try:
        # Try to use MediaPipe (most accurate)
        mp_face_detection = None
        try:
            import mediapipe as mp

            mp_face_detection = mp.solutions.face_detection.FaceDetection(
                model_selection=0,  # 0 for short-range (better for close faces)
                min_detection_confidence=0.5,
            )
            logger.info("Using MediaPipe face detector")
        except ImportError:
            logger.info("MediaPipe not available, falling back to OpenCV")
        except Exception as e:
            logger.warning(f"MediaPipe face detector failed to initialize: {e}")

        # Initialize OpenCV face detectors as fallback
        haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        # Try to load DNN face detector (more accurate than Haar)
        dnn_net = None
        try:
            prototxt_path, model_path = ensure_dnn_face_detector_models()
            if prototxt_path.exists() and model_path.exists():
                dnn_net = cv2.dnn.readNetFromTensorflow(str(model_path), str(prototxt_path))
                logger.info("OpenCV DNN face detector loaded successfully")
            else:
                logger.info("OpenCV DNN face detector files not found")
        except Exception as e:
            logger.warning(f"OpenCV DNN face detector failed to load: {e}")

        # Sample more frames for better face detection (every 0.5 seconds)
        duration = end_time - start_time
        sample_interval = min(0.5, duration / 10)  # At least 10 samples, max every 0.5s
        sample_times = []

        current_time = start_time
        while current_time < end_time:
            sample_times.append(current_time)
            current_time += sample_interval

        # Ensure we always sample the middle and end
        if duration > 1.0:
            middle_time = start_time + duration / 2
            if middle_time not in sample_times:
                sample_times.append(middle_time)

        sample_times = [t for t in sample_times if t < end_time]
        sampled_frames = extract_face_sample_frames(
            video_path,
            start_time,
            end_time,
            sample_interval,
        )
        logger.info(
            "Sampling %d downscaled frames for face detection",
            len(sampled_frames),
        )
        if not sampled_frames:
            logger.warning("Unable to decode frames for face detection: %s", video_path)
            return []

        source_width, source_height = ffprobe_video_size(video_path)
        for sample_time, frame_bgr in sampled_frames:
            try:
                height, width = frame_bgr.shape[:2]
                scale_x = source_width / max(width, 1)
                scale_y = source_height / max(height, 1)
                detected_faces = []

                # Try MediaPipe first (most accurate)
                if mp_face_detection is not None:
                    try:
                        # MediaPipe expects RGB format
                        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        results = mp_face_detection.process(frame)

                        if results.detections:
                            for detection in results.detections:
                                bbox = detection.location_data.relative_bounding_box
                                confidence = detection.score[0]

                                # Convert relative coordinates to absolute
                                x = int(bbox.xmin * width)
                                y = int(bbox.ymin * height)
                                w = int(bbox.width * width)
                                h = int(bbox.height * height)

                                if w > 30 and h > 30:  # Minimum face size
                                    detected_faces.append((x, y, w, h, confidence))
                    except Exception as e:
                        logger.warning(
                            f"MediaPipe detection failed for frame at {sample_time}s: {e}"
                        )

                # If MediaPipe didn't find faces, try DNN detector
                if not detected_faces and dnn_net is not None:
                    try:
                        blob = cv2.dnn.blobFromImage(
                            frame_bgr, 1.0, (300, 300), [104, 117, 123]
                        )
                        dnn_net.setInput(blob)
                        detections = dnn_net.forward()

                        for i in range(detections.shape[2]):
                            confidence = detections[0, 0, i, 2]
                            if confidence > 0.5:  # Confidence threshold
                                x1 = int(detections[0, 0, i, 3] * width)
                                y1 = int(detections[0, 0, i, 4] * height)
                                x2 = int(detections[0, 0, i, 5] * width)
                                y2 = int(detections[0, 0, i, 6] * height)

                                w = x2 - x1
                                h = y2 - y1

                                if w > 30 and h > 30:  # Minimum face size
                                    detected_faces.append((x1, y1, w, h, confidence))
                    except Exception as e:
                        logger.warning(
                            f"DNN detection failed for frame at {sample_time}s: {e}"
                        )

                # If still no faces found, use Haar cascade
                if not detected_faces:
                    try:
                        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

                        faces = haar_cascade.detectMultiScale(
                            gray,
                            scaleFactor=1.05,  # More sensitive
                            minNeighbors=3,  # Less strict
                            minSize=(40, 40),  # Smaller minimum size
                            maxSize=(
                                int(width * 0.7),
                                int(height * 0.7),
                            ),  # Maximum size limit
                        )

                        for x, y, w, h in faces:
                            # Estimate confidence based on face size and position
                            face_area = w * h
                            relative_size = face_area / (width * height)
                            confidence = min(
                                0.9, 0.3 + relative_size * 2
                            )  # Rough confidence estimate
                            detected_faces.append((x, y, w, h, confidence))
                    except Exception as e:
                        logger.warning(
                            f"Haar cascade detection failed for frame at {sample_time}s: {e}"
                        )

                # Process detected faces
                for x, y, w, h, confidence in detected_faces:
                    face_center_x = int((x + w / 2) * scale_x)
                    face_center_y = int((y + h / 2) * scale_y)
                    face_area = int(w * h * scale_x * scale_y)

                    # Filter out very small or very large faces
                    frame_area = source_width * source_height
                    relative_area = face_area / frame_area

                    if (
                        0.005 < relative_area < 0.3
                    ):  # Face should be 0.5% to 30% of frame
                        face_centers.append(
                            (face_center_x, face_center_y, face_area, confidence)
                        )

            except Exception as e:
                logger.warning(f"Error detecting faces in frame at {sample_time}s: {e}")
                continue

        # Close MediaPipe detector
        if mp_face_detection is not None:
            mp_face_detection.close()

        # Remove outliers (faces that are very far from the median position)
        if len(face_centers) > 2:
            face_centers = filter_face_outliers(face_centers)

        logger.info(f"Detected {len(face_centers)} reliable face centers")
        return face_centers

    except Exception as e:
        logger.error(f"Error in face detection: {e}")
        return []


def filter_face_outliers(
    face_centers: List[Tuple[int, int, int, float]],
) -> List[Tuple[int, int, int, float]]:
    """Remove face detections that are outliers (likely false positives)."""
    if len(face_centers) < 3:
        return face_centers

    try:
        # Calculate median position
        x_positions = [x for x, y, area, conf in face_centers]
        y_positions = [y for x, y, area, conf in face_centers]

        median_x = np.median(x_positions)
        median_y = np.median(y_positions)

        # Calculate standard deviation
        std_x = np.std(x_positions)
        std_y = np.std(y_positions)

        # Filter out faces that are more than 2 standard deviations away
        filtered_faces = []
        for face in face_centers:
            x, y, area, conf = face
            if abs(x - median_x) <= 2 * std_x and abs(y - median_y) <= 2 * std_y:
                filtered_faces.append(face)

        logger.info(
            f"Filtered {len(face_centers)} -> {len(filtered_faces)} faces (removed outliers)"
        )
        return (
            filtered_faces if filtered_faces else face_centers
        )  # Return original if all filtered

    except Exception as e:
        logger.warning(f"Error filtering face outliers: {e}")
        return face_centers


def run_ffmpeg_command(command: List[str], timeout: int = 900) -> subprocess.CompletedProcess:
    """Run ffmpeg/ffprobe and log stderr on failure."""
    global _NVENC_AVAILABLE
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    hwdecode_errors = (
        "No device available for decoder",
        "Failed setup for format cuda",
        "Device setup failed",
        "Hardware device setup failed",
        "is not supported",
    )
    if (
        result.returncode != 0
        and "-hwaccel" in command
        and "cuda" in command
        and any(error in result.stderr for error in hwdecode_errors)
    ):
        logger.warning("NVDEC failed during rendering; retrying this pass on the CPU")
        cpu_decode_command = list(command)
        hwaccel_index = cpu_decode_command.index("-hwaccel")
        del cpu_decode_command[hwaccel_index : hwaccel_index + 2]
        result = subprocess.run(
            cpu_decode_command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        command = cpu_decode_command
    nvenc_errors = (
        "Cannot load lib",
        "No capable devices",
        "Error while opening encoder",
        "OpenEncodeSessionEx failed",
    )
    if (
        result.returncode != 0
        and "h264_nvenc" in command
        and any(error in result.stderr for error in nvenc_errors)
    ):
        logger.warning("NVENC failed during rendering; retrying this pass on the CPU")
        _NVENC_AVAILABLE = False
        cpu_command = list(command)
        cpu_command[cpu_command.index("h264_nvenc")] = "libx264"
        if "-preset" in cpu_command:
            cpu_command[cpu_command.index("-preset") + 1] = "fast"
        quality = "20"
        if "-cq" in cpu_command:
            quality_index = cpu_command.index("-cq")
            quality = cpu_command[quality_index + 1]
            del cpu_command[quality_index : quality_index + 2]
        if "-b:v" in cpu_command:
            bitrate_index = cpu_command.index("-b:v")
            if cpu_command[bitrate_index + 1] == "0":
                del cpu_command[bitrate_index : bitrate_index + 2]
        preset_index = cpu_command.index("-preset") if "-preset" in cpu_command else 0
        cpu_command[preset_index + 2 : preset_index + 2] = ["-crf", quality]
        result = subprocess.run(
            cpu_command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    if result.returncode != 0:
        logger.error("Command failed: %s\n%s", " ".join(command), result.stderr[-4000:])
    return result


def ffprobe_has_audio(video_path: Path) -> bool:
    result = run_ffmpeg_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        timeout=60,
    )
    return result.returncode == 0 and "audio" in result.stdout


def ffprobe_video_size(video_path: Path) -> Tuple[int, int]:
    result = run_ffmpeg_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
            str(video_path),
        ],
        timeout=60,
    )
    if result.returncode != 0 or "x" not in result.stdout:
        raise RuntimeError(f"Unable to read video size for {video_path}")
    width, height = result.stdout.strip().split("x", 1)
    return int(width), int(height)


def ffprobe_duration(video_path: Path) -> float:
    result = run_ffmpeg_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Unable to read duration for {video_path}")
    try:
        return max(0.0, float(result.stdout.strip()))
    except ValueError as exc:
        raise RuntimeError(f"Invalid duration for {video_path}") from exc


def ffmpeg_escape_filter_path(path: Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument."""
    return (
        str(path)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(" ", "\\ ")
    )


def ffmpeg_escape_filter_value(value: str) -> str:
    """Escape an ffmpeg filter option value."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(" ", "\\ ")
    )


def render_source_ranges_ffmpeg(
    video_path: Path,
    keep_ranges: List[Tuple[float, float]],
    output_path: Path,
) -> bool:
    """Render source ranges into one intermediate clip using ffmpeg only."""
    keep_ranges = normalize_source_ranges(keep_ranges)
    if not keep_ranges:
        return False

    if len(keep_ranges) == 1:
        start, end = keep_ranges[0]
        command = [
            "ffmpeg",
            "-y",
            *ffmpeg_hw_decode_input_args(video_path),
            "-ss",
            f"{start:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{end - start:.3f}",
            *ffmpeg_h264_encode_args(cpu_preset="veryfast", quality=18),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        return run_ffmpeg_command(command).returncode == 0

    has_audio = ffprobe_has_audio(video_path)
    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    for idx, (start, end) in enumerate(keep_ranges):
        filter_parts.append(
            f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS[v{idx}]"
        )
        concat_inputs.append(f"[v{idx}]")
        if has_audio:
            filter_parts.append(
                f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[a{idx}]"
            )
            concat_inputs.append(f"[a{idx}]")

    if has_audio:
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(keep_ranges)}:v=1:a=1[v][a]"
        )
        map_args = ["-map", "[v]", "-map", "[a]"]
    else:
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(keep_ranges)}:v=1:a=0[v]"
        )
        map_args = ["-map", "[v]"]

    command = [
        "ffmpeg",
        "-y",
        *ffmpeg_hw_decode_input_args(video_path),
        "-i",
        str(video_path),
        "-filter_complex",
        ";".join(filter_parts),
        *map_args,
        *ffmpeg_h264_encode_args(cpu_preset="veryfast", quality=18),
    ]
    if has_audio:
        command.extend(["-c:a", "aac", "-b:a", "192k"])
    command.extend(["-movflags", "+faststart", str(output_path)])
    return run_ffmpeg_command(command, timeout=1800).returncode == 0


def ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds - (hours * 3600) - (minutes * 60)
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def hex_to_ass_color(
    value: Optional[str], fallback: str = "#FFFFFF", include_alpha: bool = True
) -> str:
    value = (value or fallback).strip()
    if value.startswith("#"):
        value = value[1:]
    value = value.upper()
    alpha = 0
    if len(value) == 8:
        css_alpha = int(value[6:8], 16)
        alpha = 255 - css_alpha
        value = value[:6]
    if len(value) != 6:
        value = fallback.lstrip("#")
        value = value.upper()
        if len(value) == 8:
            css_alpha = int(value[6:8], 16)
            alpha = 255 - css_alpha
            value = value[:6]
    red, green, blue = value[0:2], value[2:4], value[4:6]
    alpha_part = f"{alpha:02X}" if include_alpha else ""
    return f"&H{alpha_part}{blue}{green}{red}&"


def hex_to_ass_override_color(
    value: Optional[str], fallback: str = "#FFFFFF"
) -> tuple[str, str]:
    """Return ASS override colour and alpha tags from a CSS hex colour."""
    ass_color = hex_to_ass_color(value, fallback, include_alpha=True)
    match = re.fullmatch(r"&H([0-9A-F]{2})([0-9A-F]{6})&", ass_color)
    if not match:
        return hex_to_ass_color(fallback, include_alpha=False), "&H00&"
    return f"&H{match.group(2)}&", f"&H{match.group(1)}&"


def escape_ass_text(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", " ")
        .strip()
    )


def ass_font_name(font_family: str) -> str:
    font_path = find_font_path(font_family, allow_all_user_fonts=True)
    if font_path:
        return get_font_family_name(Path(font_path)) or Path(font_path).stem
    return font_family or "Arial"


def ass_fonts_dir(font_family: str) -> Optional[Path]:
    font_path = find_font_path(font_family, allow_all_user_fonts=True)
    if font_path:
        return font_path.parent
    return FONTS_DIR if FONTS_DIR.exists() else None


def ass_style_font_name(ass_path: Path) -> Optional[str]:
    try:
        for line in ass_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.startswith("Style:"):
                continue
            parts = line.split(",", 2)
            if len(parts) >= 2:
                return parts[1].strip()
    except Exception:
        return None
    return None


def resolve_ass_fonts_dir(
    ass_path: Path,
    fallback_fonts_dir: Optional[Path],
) -> Optional[Path]:
    ass_font_name = ass_style_font_name(ass_path)
    if not ass_font_name:
        return fallback_fonts_dir

    normalized_ass_font = re.sub(r"[^a-z0-9]", "", ass_font_name.lower())
    search_roots = []
    if fallback_fonts_dir:
        search_roots.append(Path(fallback_fonts_dir))
    search_roots.append(FONTS_DIR)

    seen_roots: set[Path] = set()
    for root in search_roots:
        if not root.exists() or root in seen_roots:
            continue
        seen_roots.add(root)
        for extension in ("*.ttf", "*.otf"):
            for font_path in sorted(root.glob(f"**/{extension}")):
                family_name = get_font_family_name(font_path) or font_path.stem
                normalized_family = re.sub(r"[^a-z0-9]", "", family_name.lower())
                if normalized_family == normalized_ass_font:
                    return font_path.parent

    return fallback_fonts_dir


def looks_like_arabic_font(font_name: str | None) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", (font_name or "").lower())
    return any(hint in normalized for hint in ARABIC_FONT_HINTS)


def choose_font_family_for_text(font_family: str, has_arabic: bool) -> str:
    """Prefer a bundled/user Arabic font for Arabic captions.

    This avoids relying on OS-level fallback when the selected display font has
    no Arabic glyphs, which can make the burned video differ from the preview.
    """
    if not has_arabic or looks_like_arabic_font(font_family):
        return font_family

    search_roots = [FONTS_DIR, FONTS_DIR / "users"]
    for root in search_roots:
        if not root.exists():
            continue
        for extension in ("*.ttf", "*.otf"):
            for font_path in sorted(root.glob(f"**/{extension}")):
                family_name = get_font_family_name(font_path)
                if looks_like_arabic_font(font_path.stem) or looks_like_arabic_font(
                    family_name
                ):
                    logger.info(
                        "Using Arabic-capable caption font %s instead of %s",
                        font_path.name,
                        font_family,
                    )
                    return font_path.stem

    return font_family


def contains_arabic_text(value: str) -> bool:
    return bool(ARABIC_TEXT_RE.search(value or ""))


def rtl_ass_text(value: str) -> str:
    """Keep Arabic in logical order while giving libass an explicit RTL paragraph."""
    return f"\u202B{value}\u202C"


def measure_subtitle_text(
    text: str,
    font_family: str,
    font_px: int,
) -> tuple[int, int]:
    """Measure subtitle text for custom ASS backgrounds.

    Pillow is used when available; the fallback intentionally overestimates a bit
    so the rounded box never clips Arabic glyphs or outlines.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_path = find_font_path(font_family, allow_all_user_fonts=True)
        if not font_path:
            normalized_family = re.sub(r"[^a-z0-9]", "", font_family.lower())
            for extension in ("*.ttf", "*.otf"):
                for candidate in FONTS_DIR.glob(f"**/{extension}"):
                    candidate_family = get_font_family_name(candidate)
                    normalized_candidate = re.sub(
                        r"[^a-z0-9]", "", (candidate_family or "").lower()
                    )
                    if normalized_candidate == normalized_family:
                        font_path = candidate
                        break
                if font_path:
                    break
        if font_path:
            font = ImageFont.truetype(str(font_path), font_px)
        else:
            font = ImageFont.load_default(size=font_px)

        image = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        direction = "rtl" if contains_arabic_text(text) else "ltr"
        try:
            bbox = draw.textbbox((0, 0), text, font=font, direction=direction)
        except (KeyError, ValueError):
            bbox = draw.textbbox((0, 0), text, font=font)
        width = max(1, int(bbox[2] - bbox[0]))
        height = max(font_px, int(bbox[3] - bbox[1]))
        return width, height
    except Exception:
        average_char_width = font_px * (0.62 if contains_arabic_text(text) else 0.56)
        width = int(max(font_px * 2, len(text) * average_char_width))
        height = int(font_px * 1.2)
        return width, height


def measure_subtitle_advance(
    text: str,
    font_family: str,
    font_px: int,
) -> float:
    """Measure shaped text advance for stable word-cell boundaries."""
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_path = find_font_path(font_family, allow_all_user_fonts=True)
        if font_path:
            font = ImageFont.truetype(str(font_path), font_px)
        else:
            font = ImageFont.load_default(size=font_px)

        image = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        direction = "rtl" if contains_arabic_text(text) else "ltr"
        try:
            return max(
                1.0,
                float(draw.textlength(text, font=font, direction=direction)),
            )
        except (KeyError, ValueError):
            return max(1.0, float(draw.textlength(text, font=font)))
    except Exception:
        return float(measure_subtitle_text(text, font_family, font_px)[0])


def rounded_rectangle_ass_path(width: int, height: int, radius: int) -> str:
    width = max(1, int(width))
    height = max(1, int(height))
    radius = max(0, min(int(radius), width // 2, height // 2))
    if radius == 0:
        return f"m 0 0 l {width} 0 l {width} {height} l 0 {height}"

    # Cubic Bezier approximation of a rounded rectangle.
    kappa = 0.55228475
    control = max(1, int(round(radius * kappa)))
    return (
        f"m {radius} 0 "
        f"l {width - radius} 0 "
        f"b {width - radius + control} 0 {width} {radius - control} {width} {radius} "
        f"l {width} {height - radius} "
        f"b {width} {height - radius + control} {width - radius + control} {height} {width - radius} {height} "
        f"l {radius} {height} "
        f"b {radius - control} {height} 0 {height - radius + control} 0 {height - radius} "
        f"l 0 {radius} "
        f"b 0 {radius - control} {radius - control} 0 {radius} 0"
    )


def build_subtitle_background_event(
    start: float,
    end: float,
    text: str,
    font_family: str,
    font_px: int,
    outline_px: int,
    pos_x: int,
    y_pos: int,
    caption_alignment: str,
    background_color: Optional[str],
    rotation: float = 0.0,
) -> str:
    text_width, text_height = measure_subtitle_text(text, font_family, font_px)
    is_arabic = contains_arabic_text(text)
    if is_arabic:
        # Pillow measures Arabic text much wider/taller than libass renders it
        # with HarfBuzz. Keep the custom rounded box visually tight.
        text_width = int(text_width * ARABIC_LIBASS_WIDTH_SCALE)
        # Arabic glyph height must stay constant from sentence to sentence.
        text_height = int(font_px * 0.62)
    pad_y = max(6, int(font_px * 0.22))
    pad_x = pad_y
    radius = max(8, int(font_px * 0.32))
    box_width = text_width + (pad_x * 2) + (outline_px * 2)
    box_text_height = text_height if is_arabic else max(font_px, text_height)
    box_height = box_text_height + (pad_y * 2) + (outline_px * 2)

    if caption_alignment == "left":
        box_left = pos_x - pad_x - outline_px
    elif caption_alignment == "right":
        box_left = pos_x - text_width - pad_x - outline_px
    else:
        box_left = pos_x - (box_width // 2)
        if is_arabic:
            box_left -= int(font_px * 0.03)
    box_top = y_pos - box_height + pad_y
    if is_arabic:
        # Cairo's Arabic ascenders sit above libass's visual center. Keep the
        # box height fixed, then lift it so top/bottom padding looks balanced.
        box_top -= int(font_px * 0.11)

    draw_path = rounded_rectangle_ass_path(box_width, box_height, radius)
    color_tag, alpha_tag = hex_to_ass_override_color(background_color, "#00000080")
    rotation_tag = (
        f"\\org({int(pos_x)},{int(y_pos)})\\frz{rotation:.3f}"
        if abs(rotation) > 0.001
        else ""
    )
    prefix = (
        f"{{\\an7\\pos({int(box_left)},{int(box_top)}){rotation_tag}\\p1\\bord0\\shad0"
        f"\\1c{color_tag}\\1a{alpha_tag}}}"
    )
    return (
        f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(end)},Default,,0,0,0,,"
        f"{prefix}{draw_path}"
    )


def rotated_ass_clip_tag(
    rect: tuple[int, int, int, int],
    origin_x: int,
    origin_y: int,
    rotation: float,
) -> str:
    """Return an ASS clip tag that follows rotated caption text."""
    x1, y1, x2, y2 = rect
    if abs(rotation) <= 0.001:
        return f"\\clip({x1},{y1},{x2},{y2})"

    radians = math.radians(rotation)
    cosine = math.cos(radians)
    sine = math.sin(radians)

    def rotate_point(x: int, y: int) -> tuple[int, int]:
        offset_x = x - origin_x
        offset_y = y - origin_y
        return (
            int(round(origin_x + offset_x * cosine - offset_y * sine)),
            int(round(origin_y + offset_x * sine + offset_y * cosine)),
        )

    points = [
        rotate_point(x1, y1),
        rotate_point(x2, y1),
        rotate_point(x2, y2),
        rotate_point(x1, y2),
    ]
    path = " ".join(
        [f"m {points[0][0]} {points[0][1]}"]
        + [f"l {x} {y}" for x, y in points[1:]]
    )
    return f"\\clip({path})"


def karaoke_word_clip_rect(
    chunk: List[Dict[str, Any]],
    active_index: int,
    font_family: str,
    font_px: int,
    pos_x: int,
    y_pos: int,
    caption_alignment: str,
    is_rtl: bool,
    measured_cells: Optional[List[tuple[int, int]]] = None,
) -> tuple[int, int, int, int]:
    """Return a clip rectangle for highlighting one word in a shaped full line."""
    outline_pad = max(4, int(font_px * 0.08))
    if measured_cells and 0 <= active_index < len(measured_cells):
        x1, x2 = measured_cells[active_index]
        y1 = y_pos - int(font_px * 1.25) - outline_pad
        y2 = y_pos + int(font_px * 0.35) + outline_pad
        return int(x1), int(y1), int(x2), int(y2)

    word_texts = [str(word.get("text", "")) for word in chunk]
    word_widths = [
        measure_subtitle_advance(word_text, font_family, font_px)
        for word_text in word_texts
    ]
    space_width = measure_subtitle_advance(" ", font_family, font_px)
    measured_full_width = measure_subtitle_advance(
        " ".join(word_texts),
        font_family,
        font_px,
    )
    composed_width = sum(word_widths) + (space_width * max(0, len(word_widths) - 1))
    if composed_width > 0:
        # Keep all word cells anchored to the shaped full-line width. This
        # absorbs font rounding/kerning differences without cumulative drift.
        normalization = measured_full_width / composed_width
        word_widths = [width * normalization for width in word_widths]
        space_width *= normalization
    full_width = measured_full_width
    if is_rtl:
        # Pillow and libass/HarfBuzz shape Cairo Arabic at consistently
        # different horizontal scales. This is the same calibrated scale used
        # by the subtitle background, and keeps the clip over the active word.
        word_widths = [width * ARABIC_LIBASS_WIDTH_SCALE for width in word_widths]
        space_width *= ARABIC_LIBASS_WIDTH_SCALE
        full_width *= ARABIC_LIBASS_WIDTH_SCALE

    outer_pad = max(outline_pad * 2, int(font_px * 0.22))
    # Adjacent active-word clips intentionally overlap inside whitespace. Since
    # only one highlight event is visible at a time, this removes hairline
    # uncoloured edges while never reaching a neighbouring glyph.
    space_cover = max(outline_pad, space_width * KARAOKE_SPACE_COVERAGE)

    if caption_alignment == "right":
        line_left = pos_x - full_width
    elif caption_alignment == "left":
        line_left = pos_x
    else:
        line_left = pos_x - (full_width / 2)

    if is_rtl:
        line_right = line_left + full_width
        offset_before = sum(word_widths[:active_index]) + (space_width * active_index)
        word_right = line_right - offset_before
        word_left = word_right - word_widths[active_index]
        left_pad = outer_pad if active_index == len(word_widths) - 1 else space_cover
        right_pad = outer_pad if active_index == 0 else space_cover
        x1 = word_left - left_pad
        x2 = word_right + right_pad
    else:
        offset_before = sum(word_widths[:active_index]) + (space_width * active_index)
        word_left = line_left + offset_before
        word_right = word_left + word_widths[active_index]
        left_pad = outer_pad if active_index == 0 else space_cover
        right_pad = outer_pad if active_index == len(word_widths) - 1 else space_cover
        x1 = word_left - left_pad
        x2 = word_right + right_pad

    y1 = y_pos - int(font_px * 1.25) - outline_pad
    y2 = y_pos + int(font_px * 0.35) + outline_pad
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def measure_libass_word_cells(
    word_texts: List[str],
    font_family: str,
    font_px: int,
    pos_x: int,
    y_pos: int,
    caption_alignment: str,
    is_rtl: bool,
    video_width: int,
    video_height: int,
) -> Optional[List[tuple[int, int]]]:
    """Measure word cells from the exact libass/HarfBuzz rasterizer used to burn captions."""
    if not word_texts:
        return None
    cache_key = (
        tuple(word_texts),
        font_family,
        font_px,
        pos_x,
        y_pos,
        caption_alignment,
        is_rtl,
        video_width,
        video_height,
    )
    if cache_key in _LIBASS_WORD_CELLS_CACHE:
        return _LIBASS_WORD_CELLS_CACHE[cache_key]

    if caption_alignment == "left":
        align_tag = "\\an1"
    elif caption_alignment == "right":
        align_tag = "\\an3"
    else:
        align_tag = "\\an2"

    full_line = " ".join(escape_ass_text(text) for text in word_texts)
    font_name = ass_font_name(font_family)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}
WrapStyle: 1
ScaledBorderAndShadow: yes
Language: {"ar" if is_rtl else "en"}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Measure,{font_name},{font_px},&H00FFFFFF,&H00FFFFFF,&H00000000,&HFF000000,-1,0,0,0,100,100,0,0,1,0,0,2,0,0,0,{"-1" if is_rtl else "1"}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:01.00,Measure,,0,0,0,,{{{align_tag}\\pos({pos_x},{y_pos})\\q2\\bord0\\shad0}}{full_line}
"""
    try:
        with tempfile.TemporaryDirectory(prefix="supoclip_ass_measure_") as temp_dir:
            temp_root = Path(temp_dir)
            ass_path = temp_root / "measure.ass"
            frame_path = temp_root / "measure.png"
            ass_path.write_text(header, encoding="utf-8")
            ass_filter = f"ass=filename={ffmpeg_escape_filter_path(ass_path)}"
            fonts_dir = resolve_ass_fonts_dir(ass_path, ass_fonts_dir(font_family))
            if fonts_dir:
                ass_filter += (
                    f":fontsdir={ffmpeg_escape_filter_value(str(fonts_dir))}"
                )
            result = run_ffmpeg_command(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c=black:s={video_width}x{video_height}:d=0.08:r=25",
                    "-vf",
                    ass_filter,
                    "-frames:v",
                    "1",
                    "-update",
                    "1",
                    str(frame_path),
                ],
                timeout=30,
            )
            if result.returncode != 0:
                return None
        frame = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            return None

        logical_cells = _libass_word_cells_from_frame(
            frame,
            len(word_texts),
            font_px,
            is_rtl,
            video_width,
        )
        if len(logical_cells) != len(word_texts):
            return None
        _LIBASS_WORD_CELLS_CACHE[cache_key] = logical_cells
        return logical_cells
    except Exception as error:
        logger.warning("Could not measure libass word cells: %s", error)
        return None


def _libass_word_cells_from_frame(
    frame: np.ndarray,
    word_count: int,
    font_px: int,
    is_rtl: bool,
    video_width: int,
) -> List[tuple[int, int]]:
    active_columns = np.any(frame > 12, axis=0)
    active_indexes = np.flatnonzero(active_columns)
    if active_indexes.size == 0:
        return []
    line_left = int(active_indexes[0])
    line_right = int(active_indexes[-1]) + 1
    gap_runs: List[tuple[int, int]] = []
    gap_start: Optional[int] = None
    for x_pos in range(line_left, line_right):
        if not active_columns[x_pos] and gap_start is None:
            gap_start = x_pos
        elif active_columns[x_pos] and gap_start is not None:
            gap_runs.append((gap_start, x_pos))
            gap_start = None
    if gap_start is not None:
        gap_runs.append((gap_start, line_right))

    required_gaps = word_count - 1
    if required_gaps:
        usable_gaps = [
            gap
            for gap in gap_runs
            if gap[1] - gap[0] >= max(2, int(round(font_px * 0.025)))
        ]
        if len(usable_gaps) < required_gaps:
            return []
        selected_gaps = sorted(
            sorted(
                usable_gaps,
                key=lambda gap: (gap[1] - gap[0], -gap[0]),
                reverse=True,
            )[:required_gaps],
            key=lambda gap: gap[0],
        )
        boundaries = [
            int(round((start + end) / 2))
            for start, end in selected_gaps
        ]
    else:
        boundaries = []

    edges = [max(0, line_left - 2), *boundaries, min(video_width, line_right + 2)]
    physical_cells = [
        (edges[index], edges[index + 1])
        for index in range(len(edges) - 1)
    ]
    return list(reversed(physical_cells)) if is_rtl else physical_cells


def measure_libass_word_cells_batch(
    word_groups: Sequence[List[str]],
    font_family: str,
    font_px: int,
    pos_x: int,
    y_pos: int,
    caption_alignment: str,
    is_rtl: bool,
    video_width: int,
    video_height: int,
) -> List[Optional[List[tuple[int, int]]]]:
    """Measure many shaped lines in one libass process instead of one per line."""
    results: List[Optional[List[tuple[int, int]]]] = [None] * len(word_groups)
    pending: Dict[tuple[Any, ...], Dict[str, Any]] = {}
    for index, words in enumerate(word_groups):
        cache_key = (
            tuple(words),
            font_family,
            font_px,
            pos_x,
            y_pos,
            caption_alignment,
            is_rtl,
            video_width,
            video_height,
        )
        cached = _LIBASS_WORD_CELLS_CACHE.get(cache_key)
        if cached is not None:
            results[index] = cached
            continue
        entry = pending.setdefault(
            cache_key,
            {"words": words, "indexes": []},
        )
        entry["indexes"].append(index)
    if not pending:
        return results

    if caption_alignment == "left":
        align_tag = "\\an1"
    elif caption_alignment == "right":
        align_tag = "\\an3"
    else:
        align_tag = "\\an2"

    font_name = ass_font_name(font_family)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}
WrapStyle: 1
ScaledBorderAndShadow: yes
Language: {"ar" if is_rtl else "en"}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Measure,{font_name},{font_px},&H00FFFFFF,&H00FFFFFF,&H00000000,&HFF000000,-1,0,0,0,100,100,0,0,1,0,0,2,0,0,0,{"-1" if is_rtl else "1"}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    entries = list(pending.items())
    frame_step = 0.5
    events = []
    for entry_index, (_, entry) in enumerate(entries):
        start = entry_index * frame_step
        end = start + frame_step - 0.02
        full_line = " ".join(escape_ass_text(text) for text in entry["words"])
        events.append(
            f"Dialogue: 0,{ass_timestamp(start)},{ass_timestamp(end)},Measure,,0,0,0,,"
            f"{{{align_tag}\\pos({pos_x},{y_pos})\\q2\\bord0\\shad0}}{full_line}"
        )

    try:
        with tempfile.TemporaryDirectory(prefix="supoclip_ass_measure_batch_") as temp_dir:
            temp_root = Path(temp_dir)
            ass_path = temp_root / "measure.ass"
            frame_pattern = temp_root / "measure_%04d.png"
            ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
            ass_filter = f"ass=filename={ffmpeg_escape_filter_path(ass_path)}"
            fonts_dir = resolve_ass_fonts_dir(ass_path, ass_fonts_dir(font_family))
            if fonts_dir:
                ass_filter += f":fontsdir={ffmpeg_escape_filter_value(str(fonts_dir))}"
            result = run_ffmpeg_command(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    (
                        f"color=c=black:s={video_width}x{video_height}:"
                        f"d={len(entries) * frame_step:.3f}:r=2"
                    ),
                    "-vf",
                    ass_filter,
                    "-frames:v",
                    str(len(entries)),
                    str(frame_pattern),
                ],
                timeout=max(30, len(entries) * 3),
            )
            if result.returncode != 0:
                return results
            frames = sorted(temp_root.glob("measure_*.png"))
            for (cache_key, entry), frame_path in zip(entries, frames):
                frame = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
                if frame is None:
                    continue
                cells = _libass_word_cells_from_frame(
                    frame,
                    len(entry["words"]),
                    font_px,
                    is_rtl,
                    video_width,
                )
                if len(cells) != len(entry["words"]):
                    continue
                _LIBASS_WORD_CELLS_CACHE[cache_key] = cells
                for index in entry["indexes"]:
                    results[index] = cells
        return results
    except Exception as error:
        logger.warning("Could not batch-measure libass word cells: %s", error)
        return results


def build_karaoke_word_windows(
    chunk: List[Dict[str, Any]],
    event_start: float,
    event_end: float,
    silence_intervals: Sequence[tuple[float, float]] = (),
) -> List[tuple[float, float]]:
    """Build contiguous highlight windows with a small human-perception lag."""
    if not chunk:
        return []

    def visual_lag(word: Dict[str, Any], previous_end: Optional[float]) -> float:
        start = float(word["start"])
        end = float(word.get("end", start))
        duration = max(0.01, end - start)
        duration_lag = max(
            KARAOKE_HIGHLIGHT_LAG_SECONDS,
            min(KARAOKE_MAX_VISUAL_LAG_SECONDS, duration * 0.30),
        )
        pause_lag = (
            min(0.05, max(0.0, start - previous_end) * 0.25)
            if previous_end is not None
            else 0.0
        )
        desired_lag = min(
            KARAOKE_MAX_VISUAL_LAG_SECONDS,
            duration_lag + pause_lag,
        )
        minimum_visible = min(0.11, max(0.045, duration * 0.30))
        return min(desired_lag, max(0.0, duration - minimum_visible))

    def move_to_audible_onset(timestamp: float) -> float:
        for silence_start, silence_end in silence_intervals:
            if silence_start <= timestamp <= silence_end:
                return min(
                    event_end,
                    silence_end + KARAOKE_SPEECH_ONSET_PAD_SECONDS,
                )
            if silence_start > timestamp:
                break
        return timestamp

    boundaries: List[float] = []
    for idx in range(len(chunk) - 1):
        word = chunk[idx]
        next_word = chunk[idx + 1]
        next_start = float(next_word["start"])
        word_end = float(word.get("end", next_start))
        timestamp_hold = min(
            max(word_end, next_start),
            next_start + KARAOKE_MAX_END_HOLD_SECONDS,
        )
        boundary = max(
            next_start + visual_lag(next_word, word_end),
            timestamp_hold,
        )
        boundary = move_to_audible_onset(boundary)
        if boundaries:
            boundary = max(boundary, boundaries[-1])
        boundaries.append(max(event_start, min(boundary, event_end)))

    windows: List[tuple[float, float]] = []
    window_start = move_to_audible_onset(min(
        event_end,
        max(event_start, float(chunk[0]["start"]) + visual_lag(chunk[0], None)),
    ))
    for idx in range(len(chunk)):
        window_end = boundaries[idx] if idx < len(boundaries) else event_end
        if window_end <= window_start:
            window_end = min(event_end, window_start + 0.01)
        windows.append((window_start, window_end))
        window_start = window_end
    return windows


def detect_karaoke_silence_intervals(video_path: Path) -> List[tuple[float, float]]:
    """Return merged true-pause intervals used to prevent highlights firing in silence."""
    if not video_path.exists():
        return []
    try:
        result = run_ffmpeg_command(
            [
                "ffmpeg",
                "-hide_banner",
                "-i",
                str(video_path),
                "-vn",
                "-af",
                (
                    f"silencedetect=noise={KARAOKE_SILENCE_NOISE_DB}dB:"
                    f"d={KARAOKE_SILENCE_MIN_SECONDS}"
                ),
                "-f",
                "null",
                "-",
            ],
            timeout=300,
        )
        if result.returncode != 0:
            return []
        starts = [
            float(value)
            for value in re.findall(r"silence_start:\s*([0-9.]+)", result.stderr)
        ]
        ends = [
            float(value)
            for value in re.findall(r"silence_end:\s*([0-9.]+)", result.stderr)
        ]
        intervals = [
            (start, end)
            for start, end in zip(starts, ends)
            if end > start
        ]
        merged: List[tuple[float, float]] = []
        for start, end in intervals:
            if (
                merged
                and start - merged[-1][1] <= KARAOKE_SILENCE_MERGE_GAP_SECONDS
            ):
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged
    except Exception as error:
        logger.warning("Could not detect karaoke silence intervals: %s", error)
        return []


def word_ends_sentence(text: str) -> bool:
    return bool(SENTENCE_END_RE.search((text or "").strip()))


def extend_keep_ranges_to_sentence_boundary(
    video_path: Path,
    keep_ranges: List[Tuple[float, float]],
    max_extension_seconds: float = CLIP_END_SENTENCE_EXTENSION_SECONDS,
    padding_seconds: float = CLIP_END_PADDING_SECONDS,
) -> List[Tuple[float, float]]:
    """Extend the final source range when a clip end lands mid-sentence."""
    normalized = normalize_source_ranges(keep_ranges)
    if not normalized:
        return []

    last_start, last_end = normalized[-1]
    transcript_data = load_cached_transcript_data(video_path)
    if not transcript_data or not transcript_data.get("words"):
        return normalized

    try:
        source_duration = ffprobe_duration(video_path)
    except Exception:
        source_duration = None

    cap_end = last_end + max(0.0, max_extension_seconds)
    if source_duration is not None:
        cap_end = min(cap_end, source_duration)
    if cap_end <= last_end:
        return normalized

    nearby_words = get_absolute_words_in_range(
        transcript_data,
        max(0.0, last_end - 6.0),
        cap_end,
    )
    if not nearby_words:
        return normalized

    boundary_words = [
        word for word in nearby_words if float(word["start"]) <= last_end + 0.05
    ]
    last_boundary_word = boundary_words[-1] if boundary_words else None
    if (
        last_boundary_word
        and float(last_boundary_word["end"]) <= last_end + 0.05
        and word_ends_sentence(str(last_boundary_word.get("text", "")))
    ):
        return normalized

    extended_end = last_end
    for word in nearby_words:
        word_end = float(word["end"])
        if word_end <= last_end + 0.05:
            continue
        extended_end = max(extended_end, word_end)
        if word_ends_sentence(str(word.get("text", ""))):
            extended_end += max(0.0, padding_seconds)
            break

    if extended_end <= last_end:
        return normalized
    if source_duration is not None:
        extended_end = min(extended_end, source_duration)
    extended_end = min(extended_end, cap_end + max(0.0, padding_seconds))

    if extended_end - last_start <= 0.05:
        return normalized

    return [*normalized[:-1], (last_start, extended_end)]



def build_assemblyai_ass_subtitles(
    video_path: Path,
    clip_start: float,
    clip_end: float,
    video_width: int,
    video_height: int,
    output_ass_path: Path,
    font_family: str = "THEBOLDFONT",
    font_size: int = 24,
    font_color: str = "#FFFFFF",
    caption_template: str = "default",
    keep_ranges: Optional[List[Tuple[float, float]]] = None,
    caption_alignment: str = "center",
    caption_background_enabled: bool = True,
    caption_background_color: str = "#00000080",
    caption_position_x: Optional[float] = None,
    caption_position_y: Optional[float] = None,
    caption_rotation: float = 0.0,
    caption_highlight_color: Optional[str] = None,
) -> bool:
    """Generate ASS subtitles from cached AssemblyAI word timings."""
    transcript_data = load_cached_transcript_data(video_path)
    if not transcript_data or not transcript_data.get("words"):
        logger.warning("No cached transcript data available for ASS subtitles")
        return False

    template = get_template(caption_template)
    effective_font_family = font_family or template["font_family"]
    effective_font_size = int(font_size) if font_size else int(template["font_size"])
    effective_font_color = font_color or template["font_color"]
    effective_highlight_color = caption_highlight_color or template.get(
        "highlight_color", "#FFD700"
    )
    animation = template.get("animation", "none")

    if keep_ranges:
        relevant_words = get_words_for_keep_ranges(transcript_data, keep_ranges)
    else:
        relevant_words = get_words_in_range(transcript_data, clip_start, clip_end)
    if not relevant_words:
        logger.warning("No words found in clip timerange for ASS subtitles")
        return False

    has_arabic = any(contains_arabic_text(word.get("text") or "") for word in relevant_words)
    effective_font_family = choose_font_family_for_text(
        effective_font_family,
        has_arabic,
    )

    primary = hex_to_ass_color(effective_font_color)
    highlight = hex_to_ass_color(effective_highlight_color, "#FFD700")
    primary_tag = hex_to_ass_color(effective_font_color, include_alpha=False)
    highlight_tag = hex_to_ass_color(
        effective_highlight_color, "#FFD700", include_alpha=False
    )
    outline = hex_to_ass_color(template.get("stroke_color") or "#000000", "#000000")

    # Use task settings for background if provided, else template.
    use_background = caption_background_enabled if caption_background_enabled is not None else template.get("background", False)
    back_color_hex = caption_background_color if caption_background_color else template.get("background_color")

    font_px = get_scaled_font_size(effective_font_size, video_width, video_height)
    outline_px = int(template.get("stroke_width", 2) or 0)
    shadow_px = 2 if template.get("shadow") else 0
    pos_y = (
        max(0.02, min(0.98, float(caption_position_y)))
        if caption_position_y is not None
        else float(template.get("position_y", 0.75))
    )
    y_pos = int(video_height * pos_y)
    rotation = max(-45.0, min(45.0, float(caption_rotation or 0.0)))
    font_name = ass_font_name(effective_font_family)
    style_encoding = -1 if has_arabic else 1
    ass_outline_color = outline
    ass_back_color = "&HFF000000"
    ass_outline_px = outline_px

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}
WrapStyle: 1
ScaledBorderAndShadow: yes
Language: {"ar" if has_arabic else "en"}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_px},&H00FFFFFF,&H000000FF,{ass_outline_color},{ass_back_color},-1,0,0,0,100,100,0,0,1,{ass_outline_px},{shadow_px},2,10,10,10,{style_encoding}
Style: Karaoke,{font_name},{font_px},&H00FFFFFF,&H000000FF,{ass_outline_color},{ass_back_color},-1,0,0,0,100,100,0,0,1,{ass_outline_px},{shadow_px},2,10,10,10,{style_encoding}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: List[str] = []
    karaoke_silence_intervals = (
        detect_karaoke_silence_intervals(video_path)
        if animation == "karaoke" and has_arabic
        else []
    )

    if caption_alignment == "left":
        align_tag = "\\an1"
        default_pos_x = 60
    elif caption_alignment == "right":
        align_tag = "\\an3"
        default_pos_x = video_width - 60
    else:
        align_tag = "\\an2"
        default_pos_x = video_width // 2

    pos_x = (
        int(video_width * max(0.02, min(0.98, float(caption_position_x))))
        if caption_position_x is not None
        else default_pos_x
    )
    rotation_tag = (
        f"\\org({pos_x},{y_pos})\\frz{rotation:.3f}"
        if abs(rotation) > 0.001
        else ""
    )
    base_prefix = f"{{{align_tag}\\pos({pos_x},{y_pos}){rotation_tag}}}"
    caption_chunks = group_caption_words(relevant_words, caption_template)
    measured_arabic_cells: Dict[int, Optional[List[tuple[int, int]]]] = {}
    if animation == "karaoke":
        arabic_chunk_indexes = [
            index
            for index, chunk in enumerate(caption_chunks)
            if any(contains_arabic_text(str(word.get("text") or "")) for word in chunk)
        ]
        batch_measurements = measure_libass_word_cells_batch(
            [
                [str(word["text"]) for word in caption_chunks[index]]
                for index in arabic_chunk_indexes
            ],
            effective_font_family,
            font_px,
            pos_x,
            y_pos,
            caption_alignment,
            is_rtl=True,
            video_width=video_width,
            video_height=video_height,
        )
        measured_arabic_cells = dict(zip(arabic_chunk_indexes, batch_measurements))

    for chunk_index, chunk in enumerate(caption_chunks):
        chunk_end = chunk[-1]["end"]
        chunk_text = " ".join(escape_ass_text(word["text"]) for word in chunk)
        is_chunk_arabic = any(0x0600 <= ord(c) <= 0x06FF for c in chunk_text)

        if animation == "karaoke":
            event_start = float(chunk[0]["start"])
            event_end = float(chunk_end)
            if event_end <= event_start:
                event_end = event_start + 0.05
            if use_background and back_color_hex:
                events.append(
                    build_subtitle_background_event(
                        event_start,
                        event_end,
                        " ".join(word["text"] for word in chunk),
                        effective_font_family,
                        font_px,
                        outline_px,
                        pos_x,
                        y_pos,
                        caption_alignment,
                        back_color_hex,
                        rotation,
                    )
                )

            if is_chunk_arabic:
                words_escaped = [escape_ass_text(str(word["text"])) for word in chunk]
                word_windows = build_karaoke_word_windows(
                    chunk,
                    event_start,
                    event_end,
                    karaoke_silence_intervals,
                )
                measured_cells = measured_arabic_cells.get(chunk_index)
                if measured_cells is None:
                    measured_cells = measure_libass_word_cells(
                        [str(word["text"]) for word in chunk],
                        effective_font_family,
                        font_px,
                        pos_x,
                        y_pos,
                        caption_alignment,
                        is_rtl=True,
                        video_width=video_width,
                        video_height=video_height,
                    )

                # Keep Arabic as one uninterrupted logical run. Any ASS tags
                # inserted between words can split HarfBuzz shaping runs and
                # replace connected letters with malformed isolated glyphs.
                full_line = " ".join(words_escaped)
                base_line = f"{{\\q2\\1c{primary_tag}}}{full_line}"

                events.append(
                    f"Dialogue: 1,{ass_timestamp(event_start)},{ass_timestamp(event_end)},Karaoke,,0,0,0,,{base_prefix}{base_line}"
                )

                # Render the same fully shaped line for every highlight event,
                # and reveal only the active word with a clip rectangle. The
                # clip tag lives before the text, so Arabic shaping and word
                # order remain identical to the base line.
                for active_idx, (word_start, word_end) in enumerate(word_windows):
                    clip_x1, clip_y1, clip_x2, clip_y2 = karaoke_word_clip_rect(
                        chunk,
                        active_idx,
                        effective_font_family,
                        font_px,
                        pos_x,
                        y_pos,
                        caption_alignment,
                        is_rtl=True,
                        measured_cells=measured_cells,
                    )
                    highlight_line = (
                        f"{{\\q2\\bord0\\shad0\\1c{highlight_tag}"
                        f"{rotated_ass_clip_tag((clip_x1, clip_y1, clip_x2, clip_y2), pos_x, y_pos, rotation)}}}"
                        f"{full_line}"
                    )
                    events.append(
                        f"Dialogue: 2,{ass_timestamp(word_start)},{ass_timestamp(word_end)},Karaoke,,0,0,0,,{base_prefix}{highlight_line}"
                    )
            else:
                # English karaoke: \kf tags (native ASS karaoke, LTR sweep).
                # PrimaryColour = highlight (fill target), SecondaryColour = base (before fill)
                parts = []
                for idx, word in enumerate(chunk):
                    w_start = float(word["start"])
                    w_end = float(chunk[idx + 1]["start"]) if idx + 1 < len(chunk) else chunk_end
                    if w_end <= w_start:
                        w_end = w_start + 0.05

                    kf_duration = max(1, int((w_end - w_start) * 100))
                    text = escape_ass_text(word["text"])
                    parts.append(f"{{\\kf{kf_duration}}}{text}")

                line = " ".join(parts)
                # Karaoke Text (Text + Box)
                karaoke_prefix = f"{{{align_tag}\\pos({pos_x},{y_pos}){rotation_tag}\\1c{highlight_tag}\\2c{primary_tag}}}"

                events.append(f"Dialogue: 1,{ass_timestamp(event_start)},{ass_timestamp(event_end)},Karaoke,,0,0,0,,{karaoke_prefix}{line}")
        else:
            start = float(chunk[0]["start"])
            end = float(chunk_end)
            if end <= start:
                end = start + 0.05
            if use_background and back_color_hex:
                events.append(
                    build_subtitle_background_event(
                        start,
                        end,
                        " ".join(word["text"] for word in chunk),
                        effective_font_family,
                        font_px,
                        outline_px,
                        pos_x,
                        y_pos,
                        caption_alignment,
                        back_color_hex,
                        rotation,
                    )
                )
            effect_prefix = base_prefix
            if animation == "fade":
                effect_prefix = f"{base_prefix}{{\\fad(150,150)}}"
            elif animation == "pop":
                effect_prefix = (
                    f"{base_prefix}{{\\fscx92\\fscy92\\t(0,140,\\fscx108\\fscy108)"
                    f"\\t(140,260,\\fscx100\\fscy100)}}"
                )

            if is_chunk_arabic:
                chunk_text = rtl_ass_text(chunk_text)

            events.append(
                f"Dialogue: 1,{ass_timestamp(start)},{ass_timestamp(end)},Default,,0,0,0,,{effect_prefix}{chunk_text}"
            )

    output_ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    logger.info("Wrote ASS subtitles: %s (%d events)", output_ass_path, len(events))
    return True


def count_scene_cuts(video_path: Path, threshold: float = 0.35) -> int:
    """Count likely scene cuts in a clip using ffmpeg's scene score."""
    result = run_ffmpeg_command(
        [
            "ffmpeg",
            *ffmpeg_hw_decode_input_args(video_path),
            "-i",
            str(video_path),
            "-filter:v",
            f"select='gt(scene,{threshold})',showinfo",
            "-f",
            "null",
            "-",
        ],
        timeout=300,
    )
    if result.returncode != 0:
        return 0
    return len(re.findall(r"pts_time:", result.stderr))


def parse_motion_metadata(path: Path) -> Tuple[List[float], List[float]]:
    times: List[float] = []
    values: List[float] = []
    current_time: Optional[float] = None
    for line in path.read_text(errors="ignore").splitlines():
        time_match = re.search(r"pts_time:([0-9.]+)", line)
        if time_match:
            current_time = float(time_match.group(1))
            continue
        value_match = re.search(r"lavfi\.signalstats\.YAVG=([0-9.]+)", line)
        if value_match and current_time is not None:
            times.append(current_time)
            values.append(float(value_match.group(1)))
            current_time = None
    return times, values


def smooth_values(values: List[float], window: int = 15) -> List[float]:
    if not values:
        return []
    smoothed: List[float] = []
    half = window // 2
    for idx in range(len(values)):
        start = max(0, idx - half)
        end = min(len(values), idx + half + 1)
        smoothed.append(sum(values[start:end]) / (end - start))
    return smoothed


def build_speaker_timeline_from_motion(
    times: List[float],
    left_values: List[float],
    right_values: List[float],
    min_duration: float = 1.0,
) -> List[Dict[str, Any]]:
    if not times or len(left_values) != len(right_values):
        return []

    def normalize(values: List[float]) -> List[float]:
        mean_value = sum(values) / max(len(values), 1)
        return [value / mean_value if mean_value > 0 else 0.0 for value in values]

    left = smooth_values(normalize(left_values))
    right = smooth_values(normalize(right_values))
    if not left or not right:
        return []

    margin = 1.15
    current = 0 if left[0] >= right[0] else 1
    speakers: List[int] = []
    for left_value, right_value in zip(left, right):
        if current == 0 and right_value > left_value * margin:
            current = 1
        elif current == 1 and left_value > right_value * margin:
            current = 0
        speakers.append(current)

    segments: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(speakers):
        end_idx = idx
        while end_idx + 1 < len(speakers) and speakers[end_idx + 1] == speakers[idx]:
            end_idx += 1
        seg_start = times[idx]
        seg_end = times[min(end_idx + 1, len(times) - 1)]
        if seg_end <= seg_start:
            seg_end = seg_start + 0.05
        segments.append(
            {
                "start": seg_start,
                "end": seg_end,
                "speaker": "left" if speakers[idx] == 0 else "right",
            }
        )
        idx = end_idx + 1

    merged: List[Dict[str, Any]] = []
    for segment in segments:
        if merged and segment["end"] - segment["start"] < min_duration:
            merged[-1]["end"] = segment["end"]
            continue
        if merged and merged[-1]["speaker"] == segment["speaker"]:
            merged[-1]["end"] = segment["end"]
            continue
        merged.append(segment)
    return merged


def cluster_two_face_regions(
    face_centers: List[Tuple[int, int, int, float]],
    width: int,
    height: int,
) -> Optional[Dict[str, Dict[str, int]]]:
    """Approximate left/right face regions from sampled face centers."""
    if len(face_centers) < 2:
        return None

    median_x = float(np.median([face[0] for face in face_centers]))
    left_faces = [face for face in face_centers if face[0] <= median_x]
    right_faces = [face for face in face_centers if face[0] > median_x]
    if not left_faces or not right_faces:
        return None

    def region(faces: List[Tuple[int, int, int, float]]) -> Dict[str, int]:
        center_x = int(np.median([face[0] for face in faces]))
        center_y = int(np.median([face[1] for face in faces]))
        face_size = int(np.sqrt(max(1, float(np.median([face[2] for face in faces])))))
        roi_w = max(80, int(face_size * 1.4))
        roi_h = max(70, int(face_size * 0.9))
        roi_x = clamp_even(center_x - roi_w // 2, 0, max(0, width - roi_w))
        roi_y = clamp_even(center_y, 0, max(0, height - roi_h))
        tile_w = min(width, max(160, int(face_size * 2.8)))
        tile_h = min(height, max(160, int(face_size * 2.4)))
        tile_x = clamp_even(center_x - tile_w // 2, 0, max(0, width - tile_w))
        tile_y = clamp_even(center_y - int(tile_h * 0.42), 0, max(0, height - tile_h))
        return {
            "center_x": center_x,
            "center_y": center_y,
            "roi_x": roi_x,
            "roi_y": roi_y,
            "roi_w": round_to_even(min(roi_w, width - roi_x)),
            "roi_h": round_to_even(min(roi_h, height - roi_y)),
            "tile_x": tile_x,
            "tile_y": tile_y,
            "tile_w": round_to_even(min(tile_w, width - tile_x)),
            "tile_h": round_to_even(min(tile_h, height - tile_y)),
        }

    left = region(left_faces)
    right = region(right_faces)
    if abs(right["center_x"] - left["center_x"]) < width * 0.15:
        return None
    return {"left": left, "right": right}


def build_pan_expression(
    timeline: List[Dict[str, Any]], left_x: int, right_x: int
) -> str:
    if not timeline:
        return str(left_x)
    def x_for(speaker: str) -> int:
        return left_x if speaker == "left" else right_x
    expression = str(x_for(timeline[-1]["speaker"]))
    for segment in reversed(timeline[:-1]):
        expression = (
            f"if(lt(t\\,{segment['end']:.4f})\\,{x_for(segment['speaker'])}\\,{expression})"
        )
    return expression


def detect_speaker_reframe_plan(
    clip_path: Path,
    output_format: str,
) -> Optional[Dict[str, Any]]:
    """Build a speaker-aware pan or split-screen plan for a trimmed clip."""
    try:
        width, height = ffprobe_video_size(clip_path)
        if width / max(height, 1) <= 1.2:
            return None

        scene_cuts = count_scene_cuts(clip_path)
        if scene_cuts > 2 and output_format != "vertical_split":
            logger.info("Skipping speaker reframe: %d scene cuts detected", scene_cuts)
            return None

        duration = ffprobe_duration(clip_path)
        face_centers = detect_faces_in_clip(clip_path, 0, min(duration, 12.0))
        regions = cluster_two_face_regions(face_centers, width, height)
        if not regions:
            return None

        crop_w = round_to_even(min(width, int(height * 9 / 16)))
        left_x = clamp_even(
            regions["left"]["center_x"] - crop_w // 2,
            0,
            max(0, width - crop_w),
        )
        right_x = clamp_even(
            regions["right"]["center_x"] - crop_w // 2,
            0,
            max(0, width - crop_w),
        )

        if output_format == "vertical_split":
            return {
                "mode": "split",
                "width": width,
                "height": height,
                "regions": regions,
            }

        with tempfile.TemporaryDirectory(prefix="supoclip_motion_") as motion_dir:
            left_motion = Path(motion_dir) / "left.txt"
            right_motion = Path(motion_dir) / "right.txt"
            left = regions["left"]
            right = regions["right"]
            filter_complex = (
                f"[0:v]split=2[l][r];"
                f"[l]crop={left['roi_w']}:{left['roi_h']}:{left['roi_x']}:{left['roi_y']},"
                f"format=gray,tblend=all_mode=difference,signalstats,"
                f"metadata=mode=print:key=lavfi.signalstats.YAVG:file={ffmpeg_escape_filter_path(left_motion)}[lo];"
                f"[r]crop={right['roi_w']}:{right['roi_h']}:{right['roi_x']}:{right['roi_y']},"
                f"format=gray,tblend=all_mode=difference,signalstats,"
                f"metadata=mode=print:key=lavfi.signalstats.YAVG:file={ffmpeg_escape_filter_path(right_motion)}[ro]"
            )
            result = run_ffmpeg_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(clip_path),
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[lo]",
                    "-f",
                    "null",
                    "-",
                    "-map",
                    "[ro]",
                    "-f",
                    "null",
                    "-",
                ],
                timeout=300,
            )
            if result.returncode != 0:
                return None
            times, left_values = parse_motion_metadata(left_motion)
            _, right_values = parse_motion_metadata(right_motion)
            timeline = build_speaker_timeline_from_motion(
                times,
                left_values,
                right_values,
            )
            if len(timeline) < 2:
                return None

        return {
            "mode": "pan",
            "width": width,
            "height": height,
            "crop_w": crop_w,
            "crop_h": height,
            "x_expression": build_pan_expression(timeline, left_x, right_x),
            "timeline": timeline,
        }
    except Exception as exc:
        logger.warning("Speaker reframe planning failed: %s", exc)
        return None


def _speaker_intervals_for_reframe(
    video_path: Path,
    start_offset: float,
    duration: float,
) -> List[Dict[str, Any]]:
    """Return diarized word intervals on the timeline being reframed."""
    transcript_data = load_cached_transcript_data(video_path)
    if not transcript_data:
        return []
    intervals: List[Dict[str, Any]] = []
    for word in transcript_data.get("words", []):
        speaker = word.get("speaker")
        if speaker is None:
            continue
        start = float(word.get("start", 0)) / 1000.0 - start_offset
        end = float(word.get("end", word.get("start", 0))) / 1000.0 - start_offset
        if end < 0 or start > duration:
            continue
        intervals.append(
            {
                "start": max(0.0, start),
                "end": min(duration, max(start + 0.02, end)),
                "speaker": str(speaker),
            }
        )
    intervals.sort(key=lambda item: (float(item["start"]), float(item["end"])))
    merged: List[Dict[str, Any]] = []
    for interval in intervals:
        if (
            merged
            and merged[-1]["speaker"] == interval["speaker"]
            and float(interval["start"]) <= float(merged[-1]["end"]) + 0.65
        ):
            merged[-1]["end"] = max(
                float(merged[-1]["end"]),
                float(interval["end"]),
            )
        else:
            merged.append(dict(interval))
    return merged


def detect_smart_reframe_plan(
    clip_path: Path,
    output_format: str,
    source_range: Optional[Tuple[float, float]] = None,
    camera_tracking: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build an all-face, speaker-aware dynamic framing plan."""
    try:
        source_duration = ffprobe_duration(clip_path)
        analysis_start = source_range[0] if source_range else 0.0
        analysis_end = source_range[1] if source_range else source_duration
        duration = max(0.0, analysis_end - analysis_start)
        if duration <= 0.1:
            return None

        tracks, frame_times, width, height = detect_face_tracks_in_clip(
            clip_path,
            analysis_start,
            analysis_end,
        )
        if not tracks:
            return None
        speaker_intervals = _speaker_intervals_for_reframe(
            clip_path,
            analysis_start if source_range else 0.0,
            duration,
        )
        timeline = build_layout_timeline(
            tracks,
            frame_times,
            duration,
            output_format,
            width,
            height,
            speaker_intervals,
        )
        if not timeline:
            return None
        timeline[0]["start"] = 0.0
        timeline[-1]["end"] = duration
        tracks_by_id = {track.track_id: track for track in tracks}
        planned_segments: List[Dict[str, Any]] = []
        for segment in timeline:
            track_ids = [
                track_id
                for track_id in segment["track_ids"]
                if track_id in tracks_by_id
            ]
            if not track_ids:
                continue
            if segment["mode"] == "split" and len(track_ids) >= 2:
                crops = [
                    split_crop_for_box(
                        track_box_for_segment(
                            tracks_by_id[track_id],
                            segment["start"],
                            segment["end"],
                        ),
                        width,
                        height,
                    )
                    for track_id in track_ids[:2]
                ]
                planned_segments.append(
                    {
                        **segment,
                        "scene": tracks_by_id[track_ids[0]].scene,
                        "track_ids": track_ids[:2],
                        "crops": crops,
                    }
                )
            else:
                track_id = track_ids[0]
                scene = tracks_by_id[track_id].scene
                window = {
                    "start": float(segment["start"]),
                    "end": float(segment["end"]),
                    "track_id": track_id,
                }
                if (
                    planned_segments
                    and planned_segments[-1]["mode"] == "single"
                    and planned_segments[-1].get("scene") == scene
                    and planned_segments[-1]["track_ids"][-1] == track_id
                    and abs(
                        float(planned_segments[-1]["end"]) - float(segment["start"])
                    )
                    <= 0.05
                ):
                    planned_segments[-1]["end"] = float(segment["end"])
                    planned_segments[-1]["track_windows"].append(window)
                    planned_segments[-1]["track_ids"] = list(
                        dict.fromkeys(planned_segments[-1]["track_ids"] + [track_id])
                    )
                else:
                    planned_segments.append(
                        {
                            **segment,
                            "mode": "single",
                            "scene": scene,
                            "track_ids": [track_id],
                            "track_windows": [window],
                        }
                    )
        if not planned_segments:
            return None

        scene_cuts = refine_scene_cut_times(
            clip_path,
            analysis_start,
            duration,
            tracks,
        )
        for index in range(1, len(planned_segments)):
            previous = planned_segments[index - 1]
            current = planned_segments[index]
            current_scene = current.get("scene")
            if current_scene == previous.get("scene") or current_scene not in scene_cuts:
                continue
            boundary = max(
                float(previous["start"]) + 0.04,
                min(float(current["end"]) - 0.04, scene_cuts[current_scene]),
            )
            previous["end"] = boundary
            current["start"] = boundary
            if previous.get("track_windows"):
                previous["track_windows"][-1]["end"] = boundary
            if current.get("track_windows"):
                current["track_windows"][0]["start"] = boundary

        for segment in planned_segments:
            if segment["mode"] != "single":
                continue
            if camera_tracking:
                path = build_stabilized_camera_path(
                    segment["track_windows"],
                    tracks_by_id,
                    width,
                    height,
                )
                if not path:
                    return None
                segment["camera_path"] = path
                first = path[0]
            else:
                track_id = int(segment["track_windows"][0]["track_id"])
                crop = portrait_crop_for_box(
                    track_box_for_segment(
                        tracks_by_id[track_id],
                        float(segment["start"]),
                        float(segment["end"]),
                    ),
                    width,
                    height,
                )
                first = {
                    "x": crop[0],
                    "y": crop[1],
                    "width": crop[2],
                    "height": crop[3],
                }
            segment["crops"] = [
                (
                    int(round(first["x"])),
                    int(round(first["y"])),
                    int(round(first["width"])),
                    int(round(first["height"])),
                )
            ]
        if not camera_tracking:
            planned_segments = coalesce_nearby_fixed_single_segments(
                planned_segments,
                tracks_by_id,
            )
        if output_format == "vertical":
            planned_segments = apply_editorial_transition_variety(planned_segments)
        mode_counts = {
            mode: sum(1 for segment in planned_segments if segment["mode"] == mode)
            for mode in {"single", "split"}
        }
        logger.info(
            "Smart framing plan: %d tracks, %d segments (%d single, %d split), "
            "%d diarized words, camera_tracking=%s",
            len(tracks),
            len(planned_segments),
            mode_counts["single"],
            mode_counts["split"],
            len(speaker_intervals),
            camera_tracking,
        )
        return {
            "mode": "smart",
            "width": width,
            "height": height,
            "duration": duration,
            "segments": planned_segments,
        }
    except Exception as exc:
        logger.warning("Smart framing planning failed: %s", exc)
        return None


def _even_crop(
    crop: Tuple[int, int, int, int],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    x, y, crop_width, crop_height = crop
    crop_width = clamp_even(crop_width, 2, width)
    crop_height = clamp_even(crop_height, 2, height)
    x = clamp_even(x, 0, max(0, width - crop_width))
    y = clamp_even(y, 0, max(0, height - crop_height))
    return x, y, crop_width, crop_height


def _camera_axis_expression(
    path: Sequence[Dict[str, float]],
    axis: str,
    segment_start: float,
) -> str:
    """Create a continuous smoothstep expression for one crop axis."""
    values = [float(point[axis]) for point in path]
    if len(path) <= 1 or max(values) - min(values) < 1.0:
        return f"{float(path[0][axis]):.3f}"
    expression = f"{float(path[-1][axis]):.3f}"
    for first, second in reversed(list(zip(path, path[1:]))):
        first_time = max(0.0, float(first["time"]) - segment_start)
        second_time = max(first_time + 0.001, float(second["time"]) - segment_start)
        duration = second_time - first_time
        progress = f"clip((t-{first_time:.3f})/{duration:.3f},0,1)"
        smooth = f"({progress}*{progress}*(3-2*{progress}))"
        interpolation = (
            f"lerp({float(first[axis]):.3f},{float(second[axis]):.3f},{smooth})"
        )
        expression = f"if(lt(t,{second_time:.3f}),{interpolation},{expression})"
    return expression


def build_smart_reframe_filter(plan: Dict[str, Any]) -> str:
    """Render a temporal layout plan as one FFmpeg video filter graph."""
    segments = plan["segments"]
    width = int(plan["width"])
    height = int(plan["height"])
    graph: List[str] = []
    render_starts = [max(0.0, float(segment["start"])) for segment in segments]
    render_ends = [
        max(render_starts[index] + 0.02, float(segment["end"]))
        for index, segment in enumerate(segments)
    ]
    transition_durations = [0.0 for _ in segments]
    for index in range(1, len(segments)):
        if segments[index].get("transition") != "fade":
            continue
        requested = max(
            0.0,
            min(0.30, float(segments[index].get("transition_duration") or 0.16)),
        )
        previous_duration = float(segments[index - 1]["end"]) - float(
            segments[index - 1]["start"]
        )
        current_duration = float(segments[index]["end"]) - float(
            segments[index]["start"]
        )
        duration = min(requested, previous_duration * 0.20, current_duration * 0.20)
        if duration < 0.05:
            continue
        transition_durations[index] = duration
        render_ends[index - 1] += duration / 2
        render_starts[index] = max(0.0, render_starts[index] - duration / 2)

    if len(segments) == 1:
        source_labels = ["0:v"]
    else:
        source_labels = [f"smart_src_{index}" for index in range(len(segments))]
        graph.append(
            f"[0:v]split={len(segments)}"
            + "".join(f"[{label}]" for label in source_labels)
        )

    output_labels: List[str] = []
    for index, (segment, source_label) in enumerate(zip(segments, source_labels)):
        start = render_starts[index]
        end = render_ends[index]
        trimmed_label = f"smart_trim_{index}"
        graph.append(
            f"[{source_label}]trim=start={start:.4f}:end={end:.4f},"
            f"setpts=PTS-STARTPTS[{trimmed_label}]"
        )
        output_label = f"smart_v_{index}"
        if segment["mode"] == "split" and len(segment["crops"]) >= 2:
            top_input = f"smart_top_in_{index}"
            bottom_input = f"smart_bottom_in_{index}"
            top_output = f"smart_top_{index}"
            bottom_output = f"smart_bottom_{index}"
            graph.append(
                f"[{trimmed_label}]split=2[{top_input}][{bottom_input}]"
            )
            top_x, top_y, top_w, top_h = _even_crop(
                tuple(segment["crops"][0]), width, height
            )
            bottom_x, bottom_y, bottom_w, bottom_h = _even_crop(
                tuple(segment["crops"][1]), width, height
            )
            graph.append(
                f"[{top_input}]crop={top_w}:{top_h}:{top_x}:{top_y},"
                f"scale=1080:960:flags=lanczos,setsar=1[{top_output}]"
            )
            graph.append(
                f"[{bottom_input}]crop={bottom_w}:{bottom_h}:{bottom_x}:{bottom_y},"
                f"scale=1080:960:flags=lanczos,setsar=1[{bottom_output}]"
            )
            graph.append(
                f"[{top_output}][{bottom_output}]vstack,setsar=1,"
                f"settb=AVTB[{output_label}]"
            )
        else:
            crop_x, crop_y, crop_w, crop_h = _even_crop(
                tuple(segment["crops"][0]), width, height
            )
            camera_path = segment.get("camera_path") or []
            if camera_path:
                x_expression = _camera_axis_expression(camera_path, "x", start)
                y_expression = _camera_axis_expression(camera_path, "y", start)
            else:
                x_expression = str(crop_x)
                y_expression = str(crop_y)
            graph.append(
                f"[{trimmed_label}]crop={crop_w}:{crop_h}:"
                f"x='{x_expression}':y='{y_expression}',"
                f"scale=1080:1920:flags=lanczos,setsar=1,"
                f"settb=AVTB[{output_label}]"
            )
        output_labels.append(output_label)

    if len(output_labels) == 1:
        graph.append(f"[{output_labels[0]}]null[v]")
    else:
        current_label = output_labels[0]
        current_duration = render_ends[0] - render_starts[0]
        for index in range(1, len(output_labels)):
            combined_label = (
                "v" if index == len(output_labels) - 1 else f"smart_join_{index}"
            )
            next_duration = render_ends[index] - render_starts[index]
            fade_duration = transition_durations[index]
            if fade_duration > 0:
                offset = max(0.0, current_duration - fade_duration)
                graph.append(
                    f"[{current_label}][{output_labels[index]}]"
                    f"xfade=transition=fade:duration={fade_duration:.3f}:"
                    f"offset={offset:.3f}[{combined_label}]"
                )
                current_duration += next_duration - fade_duration
            else:
                graph.append(
                    f"[{current_label}][{output_labels[index]}]"
                    f"concat=n=2:v=1:a=0[{combined_label}]"
                )
                current_duration += next_duration
            current_label = combined_label
    return ";".join(graph)


def build_static_vertical_filter(
    input_path: Path,
    width: int,
    height: int,
    source_range: Optional[Tuple[float, float]] = None,
) -> str:
    duration = ffprobe_duration(input_path)
    analysis_start = source_range[0] if source_range else 0.0
    analysis_end = source_range[1] if source_range else duration
    crop_x, crop_y, crop_w, crop_h = detect_optimal_crop_region(
        input_path,
        analysis_start,
        min(analysis_end, analysis_start + 12.0),
    )
    return (
        f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},"
        "scale=1080:1920:flags=lanczos,setsar=1"
    )


def render_reframed_clip_ffmpeg(
    input_path: Path,
    output_path: Path,
    output_format: str,
    source_range: Optional[Tuple[float, float]] = None,
    camera_tracking: bool = False,
) -> Tuple[bool, int, int]:
    """Render the requested aspect/framing mode and return final dimensions."""
    width, height = ffprobe_video_size(input_path)
    if output_format == "original":
        if source_range is None:
            shutil.copyfile(input_path, output_path)
            return True, round_to_even(width), round_to_even(height)
        return (
            render_source_ranges_ffmpeg(input_path, [source_range], output_path),
            round_to_even(width),
            round_to_even(height),
        )

    smart_plan = detect_smart_reframe_plan(
        input_path,
        output_format,
        source_range=source_range,
        camera_tracking=camera_tracking,
    )
    if smart_plan:
        command = [
            "ffmpeg",
            "-y",
            *ffmpeg_hw_decode_input_args(input_path),
        ]
        if source_range is not None:
            command.extend(["-ss", f"{source_range[0]:.3f}"])
        command.extend(["-i", str(input_path)])
        if source_range is not None:
            command.extend(["-t", f"{source_range[1] - source_range[0]:.3f}"])
        command.extend(
            [
                "-filter_complex",
                build_smart_reframe_filter(smart_plan),
                "-map",
                "[v]",
                "-map",
                "0:a?",
                *ffmpeg_h264_encode_args(cpu_preset="fast", quality=20),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_path),
            ]
        )
        return run_ffmpeg_command(command).returncode == 0, 1080, 1920

    # Retain the proven two-region planner as a fallback for explicit modes
    # when the temporal detector cannot produce a reliable all-face plan.
    plan = (
        detect_speaker_reframe_plan(input_path, output_format)
        if output_format in {"vertical_pan", "vertical_split"}
        else None
    )
    if plan and plan["mode"] == "pan":
        video_filter = (
            f"crop={plan['crop_w']}:{plan['crop_h']}:x='{plan['x_expression']}':y=0,"
            "scale=1080:1920:flags=lanczos,setsar=1"
        )
    elif plan and plan["mode"] == "split":
        left = plan["regions"]["left"]
        right = plan["regions"]["right"]
        video_filter = (
            f"[0:v]split=2[l][r];"
            f"[l]crop={left['tile_w']}:{left['tile_h']}:{left['tile_x']}:{left['tile_y']},"
            f"scale=1080:960:flags=lanczos,setsar=1[lv];"
            f"[r]crop={right['tile_w']}:{right['tile_h']}:{right['tile_x']}:{right['tile_y']},"
            f"scale=1080:960:flags=lanczos,setsar=1[rv];"
            "[lv][rv]vstack,setsar=1[v]"
        )
        command = [
            "ffmpeg",
            "-y",
            *ffmpeg_hw_decode_input_args(input_path),
            "-i",
            str(input_path),
            "-filter_complex",
            video_filter,
            "-map",
            "[v]",
            "-map",
            "0:a?",
            *ffmpeg_h264_encode_args(cpu_preset="fast", quality=20),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        return run_ffmpeg_command(command).returncode == 0, 1080, 1920
    else:
        video_filter = build_static_vertical_filter(
            input_path,
            width,
            height,
            source_range=source_range,
        )

    command = [
        "ffmpeg",
        "-y",
        *ffmpeg_hw_decode_input_args(input_path),
    ]
    if source_range is not None:
        command.extend(["-ss", f"{source_range[0]:.3f}"])
    command.extend(
        [
        "-i",
        str(input_path),
        ]
    )
    if source_range is not None:
        command.extend(["-t", f"{source_range[1] - source_range[0]:.3f}"])
    command.extend(
        [
        "-vf",
        video_filter,
        *ffmpeg_h264_encode_args(cpu_preset="fast", quality=20),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_path),
        ]
    )
    return run_ffmpeg_command(command).returncode == 0, 1080, 1920


def burn_ass_subtitles_ffmpeg(
    input_path: Path,
    ass_path: Path,
    output_path: Path,
    fonts_dir: Optional[Path] = None,
) -> bool:
    # The generic `subtitles` filter re-demuxes ASS through libavformat. That
    # path changes Arabic BiDi/shaping and can replace connected letters with
    # malformed isolated glyphs. Load native ASS directly with libass instead.
    ass_filter = f"ass=filename={ffmpeg_escape_filter_path(ass_path)}"
    resolved_fonts_dir = resolve_ass_fonts_dir(ass_path, fonts_dir)
    if resolved_fonts_dir:
        ass_filter += f":fontsdir={ffmpeg_escape_filter_value(str(resolved_fonts_dir))}"
    # Render libass at 2x resolution, then downsample once. This materially
    # improves Arabic curves, outlines and karaoke colour edges.
    video_filter = (
        f"scale=2*iw:2*ih:flags=lanczos,{ass_filter},"
        "scale=iw/2:ih/2:flags=lanczos,setsar=1"
    )

    command = [
        "ffmpeg",
        "-y",
        *ffmpeg_hw_decode_input_args(input_path),
        "-i",
        str(input_path),
        "-vf",
        video_filter,
        *ffmpeg_h264_encode_args(cpu_preset="fast", quality=20),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return run_ffmpeg_command(command).returncode == 0




def parse_timestamp_to_seconds(timestamp_str: str) -> float:
    """Parse timestamp string to seconds."""
    try:
        timestamp_str = timestamp_str.strip()
        logger.info(f"Parsing timestamp: '{timestamp_str}'")  # Debug logging

        if ":" in timestamp_str:
            parts = timestamp_str.split(":")
            if len(parts) == 2:
                minutes, seconds = map(int, parts)
                result = minutes * 60 + seconds
                logger.info(f"Parsed '{timestamp_str}' -> {result}s")
                return result
            elif len(parts) == 3:  # HH:MM:SS format
                hours, minutes, seconds = map(int, parts)
                result = hours * 3600 + minutes * 60 + seconds
                logger.info(f"Parsed '{timestamp_str}' -> {result}s")
                return result

        # Try parsing as pure seconds
        result = float(timestamp_str)
        logger.info(f"Parsed '{timestamp_str}' as seconds -> {result}s")
        return result

    except (ValueError, IndexError) as e:
        logger.error(f"Failed to parse timestamp '{timestamp_str}': {e}")
        return 0.0


def seconds_to_mmss(seconds: float) -> str:
    """Format seconds as MM:SS with integer-second precision."""
    total = max(0, int(round(seconds)))
    minutes = total // 60
    secs = total % 60
    return f"{minutes:02d}:{secs:02d}"


def parse_transcript_lines(transcript: str) -> List[Dict[str, Any]]:
    """Parse formatted transcript lines into timestamped records."""
    lines: List[Dict[str, Any]] = []
    pattern = re.compile(
        r"^\[(?P<start>\d{1,3}:\d{2})\s*-\s*(?P<end>\d{1,3}:\d{2})\]\s*(?P<text>.*)$"
    )
    for raw_line in transcript.splitlines():
        match = pattern.match(raw_line.strip())
        if not match:
            continue
        text = match.group("text").strip()
        speaker = None
        speaker_match = re.match(r"Speaker\s+([^:]+):\s*(.*)$", text)
        if speaker_match:
            speaker = speaker_match.group(1).strip()
            text = speaker_match.group(2).strip()
        lines.append(
            {
                "start": parse_timestamp_to_seconds(match.group("start")),
                "end": parse_timestamp_to_seconds(match.group("end")),
                "start_label": match.group("start"),
                "end_label": match.group("end"),
                "speaker": speaker,
                "text": text,
            }
        )
    return lines


def detect_audio_peak_times(video_path: Path, max_peaks: int = 8) -> List[float]:
    """Find approximate one-second audio energy peaks with ffmpeg astats."""
    result = run_ffmpeg_command(
        [
            "ffmpeg",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-af",
            (
                "asetnsamples=n=16000:p=0,"
                "astats=metadata=1:reset=1,"
                "ametadata=print:key=lavfi.astats.Overall.RMS_level"
            ),
            "-f",
            "null",
            "-",
        ],
        timeout=600,
    )
    if result.returncode != 0:
        return []

    current_time: Optional[float] = None
    samples: List[Tuple[float, float]] = []
    for line in result.stderr.splitlines():
        time_match = re.search(r"pts_time:([0-9.]+)", line)
        if time_match:
            current_time = float(time_match.group(1))
            continue
        rms_match = re.search(r"lavfi\.astats\.Overall\.RMS_level=([-0-9.]+)", line)
        if rms_match and current_time is not None:
            try:
                samples.append((current_time, float(rms_match.group(1))))
            except ValueError:
                pass
            current_time = None

    if not samples:
        return []
    samples.sort(key=lambda item: item[1], reverse=True)
    peaks: List[float] = []
    for timestamp, _ in samples:
        if all(abs(timestamp - existing) >= 4.0 for existing in peaks):
            peaks.append(timestamp)
        if len(peaks) >= max_peaks:
            break
    return sorted(peaks)


def build_clip_signal_summary(video_path: Path, transcript: str) -> str:
    """Build deterministic clipping hints for the LLM ranking step."""
    transcript_lines = parse_transcript_lines(transcript)
    if not transcript_lines:
        return ""

    trigger_pattern = re.compile(
        r"\b(wait|what|no way|seriously|actually|but|however|because|mistake|secret|"
        r"wild|crazy|insane|never|always|nobody|everybody|why|how|haha|laugh|lol|damn|"
        r"shit|fuck)\b",
        re.IGNORECASE,
    )
    candidates: List[Tuple[float, Dict[str, Any], str]] = []
    audio_peaks = detect_audio_peak_times(video_path)

    for idx, line in enumerate(transcript_lines):
        text = line["text"]
        score = 0.0
        reasons: List[str] = []
        if trigger_pattern.search(text):
            score += 2.0
            reasons.append("trigger phrase")
        if "?" in text:
            score += 1.5
            reasons.append("question/hook")
        if "!" in text:
            score += 1.0
            reasons.append("emphatic delivery")
        if re.search(r"\b(I|we)\s+(thought|realized|found|learned|made|lost|won)\b", text, re.I):
            score += 1.0
            reasons.append("story turn")
        if len(text.split()) <= 8:
            score += 0.5
            reasons.append("short punchy line")

        previous_line = transcript_lines[idx - 1] if idx > 0 else None
        next_line = transcript_lines[idx + 1] if idx + 1 < len(transcript_lines) else None
        if previous_line and line["start"] - previous_line["end"] >= 1.0:
            score += 1.0
            reasons.append("pause before line")
        if previous_line and previous_line.get("speaker") and line.get("speaker"):
            if previous_line["speaker"] != line["speaker"] and line["end"] - line["start"] <= 6:
                score += 1.25
                reasons.append("rapid speaker turn")
        if next_line and next_line.get("speaker") and line.get("speaker"):
            if next_line["speaker"] != line["speaker"] and next_line["end"] - line["start"] <= 10:
                score += 1.0
                reasons.append("back-and-forth")
        if any(line["start"] <= peak <= line["end"] for peak in audio_peaks):
            score += 1.25
            reasons.append("audio energy peak")

        if score > 0:
            candidates.append((score, line, ", ".join(reasons)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    summary_lines = [
        "Deterministic clip-worthiness signals to consider before ranking:",
    ]
    for score, line, reason in candidates[:12]:
        summary_lines.append(
            f"- [{line['start_label']} - {line['end_label']}] score={score:.1f}: {reason}; {line['text']}"
        )
    return "\n".join(summary_lines)


def get_words_in_range(
    transcript_data: Dict, clip_start: float, clip_end: float
) -> List[Dict]:
    """Extract words that fall within a clip timerange."""
    if not transcript_data or not transcript_data.get("words"):
        return []

    clip_start_ms = int(clip_start * 1000)
    clip_end_ms = int(clip_end * 1000)

    relevant_words = []
    for word_data in transcript_data["words"]:
        word_start = word_data["start"]
        word_end = word_data["end"]

        if word_start < clip_end_ms and word_end > clip_start_ms:
            relative_start = max(0, (word_start - clip_start_ms) / 1000.0)
            relative_end = min(
                (clip_end_ms - clip_start_ms) / 1000.0,
                (word_end - clip_start_ms) / 1000.0,
            )

            if relative_end > relative_start:
                relevant_words.append(
                    {
                        "text": word_data["text"],
                        "start": relative_start,
                        "end": relative_end,
                        "confidence": word_data.get("confidence", 1.0),
                        **(
                            {"caption_block": word_data["caption_block"]}
                            if word_data.get("caption_block") is not None
                            else {}
                        ),
                        **(
                            {"speaker": word_data["speaker"]}
                            if word_data.get("speaker") is not None
                            else {}
                        ),
                    }
                )

    return relevant_words


def get_absolute_words_in_range(
    transcript_data: Dict, clip_start: float, clip_end: float
) -> List[Dict[str, Any]]:
    """Extract absolute-timing words that overlap a clip timerange."""
    if not transcript_data or not transcript_data.get("words"):
        return []

    clip_start_ms = int(clip_start * 1000)
    clip_end_ms = int(clip_end * 1000)

    relevant_words: List[Dict[str, Any]] = []
    for word_data in transcript_data["words"]:
        word_start = int(word_data["start"])
        word_end = int(word_data["end"])
        overlap_start = max(word_start, clip_start_ms)
        overlap_end = min(word_end, clip_end_ms)

        if overlap_end <= overlap_start:
            continue

        relevant_words.append(
            {
                "text": word_data["text"],
                "start": overlap_start / 1000.0,
                "end": overlap_end / 1000.0,
                "confidence": word_data.get("confidence", 1.0),
                **(
                    {"speaker": word_data["speaker"]}
                    if word_data.get("speaker") is not None
                    else {}
                ),
                **(
                    {"caption_block": word_data["caption_block"]}
                    if word_data.get("caption_block") is not None
                    else {}
                ),
            }
        )

    return relevant_words


def _normalize_transcript_alignment_token(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    normalized = normalized.translate(
        str.maketrans(
            {
                "أ": "ا",
                "إ": "ا",
                "آ": "ا",
                "ٱ": "ا",
                "ى": "ي",
                "ؤ": "و",
                "ئ": "ي",
                "ة": "ه",
                "ـ": "",
            }
        )
    )
    normalized = "".join(char for char in normalized if char.isalnum())
    return re.sub(r"(.)\1{2,}", r"\1\1", normalized)


def align_segment_text_to_transcript(
    video_path: Path,
    segment_text: str,
    hint_start: Optional[float] = None,
    hint_end: Optional[float] = None,
    minimum_score: float = 0.68,
) -> Optional[Dict[str, Any]]:
    """Locate model-selected text in the word-timed transcript.

    LLMs occasionally return the right transcript text with timestamps from a
    different span. Word-level alignment makes the selected text authoritative
    and repairs those hallucinated bounds before rendering.
    """
    transcript_data = load_cached_transcript_data(video_path)
    if not transcript_data or not transcript_data.get("words"):
        return None

    source_words = []
    source_tokens = []
    for word in transcript_data["words"]:
        token = _normalize_transcript_alignment_token(word.get("text", ""))
        if not token:
            continue
        source_words.append(word)
        source_tokens.append(token)

    target_tokens = [
        token
        for token in (
            _normalize_transcript_alignment_token(part)
            for part in str(segment_text or "").split()
        )
        if token
    ]
    if len(target_tokens) < 3 or len(source_tokens) < len(target_tokens):
        return None

    target_length = len(target_tokens)
    exact_starts = [
        index
        for index in range(len(source_tokens) - target_length + 1)
        if source_tokens[index] == target_tokens[0]
        and source_tokens[index : index + target_length] == target_tokens
    ]

    hint_midpoint = None
    if hint_start is not None and hint_end is not None:
        hint_midpoint = (float(hint_start) + float(hint_end)) / 2

    if exact_starts:
        if hint_midpoint is None:
            best_start = exact_starts[0]
        else:
            best_start = min(
                exact_starts,
                key=lambda index: abs(
                    (
                        float(source_words[index]["start"])
                        + float(source_words[index + target_length - 1]["end"])
                    )
                    / 2000.0
                    - hint_midpoint
                ),
            )
        best_end = best_start + target_length
        best_score = 1.0
    else:
        full_matcher = SequenceMatcher(
            None,
            target_tokens,
            source_tokens,
            autojunk=False,
        )
        anchor = full_matcher.find_longest_match(
            0,
            len(target_tokens),
            0,
            len(source_tokens),
        )
        minimum_anchor = max(3, min(10, int(round(target_length * 0.08))))
        if anchor.size < minimum_anchor:
            return None

        estimated_start = anchor.b - anchor.a
        start_radius = max(8, min(24, int(round(target_length * 0.15))))
        length_radius = max(8, min(24, int(round(target_length * 0.15))))
        best_start = -1
        best_end = -1
        best_score = 0.0

        for candidate_start in range(
            max(0, estimated_start - start_radius),
            min(len(source_tokens) - 2, estimated_start + start_radius) + 1,
        ):
            for candidate_length in range(
                max(3, target_length - length_radius),
                target_length + length_radius + 1,
            ):
                candidate_end = candidate_start + candidate_length
                if candidate_end > len(source_tokens):
                    break
                score = SequenceMatcher(
                    None,
                    target_tokens,
                    source_tokens[candidate_start:candidate_end],
                    autojunk=False,
                ).ratio()
                if score > best_score:
                    best_start = candidate_start
                    best_end = candidate_end
                    best_score = score

        if best_start < 0 or best_score < minimum_score:
            return None

    matched_words = source_words[best_start:best_end]
    start_seconds = float(matched_words[0]["start"]) / 1000.0
    end_seconds = float(matched_words[-1]["end"]) / 1000.0
    return {
        "start": start_seconds,
        "end": end_seconds,
        "text": " ".join(str(word.get("text", "")) for word in matched_words).strip(),
        "score": best_score,
    }


def get_transcript_text_for_ranges(
    video_path: Path,
    keep_ranges: List[Tuple[float, float]],
) -> str:
    """Return exactly the spoken words retained in a rendered clip."""
    transcript_data = load_cached_transcript_data(video_path)
    if not transcript_data or not transcript_data.get("words"):
        return ""

    words = [
        word["text"]
        for range_start, range_end in normalize_source_ranges(keep_ranges)
        for word in get_absolute_words_in_range(
            transcript_data,
            range_start,
            range_end,
        )
    ]
    return " ".join(str(word) for word in words).strip()


def _normalize_cleanup_token(value: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", value.lower())


def _build_cleanup_phrases(
    remove_filler_words: bool, filtered_words: Optional[List[str]]
) -> List[List[str]]:
    raw_phrases: List[str] = []
    if remove_filler_words:
        raw_phrases.extend(DEFAULT_FILTERED_WORDS)
    raw_phrases.extend(filtered_words or [])

    normalized_phrases: List[List[str]] = []
    seen: set[tuple[str, ...]] = set()
    for phrase in raw_phrases:
        tokens = [
            _normalize_cleanup_token(part)
            for part in phrase.split()
            if _normalize_cleanup_token(part)
        ]
        if not tokens:
            continue
        key = tuple(tokens)
        if key in seen:
            continue
        seen.add(key)
        normalized_phrases.append(tokens)

    normalized_phrases.sort(key=len, reverse=True)
    return normalized_phrases


def _merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []

    merged: List[Tuple[float, float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def build_clip_keep_ranges(
    video_path: Path,
    clip_start: float,
    clip_end: float,
    cleanup_settings: Optional[Dict[str, Any]] = None,
) -> List[Tuple[float, float]]:
    """Build source-video keep ranges after removing pauses and filtered words."""
    if clip_end <= clip_start:
        return []

    settings = cleanup_settings or {}
    if not clip_cleanup_enabled(settings):
        return [(clip_start, clip_end)]

    transcript_data = load_cached_transcript_data(video_path)
    if not transcript_data or not transcript_data.get("words"):
        return [(clip_start, clip_end)]

    relevant_words = get_absolute_words_in_range(transcript_data, clip_start, clip_end)
    if not relevant_words:
        return [(clip_start, clip_end)]

    removal_intervals: List[Tuple[float, float]] = []
    pause_threshold_seconds = max(
        0.25, float(settings.get("pause_threshold_ms", 900)) / 1000.0
    )
    cut_long_pauses = bool(settings.get("cut_long_pauses"))

    if cut_long_pauses:
        leading_gap = relevant_words[0]["start"] - clip_start
        if leading_gap >= pause_threshold_seconds:
            removal_intervals.append((clip_start, relevant_words[0]["start"]))

        for current, nxt in zip(relevant_words, relevant_words[1:]):
            gap = nxt["start"] - current["end"]
            if gap >= pause_threshold_seconds:
                removal_intervals.append((current["end"], nxt["start"]))

        trailing_gap = clip_end - relevant_words[-1]["end"]
        if trailing_gap >= pause_threshold_seconds:
            removal_intervals.append((relevant_words[-1]["end"], clip_end))

    phrase_tokens = _build_cleanup_phrases(
        bool(settings.get("remove_filler_words")),
        settings.get("filtered_words"),
    )
    if phrase_tokens:
        normalized_words = [
            _normalize_cleanup_token(word["text"]) for word in relevant_words
        ]
        idx = 0
        while idx < len(relevant_words):
            matched_length = 0
            for phrase in phrase_tokens:
                end_idx = idx + len(phrase)
                if end_idx > len(normalized_words):
                    continue
                if normalized_words[idx:end_idx] == phrase:
                    matched_length = len(phrase)
                    break

            if matched_length:
                removal_intervals.append(
                    (
                        relevant_words[idx]["start"],
                        relevant_words[idx + matched_length - 1]["end"],
                    )
                )
                idx += matched_length
                continue

            idx += 1

    merged_removals = _merge_intervals(removal_intervals)
    if not merged_removals:
        return [(clip_start, clip_end)]

    keep_ranges: List[Tuple[float, float]] = []
    cursor = clip_start
    for removal_start, removal_end in merged_removals:
        if removal_start - cursor >= 0.12:
            keep_ranges.append((cursor, removal_start))
        cursor = max(cursor, removal_end)

    if clip_end - cursor >= 0.12:
        keep_ranges.append((cursor, clip_end))

    total_kept = sum(max(0.0, end - start) for start, end in keep_ranges)
    if not keep_ranges or total_kept < 0.5:
        return [(clip_start, clip_end)]

    return keep_ranges


def build_keep_ranges_from_source_ranges(
    video_path: Path,
    source_ranges: List[Tuple[float, float]],
    cleanup_settings: Optional[Dict[str, Any]] = None,
) -> List[Tuple[float, float]]:
    """Apply cleanup to a list of source ranges while preserving their ordering."""
    normalized_ranges = normalize_source_ranges(source_ranges)
    if not normalized_ranges:
        return []

    keep_ranges: List[Tuple[float, float]] = []
    for range_start, range_end in normalized_ranges:
        keep_ranges.extend(
            build_clip_keep_ranges(
                video_path,
                range_start,
                range_end,
                cleanup_settings,
            )
        )
    return normalize_source_ranges(keep_ranges)


def get_words_for_keep_ranges(
    transcript_data: Dict, keep_ranges: List[Tuple[float, float]]
) -> List[Dict[str, Any]]:
    """Project transcript word timings into the output timeline after cuts."""
    if not transcript_data or not transcript_data.get("words") or not keep_ranges:
        return []

    relevant_words: List[Dict[str, Any]] = []
    timeline_offset = 0.0

    for keep_start, keep_end in keep_ranges:
        range_words = get_absolute_words_in_range(transcript_data, keep_start, keep_end)
        for word in range_words:
            relevant_words.append(
                {
                    "text": word["text"],
                    "start": timeline_offset + (word["start"] - keep_start),
                    "end": timeline_offset + (word["end"] - keep_start),
                    "confidence": word.get("confidence", 1.0),
                    **(
                        {"speaker": word["speaker"]}
                        if word.get("speaker") is not None
                        else {}
                    ),
                }
            )
        timeline_offset += keep_end - keep_start

    return relevant_words


def create_optimized_clip(
    video_path: Path,
    start_time: float,
    end_time: float,
    output_path: Path,
    add_subtitles: bool = True,
    font_family: str = "THEBOLDFONT",
    font_size: int = 24,
    font_color: str = "#FFFFFF",
    caption_template: str = "default",
    output_format: str = "vertical",
    keep_ranges: Optional[List[Tuple[float, float]]] = None,
    caption_alignment: str = "center",
    caption_background_enabled: bool = True,
    caption_background_color: str = "#00000080",
    caption_position_x: Optional[float] = None,
    caption_position_y: Optional[float] = None,
    caption_rotation: float = 0.0,
    caption_words: Optional[List[Dict[str, Any]]] = None,
    camera_tracking: bool = False,
    caption_highlight_color: Optional[str] = None,
) -> bool:
    """Create clip with optional subtitles. output_format: 'vertical' (9:16) or 'original' (keep source size)."""
    try:
        if keep_ranges:
            effective_keep_ranges = normalize_source_ranges(keep_ranges)
        else:
            effective_keep_ranges = [
                (max(start_time, start), min(end_time, end))
                for start, end in [(start_time, end_time)]
                if min(end_time, end) - max(start_time, start) > 0.05
            ]
            effective_keep_ranges = extend_keep_ranges_to_sentence_boundary(
                video_path,
                effective_keep_ranges,
            )
        duration = sum(end - start for start, end in effective_keep_ranges)
        if duration <= 0:
            logger.error(f"Invalid clip duration: {duration:.1f}s")
            return False

        keep_original = output_format == "original"
        logger.info(
            f"Creating clip: {start_time:.1f}s - {end_time:.1f}s ({duration:.1f}s) "
            f"subtitles={add_subtitles} template '{caption_template}' format={'original' if keep_original else 'vertical'}"
        )

        # Fast path: no subtitles + original = ffmpeg stream copy (no re-encoding)
        if not add_subtitles and keep_original and len(effective_keep_ranges) == 1:
            fast_path_start, fast_path_end = effective_keep_ranges[0]
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss", str(fast_path_start),
                    "-i", str(video_path),
                    "-t", str(fast_path_end - fast_path_start),
                    "-c", "copy",
                    "-movflags", "+faststart",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                logger.error(f"ffmpeg stream copy failed: {result.stderr}")
                return False
            logger.info(f"Successfully created clip (stream copy): {output_path}")
            return True

        with tempfile.TemporaryDirectory(prefix="supoclip_render_") as temp_dir:
            temp_root = Path(temp_dir)
            source_clip_path = temp_root / "source.mp4"
            framed_clip_path = temp_root / "framed.mp4"
            subtitled_clip_path = temp_root / "subtitled.mp4"
            ass_path = temp_root / "captions.ass"

            source_duration = ffprobe_duration(video_path)
            reframe_format = (
                output_format if output_format in VALID_OUTPUT_FORMATS else "vertical"
            )
            can_reuse_full_source = (
                len(effective_keep_ranges) == 1
                and effective_keep_ranges[0][0] <= 0.01
                and abs(effective_keep_ranges[0][1] - source_duration) <= 0.08
            )
            direct_vertical_range = (
                effective_keep_ranges[0]
                if len(effective_keep_ranges) == 1 and reframe_format == "vertical"
                else None
            )
            transcript_timeline_path = source_clip_path
            if direct_vertical_range is not None:
                logger.info(
                    "Rendering single-range vertical clip directly to avoid an extra decode/encode pass"
                )
                framed_ok, target_width, target_height = render_reframed_clip_ffmpeg(
                    video_path,
                    framed_clip_path,
                    reframe_format,
                    source_range=direct_vertical_range,
                    camera_tracking=camera_tracking,
                )
                transcript_timeline_path = framed_clip_path
            else:
                if can_reuse_full_source:
                    shutil.copyfile(video_path, source_clip_path)
                elif not render_source_ranges_ffmpeg(
                    video_path,
                    effective_keep_ranges,
                    source_clip_path,
                ):
                    raise RuntimeError("ffmpeg source-range render failed")

                # Give smart framing the diarized speaker timeline before the
                # visual render. Caption review may change text later, but it
                # must never erase the original speaker identity/timing cues.
                write_projected_transcript_cache(
                    video_path,
                    source_clip_path,
                    effective_keep_ranges,
                )
                framed_ok, target_width, target_height = render_reframed_clip_ffmpeg(
                    source_clip_path,
                    framed_clip_path,
                    reframe_format,
                    camera_tracking=camera_tracking,
                )
            if not framed_ok:
                raise RuntimeError("ffmpeg reframe render failed")

            if add_subtitles:
                if caption_words:
                    transcript_ready = write_caption_words_cache(
                        transcript_timeline_path,
                        caption_words,
                    )
                else:
                    transcript_ready = write_projected_transcript_cache(
                        video_path,
                        transcript_timeline_path,
                        effective_keep_ranges,
                    )
                if not transcript_ready:
                    raise RuntimeError(
                        "could not attach reviewed transcript to the rendered source timeline"
                    )

            if add_subtitles:
                if build_assemblyai_ass_subtitles(
                    transcript_timeline_path,
                    0.0,
                    duration,
                    target_width,
                    target_height,
                    ass_path,
                    font_family,
                    font_size,
                    font_color,
                    caption_template,
                    None,
                    caption_alignment=caption_alignment,
                    caption_background_enabled=caption_background_enabled,
                    caption_background_color=caption_background_color,
                    caption_position_x=caption_position_x,
                    caption_position_y=caption_position_y,
                    caption_rotation=caption_rotation,
                    caption_highlight_color=caption_highlight_color,
                ):
                    if not burn_ass_subtitles_ffmpeg(
                        framed_clip_path,
                        ass_path,
                        subtitled_clip_path,
                        ass_fonts_dir(
                            font_family or get_template(caption_template)["font_family"]
                        ),
                    ):
                        raise RuntimeError("ffmpeg subtitle burn failed")
                    shutil.move(str(subtitled_clip_path), str(output_path))
                else:
                    shutil.move(str(framed_clip_path), str(output_path))
            else:
                shutil.move(str(framed_clip_path), str(output_path))

            logger.info(f"Successfully created clip with ffmpeg: {output_path}")
            return True

    except Exception as e:
        logger.error(f"Failed to create clip: {e}")
        return False


def create_clips_from_segments(
    video_path: Path,
    segments: List[Dict[str, Any]],
    output_dir: Path,
    font_family: str = "THEBOLDFONT",
    font_size: int = 24,
    font_color: str = "#FFFFFF",
    caption_template: str = "default",
    output_format: str = "vertical",
    add_subtitles: bool = True,
    cleanup_settings: Optional[Dict[str, Any]] = None,
    caption_alignment: str = "center",
    caption_background_enabled: bool = True,
    caption_background_color: str = "#00000080",
    caption_position_x: Optional[float] = None,
    caption_position_y: Optional[float] = None,
    caption_rotation: float = 0.0,
    caption_highlight_color: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Create optimized video clips from segments with template support."""
    logger.info(
        f"Creating {len(segments)} clips subtitles={add_subtitles} template '{caption_template}'"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    clips_info = []

    for i, segment in enumerate(segments):
        try:
            # Debug log the segment data
            logger.info(
                f"Processing segment {i + 1}: start='{segment.get('start_time')}', end='{segment.get('end_time')}'"
            )

            provided_keep_ranges = normalize_source_ranges(segment.get("keep_ranges"))
            provided_source_ranges = normalize_source_ranges(segment.get("source_ranges"))
            if provided_keep_ranges:
                start_seconds = provided_keep_ranges[0][0]
                end_seconds = provided_keep_ranges[-1][1]
            elif provided_source_ranges:
                start_seconds = provided_source_ranges[0][0]
                end_seconds = provided_source_ranges[-1][1]
            else:
                start_seconds = parse_timestamp_to_seconds(segment["start_time"])
                end_seconds = parse_timestamp_to_seconds(segment["end_time"])

            duration = end_seconds - start_seconds
            logger.info(
                f"Segment {i + 1} duration: {duration:.1f}s (start: {start_seconds}s, end: {end_seconds}s)"
            )

            if duration <= 0:
                logger.warning(
                    f"Skipping clip {i + 1}: invalid duration {duration:.1f}s (start: {start_seconds}s, end: {end_seconds}s)"
                )
                continue

            clip_filename = (
                f"clip_{i + 1}_{segment['start_time'].replace(':', '')}-"
                f"{segment['end_time'].replace(':', '')}_{uuid.uuid4().hex[:12]}.mp4"
            )
            clip_path = output_dir / clip_filename

            if provided_keep_ranges:
                keep_ranges = provided_keep_ranges
            elif provided_source_ranges:
                keep_ranges = build_keep_ranges_from_source_ranges(
                    video_path,
                    provided_source_ranges,
                    cleanup_settings,
                )
            else:
                keep_ranges = build_clip_keep_ranges(
                    video_path, start_seconds, end_seconds, cleanup_settings
                )
            if not provided_keep_ranges:
                keep_ranges = extend_keep_ranges_to_sentence_boundary(
                    video_path,
                    keep_ranges,
                )

            success = create_optimized_clip(
                video_path,
                start_seconds,
                end_seconds,
                clip_path,
                add_subtitles,
                font_family,
                font_size,
                font_color,
                caption_template,
                output_format,
                keep_ranges,
                caption_alignment=caption_alignment,
                caption_background_enabled=caption_background_enabled,
                caption_background_color=caption_background_color,
                caption_position_x=caption_position_x,
                caption_position_y=caption_position_y,
                caption_rotation=caption_rotation,
                caption_highlight_color=caption_highlight_color,
            )

            if success:
                save_clip_source_ranges(clip_path, keep_ranges)
                cleaned_duration = sum(end - start for start, end in keep_ranges)
                rendered_text = (
                    get_transcript_text_for_ranges(video_path, keep_ranges)
                    or segment["text"]
                )
                clip_info = {
                    "clip_id": i + 1,
                    "filename": clip_filename,
                    "path": str(clip_path),
                    "start_time": seconds_to_mmss(keep_ranges[0][0]),
                    "end_time": seconds_to_mmss(keep_ranges[-1][1]),
                    "duration": cleaned_duration,
                    "text": rendered_text,
                    "relevance_score": segment["relevance_score"],
                    "reasoning": segment["reasoning"],
                    # Include virality data if available
                    "virality_score": segment.get("virality_score", 0),
                    "hook_score": segment.get("hook_score", 0),
                    "engagement_score": segment.get("engagement_score", 0),
                    "value_score": segment.get("value_score", 0),
                    "shareability_score": segment.get("shareability_score", 0),
                    "hook_type": segment.get("hook_type"),
                    "keep_ranges": keep_ranges,
                }
                clips_info.append(clip_info)
                logger.info(f"Created clip {i + 1}: {cleaned_duration:.1f}s")
            else:
                logger.error(f"Failed to create clip {i + 1}")

        except Exception as e:
            logger.error(f"Error processing clip {i + 1}: {e}")

    logger.info(f"Successfully created {len(clips_info)}/{len(segments)} clips")
    return clips_info


def get_available_transitions() -> List[str]:
    """Get list of available transition video files."""
    transitions_dir = Path(__file__).parent.parent / "transitions"
    if not transitions_dir.exists():
        logger.warning("Transitions directory not found")
        return []

    transition_files = []
    for file_path in transitions_dir.glob("*.mp4"):
        transition_files.append(str(file_path))

    logger.info(f"Found {len(transition_files)} transition files")
    return transition_files


def apply_transition_effect(
    clip1_path: Path, clip2_path: Path, transition_path: Path, output_path: Path
) -> bool:
    """Apply transition effect between two clips using a transition video."""
    try:
        clip1_duration = ffprobe_duration(clip1_path)
        clip2_duration = ffprobe_duration(clip2_path)
        transition_duration = min(1.5, clip1_duration, clip2_duration)
        if transition_duration <= 0:
            logger.warning("Transition duration is zero, skipping transition effect")
            return False

        width, height = ffprobe_video_size(clip2_path)
        clip1_tail_start = max(0.0, clip1_duration - transition_duration)
        filter_parts = [
            (
                f"[0:v]trim=start={clip1_tail_start:.3f}:end={clip1_duration:.3f},"
                f"setpts=PTS-STARTPTS,scale={width}:{height}:flags=lanczos[v0]"
            ),
            (
                f"[1:v]trim=start=0:end={transition_duration:.3f},"
                f"setpts=PTS-STARTPTS,scale={width}:{height}:flags=lanczos[v1]"
            ),
            (
                f"[v0][v1]xfade=transition=fade:duration={transition_duration:.3f}:"
                "offset=0[vintro]"
            ),
        ]
        if clip2_duration - transition_duration > 0.05:
            filter_parts.extend(
                [
                    (
                        f"[1:v]trim=start={transition_duration:.3f}:end={clip2_duration:.3f},"
                        "setpts=PTS-STARTPTS[vrem]"
                    ),
                    "[vintro][vrem]concat=n=2:v=1:a=0[v]",
                ]
            )
            video_label = "[v]"
        else:
            video_label = "[vintro]"

        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(clip1_path),
            "-i",
            str(clip2_path),
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            video_label,
            "-map",
            "1:a?",
            *ffmpeg_h264_encode_args(cpu_preset="fast", quality=20),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        success = run_ffmpeg_command(command).returncode == 0
        if success:
            logger.info("Applied transition effect: %s", output_path)
        return success

    except Exception as e:
        logger.error(f"Error applying transition effect: {e}")
        return False


def resize_for_916_filter(target_width: int, target_height: int) -> str:
    """Return a scale/crop filter that fills a target portrait frame."""
    return (
        f"scale={target_width}:{target_height}:force_original_aspect_ratio=increase:"
        f"flags=lanczos,crop={target_width}:{target_height},setsar=1"
    )


def create_clips_with_transitions(
    video_path: Path,
    segments: List[Dict[str, Any]],
    output_dir: Path,
    font_family: str = "THEBOLDFONT",
    font_size: int = 24,
    font_color: str = "#FFFFFF",
    caption_template: str = "default",
    output_format: str = "vertical",
    add_subtitles: bool = True,
    cleanup_settings: Optional[Dict[str, Any]] = None,
    caption_alignment: str = "center",
    caption_background_enabled: bool = True,
    caption_background_color: str = "#00000080",
    caption_position_x: Optional[float] = None,
    caption_position_y: Optional[float] = None,
    caption_rotation: float = 0.0,
    caption_highlight_color: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Create standalone video clips without inter-clip transitions.

    Kept as a backward-compatible wrapper for older call sites.
    """
    logger.info(
        f"Creating {len(segments)} standalone clips subtitles={add_subtitles} template '{caption_template}'"
    )
    logger.info(
        "Inter-clip transitions are disabled for standalone SupoClip exports"
    )
    return create_clips_from_segments(
        video_path,
        segments,
        output_dir,
        font_family,
        font_size,
        font_color,
        caption_template,
        output_format,
        add_subtitles,
        cleanup_settings,
        caption_alignment,
        caption_background_enabled,
        caption_background_color,
        caption_position_x,
        caption_position_y,
        caption_rotation,
        caption_highlight_color,
    )


# Backward compatibility functions
def get_video_transcript_with_assemblyai(path: Path) -> str:
    """Backward compatibility wrapper."""
    return get_video_transcript(path)


def create_9_16_clip(
    video_path: Path,
    start_time: float,
    end_time: float,
    output_path: Path,
    subtitle_text: str = "",
) -> bool:
    """Backward compatibility wrapper."""
    return create_optimized_clip(
        video_path, start_time, end_time, output_path, add_subtitles=bool(subtitle_text)
    )


# B-Roll compositing functions


def insert_broll_into_clip(
    main_clip_path: Path,
    broll_path: Path,
    insert_time: float,
    broll_duration: float,
    output_path: Path,
    transition_duration: float = 0.3,
) -> bool:
    """
    Insert B-roll footage into a clip at a specified timestamp.

    Args:
        main_clip_path: Path to the main video clip
        broll_path: Path to the B-roll video
        insert_time: When to insert B-roll (seconds from clip start)
        broll_duration: How long to show B-roll (seconds)
        output_path: Where to save the composited clip
        transition_duration: Crossfade duration (seconds)

    Returns:
        True if successful
    """
    try:
        main_duration = ffprobe_duration(main_clip_path)
        source_broll_duration = ffprobe_duration(broll_path)
        target_width, target_height = ffprobe_video_size(main_clip_path)

        insert_time = max(0.0, min(insert_time, max(0.0, main_duration - 0.5)))
        actual_broll_duration = min(
            max(0.0, broll_duration),
            source_broll_duration,
            max(0.0, main_duration - insert_time),
        )
        if actual_broll_duration <= 0.05:
            logger.warning("B-roll duration is too short, skipping insertion")
            return False

        broll_end_time = insert_time + actual_broll_duration
        fade_duration = min(
            max(0.0, transition_duration),
            max(0.0, actual_broll_duration / 3),
        )

        filter_parts: List[str] = []
        concat_labels: List[str] = []
        segment_count = 0
        if insert_time > 0.05:
            filter_parts.append(
                f"[0:v]trim=start=0:end={insert_time:.3f},setpts=PTS-STARTPTS[vpre]"
            )
            concat_labels.append("[vpre]")
            segment_count += 1

        broll_filter = (
            f"[1:v]trim=start=0:end={actual_broll_duration:.3f},setpts=PTS-STARTPTS,"
            f"{resize_for_916_filter(target_width, target_height)}"
        )
        if fade_duration > 0:
            broll_filter += (
                f",fade=t=in:st=0:d={fade_duration:.3f},"
                f"fade=t=out:st={max(0.0, actual_broll_duration - fade_duration):.3f}:"
                f"d={fade_duration:.3f}"
            )
        filter_parts.append(f"{broll_filter}[vbroll]")
        concat_labels.append("[vbroll]")
        segment_count += 1

        if main_duration - broll_end_time > 0.05:
            filter_parts.append(
                f"[0:v]trim=start={broll_end_time:.3f}:end={main_duration:.3f},"
                "setpts=PTS-STARTPTS[vpost]"
            )
            concat_labels.append("[vpost]")
            segment_count += 1

        if segment_count > 1:
            filter_parts.append(
                f"{''.join(concat_labels)}concat=n={segment_count}:v=1:a=0[v]"
            )
            video_label = "[v]"
        else:
            video_label = concat_labels[0]

        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(main_clip_path),
            "-i",
            str(broll_path),
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            video_label,
            "-map",
            "0:a?",
            *ffmpeg_h264_encode_args(cpu_preset="fast", quality=20),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        if run_ffmpeg_command(command).returncode != 0:
            return False

        logger.info(
            f"Inserted B-roll at {insert_time:.1f}s ({actual_broll_duration:.1f}s duration): {output_path}"
        )
        return True

    except Exception as e:
        logger.error(f"Error inserting B-roll: {e}")
        return False


def apply_broll_to_clip(
    clip_path: Path, broll_suggestions: List[Dict[str, Any]], output_path: Path
) -> bool:
    """
    Apply multiple B-roll insertions to a clip.

    Args:
        clip_path: Path to the main clip
        broll_suggestions: List of B-roll suggestions with local_path, timestamp, duration
        output_path: Where to save the final clip

    Returns:
        True if successful
    """
    if not broll_suggestions:
        logger.info("No B-roll suggestions to apply")
        return False

    try:
        # Sort suggestions by timestamp (process from end to start to preserve timing)
        sorted_suggestions = sorted(
            broll_suggestions, key=lambda x: x.get("timestamp", 0), reverse=True
        )

        current_clip_path = clip_path
        temp_paths = []

        for i, suggestion in enumerate(sorted_suggestions):
            broll_path = suggestion.get("local_path")
            if not broll_path or not Path(broll_path).exists():
                logger.warning(f"B-roll file not found: {broll_path}")
                continue

            timestamp = suggestion.get("timestamp", 0)
            duration = suggestion.get("duration", 3.0)

            # Create temp output for intermediate clips
            if i < len(sorted_suggestions) - 1:
                temp_output = output_path.parent / f"temp_broll_{i}.mp4"
                temp_paths.append(temp_output)
            else:
                temp_output = output_path

            success = insert_broll_into_clip(
                current_clip_path, Path(broll_path), timestamp, duration, temp_output
            )

            if success:
                current_clip_path = temp_output
            else:
                logger.warning(f"Failed to insert B-roll at {timestamp}s")

        # Cleanup temp files
        for temp_path in temp_paths:
            if temp_path.exists() and temp_path != output_path:
                try:
                    temp_path.unlink()
                except Exception:
                    pass

        return True

    except Exception as e:
        logger.error(f"Error applying B-roll to clip: {e}")
        return False
