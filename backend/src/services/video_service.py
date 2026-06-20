"""
Video service - handles video processing business logic.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Callable, Awaitable
import logging
import json
import subprocess
import uuid

from ..utils.async_helpers import run_in_thread
from ..youtube_utils import (
    async_download_youtube_video,
    async_get_youtube_video_info,
    async_get_youtube_video_title,
    get_youtube_video_id,
)
from ..video_utils import (
    get_video_transcript,
    load_cached_transcript_data,
    create_clips_with_transitions,
    create_optimized_clip,
    parse_timestamp_to_seconds,
    build_clip_keep_ranges,
    build_keep_ranges_from_source_ranges,
    build_clip_signal_summary,
    extend_keep_ranges_to_sentence_boundary,
    align_segment_text_to_transcript,
    get_transcript_text_for_ranges,
    get_words_for_keep_ranges,
    build_caption_review_segments,
    seconds_to_mmss,
)
from ..clip_source_map import (
    normalize_source_ranges,
    save_clip_source_ranges,
)
from ..ai import get_most_relevant_parts_by_transcript
from ..config import get_config

logger = logging.getLogger(__name__)
UPLOAD_URL_PREFIX = "upload://"


class VideoService:
    """Service for video processing operations."""

    @staticmethod
    def _get_file_duration(path: Path) -> Optional[float]:
        """Return video duration in seconds via ffprobe, or None on failure."""
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "csv=p=0",
                    str(path),
                ],
                capture_output=True, text=True, check=True,
            )
            return float(result.stdout.strip())
        except Exception:
            return None

    @staticmethod
    def resolve_local_video_path(url: str) -> Path:
        """Resolve uploaded-video references without exposing server filesystem paths."""
        if url.startswith(UPLOAD_URL_PREFIX):
            filename = Path(url.removeprefix(UPLOAD_URL_PREFIX)).name
            return Path(get_config().temp_dir) / "uploads" / filename
        raise ValueError("Only upload:// references are allowed for local video sources")

    @staticmethod
    async def download_video(url: str, task_id: Optional[str] = None) -> Optional[Path]:
        """
        Download a YouTube video asynchronously.
        """
        logger.info(f"Starting video download: {url}")
        video_path = await async_download_youtube_video(url, 3, task_id)

        if not video_path:
            logger.error(f"Failed to download video: {url}")
            return None

        logger.info(f"Video downloaded successfully: {video_path}")
        return video_path

    @staticmethod
    async def get_video_title(url: str) -> str:
        """
        Get video title asynchronously.
        Returns a default title if retrieval fails.
        """
        try:
            title = await async_get_youtube_video_title(url)
            return title or "YouTube Video"
        except Exception as e:
            logger.warning(f"Failed to get video title: {e}")
            return "YouTube Video"

    @staticmethod
    async def generate_transcript(
        video_path: Path, processing_mode: str = "balanced"
    ) -> str:
        """
        Generate transcript from video using AssemblyAI.
        Runs in thread pool to avoid blocking.
        """
        logger.info(f"Generating transcript for: {video_path}")
        speech_model = "best"
        runtime_config = get_config()
        if processing_mode == "fast":
            speech_model = runtime_config.fast_mode_transcript_model

        transcript = await run_in_thread(get_video_transcript, video_path, speech_model)
        logger.info(f"Transcript generated: {len(transcript)} characters")
        return transcript

    @staticmethod
    async def analyze_transcript(transcript: str, clip_signals: Optional[str] = None) -> Any:
        """
        Analyze transcript with AI to find relevant segments.
        This is already async, no need to wrap.
        """
        logger.info("Starting AI analysis of transcript")
        relevant_parts = await get_most_relevant_parts_by_transcript(
            transcript,
            clip_signals=clip_signals,
        )
        logger.info(
            f"AI analysis complete: {len(relevant_parts.most_relevant_segments)} segments found"
        )
        return relevant_parts

    @staticmethod
    async def create_video_clips(
        video_path: Path,
        segments: List[Dict[str, Any]],
        font_family: str = "TikTokSans-Regular",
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
        """
        Create standalone video clips from segments with optional subtitles.
        Runs in thread pool as video processing is CPU-intensive.
        output_format: 'vertical' (9:16) or 'original' (keep source size, faster).
        add_subtitles: False skips subtitles; with original format uses ffmpeg stream copy (no re-encode).
        """
        logger.info(f"Creating {len(segments)} video clips subtitles={add_subtitles}")
        clips_output_dir = Path(get_config().temp_dir) / "clips"
        clips_output_dir.mkdir(parents=True, exist_ok=True)

        clips_info = await run_in_thread(
            create_clips_with_transitions,
            video_path,
            segments,
            clips_output_dir,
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

        logger.info(f"Successfully created {len(clips_info)} clips")
        return clips_info

    @staticmethod
    async def create_single_clip(
        video_path: Path,
        segment: Dict[str, Any],
        clip_index: int,
        output_dir: Path,
        font_family: str = "TikTokSans-Regular",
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
        camera_tracking: bool = False,
        caption_highlight_color: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Render a single clip in the thread pool and return clip_info dict, or None on failure."""
        try:
            provided_keep_ranges = normalize_source_ranges(segment.get("keep_ranges"))
            source_ranges = normalize_source_ranges(segment.get("source_ranges"))
            if provided_keep_ranges:
                start_seconds = provided_keep_ranges[0][0]
                end_seconds = provided_keep_ranges[-1][1]
            elif source_ranges:
                start_seconds = source_ranges[0][0]
                end_seconds = source_ranges[-1][1]
            else:
                start_seconds = parse_timestamp_to_seconds(segment["start_time"])
                end_seconds = parse_timestamp_to_seconds(segment["end_time"])
            duration = end_seconds - start_seconds

            if duration <= 0:
                logger.warning(
                    f"Skipping clip {clip_index + 1}: invalid duration {duration:.1f}s"
                )
                return None

            unique_suffix = uuid.uuid4().hex[:12]
            clip_filename = (
                f"clip_{clip_index + 1}_"
                f"{segment['start_time'].replace(':', '')}-"
                f"{segment['end_time'].replace(':', '')}_"
                f"{unique_suffix}.mp4"
            )
            clip_path = output_dir / clip_filename
            if provided_keep_ranges:
                keep_ranges = provided_keep_ranges
            elif source_ranges:
                keep_ranges = build_keep_ranges_from_source_ranges(
                    video_path,
                    source_ranges,
                    cleanup_settings,
                )
            else:
                keep_ranges = build_clip_keep_ranges(
                    video_path,
                    start_seconds,
                    end_seconds,
                    cleanup_settings,
                )
            if not provided_keep_ranges:
                keep_ranges = extend_keep_ranges_to_sentence_boundary(
                    video_path,
                    keep_ranges,
                )

            success = await run_in_thread(
                create_optimized_clip,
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
                caption_words=segment.get("caption_words"),
                camera_tracking=camera_tracking,
                caption_highlight_color=caption_highlight_color,
            )

            if not success:
                logger.error(f"Failed to create clip {clip_index + 1}")
                return None

            save_clip_source_ranges(clip_path, keep_ranges)
            cleaned_duration = sum(end - start for start, end in keep_ranges)
            caption_words = segment.get("caption_words") or []
            rendered_text = (
                " ".join(str(word.get("text", "")) for word in caption_words).strip()
                if caption_words
                else get_transcript_text_for_ranges(video_path, keep_ranges)
                or segment.get("text", "")
            )
            logger.info(
                f"Created clip {clip_index + 1}: {cleaned_duration:.1f}s"
            )
            return {
                "clip_id": clip_index + 1,
                "filename": clip_filename,
                "path": str(clip_path),
                "start_time": seconds_to_mmss(keep_ranges[0][0]),
                "end_time": seconds_to_mmss(keep_ranges[-1][1]),
                "duration": cleaned_duration,
                "text": rendered_text,
                "relevance_score": segment.get("relevance_score", 0.0),
                "reasoning": segment.get("reasoning", ""),
                "virality_score": segment.get("virality_score", 0),
                "hook_score": segment.get("hook_score", 0),
                "engagement_score": segment.get("engagement_score", 0),
                "value_score": segment.get("value_score", 0),
                "shareability_score": segment.get("shareability_score", 0),
                "hook_type": segment.get("hook_type"),
                "keep_ranges": keep_ranges,
            }
        except Exception as e:
            logger.error(f"Error creating clip {clip_index + 1}: {e}")
            return None

    @staticmethod
    async def prepare_caption_review(
        video_path: Path,
        segments: List[Dict[str, Any]],
        cleanup_settings: Optional[Dict[str, Any]] = None,
        caption_template: str = "default",
        output_format: str = "vertical",
        task_id: Optional[str] = None,
        camera_tracking: bool = False,
    ) -> List[Dict[str, Any]]:
        """Resolve final cuts and exact caption words before rendering."""
        transcript_data = load_cached_transcript_data(video_path)
        if not transcript_data:
            raise ValueError("Transcript timing data is unavailable for caption review")

        prepared_segments: List[Dict[str, Any]] = []
        preview_dir = Path(get_config().temp_dir) / "caption_review_previews"
        preview_dir.mkdir(parents=True, exist_ok=True)

        for index, segment in enumerate(segments):
            provided_keep_ranges = normalize_source_ranges(segment.get("keep_ranges"))
            source_ranges = normalize_source_ranges(segment.get("source_ranges"))
            if provided_keep_ranges:
                keep_ranges = provided_keep_ranges
            elif source_ranges:
                keep_ranges = build_keep_ranges_from_source_ranges(
                    video_path,
                    source_ranges,
                    cleanup_settings,
                )
            else:
                start_seconds = parse_timestamp_to_seconds(segment["start_time"])
                end_seconds = parse_timestamp_to_seconds(segment["end_time"])
                keep_ranges = build_clip_keep_ranges(
                    video_path,
                    start_seconds,
                    end_seconds,
                    cleanup_settings,
                )

            if not provided_keep_ranges:
                keep_ranges = extend_keep_ranges_to_sentence_boundary(
                    video_path,
                    keep_ranges,
                )
            if not keep_ranges:
                continue

            caption_words = get_words_for_keep_ranges(transcript_data, keep_ranges)
            if not caption_words:
                continue
            caption_words, caption_segments = build_caption_review_segments(
                caption_words,
                caption_template,
            )

            preview_path = preview_dir / (
                f"{task_id or 'task'}_clip_{index + 1}.mp4"
            )
            preview_ready = await run_in_thread(
                create_optimized_clip,
                video_path,
                keep_ranges[0][0],
                keep_ranges[-1][1],
                preview_path,
                False,
                "TikTokSans-Regular",
                24,
                "#FFFFFF",
                caption_template,
                output_format,
                keep_ranges,
                camera_tracking=camera_tracking,
            )
            if not preview_ready:
                logger.warning(
                    "Unable to create caption review preview for clip %s",
                    index + 1,
                )

            prepared_segments.append(
                {
                    **segment,
                    "keep_ranges": keep_ranges,
                    "caption_words": caption_words,
                    "caption_segments": caption_segments,
                    "preview_path": str(preview_path) if preview_ready else None,
                    "text": " ".join(
                        str(word.get("text", "")) for word in caption_words
                    ).strip(),
                    "start_time": seconds_to_mmss(keep_ranges[0][0]),
                    "end_time": seconds_to_mmss(keep_ranges[-1][1]),
                    "duration": sum(end - start for start, end in keep_ranges),
                }
            )

        return prepared_segments

    @staticmethod
    async def apply_single_transition(
        prev_clip_path: Path,
        current_clip_info: Dict[str, Any],
        clip_index: int,
        output_dir: Path,
    ) -> Dict[str, Any]:
        """Return the original clip info.

        Standalone exports intentionally do not depend on adjacent clips.
        """
        logger.info(
            "Skipping inter-clip transition for clip %s to preserve standalone exports",
            clip_index + 1,
        )
        return current_clip_info

    @staticmethod
    def determine_source_type(url: str) -> str:
        """Determine if source is YouTube or uploaded file."""
        video_id = get_youtube_video_id(url)
        if video_id:
            return "youtube"
        if url.startswith(UPLOAD_URL_PREFIX):
            return "video_url"
        raise ValueError("Only YouTube URLs or upload:// references are supported")

    @staticmethod
    async def process_video_complete(
        url: str,
        source_type: str,
        task_id: Optional[str] = None,
        font_family: str = "TikTokSans-Regular",
        font_size: int = 24,
        font_color: str = "#FFFFFF",
        caption_template: str = "default",
        processing_mode: str = "fast",
        output_format: str = "vertical",
        add_subtitles: bool = True,
        cached_transcript: Optional[str] = None,
        cached_analysis_json: Optional[str] = None,
        progress_callback: Optional[Callable[[int, str, str], Awaitable[None]]] = None,
        should_cancel: Optional[Callable[[], Awaitable[bool]]] = None,
        max_clips: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Complete video processing pipeline.
        Returns dict with segments and clips info.

        progress_callback: Optional function to call with progress updates
                          Signature: async def callback(progress: int, message: str, status: str)
        """
        try:
            runtime_config = get_config()
            # Step 1: Get video path (download or use existing)
            if should_cancel and await should_cancel():
                raise Exception("Task cancelled")

            if progress_callback:
                await progress_callback(10, "Downloading video...", "processing")

            if source_type == "youtube":
                video_info = await async_get_youtube_video_info(url, task_id=task_id)
                if video_info:
                    duration = video_info.get("duration", 0)
                    if duration and duration > runtime_config.max_video_duration:
                        mins = runtime_config.max_video_duration // 60
                        raise Exception(
                            f"Video is too long ({duration // 60} min). "
                            f"Maximum allowed duration is {mins} minutes."
                        )

                video_path = await VideoService.download_video(url, task_id=task_id)
                if not video_path:
                    raise Exception("Failed to download video")
            else:
                video_path = VideoService.resolve_local_video_path(url)
                if not video_path.exists():
                    raise Exception("Video file not found")

            # Post-download duration guard (catches cases where preflight info was unavailable)
            file_duration = VideoService._get_file_duration(video_path)
            if file_duration and file_duration > runtime_config.max_video_duration:
                mins = runtime_config.max_video_duration // 60
                raise Exception(
                    f"Video is too long ({int(file_duration) // 60} min). "
                    f"Maximum allowed duration is {mins} minutes."
                )

            # Step 2: Generate transcript
            if should_cancel and await should_cancel():
                raise Exception("Task cancelled")

            if progress_callback:
                await progress_callback(30, "Generating transcript...", "processing")

            transcript = cached_transcript
            cache_file = video_path.with_suffix(".transcript_cache.json")
            valid_timing_cache = (
                load_cached_transcript_data(video_path)
                if cache_file.exists()
                else None
            )
            if not transcript or not valid_timing_cache:
                if transcript and not valid_timing_cache:
                    logger.info(
                        "Database transcript cache exists, but the local word-timing "
                        "cache is missing or belongs to different media. "
                        "Forcing transcription again."
                    )
                transcript = await VideoService.generate_transcript(
                    video_path, processing_mode=processing_mode
                )

            # Step 3: AI analysis
            if should_cancel and await should_cancel():
                raise Exception("Task cancelled")

            if progress_callback:
                await progress_callback(
                    50, "Analyzing content with AI...", "processing"
                )

            relevant_parts = None
            if cached_analysis_json:
                try:
                    cached_analysis = json.loads(cached_analysis_json)
                    segments = cached_analysis.get("most_relevant_segments", [])
                    if not segments:
                        logger.info(
                            "Ignoring cached transcript analysis with no clip segments"
                        )
                    else:

                        class _SimpleResult:
                            def __init__(self, payload: Dict[str, Any]):
                                self.summary = payload.get("summary")
                                self.key_topics = payload.get("key_topics")
                                self.most_relevant_segments = payload.get(
                                    "most_relevant_segments", []
                                )

                        relevant_parts = _SimpleResult(
                            {
                                "summary": cached_analysis.get("summary"),
                                "key_topics": cached_analysis.get("key_topics", []),
                                "most_relevant_segments": segments,
                            }
                        )
                except Exception:
                    relevant_parts = None

            if relevant_parts is None:
                try:
                    clip_signals = await run_in_thread(
                        build_clip_signal_summary,
                        video_path,
                        transcript,
                    )
                except Exception as exc:
                    logger.warning("Clip signal extraction failed: %s", exc)
                    clip_signals = None
                relevant_parts = await VideoService.analyze_transcript(
                    transcript,
                    clip_signals=clip_signals,
                )

            # Step 4: Create clips
            if should_cancel and await should_cancel():
                raise Exception("Task cancelled")

            if progress_callback:
                await progress_callback(70, "Creating video clips...", "processing")

            raw_segments = relevant_parts.most_relevant_segments
            segments_json: List[Dict[str, Any]] = []
            for segment in raw_segments:
                if isinstance(segment, dict):
                    virality = segment.get("virality") or {}
                    if hasattr(virality, "model_dump"):
                        virality = virality.model_dump()
                    segments_json.append(
                        {
                            "start_time": segment.get("start_time"),
                            "end_time": segment.get("end_time"),
                            "text": segment.get("text", ""),
                            "relevance_score": segment.get("relevance_score", 0.0),
                            "reasoning": segment.get("reasoning", ""),
                            "virality_score": virality.get("total_score", 0),
                            "hook_score": virality.get("hook_score", 0),
                            "engagement_score": virality.get("engagement_score", 0),
                            "value_score": virality.get("value_score", 0),
                            "shareability_score": virality.get("shareability_score", 0),
                            "hook_type": virality.get("hook_type"),
                        }
                    )
                else:
                    virality = segment.virality.model_dump() if segment.virality else {}
                    segments_json.append(
                        {
                            "start_time": segment.start_time,
                            "end_time": segment.end_time,
                            "text": segment.text,
                            "relevance_score": segment.relevance_score,
                            "reasoning": segment.reasoning,
                            "virality_score": virality.get("total_score", 0),
                            "hook_score": virality.get("hook_score", 0),
                            "engagement_score": virality.get("engagement_score", 0),
                            "value_score": virality.get("value_score", 0),
                            "shareability_score": virality.get("shareability_score", 0),
                            "hook_type": virality.get("hook_type"),
                        }
                    )

            for segment in segments_json:
                hinted_start = parse_timestamp_to_seconds(segment["start_time"])
                hinted_end = parse_timestamp_to_seconds(segment["end_time"])
                alignment = await run_in_thread(
                    align_segment_text_to_transcript,
                    video_path,
                    segment.get("text", ""),
                    hinted_start,
                    hinted_end,
                )
                if not alignment:
                    logger.warning(
                        "Could not word-align selected segment %s-%s; keeping model bounds",
                        segment["start_time"],
                        segment["end_time"],
                    )
                    continue

                aligned_start = float(alignment["start"])
                aligned_end = float(alignment["end"])
                drift_seconds = max(
                    abs(aligned_start - hinted_start),
                    abs(aligned_end - hinted_end),
                )
                logger.info(
                    "Word-aligned selected segment %s-%s -> %s-%s "
                    "(score=%.3f, max drift=%.1fs)",
                    segment["start_time"],
                    segment["end_time"],
                    seconds_to_mmss(aligned_start),
                    seconds_to_mmss(aligned_end),
                    alignment["score"],
                    drift_seconds,
                )
                segment["start_time"] = seconds_to_mmss(aligned_start)
                segment["end_time"] = seconds_to_mmss(aligned_end)
                segment["text"] = alignment["text"]
                segment["source_ranges"] = [(aligned_start, aligned_end)]

            if max_clips is not None and max_clips > 0:
                segments_json = segments_json[:max_clips]
            elif processing_mode == "fast":
                segments_json = segments_json[: runtime_config.fast_mode_max_clips]

            return {
                "segments": segments_json,
                "segments_to_render": segments_json,
                "video_path": str(video_path),
                "clips": [],
                "summary": relevant_parts.summary if relevant_parts else None,
                "key_topics": relevant_parts.key_topics if relevant_parts else None,
                "transcript": transcript,
                "analysis_json": json.dumps(
                    {
                        "summary": relevant_parts.summary if relevant_parts else None,
                        "key_topics": relevant_parts.key_topics
                        if relevant_parts
                        else [],
                        "most_relevant_segments": segments_json,
                    }
                ),
            }

        except Exception as e:
            logger.error(f"Error in video processing pipeline: {e}")
            raise
