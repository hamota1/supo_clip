"""Temporal face tracking and layout decisions for professional portrait reframing."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, hypot
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Box = Tuple[float, float, float, float]


@dataclass
class FaceSample:
    time: float
    box: Box
    confidence: float
    activity: float = 0.0
    scene: int = 0

    @property
    def center(self) -> Tuple[float, float]:
        x, y, width, height = self.box
        return x + width / 2, y + height / 2

    @property
    def area(self) -> float:
        return max(1.0, self.box[2] * self.box[3])


@dataclass
class FaceTrack:
    track_id: int
    samples: List[FaceSample] = field(default_factory=list)

    @property
    def first_time(self) -> float:
        return self.samples[0].time

    @property
    def last_time(self) -> float:
        return self.samples[-1].time

    @property
    def scene(self) -> int:
        return self.samples[-1].scene

    def nearest(self, timestamp: float, tolerance: float = 0.38) -> Optional[FaceSample]:
        if not self.samples:
            return None
        # A future detection must never move the virtual camera before the
        # source shot actually changes. A small trailing hold is safe and
        # prevents a missed frame from causing visual jitter.
        if timestamp < self.first_time - 0.04 or timestamp > self.last_time + tolerance:
            return None
        sample = min(self.samples, key=lambda item: abs(item.time - timestamp))
        return sample if abs(sample.time - timestamp) <= tolerance else None

    def activity_near(self, timestamp: float, radius: float = 0.42) -> float:
        values = [
            sample.activity
            for sample in self.samples
            if abs(sample.time - timestamp) <= radius
        ]
        return float(np.median(values)) if values else 0.0


def box_iou(first: Box, second: Box) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = max(1.0, aw * ah + bw * bh - intersection)
    return intersection / union


def non_max_suppression(
    detections: Sequence[Tuple[float, float, float, float, float]],
    iou_threshold: float = 0.38,
) -> List[Tuple[float, float, float, float, float]]:
    """Merge duplicate detections without suppressing nearby distinct people."""
    kept: List[Tuple[float, float, float, float, float]] = []
    for detection in sorted(detections, key=lambda item: item[4], reverse=True):
        box = detection[:4]
        if all(box_iou(box, existing[:4]) < iou_threshold for existing in kept):
            kept.append(detection)
    return kept


def build_face_tracks(
    frame_samples: Sequence[Sequence[FaceSample]],
    frame_width: int,
    frame_height: int,
    max_gap: float = 1.25,
) -> List[FaceTrack]:
    """Associate every detected face across time using geometry and scene boundaries."""
    tracks: List[FaceTrack] = []
    next_track_id = 0
    diagonal = max(1.0, hypot(frame_width, frame_height))

    for observations in frame_samples:
        if not observations:
            continue
        timestamp = observations[0].time
        candidates: List[Tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            previous = track.samples[-1]
            gap = timestamp - previous.time
            if gap < 0 or gap > max_gap or previous.scene != observations[0].scene:
                continue
            for observation_index, observation in enumerate(observations):
                iou = box_iou(previous.box, observation.box)
                px, py = previous.center
                ox, oy = observation.center
                distance = hypot(px - ox, py - oy) / diagonal
                size_delta = abs(np.log(max(previous.area, 1.0) / max(observation.area, 1.0)))
                if iou < 0.025 and distance > 0.16:
                    continue
                cost = (1.0 - iou) * 0.56 + distance * 2.2 + min(size_delta, 2.0) * 0.10
                candidates.append((cost, track_index, observation_index))

        assigned_tracks: set[int] = set()
        assigned_observations: set[int] = set()
        for _, track_index, observation_index in sorted(candidates):
            if track_index in assigned_tracks or observation_index in assigned_observations:
                continue
            tracks[track_index].samples.append(observations[observation_index])
            assigned_tracks.add(track_index)
            assigned_observations.add(observation_index)

        for observation_index, observation in enumerate(observations):
            if observation_index in assigned_observations:
                continue
            tracks.append(FaceTrack(track_id=next_track_id, samples=[observation]))
            next_track_id += 1

    return tracks


def filter_reliable_tracks(
    tracks: Sequence[FaceTrack],
    frame_width: int,
    frame_height: int,
) -> List[FaceTrack]:
    """Keep real appearances while allowing a briefly speaking guest to survive."""
    frame_area = max(1.0, frame_width * frame_height)
    reliable: List[FaceTrack] = []
    for track in tracks:
        median_area = float(np.median([sample.area for sample in track.samples]))
        duration = track.last_time - track.first_time
        if median_area / frame_area < 0.0012:
            continue
        if len(track.samples) >= 3 or (len(track.samples) >= 2 and duration >= 0.16):
            reliable.append(track)
    return reliable


def reconnect_fragmented_tracks(
    tracks: Sequence[FaceTrack],
    frame_width: int,
    frame_height: int,
    max_gap: float = 4.0,
) -> List[FaceTrack]:
    """Reconnect one seated face after a temporary detector loss.

    Hands, profile turns, and glasses can hide a face long enough to create a
    new detector track. Treating that fragment as a new person causes a small
    but visible camera cut. Reconnect only non-overlapping fragments in the
    same source scene whose geometry strongly indicates the same person.
    """
    if not tracks:
        return []

    diagonal = max(1.0, hypot(frame_width, frame_height))
    connected: List[FaceTrack] = []

    def edge_box(track: FaceTrack, *, first: bool) -> Box:
        samples = track.samples[:3] if first else track.samples[-3:]
        return tuple(
            float(np.median([sample.box[index] for sample in samples]))
            for index in range(4)
        )  # type: ignore[return-value]

    for fragment in sorted(tracks, key=lambda track: (track.first_time, track.track_id)):
        fragment_box = edge_box(fragment, first=True)
        fx, fy, fw, fh = fragment_box
        fragment_center = (fx + fw / 2, fy + fh / 2)
        best_match: Optional[FaceTrack] = None
        best_cost = float("inf")

        for existing in connected:
            gap = fragment.first_time - existing.last_time
            if gap <= 0.04 or gap > max_gap or existing.scene != fragment.scene:
                continue
            existing_box = edge_box(existing, first=False)
            ex, ey, ew, eh = existing_box
            existing_center = (ex + ew / 2, ey + eh / 2)
            center_distance = hypot(
                fragment_center[0] - existing_center[0],
                fragment_center[1] - existing_center[1],
            )
            size_ratio = max(fw * fh, ew * eh) / max(1.0, min(fw * fh, ew * eh))
            allowed_distance = max(
                diagonal * 0.035,
                max(fw, fh, ew, eh) * 1.35,
            )
            if center_distance > allowed_distance or size_ratio > 2.40:
                continue
            cost = center_distance / allowed_distance + gap / max_gap + abs(np.log(size_ratio))
            if cost < best_cost:
                best_cost = cost
                best_match = existing

        if best_match is None:
            connected.append(FaceTrack(fragment.track_id, list(fragment.samples)))
        else:
            best_match.samples.extend(fragment.samples)
            best_match.samples.sort(key=lambda sample: sample.time)

    return connected


def _active_speakers_at(
    timestamp: float,
    speaker_intervals: Sequence[Dict[str, Any]],
) -> List[str]:
    return list(
        dict.fromkeys(
            str(interval["speaker"])
            for interval in speaker_intervals
            if interval.get("speaker") is not None
            and float(interval["start"]) - 0.08 <= timestamp <= float(interval["end"]) + 0.08
        )
    )


def _faces_are_distinct(first: FaceSample, second: FaceSample) -> bool:
    """Reject duplicate detector tracks before building a split screen."""
    if first.scene != second.scene:
        return False
    center_distance = hypot(
        first.center[0] - second.center[0],
        first.center[1] - second.center[1],
    )
    minimum_distance = max(
        48.0,
        max(first.box[2], second.box[2], first.box[3], second.box[3]) * 0.78,
    )
    return center_distance >= minimum_distance and box_iou(first.box, second.box) < 0.20


def _handoff_tracks_at(
    timestamp: float,
    speaker_intervals: Sequence[Dict[str, Any]],
    speaker_map: Dict[str, int],
    track_by_id: Dict[int, FaceTrack],
    current_scene: int,
) -> List[int]:
    """Return both participants for a genuine quick interruption.

    A normal long handoff deserves a clean cut. Split screen is reserved for a
    short interjection, or when the previous speaker resumes quickly, and only
    when both faces really exist in the current source frame.
    """
    ordered = sorted(speaker_intervals, key=lambda item: float(item["start"]))
    for index in range(1, len(ordered)):
        previous = ordered[index - 1]
        current = ordered[index]
        previous_speaker = str(previous.get("speaker"))
        current_speaker = str(current.get("speaker"))
        if previous_speaker == current_speaker:
            continue
        gap = float(current["start"]) - float(previous["end"])
        if gap > 0.45:
            continue
        current_start = float(current["start"])
        current_end = float(current["end"])
        current_duration = max(0.0, current_end - current_start)
        next_interval = ordered[index + 1] if index + 1 < len(ordered) else None
        previous_resumes = bool(
            next_interval
            and str(next_interval.get("speaker")) == previous_speaker
            and float(next_interval["start"]) - current_end <= 0.90
        )
        if current_duration > 1.60 and not previous_resumes:
            continue

        handoff_start = max(0.0, current_start - 0.12)
        natural_end = (
            float(next_interval["start"]) + 0.55
            if previous_resumes and next_interval
            else current_end + 0.55
        )
        handoff_end = min(handoff_start + 2.80, max(handoff_start + 1.25, natural_end))
        if not handoff_start <= timestamp <= handoff_end:
            continue
        track_ids: List[int] = []
        for speaker in (previous_speaker, current_speaker):
            if speaker not in speaker_map:
                continue
            track_id = speaker_map[speaker]
            sample = track_by_id[track_id].nearest(timestamp)
            if sample is not None and sample.scene == current_scene:
                track_ids.append(track_id)
        unique_tracks = list(dict.fromkeys(track_ids))[:2]
        if len(unique_tracks) >= 2:
            first_sample = track_by_id[unique_tracks[0]].nearest(timestamp)
            second_sample = track_by_id[unique_tracks[1]].nearest(timestamp)
            if (
                first_sample is not None
                and second_sample is not None
                and _faces_are_distinct(first_sample, second_sample)
            ):
                return unique_tracks
    return []


def _visual_interruption_tracks(
    visual_scores: Sequence[Tuple[float, FaceTrack, FaceSample]],
    current_single: Optional[int],
) -> List[int]:
    """Detect a likely spoken interruption when audio diarization is weak."""
    if current_single is None or len(visual_scores) < 2:
        return []
    current = next(
        (item for item in visual_scores if item[1].track_id == current_single),
        None,
    )
    challenger = next(
        (item for item in visual_scores if item[1].track_id != current_single),
        None,
    )
    if current is None or challenger is None:
        return []
    if not _faces_are_distinct(current[2], challenger[2]):
        return []
    current_activity = max(0.35, current[1].activity_near(challenger[2].time))
    challenger_activity = challenger[1].activity_near(challenger[2].time)
    if challenger_activity < 1.8 or challenger_activity < current_activity * 1.55:
        return []
    if challenger[0] < current[0] * 1.15:
        return []
    return [current_single, challenger[1].track_id]


def map_speakers_to_tracks(
    tracks: Sequence[FaceTrack],
    speaker_intervals: Sequence[Dict[str, Any]],
    frame_width: int,
    frame_height: int,
) -> Dict[str, int]:
    """Map audio-diarized speakers to faces using contrastive mouth activity.

    Raw motion is not enough: a listener may gesture or move more than the
    speaker. The useful signal is whether a face moves *more while this
    speaker talks* than while other speakers talk.
    """
    speakers = sorted(
        {
            str(interval["speaker"])
            for interval in speaker_intervals
            if interval.get("speaker") is not None
        }
    )
    if not speakers or not tracks:
        return {}

    frame_area = max(1.0, frame_width * frame_height)
    scores: List[Tuple[float, str, int]] = []
    for speaker in speakers:
        intervals = [
            interval
            for interval in speaker_intervals
            if str(interval.get("speaker")) == speaker
        ]
        for track in tracks:
            matching = [
                sample
                for sample in track.samples
                if any(
                    float(interval["start"]) - 0.12
                    <= sample.time
                    <= float(interval["end"]) + 0.12
                    for interval in intervals
                )
            ]
            if not matching:
                continue
            competing = [
                sample
                for sample in track.samples
                if any(
                    str(interval.get("speaker")) != speaker
                    and float(interval["start"]) - 0.12
                    <= sample.time
                    <= float(interval["end"]) + 0.12
                    for interval in speaker_intervals
                )
            ]
            activity = float(np.percentile([sample.activity for sample in matching], 65))
            baseline = (
                float(np.percentile([sample.activity for sample in competing], 60))
                if competing
                else float(np.percentile([sample.activity for sample in track.samples], 35))
            )
            contrast = max(0.0, activity - baseline * 0.82)
            prominence = float(np.median([sample.area / frame_area for sample in matching]))
            confidence = float(np.median([sample.confidence for sample in matching]))
            coverage = min(1.0, len(matching) / 5.0)
            score = (
                contrast * 1.75
                + activity * 0.18
                + prominence * 8.0
                + confidence * 0.06
            ) * coverage
            scores.append((score, speaker, track.track_id))

    mapping: Dict[str, int] = {}
    used_tracks: set[int] = set()
    for score, speaker, track_id in sorted(scores, reverse=True):
        if score <= 0 or speaker in mapping or track_id in used_tracks:
            continue
        mapping[speaker] = track_id
        used_tracks.add(track_id)
    return mapping


def _visual_track_scores(
    timestamp: float,
    tracks: Sequence[FaceTrack],
    frame_width: int,
    frame_height: int,
) -> List[Tuple[float, FaceTrack, FaceSample]]:
    frame_area = max(1.0, frame_width * frame_height)
    scored: List[Tuple[float, FaceTrack, FaceSample]] = []
    for track in tracks:
        sample = track.nearest(timestamp)
        if sample is None:
            continue
        activity = track.activity_near(timestamp)
        prominence = sample.area / frame_area
        score = activity + prominence * 12.0 + sample.confidence * 0.08
        scored.append((score, track, sample))
    if scored:
        # A trailing detection may bridge a missed frame, but it must never
        # survive after a newer source scene is already visible.
        newest_scene = max(item[2].scene for item in scored)
        scored = [item for item in scored if item[2].scene == newest_scene]
    return sorted(scored, key=lambda item: item[0], reverse=True)


def _upcoming_speakers_at(
    timestamp: float,
    speaker_intervals: Sequence[Dict[str, Any]],
    lookahead: float = 0.85,
) -> List[str]:
    """Return the next speakers near a source cut, ordered by first speech."""
    candidates = [
        interval
        for interval in speaker_intervals
        if float(interval["end"]) >= timestamp - 0.04
        and float(interval["start"]) <= timestamp + lookahead
    ]
    candidates.sort(
        key=lambda interval: (
            max(timestamp, float(interval["start"])),
            float(interval["end"]),
        )
    )
    return list(
        dict.fromkeys(str(interval["speaker"]) for interval in candidates)
    )


def _merge_layout_segments(
    decisions: Sequence[Dict[str, Any]],
    duration: float,
    min_segment_duration: float = 0.18,
) -> List[Dict[str, Any]]:
    if not decisions:
        return []
    segments: List[Dict[str, Any]] = []
    for index, decision in enumerate(decisions):
        start = float(decision["time"])
        end = (
            float(decisions[index + 1]["time"])
            if index + 1 < len(decisions)
            else duration
        )
        key = (decision["mode"], tuple(decision["track_ids"]))
        if segments and segments[-1]["key"] == key:
            segments[-1]["end"] = end
        else:
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "mode": decision["mode"],
                    "track_ids": list(decision["track_ids"]),
                    "single_track_id": decision.get("single_track_id"),
                    "key": key,
                }
            )

    index = 0
    while index < len(segments):
        segment = segments[index]
        if segment["end"] - segment["start"] >= min_segment_duration or len(segments) == 1:
            index += 1
            continue
        if index > 0:
            segments[index - 1]["end"] = segment["end"]
            segments.pop(index)
        else:
            segments[1]["start"] = segment["start"]
            segments.pop(0)
    for segment in segments:
        segment.pop("key", None)
    return segments


def _remove_brief_auto_splits(
    segments: List[Dict[str, Any]],
    min_duration: float = 1.0,
) -> List[Dict[str, Any]]:
    """Prevent a short overlap signal from flashing split-screen on and off."""
    index = 0
    while index < len(segments):
        segment = segments[index]
        if (
            segment["mode"] != "split"
            or float(segment["end"]) - float(segment["start"]) >= min_duration
        ):
            index += 1
            continue
        if index > 0 and segments[index - 1]["mode"] == "single":
            segments[index - 1]["end"] = segment["end"]
            segments.pop(index)
        elif index + 1 < len(segments) and segments[index + 1]["mode"] == "single":
            segments[index + 1]["start"] = segment["start"]
            segments.pop(index)
        else:
            index += 1
    return segments


def alternate_auto_split_segments(
    segments: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Alternate eligible interruption layouts between split and clean cut."""
    varied: List[Dict[str, Any]] = []
    split_index = 0
    for source in segments:
        segment = {**source, "track_ids": list(source.get("track_ids") or [])}
        if segment.get("mode") == "split":
            if split_index % 2 == 1:
                focus_track = segment.get("single_track_id")
                if focus_track is None and segment["track_ids"]:
                    focus_track = segment["track_ids"][-1]
                if focus_track is not None:
                    segment["mode"] = "single"
                    segment["track_ids"] = [int(focus_track)]
            split_index += 1

        key = (segment.get("mode"), tuple(segment.get("track_ids") or []))
        previous_key = (
            (varied[-1].get("mode"), tuple(varied[-1].get("track_ids") or []))
            if varied
            else None
        )
        if varied and key == previous_key:
            varied[-1]["end"] = float(segment["end"])
        else:
            varied.append(segment)
    return varied


def delay_layout_transitions(
    segments: Sequence[Dict[str, Any]],
    duration: float,
    delay: float = 0.20,
) -> List[Dict[str, Any]]:
    """Keep the previous camera through the sampled source-cut boundary."""
    delayed = [{**segment, "track_ids": list(segment["track_ids"])} for segment in segments]
    for index in range(1, len(delayed)):
        previous = delayed[index - 1]
        current = delayed[index]
        boundary = min(
            float(current["end"]) - 0.05,
            float(current["start"]) + delay,
        )
        boundary = max(float(previous["start"]) + 0.05, boundary)
        previous["end"] = boundary
        current["start"] = boundary
    if delayed:
        delayed[0]["start"] = 0.0
        delayed[-1]["end"] = duration
    return delayed


def build_layout_timeline(
    tracks: Sequence[FaceTrack],
    frame_times: Sequence[float],
    duration: float,
    output_format: str,
    frame_width: int,
    frame_height: int,
    speaker_intervals: Sequence[Dict[str, Any]] = (),
) -> List[Dict[str, Any]]:
    """Choose a stable single-speaker or two-person split layout over time."""
    if not tracks or not frame_times:
        return []

    track_by_id = {track.track_id: track for track in tracks}
    speaker_maps_by_scene = {
        scene: map_speakers_to_tracks(
            [track for track in tracks if track.scene == scene],
            speaker_intervals,
            frame_width,
            frame_height,
        )
        for scene in {track.scene for track in tracks}
    }
    current_single: Optional[int] = None
    pending_single: Optional[int] = None
    pending_since: Optional[float] = None
    current_hold_until = 0.0
    minimum_camera_hold = 1.45
    previous_scene: Optional[int] = None
    decisions: List[Dict[str, Any]] = []

    for timestamp in frame_times:
        visual_scores = _visual_track_scores(
            timestamp, tracks, frame_width, frame_height
        )
        if not visual_scores:
            continue

        visible_track_ids = {item[1].track_id for item in visual_scores}
        current_scene = visual_scores[0][2].scene
        entered_scene = previous_scene is None or current_scene != previous_scene
        speaker_map = speaker_maps_by_scene.get(current_scene, {})
        active_speakers = _active_speakers_at(timestamp, speaker_intervals)
        if entered_scene and not active_speakers:
            active_speakers = _upcoming_speakers_at(timestamp, speaker_intervals)
        mapped_tracks = [
            speaker_map[speaker]
            for speaker in active_speakers
            if speaker in speaker_map
            and speaker_map[speaker] in visible_track_ids
        ]
        mapped_tracks = list(dict.fromkeys(mapped_tracks))
        handoff_tracks = _handoff_tracks_at(
            timestamp,
            speaker_intervals,
            speaker_map,
            track_by_id,
            current_scene,
        )

        top_track = visual_scores[0][1].track_id
        selection_from_audio = bool(mapped_tracks)
        if selection_from_audio:
            proposed_single = mapped_tracks[0]
        elif current_single is not None and any(
            item[1].track_id == current_single
            and item[0] >= visual_scores[0][0] * 0.72
            for item in visual_scores
        ):
            proposed_single = current_single
        else:
            proposed_single = top_track

        current_recent_sample = (
            track_by_id[current_single].nearest(timestamp, tolerance=0.95)
            if current_single is not None and current_single in track_by_id
            else None
        )
        current_is_temporarily_usable = (
            current_recent_sample is not None
            and current_recent_sample.scene == current_scene
            and timestamp < current_hold_until
        )

        if current_single is None or (
            current_single not in visible_track_ids
            and not current_is_temporarily_usable
        ):
            current_single = proposed_single
            pending_single = None
            pending_since = None
            # Commit to one intentional shot at a source cut. A short audio
            # lookahead above chooses the upcoming speaker before the first
            # rendered frame, so the camera never flashes a visual guess and
            # corrects it a moment later.
            current_hold_until = timestamp + minimum_camera_hold
        elif proposed_single == current_single:
            pending_single = None
            pending_since = None
        elif timestamp < current_hold_until:
            # Once the director commits to a speaker, keep that shot long
            # enough to read as an intentional edit. This prevents a quick
            # interruption from producing a distracting A-B-A camera flash.
            pending_single = None
            pending_since = None
        else:
            if pending_single != proposed_single:
                pending_single = proposed_single
                pending_since = timestamp
            required_hold = 0.28 if selection_from_audio else 0.72
            if (
                pending_since is not None
                and timestamp - pending_since >= required_hold
            ):
                current_single = proposed_single
                pending_single = None
                pending_since = None
                current_hold_until = timestamp + minimum_camera_hold

        split_tracks: List[int] = []
        if output_format == "vertical_split" and len(visual_scores) >= 2:
            first_track = visual_scores[0]
            second_track = next(
                (
                    item
                    for item in visual_scores[1:]
                    if _faces_are_distinct(first_track[2], item[2])
                ),
                None,
            )
            if second_track is not None:
                split_tracks = [
                    first_track[1].track_id,
                    second_track[1].track_id,
                ]
        elif output_format == "vertical" and len(handoff_tracks) >= 2:
            split_tracks = handoff_tracks
        elif output_format == "vertical" and len(speaker_map) < 2:
            split_tracks = _visual_interruption_tracks(visual_scores, current_single)

        if split_tracks:
            split_tracks.sort(
                key=lambda track_id: (
                    track_by_id[track_id].nearest(timestamp).center[0]
                    if track_by_id[track_id].nearest(timestamp)
                    else 0
                )
            )
            decision = {
                "time": timestamp,
                "mode": "split",
                "track_ids": split_tracks,
                "single_track_id": current_single,
            }
        else:
            decision = {
                "time": timestamp,
                "mode": "single",
                "track_ids": [current_single],
            }
        decisions.append(decision)
        previous_scene = current_scene

    segments = _merge_layout_segments(decisions, duration)
    if output_format == "vertical":
        segments = _remove_brief_auto_splits(segments)
        segments = alternate_auto_split_segments(segments)
    return segments


def track_box_for_segment(
    track: FaceTrack,
    start: float,
    end: float,
) -> Box:
    samples = [
        sample
        for sample in track.samples
        if start - 0.25 <= sample.time <= end + 0.25
    ] or track.samples
    if len(samples) >= 5:
        centers = np.asarray([sample.center for sample in samples], dtype=float)
        center_median = np.median(centers, axis=0)
        distances = np.linalg.norm(centers - center_median, axis=1)
        distance_median = float(np.median(distances))
        mad = float(np.median(np.abs(distances - distance_median)))
        threshold = distance_median + max(8.0, mad * 3.5)
        stable_samples = [
            sample
            for sample, distance in zip(samples, distances)
            if distance <= threshold
        ]
        if len(stable_samples) >= max(3, len(samples) // 2):
            samples = stable_samples
    return tuple(
        float(np.median([sample.box[index] for sample in samples]))
        for index in range(4)
    )  # type: ignore[return-value]


def portrait_crop_for_box(
    box: Box,
    frame_width: int,
    frame_height: int,
    target_ratio: float = 9 / 16,
) -> Tuple[int, int, int, int]:
    """Create a portrait crop with the face centered and comfortable head room."""
    if frame_width / max(frame_height, 1) > target_ratio:
        crop_height = frame_height
        crop_width = int(crop_height * target_ratio)
    else:
        crop_width = frame_width
        crop_height = int(crop_width / target_ratio)
    x, y, width, height = box
    face_x = x + width / 2
    face_y = y + height / 2
    crop_x = int(round(face_x - crop_width / 2))
    crop_y = int(round(face_y - crop_height * 0.38))
    crop_x = max(0, min(crop_x, frame_width - crop_width))
    crop_y = max(0, min(crop_y, frame_height - crop_height))
    return crop_x, crop_y, crop_width, crop_height


def coalesce_nearby_fixed_single_segments(
    segments: Sequence[Dict[str, Any]],
    tracks_by_id: Dict[int, FaceTrack],
) -> List[Dict[str, Any]]:
    """Keep one fixed crop when duplicate face tracks alternate in one shot."""
    merged: List[Dict[str, Any]] = []

    def segment_copy(segment: Dict[str, Any]) -> Dict[str, Any]:
        copied = {
            **segment,
            "track_ids": list(segment.get("track_ids") or []),
            "track_windows": [
                dict(window) for window in segment.get("track_windows") or []
            ],
            "crops": [tuple(crop) for crop in segment.get("crops") or []],
        }
        copied["_crop_weight"] = max(
            0.02,
            float(segment["end"]) - float(segment["start"]),
        )
        return copied

    def same_face_region(previous: Dict[str, Any], current: Dict[str, Any]) -> bool:
        if not previous.get("track_windows") or not current.get("track_windows"):
            return False
        previous_window = previous["track_windows"][-1]
        current_window = current["track_windows"][0]
        previous_track = tracks_by_id.get(int(previous_window["track_id"]))
        current_track = tracks_by_id.get(int(current_window["track_id"]))
        if previous_track is None or current_track is None:
            return False
        previous_end = float(previous_window["end"])
        current_start = float(current_window["start"])
        previous_box = track_box_for_segment(
            previous_track,
            max(float(previous_window["start"]), previous_end - 1.2),
            previous_end,
        )
        current_box = track_box_for_segment(
            current_track,
            current_start,
            min(float(current_window["end"]), current_start + 1.2),
        )
        px, py, pw, ph = previous_box
        cx, cy, cw, ch = current_box
        center_distance = hypot(
            px + pw / 2 - (cx + cw / 2),
            py + ph / 2 - (cy + ch / 2),
        )
        size_ratio = max(pw * ph, cw * ch) / max(1.0, min(pw * ph, cw * ch))
        return (
            center_distance <= max(pw, ph, cw, ch) * 1.10
            and size_ratio <= 2.20
        )

    for source_segment in segments:
        current = segment_copy(source_segment)
        if not merged:
            merged.append(current)
            continue
        previous = merged[-1]
        can_merge = (
            previous.get("mode") == "single"
            and current.get("mode") == "single"
            and not previous.get("camera_path")
            and not current.get("camera_path")
            and previous.get("scene") == current.get("scene")
            and abs(float(previous["end"]) - float(current["start"])) <= 0.08
            and previous.get("crops")
            and current.get("crops")
            and same_face_region(previous, current)
        )
        if can_merge:
            previous_crop = previous["crops"][0]
            current_crop = current["crops"][0]
            crop_width = max(1.0, float(previous_crop[2]))
            crop_height = max(1.0, float(previous_crop[3]))
            can_merge = (
                abs(float(previous_crop[0]) - float(current_crop[0]))
                <= crop_width * 0.18
                and abs(float(previous_crop[1]) - float(current_crop[1]))
                <= crop_height * 0.10
            )
        if not can_merge:
            merged.append(current)
            continue

        previous_weight = float(previous["_crop_weight"])
        current_weight = float(current["_crop_weight"])
        total_weight = previous_weight + current_weight
        previous["crops"] = [
            tuple(
                int(
                    round(
                        (
                            float(previous_crop[index]) * previous_weight
                            + float(current_crop[index]) * current_weight
                        )
                        / total_weight
                    )
                )
                for index in range(4)
            )
        ]
        previous["_crop_weight"] = total_weight
        previous["end"] = float(current["end"])
        previous["track_windows"].extend(current["track_windows"])
        previous["track_ids"] = list(
            dict.fromkeys(previous["track_ids"] + current["track_ids"])
        )

    for segment in merged:
        segment.pop("_crop_weight", None)
    return merged


def apply_editorial_transition_variety(
    segments: Sequence[Dict[str, Any]],
    fade_duration: float = 0.16,
) -> List[Dict[str, Any]]:
    """Soften every other short A-B-A angle cut while preserving clean cuts."""
    varied = [
        {
            **segment,
            "track_ids": list(segment.get("track_ids") or []),
            "track_windows": [
                dict(window) for window in segment.get("track_windows") or []
            ],
            "crops": [tuple(crop) for crop in segment.get("crops") or []],
            "transition": "cut",
            "transition_duration": 0.0,
        }
        for segment in segments
    ]
    if varied:
        varied[0]["transition"] = "none"

    brief_angle_index = 0
    for index in range(1, len(varied) - 1):
        previous = varied[index - 1]
        current = varied[index]
        following = varied[index + 1]
        if not all(
            segment.get("mode") == "single"
            and not segment.get("camera_path")
            and segment.get("crops")
            for segment in (previous, current, following)
        ):
            continue
        current_duration = float(current["end"]) - float(current["start"])
        if not 1.20 <= current_duration <= 3.25:
            continue
        if (
            current.get("scene") == previous.get("scene")
            or current.get("scene") == following.get("scene")
        ):
            continue

        previous_crop = previous["crops"][0]
        current_crop = current["crops"][0]
        following_crop = following["crops"][0]
        crop_width = max(1.0, float(previous_crop[2]))
        main_camera_distance = abs(
            float(previous_crop[0]) - float(following_crop[0])
        )
        detour_distance = min(
            abs(float(current_crop[0]) - float(previous_crop[0])),
            abs(float(current_crop[0]) - float(following_crop[0])),
        )
        if (
            main_camera_distance > crop_width * 0.22
            or detour_distance < crop_width * 0.32
        ):
            continue

        if brief_angle_index % 2 == 0:
            for segment in (current, following):
                segment["transition"] = "fade"
                segment["transition_duration"] = fade_duration
        brief_angle_index += 1
    return varied


def build_stabilized_camera_path(
    track_windows: Sequence[Dict[str, Any]],
    tracks_by_id: Dict[int, FaceTrack],
    frame_width: int,
    frame_height: int,
    sample_step: float = 0.10,
) -> List[Dict[str, float]]:
    """Build a deliberately calm virtual-camera path.

    A seated subject gets one robust anchor. Tracking only reacts after a
    large displacement remains present across multiple temporal windows.
    Speaker switches still glide to the new stable anchor.
    """
    if not track_windows:
        return []

    start = float(track_windows[0]["start"])
    end = float(track_windows[-1]["end"])
    if end <= start:
        return []

    _, _, crop_width, crop_height = portrait_crop_for_box(
        (frame_width / 2, frame_height / 2, 1, 1),
        frame_width,
        frame_height,
    )
    dead_zone_x = crop_width * 0.30
    dead_zone_y = crop_height * 0.18
    cut_epsilon = 0.002
    path: List[Dict[str, float]] = []
    anchor_x: Optional[float] = None
    anchor_y: Optional[float] = None
    previous_track_id: Optional[int] = None

    def append_point(timestamp: float, x: float, y: float, *, force: bool = False) -> None:
        point = {
            "time": float(max(start, min(end, timestamp))),
            "x": float(max(0.0, min(frame_width - crop_width, x))),
            "y": float(max(0.0, min(frame_height - crop_height, y))),
            "width": float(crop_width),
            "height": float(crop_height),
        }
        if path and abs(point["time"] - path[-1]["time"]) < 0.001:
            path[-1] = point
        elif force or not path or (
            abs(point["x"] - path[-1]["x"]) >= 1.0
            or abs(point["y"] - path[-1]["y"]) >= 1.0
            or point["time"] - path[-1]["time"] >= 1.0
        ):
            path.append(point)

    for window in track_windows:
        window_start = float(window["start"])
        window_end = float(window["end"])
        track_id = int(window["track_id"])
        track = tracks_by_id[track_id]
        stable_box = track_box_for_segment(
            track,
            window_start,
            min(window_end, window_start + 1.0),
        )
        stable_x, stable_y, _, _ = portrait_crop_for_box(
            stable_box, frame_width, frame_height
        )

        if anchor_x is None or anchor_y is None:
            anchor_x, anchor_y = float(stable_x), float(stable_y)
            append_point(window_start, anchor_x, anchor_y)
        elif track_id != previous_track_id:
            # Speaker changes are editorial cuts, not camera moves between
            # people. Keep tracking smooth inside a shot, but jump directly to
            # the new subject at the boundary with no wrong opening crop.
            while path and path[-1]["time"] >= window_start - cut_epsilon:
                path.pop()
            append_point(
                max(start, window_start - cut_epsilon),
                anchor_x,
                anchor_y,
                force=True,
            )
            anchor_x, anchor_y = float(stable_x), float(stable_y)
            append_point(window_start, anchor_x, anchor_y, force=True)

        # Detect real movement from robust one-second windows. A single bad
        # face box or a hand crossing the face cannot move the camera.
        bin_start = window_start
        sustained: List[Tuple[float, float, float]] = []
        while bin_start < window_end - 0.20:
            bin_end = min(window_end, bin_start + 1.2)
            box = track_box_for_segment(track, bin_start, bin_end)
            target_x, target_y, _, _ = portrait_crop_for_box(
                box, frame_width, frame_height
            )
            if (
                abs(target_x - anchor_x) > dead_zone_x
                or abs(target_y - anchor_y) > dead_zone_y
            ):
                sustained.append((bin_end, float(target_x), float(target_y)))
            else:
                sustained.clear()

            if len(sustained) >= 3:
                first_target = sustained[-3]
                second_target = sustained[-1]
                same_direction_x = (first_target[1] - anchor_x) * (
                    second_target[1] - anchor_x
                ) >= 0
                same_direction_y = (first_target[2] - anchor_y) * (
                    second_target[2] - anchor_y
                ) >= 0
                if same_direction_x and same_direction_y:
                    append_point(
                        max(window_start, first_target[0] - 1.2),
                        anchor_x,
                        anchor_y,
                    )
                    anchor_x = float(
                        np.median([item[1] for item in sustained[-3:]])
                    )
                    anchor_y = float(
                        np.median([item[2] for item in sustained[-3:]])
                    )
                    append_point(second_target[0], anchor_x, anchor_y)
                    sustained.clear()
            bin_start += 0.80

        append_point(window_end, anchor_x, anchor_y)
        previous_track_id = track_id

    if path:
        path[0]["time"] = start
        path[-1]["time"] = end
    return path


def split_crop_for_box(
    box: Box,
    frame_width: int,
    frame_height: int,
    target_ratio: float = 9 / 8,
) -> Tuple[int, int, int, int]:
    """Create a horizontal half-screen crop with the head near visual center."""
    _, _, face_width, face_height = box
    desired_height = int(max(face_height * 4.6, frame_height * 0.62))
    crop_height = min(frame_height, desired_height)
    crop_width = min(frame_width, int(crop_height * target_ratio))
    if crop_width / max(crop_height, 1) < target_ratio:
        crop_height = int(crop_width / target_ratio)
    face_x, face_y = FaceSample(0, box, 1).center
    crop_x = int(round(face_x - crop_width / 2))
    crop_y = int(round(face_y - crop_height * 0.40))
    crop_x = max(0, min(crop_x, frame_width - crop_width))
    crop_y = max(0, min(crop_y, frame_height - crop_height))
    return crop_x, crop_y, crop_width, crop_height
