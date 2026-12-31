from __future__ import annotations

import logging
import os
import queue
from collections import defaultdict, deque
from datetime import datetime
from types import SimpleNamespace

import numpy as np

import utils
from config import OUTPUT_DIR, TIMESTAMP_FORMAT, settings
from detection import Frame
from shared import (
    capture_stopped_event,
    frame_queue,
    processing_busy_event,
    set_recording_queue_size,
)
from tracking import TrackManager, VideoHashMap
from video_io import Deterrent, FfmpegWriter

logger = logging.getLogger(__name__)


def release_writer(
    writer: FfmpegWriter,
    frame_hash: str | None = None,
    log_msg: str = "",
) -> FfmpegWriter | None:
    """Finish a recording and move it from its temporary to its final path"""

    # prepare optional log context
    hash_msg = f"({frame_hash}) " if frame_hash else ""
    log_msg = f" ({log_msg})" if log_msg else ""

    # close writer and rename the finished video
    writer.release()
    final_path = writer.output_path.replace(".tmp.", ".")
    os.rename(writer.output_path, final_path)
    logger.info(f"{hash_msg}Saving recording{log_msg}: {final_path}")

    return None


def processing_thread() -> None:
    """Process frames to detect objects and record videos"""
    logger.info("Processing thread started")

    # initialise buffers
    pre_buffer = deque(  # type: ignore[var-annotated]
        maxlen=int(np.ceil(settings.FPS * settings.BUFFER_DUR))
    )
    processing_buffer = deque()  # type: ignore[var-annotated]

    # initialise state and previous frame
    recording = False
    writer = None
    prev_frame = None
    frames_since_detection = 0
    track_manager = TrackManager()
    video_hash_map = VideoHashMap()
    deterrent = Deterrent(repeat_gap_s=5, cooldown_s=120)

    while (
        not capture_stopped_event.is_set()
        or not frame_queue.empty()
        or processing_buffer
    ):

        # get frame from capture queue
        start_capture = datetime.now()
        try:
            timestamp, image = frame_queue.get(timeout=0.1)
        except queue.Empty:
            if not capture_stopped_event.is_set():
                continue
            frame_proc: Frame | SimpleNamespace = SimpleNamespace(
                hash="", has_search_area=False, forced_detection_run=False
            )
        else:

            # prepare frame with previous frame and track context
            frame_proc = Frame(
                timestamp=timestamp,
                image=image,
                prev_frame=prev_frame,
                prev_track_mask=track_manager.all_tracks_mask(
                    settings.FRAME_WIDTH, settings.FRAME_HEIGHT
                ),
                forced_detection_run=frames_since_detection + 1 >= settings.FPS,
            )

        # coordinate detection and draining with annotation
        draining = capture_stopped_event.is_set() and frame_queue.empty()
        if (
            frame_proc.has_search_area
            or frame_proc.forced_detection_run
            or recording
            or track_manager.tracks
        ):
            processing_busy_event.set()
        else:
            processing_busy_event.clear()

        # process the current frame if it is a valid Frame instance
        if isinstance(frame_proc, Frame):
            logger.debug(f"({frame_proc.hash}) Running processing")

            # detect objects
            track_frames, did_run_detection = frame_proc.detect_objects()

            # update tracking state
            track_manager.update(
                track_frames,
                frame_proc.hash,
                video_hash_map=video_hash_map,
                frame_image=frame_proc.image,
            )

            # deter cats showing bad behaviour in this frame
            bad_tracks = {
                t.summary.cat_name: t
                for t in track_manager.non_expired_tracks
                if t
                and t.behaviour_history.get(frame_proc.hash)
                in settings.DETERRED_BEHAVIOURS
            }
            if played := deterrent(list(bad_tracks), frame_proc.timestamp):
                bad_tracks[played["cat_id"]].deterrents.append(
                    {**played, "frame_hash": frame_proc.hash}
                )

            frame_proc.proc_ids = [
                t.summary.track_id for t in track_manager.non_expired_tracks
            ]

            # add captured frame to processing buffer
            processing_buffer.append(frame_proc)

            # update non-detection counter
            if did_run_detection:
                frames_since_detection = 0
            else:
                frames_since_detection += 1

            # update current frame to be previous frame
            prev_frame = frame_proc

        # log processing rate
        elapsed_capture = utils.log_timing(
            logger, "Processing", start_capture, frame_proc.hash
        )

        # process frames in the buffer
        start_recording = datetime.now()
        while (processing_buffer and draining) or (
            len(processing_buffer) > settings.TRACK_NEW_FRAMES
        ):

            # extract frame and check for excluded objects
            frame_rec = processing_buffer.popleft()
            rec_summaries = [
                track_manager.get_track(i).summary for i in frame_rec.proc_ids
            ]
            rec_summaries_valid = [s for s in rec_summaries if s]
            has_excluded_object = any(not s.object_valid for s in rec_summaries_valid)

            # log concurrent cat identities
            cat_tracks = defaultdict(list)
            for summary in rec_summaries_valid:
                if summary.cat_name is not None:
                    cat_tracks[summary.cat_name].append(summary)
            for cat_name, summaries in cat_tracks.items():
                if len(summaries) > 1:
                    details = "; ".join(
                        f"id={s.track_id} state={s.state.name} object_conf={s.last_valid_frame.confidence:.2f} identity_conf={s.cat_conf:.2f}"
                        for s in summaries
                    )
                    logger.warning(
                        f"({frame_rec.hash}) Concurrent cat identity: cat={cat_name} tracks=[{details}]"
                    )

            if rec_summaries_valid:

                if has_excluded_object:

                    # clear buffers
                    processing_buffer.clear()
                    pre_buffer.clear()
                    track_manager.remove_tracks("all", video_hash_map=video_hash_map)
                    logger.info(
                        f"({frame_rec.hash}) Clearing buffer and Tracks due to detection of excluded object"
                    )

                else:

                    # initialise recording and write pre buffer to video file
                    if not recording:

                        writer = FfmpegWriter(
                            os.path.join(
                                OUTPUT_DIR,
                                f"{frame_rec.timestamp.strftime(TIMESTAMP_FORMAT)}.tmp.mp4",
                            ),
                            settings.FPS,
                            settings.FRAME_WIDTH,
                            settings.FRAME_HEIGHT,
                            settings.VIDEO_QUALITY,
                            queue_size_callback=set_recording_queue_size,
                        )
                        logger.info(
                            f"({frame_rec.hash}) Starting recording: {writer.output_path}"
                        )
                        pre_buffer_len = len(pre_buffer)
                        while pre_buffer:
                            bf = pre_buffer.popleft()
                            video_hash_map.append(writer, bf.hash)
                            writer.write(bf.image, bf.hash)
                        logger.info(
                            f"({frame_rec.hash}) Written {pre_buffer_len} frames from pre detection buffer"
                        )
                        recording = True

            if recording:

                # write current frame and assess post buffer termination
                if not has_excluded_object:
                    video_hash_map.append(writer, frame_rec.hash)
                    writer.write(frame_rec.image, frame_rec.hash)

                # stop recording close video file
                if not rec_summaries_valid or has_excluded_object:
                    if has_excluded_object:
                        log_msg = "excluded object detected"
                        pre_buffer.clear()
                        track_manager.remove_tracks(
                            "all", video_hash_map=video_hash_map
                        )
                    elif not rec_summaries_valid:
                        log_msg = "all tracks expired"
                    writer = release_writer(
                        writer,
                        frame_rec.hash,
                        log_msg,
                    )
                    recording = False

            else:

                # store current frame image and timestamp to rolling buffer
                if not has_excluded_object:
                    pre_buffer.append(frame_rec)

        # log recording rate
        elapsed_recording = utils.log_timing(
            logger, "Recording", start_recording, frame_proc.hash
        )

        # log overall FPS
        if (overall_fps := 1 / (elapsed_capture + elapsed_recording)) < settings.FPS:
            logger.warning(f"Processing/recording thread slow: {overall_fps:.1f} FPS")

    # cleanup
    track_manager.remove_tracks("all", video_hash_map=video_hash_map)
    if writer:
        writer = release_writer(writer)

    logger.info("Processing thread stopped")
