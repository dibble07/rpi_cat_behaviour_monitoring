import logging
import os
import queue
import random
import re
import subprocess
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

import utils
from config import SYSTEM, TIMESTAMP_FORMAT, settings

logger = logging.getLogger(__name__)

_AUDIO_DIR = Path("audio")


class Deterrent:
    """Play escalating audio clips when cats exhibiting deterred behaviour"""

    def __init__(self, repeat_gap_s: float, cooldown_s: float) -> None:

        # initialise deterrent parameters
        self._repeat_gap = timedelta(seconds=repeat_gap_s)
        self._cooldown = timedelta(seconds=cooldown_s)

        # start of each cat's current deterred behaviour
        self._behaviour_starts: dict[str, datetime] = {}

        # next clip index and latest play time for each cat
        self._history: dict[str, tuple[int, datetime]] = {}

    def __call__(self, cat_ids: list[str], timestamp: datetime) -> dict | None:
        """Play a clip if one is due for any misbehaving cat and describe it"""

        # restart the count of any cat which is no longer reported
        self._behaviour_starts = {
            c: self._behaviour_starts.get(c, timestamp) for c in cat_ids
        }

        for cat_id, start in self._behaviour_starts.items():

            # require the behaviour to have lasted as long as the repeat gap
            clips = settings.DETERRENT_CLIPS.get(cat_id)
            if not clips or timestamp - start < self._repeat_gap:
                continue

            # restart after the cool down, otherwise wait for the next clip to be due
            index, last_played = self._history.get(cat_id, (0, None))
            if last_played:
                elapsed = timestamp - last_played
                if elapsed >= self._cooldown:
                    index = 0
                elif index >= len(clips) or elapsed < self._repeat_gap:
                    continue

            # play the next clip for this cat
            clip = clips[index]
            path = _AUDIO_DIR / clip
            threading.Thread(target=self._play, args=(path,), daemon=True).start()
            self._history[cat_id] = (index + 1, timestamp)
            logger.info(f"Playing deterrent: cat={cat_id} clip={clip}")
            return {
                "cat_id": cat_id,
                "clip": clip,
                "dt_tm": timestamp.isoformat(timespec="microseconds"),
            }

        return None

    def _play(self, path: Path) -> None:
        """Play a clip and log any failure"""
        volume = settings.DETERRENT_VOLUME
        if SYSTEM == "Darwin":
            cmd = ["afplay", "-v", str(volume), str(path)]
        else:
            cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path)]
            cmd += ["-filter:a", f"volume={volume}", "-f", "alsa", "default"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            logger.error(f"Audio player failed ({result.returncode}): {result.stderr}")


class Cv2Camera:
    def __init__(self, video_path: str | None = None) -> None:
        # initialise camera object
        self.video_path = (
            random.choice(utils.get_video_paths(mock_inputs=True))
            if video_path is None
            else video_path
        )
        logger.info(f"Using Cv2Camera with mock video: {self.video_path}")
        self.cam = cv2.VideoCapture(self.video_path)
        if match := re.search(r"\d{8}_\d{6}", Path(self.video_path).name):
            self._timestamp = datetime.strptime(match.group(), TIMESTAMP_FORMAT)
        else:
            pass
        self._timestamp = datetime.now()

        # check resolution set correctly
        width = int(self.cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._resize = width != settings.FRAME_WIDTH or height != settings.FRAME_HEIGHT
        if self._resize:
            logger.warning(
                f"Camera resolution ({width} x {height}) does not match target ({settings.FRAME_WIDTH}x{settings.FRAME_HEIGHT})"
            )

        logger.info("Camera object initialised")

    def __call__(self) -> tuple[datetime, np.ndarray | None]:
        # capture frame from camera
        success, frame = self.cam.read()
        if not success:
            return self._timestamp, None

        # resize to settings specified resolution
        if self._resize and frame is not None:
            frame = cv2.resize(frame, (settings.FRAME_WIDTH, settings.FRAME_HEIGHT))

        # update mock timestamp
        timestamp = self._timestamp
        self._timestamp += timedelta(seconds=1 / settings.FPS)

        # store for potential buffering
        self._buffer_count = 0
        self._last_frame = frame

        logger.debug(f"Frame is of type {type(frame)}")
        return timestamp, frame


class Picamera2Camera:
    def __init__(self) -> None:
        # import raspberry pi specific library
        from picamera2 import Picamera2

        # initialise camera
        self.cam = Picamera2()

        # configure camera
        config = self.cam.create_video_configuration(
            main={
                "size": (settings.FRAME_WIDTH, settings.FRAME_HEIGHT),
                "format": "RGB888",
            },
            controls={
                "FrameRate": settings.FPS,
                "AeEnable": True,
                "AeMeteringMode": 2,
                "AwbEnable": True,
                "HdrMode": 4,
            },
        )
        self.cam.configure(config)

        # start camera
        self.cam.start()

        logger.info("Camera object initialised")

    def __call__(self) -> tuple[datetime, np.ndarray]:
        frame = self.cam.capture_array()[..., :3]
        logger.debug(f"Frame is of type {type(frame)} and shape {frame.shape}")
        return datetime.now(), frame


def get_camera(
    mock_video_path: str | None = None,
) -> Cv2Camera | Picamera2Camera:
    """Create the camera source suited to the current platform"""
    match SYSTEM:
        case "Darwin":
            return Cv2Camera(mock_video_path)
        case "Linux":
            return Picamera2Camera()
        case _:
            raise ValueError(f"Unexpected system: {SYSTEM}")


class FfmpegWriter:
    """Drop-in replacement for cv2.VideoWriter using ffmpeg H.264 encoding"""

    def __init__(
        self,
        path: str | os.PathLike[str],
        fps: float,
        width: int,
        height: int,
        quality: int,
        queue_size_callback: Callable | None = None,
    ) -> None:

        # prepare output path and recording queue
        self.output_path = os.fspath(path)
        self.init_timestamp = os.path.basename(self.output_path).removesuffix(
            ".tmp.mp4"
        )
        self._queue_size_callback = queue_size_callback
        self._queue: queue.Queue = queue.Queue(maxsize=25)
        self._report_queue_size()
        self._check_queue_empty()

        # start ffmpeg encoding raw BGR frames from stdin
        cmd = [
            "ffmpeg",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(quality),
            "-movflags",
            "faststart",
            "-pix_fmt",
            "yuv420p",
            self.output_path,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if self._proc.poll() is not None:
            raise RuntimeError(f"ffmpeg failed to start for {self.output_path}")

        # write queued frames in a background thread
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

    def _check_queue_empty(self) -> None:
        """Warn if frames are still waiting to be written"""
        pending = self._queue.qsize()
        if pending:
            logger.warning(
                f"Recording queue not empty: {pending} item(s) for {self.output_path}"
            )

    def _report_queue_size(self) -> None:
        """Share the current queue size with the optional callback"""
        if self._queue_size_callback is not None:
            self._queue_size_callback(self._queue.qsize())

    def _writer_loop(self) -> None:
        """Pipe queued frames to ffmpeg until the end-of-stream marker arrives"""

        # get next frame or stop at the end-of-stream marker
        while True:
            item = self._queue.get()
            self._report_queue_size()
            if item is None:
                break

            # write frame to ffmpeg and log timings
            enqueue_ts, frame_hash, frame = item
            utils.log_timing(logger, "FFmpeg queue delay", enqueue_ts, frame_hash)
            start = datetime.now()
            self._proc.stdin.write(frame.tobytes())
            utils.log_timing(logger, "FFmpeg write", start, frame_hash)

    def write(self, frame: np.ndarray, frame_hash: str) -> None:
        """Queue a frame for encoding"""
        start = datetime.now()
        self._queue.put((start, frame_hash, frame))
        self._report_queue_size()
        utils.log_timing(logger, "FFmpeg enqueue", start, frame_hash)

    def release(self) -> None:
        """Flush queued frames and close the ffmpeg process"""
        self._queue.put(None)
        self._report_queue_size()
        self._thread.join()
        self._proc.stdin.close()
        self._proc.wait()
        self._report_queue_size()
        self._check_queue_empty()
