# RPi Cat Behaviour Monitoring

## Purpose

A real-time video monitoring system running on Raspberry Pi that detects cats and people, identifies specific cats and tracks them temporally. If no people are present, the system automatically records video clips and stores tracking metadata used to generate annotated playback copies. The system uses multi-threaded processing to efficiently handle continuous video capture, motion-aware detection, and recording workflows on resource-constrained hardware.

## Demo

![Cat monitoring system in action](readme.gif)

## Logic and Architecture

### Thread-Based Approach

The system uses four threads that synchronise via thread-safe queues and event signals. This approach is taken to avoid delays and buffer in one process blocking other periodic behaviours that require specific timing.

### Capture Thread

Continuously acquires frames from the camera and enqueues them:
1. Acquires raw frame from camera
1. Enqueues the image and timestamp to `frame_queue` for processing

### Processing Thread

The core pipeline. For each frame dequeued, it:
1. Identifies search regions based on observed motion, image foreground and existing tracks
2. Crops image to area of interest and runs object detection
3. Updates Tracks
    - Assigns detections to existing Tracks
    - Updates state of each Track
    - Identifies cat
4. Buffers and records video clips based on track state

#### Object Detection

Areas that have motion, are not background or contain existing tracks are searched using a detection model. If no detections have been run for a period of time, detection will be run on the entire frame.

```mermaid
flowchart TD
    A["Dequeued Frame"] --> B["Motion detection"]
    A --> C["Background subtraction"]
    A --> D["Existing Track locations"]
    B --> E{"Search area<br/>present?"}
    C -->E
    D -->E
    E -->|YES| F["Run Detection"]
    E -->|NO| G["Skip Detection"]
    F --> H["Extract Detections"]
    G --> H
```

#### Tracking updates

The system maintains persistent tracks across frames by assigning detections to existing Tracks based on:
- Spatial overlap between detection and forecast Track location
- Detection confidence
- Visual similarity
- Age of most recent detection in Track

```mermaid
flowchart TD
    A["Frame detections<br/>and existing Tracks"] --> B["Compute match scores for<br/>all possible pairings"]
    B --> C["Determine best global detection-Track pairing"]
    C --> D{"Approve match<br/>found?"}
    D -->|YES| E["Update Track"]
    D -->|NO| F["New Track"]
```

#### Tracking State Machine

Tracks move between various states based on the age and confidence of recent detections. These states determine the initialisation and termination of recording.

| State | Description |
|-------|-------|
| **NEW** | Holding state until enough detections of high enough confidence are matched |
| **ACTIVE** | Confirmed Track with detection in current Frame |
| **STALE** | Previously active Track without current detection |
| **EXPIRED** | Tracks that were not confirmed or were stale for too long |

```mermaid
stateDiagram-v2    
    NEW --> ACTIVE: Sustained<br/>presence
    NEW --> EXPIRED: Too few<br/>detections<br/>of required<br/>confidence
    ACTIVE --> STALE: Detection<br/>lost
    STALE --> ACTIVE: Detection<br/>reacquired
    STALE --> EXPIRED: Timeout
```

#### Cat Identification

After updating, each TrackFrame is identified as being one of the possible cats using a classifier model on top of the existing embeddings. The history of identities across the Track is aggregated using a confidence-weighted mean. This assigns a cat identity label to the Track and keeps that label stable across short detection gaps. The resulting label is included in the metadata used to generate annotated playback copies.

#### Behaviour Classification

After updating, each TrackFrame is classified as exhibiting using one of the possible behaviours using a video classifier model on top of the existing embeddings. This behaviour class can change over time so it is calculated at each frame and not aggregated.

#### Deterrent

An audio clip is played to deter a confirmed Track of an identified cat once it has shown a deterred behaviour for 5 seconds. Each cat has its own list of clips, played in escalation order with at least 5 seconds between them, after which it stays silent. The sequence restarts 120 seconds after the cat's last clip. Clips are stored in `audio/`, and the behaviours, clip lists and volume are set in [src/settings.toml](src/settings.toml).

#### Recording

Recording is deliberately decoupled from processing via a buffer to introduce a delay in the recording. The delay enables New Tracks to reach maturity (Active or Expired) before impacting the recording. This avoids small videos initiated by false positives or splitting of large files due to brief false detections of an excluded class.

The exported video relies on a few different components and conditions:
- Rolling pre-detection buffer
    - Maintains a rolling buffer of recent frames
- When a track transitions to Active state
    1. Video recording begins
    1. Pre-buffer frames are flushed to disk (provides context before detection)
- While Active tracks exist
    - Frames written continuously if active tracks or are of permitted class
    - Active tracks of excluded class will terminate recording and clear buffers
- When no ACTIVE tracks remain
    - Video file closed

Recording start decision logic:

```mermaid
flowchart TD
    A["Deque Frame for recording"] --> B{"Any confirmed <br>Active Tracks?"}
    B -->M["Proceed to current frame writing"]
    B -->|Yes| D{"Any excluded objects<br>in Active Tracks?"}
    D -->|Yes| E["Clear processing buffers<br>and reset TrackManager"]
    E --> M
    D -->|No| I{"Already<br>recording?"}
    I -->|Yes| M
    I -->|No| K["Start recording"]
    K --> L["Flush pre-buffer frames to disk"]
    L --> M
```

Post-decision frame handling logic:

```mermaid
flowchart TD
    A["Current frame writing"] --> B{"Recording open?"}
    B -->|No| C{"Excluded object present?"}
    C -->|Yes| D["Do not add frame to pre-buffer"]
    C -->|No| E["Append frame to rolling pre-buffer"]
    B -->|Yes| F{"Excluded object present?"}
    F -->|Yes| G["Release video writers"]
    G --> H["Proceed to next Frame"]
    F -->|No| I["Write frame"]
    I --> K{"Any non-expired tracks remain?"}
    K -->|Yes| L["Continue recording"]
    L --> H
    K -->|No| M["Release video writers"]
    M --> N["Queue delayed frames for replay and reset state"]
    N --> H
```

Recorded source clips contain the original camera frames. The annotation thread creates validated annotated copies for playback in the track browser.

### Annotation Thread

Waits until processing is idle, then draws bounding boxes, behaviour labels and the names of playing deterrent clips frame-by-frame. The matching metadata is then removed once the video is annotated.

## Web Interface

The web player provides a web-based interface for viewing recorded tracks. Access locally at `http://localhost:5000` when the system is running, or remotely via Tailscale at the device's tailscale hostname. Filter tracks by cat identity, behaviour, training-video status, and date range, then replay the annotated video copies. If an annotated copy is not ready, the track remains selectable and plays its original video instead; these rows are highlighted in red. Marking a video for training applies to every track from that video.

## File Structure

### Root Level & Configuration

| File/Directory | Purpose |
|---|---|
| [pyproject.toml](pyproject.toml) | Python project dependencies and metadata |
| [RPi_setup.md](RPi_setup.md) | Raspberry Pi hardware setup and initialisation guide |
| [src/](src/) | Core application source code |
| [datasets/](datasets/) | Model training and app development datasets |
| [models/](models/) | Trained model files for deployment |
| [models_staging/](models_staging/) | Model experimentation and evaluation |
| [notebooks/](notebooks/) | Jupyter notebooks for analysis, model training and app development |

### Source Files

| File | Purpose |
|---|---|
| [src/app.py](src/app.py) | Main entry point: spawns threads, coordinates graceful shutdown |
| [src/shared.py](src/shared.py) | Shared state and synchronisation primitives: `frame_queue`, `processing_busy_event`, `shutdown_event`, camera instance |
| [src/capture.py](src/capture.py) | Camera frame acquisition: reads frames and enqueues to `frame_queue` |
| [src/processing.py](src/processing.py) | Core processing pipeline: object detection, tracking, recording |
| [src/annotate.py](src/annotate.py) | Background thread that creates annotated copies of recordings |
| [src/monitoring.py](src/monitoring.py) | Resource monitoring: logs system metrics periodically |
| [src/settings.toml](src/settings.toml) | Application configuration |
| [src/config.py](src/config.py) | Configuration loader: reads settings from `settings.toml` |
| [src/tracking.py](src/tracking.py) | Tracking system: Hungarian algorithm, Kalman filtering, state machine |
| [src/detection.py](src/detection.py) | Object detection: YOLO model, wrappers and gates |
| [src/utils.py](src/utils.py) | Utility functions |
| [src/video_io.py](src/video_io.py) | Camera and video input/output: frame capture, ffmpeg recording and deterrent audio playback |
| [src/raw_capture.py](src/raw_capture.py) | Minimal app for recording raw test video to mock inputs |
| [src/web_player.py](src/web_player.py) | Flask web server serving web player interface and video playback |
| [src/static/](src/static/) | Web player static files |

### Datasets

| Directory | Purpose |
|---|---|
| **identification_dataset/** | Training data for cat identification |
| **detection_core_dataset/** | COCO object detection training data configuration files: base and variant configurations |
| **detection_finetune_dataset/** | Fine-tuning dataset with images and label annotations |
| **detection_finetune_cropped_dataset/** | Pre-processed version of fine-tuning data |
| **mock_inputs/** | Raw video for development camera mocking |
| **mock_inputs_long/** | Long (~5 mins) raw video for development camera mocking |
| **raw_behaviour/** | Raw video files for to train behaviour model |
| **raw_detection_identification/** | Raw video files for to train detection and identification models |
