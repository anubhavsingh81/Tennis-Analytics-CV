# Tennis Match Vision

Tennis Match Vision is a computer-vision pipeline for analyzing tennis match videos. It detects players and the ball, identifies court keypoints, maps action onto a miniature court, and estimates shot and player movement speeds.

![Tennis analysis output](output_videos/screenshot.jpeg)

## Features

- Detect and track tennis players with YOLOv8
- Detect and interpolate tennis ball positions with a fine-tuned YOLO model
- Identify court keypoints for perspective-aware mini-court projection
- Detect likely shot frames from ball trajectory changes
- Estimate ball shot speed and opponent movement speed
- Generate an annotated video with bounding boxes, court landmarks, mini-court positions, and performance statistics

## Pipeline

1. Read the input match video.
2. Track players and the ball.
3. Interpolate missing ball detections.
4. Detect court keypoints.
5. Select and filter the two relevant players.
6. Project detections onto a miniature court.
7. Identify shot transitions and calculate performance statistics.
8. Render an annotated output video.

## Project Structure

```text
analysis/             Analysis and experimental notebooks or scripts
constants/            Court dimensions and shared constants
court_line_detector/  Court keypoint detection implementation
mini_court/           Mini-court mapping and rendering
models/               Detection model weights
trackers/             Player and ball tracking logic
tracker_stubs/        Cached detection results
training/             Model training utilities
utils/                Video, drawing, and measurement helpers
main.py               Main end-to-end processing pipeline
```

## Requirements

- Python 3.9 or newer
- PyTorch
- FFmpeg-compatible video support
- A CUDA-capable GPU is recommended for faster inference

## Installation

```bash
git clone https://github.com/avinashsinghgit/tennis.git
cd tennis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the required model weights in `models/`:

- `yolo5_last.pt` - fine-tuned tennis ball detector
- `keypoints_model.pth` - tennis court keypoint detector

The player tracker downloads the `yolov8x` weights through Ultralytics when needed.

## Usage

The default pipeline processes `input_videos/input_video.mp4` and writes `output_videos/output_video.avi`.

```bash
python main.py
```

To analyze another clip, replace `input_videos/input_video.mp4` or update `input_video_path` in `main.py`.

## Model and Data Files

This repository includes a sample input video and cached player/ball detection stubs. Large custom model weights may not be stored in Git. Add them to `models/` before running the default pipeline without cached detections.

## Output

The generated video includes:

- Player and tennis ball bounding boxes
- Court keypoints
- Mini-court player and ball positions
- Shot count and estimated shot speed
- Estimated opponent movement speed
- Frame number

A sample frame is available in [`output_videos/screenshot.jpeg`](output_videos/screenshot.jpeg).

## Current Limitations

- The hardcoded input and output paths can be configured by editing `main.py`.
- Player and ball tracking accuracy depends on the supplied video and model weights.
- Speed estimates are approximate and depend on frame rate, court calibration, and projection accuracy.
- The pipeline currently assumes two players and an approximately complete court view.

## Suggested Repository Name

**`tennis-match-vision`** is a clearer, more searchable name for the project than the generic `tennis`. It describes both the sport and the computer-vision use case.
