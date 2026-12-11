"""Video Frame Sample Extraction Helper.

Extracts frames at a fixed 1 FPS rate (1 frame every 1.0 second) from videos
in the 'video_samples_medanta' folder and saves them ready for AnyLabeling
into 'backend/samples/'.
"""

import argparse
import os
import pathlib
import sys
import cv2
import numpy as np

# ==============================================================================
# 🎯 CONFIGURE YOUR VIDEO HERE:
# Change VIDEO_NAME below whenever you want to process a different video.
# (The video must be located in the 'video_samples_medanta' folder).
# ==============================================================================
VIDEO_NAME = "reception2_20261113_143448_60s.mp4"
INTERVAL_SECONDS = 1.0  # 1 FPS sampling: extracts exactly 1 frame every 1.0 second
# ==============================================================================

# Directory Paths
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent.parent
DEFAULT_VIDEO_DIR = ROOT_DIR / "video_samples_medanta"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "samples"


def extract_video_samples(
    video_name: str = VIDEO_NAME,
    interval_seconds: float = INTERVAL_SECONDS,
    video_dir: pathlib.Path = DEFAULT_VIDEO_DIR,
    output_dir: pathlib.Path = DEFAULT_OUTPUT_DIR,
) -> int:
    """Extracts 1 frame every interval_seconds (1 FPS) from a video file.

    Args:
        video_name: Name of the video file inside 'video_samples_medanta'.
        interval_seconds: Seconds between extracted frames (default: 1.0 = 1 FPS).
        video_dir: Folder containing the source video files.
        output_dir: Folder where extracted JPEG images are saved.

    Returns:
        Number of successfully extracted and saved frames.
    """
    video_path = pathlib.Path(video_dir) / video_name
    out_dir = pathlib.Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" 📹 Harley's Video Frame Extraction Tool (1 FPS Sampling)")
    print("=" * 70)
    print(f" Source Video   : {video_path}")
    print(f" Sampling Rate  : 1 frame every {interval_seconds:.1f}s (1 FPS)")
    print(f" Output Folder  : {out_dir.resolve()}")
    print("=" * 70)

    if not video_path.exists():
        print(f"\n❌ ERROR: Video file not found: {video_path}")
        print(f"Available videos in '{video_dir.resolve()}':")
        if video_dir.exists():
            for f in sorted(video_dir.glob("*.mp4")):
                print(f"   • {f.name}")
        else:
            print(f"   (Folder '{video_dir.name}' does not exist)")
        return 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"\n❌ ERROR: OpenCV could not open video: {video_path}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps if fps > 0 else 0.0

    print(f" Resolution     : {w}x{h}")
    print(f" Frame Count    : {total_frames} frames (~{duration_sec:.1f}s at {fps:.1f} FPS)")

    if total_frames <= 0:
        print("❌ ERROR: Video has 0 reported frames.")
        cap.release()
        return 0

    # 1 FPS: Calculate target frame index for every 1.0 second of video
    step_frames = max(1, int(round(fps * interval_seconds)))
    target_indices = [idx for idx in range(0, total_frames, step_frames)]
    target_set = set(target_indices)
    total_target = len(target_indices)

    print(f" Target Frames  : {total_target} frames (1 frame every {step_frames} frames)")
    print(" Extracting samples, please wait...\n")

    video_stem = video_path.stem
    saved_count = 0
    current_frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if current_frame_idx in target_set:
            saved_count += 1
            time_pos = current_frame_idx / fps if fps > 0 else 0.0
            second_mark = int(round(time_pos))
            filename = f"{video_stem}_sec_{second_mark:03d}s.jpg"
            file_path = out_dir / filename

            # Save as high-quality JPEG (95% quality)
            cv2.imwrite(str(file_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            percent = (saved_count / total_target) * 100
            print(f" [{saved_count:03d}/{total_target}] Saved: {filename} (at {time_pos:.1f}s, {percent:.0f}%)")

        current_frame_idx += 1

    cap.release()

    print("\n" + "=" * 70)
    print(f"🎉 Success! Extracted {saved_count} frames at 1 FPS from '{video_name}'")
    print(f"📁 Destination Folder: {out_dir.resolve()}")
    print("=" * 70)
    return saved_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract 1 FPS frame samples from Harley's video for AnyLabeling.")
    parser.add_argument(
        "--video",
        type=str,
        default=VIDEO_NAME,
        help=f"Video file name inside video_samples_medanta (default: {VIDEO_NAME})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=INTERVAL_SECONDS,
        help=f"Sampling interval in seconds (default: {INTERVAL_SECONDS}s = 1 FPS)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Custom output folder path",
    )

    args = parser.parse_args()
    extract_video_samples(
        video_name=args.video,
        interval_seconds=args.interval,
        output_dir=pathlib.Path(args.output),
    )
