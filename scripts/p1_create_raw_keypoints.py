"""
scripts/p1_create_raw_keypoints.py

Extracts MediaPipe BlazePose landmarks from every video, one .npz per video (existing files are skipped).

Run from final_project/ :
    python scripts/p1_create_raw_keypoints.py           # data/raw_videos/<step>/  -> data/raw_keypoints/  (training)
    python scripts/p1_create_raw_keypoints.py --test    # data/test_videos/<step>/ -> data/test_keypoints/ (held out)
Option: --overwrite  extract again even if the .npz exists
"""
import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")  # held-out performer, never read by p2

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
POSE_ARGS = dict(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data"):
    # new model per video: tracking/smoothing state must not carry over from the previous video
    pose_model = mp_pose.Pose(**POSE_ARGS)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    pose_rows = []
    image_rows = []  # 2D image landmarks: keep whole-body travel / jumps that hip-centered world coords drop

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
            # same frames: image coords (x, y normalized to [0,1], y downwards), saved separately
            for i, lm in enumerate(res.pose_landmarks.landmark):
                image_rows.append([frame_idx, i, lm.x, lm.y, lm.z, lm.visibility])

        frame_idx += 1
    cap.release()
    pose_model.close()

    df = pd.DataFrame(pose_rows)

    out_path = f"{dir_path}/{name}.npz"
    # "data" = world landmarks (unchanged format, used by p2/p4)
    # "image", "fps", "width", "height" = extra keys, read by p1_3_analyze_postprocessing.py
    np.savez(out_path, data=df.to_numpy(), image=np.asarray(image_rows, dtype=float).reshape(-1, 6),
             fps=fps, width=width, height=height)
    n_detected = len(pose_rows) // 33
    print(f"Saved 3D keypoints -> {out_path}  (fps={fps:.2f}, "
          f"pose detected in {n_detected}/{frame_idx} frames)")
    if n_detected < frame_idx * 0.9:
        print("  WARNING: pose missing in >10% of frames - check framing / lighting")


def extract_local_videos(overwrite=False, src_dir=RAW_VIDEO_DIR, dst_dir=RAW_KEYPOINT_DIR):
    """<src_dir>/<label>/<name>.mp4  ->  <dst_dir>/<label>/<name>.npz"""
    os.makedirs(src_dir, exist_ok=True)
    class_dirs = sorted((d for d in os.scandir(src_dir) if d.is_dir()), key=lambda e: e.name)
    if not class_dirs:
        print(f"No label folders in {src_dir} (expected e.g. crab/, penguin/, ...)")
    for d in class_dirs:
        out_dir = os.path.join(dst_dir, d.name)
        os.makedirs(out_dir, exist_ok=True)
        for f in sorted(os.scandir(d.path), key=lambda e: e.name):
            name, ext = os.path.splitext(f.name)
            if ext.lower() not in VIDEO_EXTS:
                continue
            if not overwrite and os.path.exists(os.path.join(out_dir, f"{name}.npz")):
                print(f"skip (already extracted): {d.name}/{f.name}")
                continue
            print(f"{d.name}/{f.name}")
            extract_3d_keypoints(f.path, out_dir, name)


def main():
    overwrite = "--overwrite" in sys.argv
    if "--test" in sys.argv:
        extract_local_videos(overwrite, TEST_VIDEO_DIR, RAW_TEST_DIR)
    else:
        extract_local_videos(overwrite)


if __name__ == "__main__":
    main()
