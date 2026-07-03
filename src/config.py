import os

# ------------------------------------------------------------------------
# System Path Configurations
# ------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

VIDEO_PATH = os.path.join(DATA_DIR, "videos", "vlc-record-2026-07-01-12h14m55s-ch10_20260618130050_3_0_84DD.mp4-.mp4")
OUTPUT_VIDEO_PATH = os.path.join(DATA_DIR, "output", "output.mp4")
OUTPUT_CSV_PATH = os.path.join(DATA_DIR, "output", "attendance.csv")
DB_PATH = os.path.join(DATA_DIR, "database", "students.db")
FACES_DIR = os.path.join(DATA_DIR, "faces")

# ------------------------------------------------------------------------
# Pipeline & Tracking Performance Knobs
# ------------------------------------------------------------------------
FPS = 25.0
MAX_SECONDS = 10
MAX_FRAMES = int(MAX_SECONDS * FPS)

# Execution interval for face detection (run every N frames)
# Set to 1 for high accuracy / fast CPUs, higher (e.g., 5) for Intel i3 optimization
DETECTION_INTERVAL = 3  

# ------------------------------------------------------------------------
# AI Model Confidence Thresholds
# ------------------------------------------------------------------------
# InsightFace internal detector boundaries (0.0 - 1.0)
RED_THRESHOLD = 0.50
GREEN_THRESHOLD = 0.80

# Face Recognition Cosine Similarity Threshold (InsightFace feature vectors)
# 0.75+ ensures reliable matches; below 0.60 causes false positives
RECOGNITION_THRESHOLD = 0.75  

# ------------------------------------------------------------------------
# ByteTrack Tuning Hyperparameters
# ------------------------------------------------------------------------
TRACK_ACTIVATION_THRESHOLD = 0.55  # Ignores transient, low-confidence blips
TRACK_BUFFER = 60                  # Retain lost tracks up to 60 frames (~2.4s at 25FPS)
MIN_MATCHING_THRESHOLD = 0.85      # Strict IoU matching limits to prevent track ID flipping
TRACK_TIMEOUT = 2                  # Seconds before a lost track is finalized as exited