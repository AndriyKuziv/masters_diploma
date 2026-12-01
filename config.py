"""Shared defaults. Every script can override them via CLI flags"""

RAW_DIR = "data/raw"
TFRECORD_DIR = "data/tfrecords"
OUT_DIR = "artifacts"

HAND_MODEL = "models/hand_landmarker.task"
POSE_MODEL = "models/pose_landmarker_lite.task"

CAPTURE_WIDTH, CAPTURE_HEIGHT, CAPTURE_FPS = 1920, 1080, 30

CAPTURE_BACKEND = "MSMF"
CAPTURE_FOURCC = None

# Preprocessing: clips are stored slightly larger/longer than the model input
# so that temporal + spatial augmentation has room to work.
STORED_FRAMES = 60
STORED_CROP = 112
CROP_MARGIN = 1.4
MAX_GAP = 5
JPEG_QUALITY = 90
SHARD_SIZE = 64

MIN_TEMPORAL_COVERAGE = 0.9

# Model input. The dataset pipeline samples the whole stored clip down to this
# sequence length; keeping it below STORED_FRAMES limits CNN activation memory.
FRAMES = 30
CROP_SIZE = 96
EVAL_CROP_RATIO = 0.93

POSE_IDS = [0, 11, 12, 13, 14, 15, 16 ] # nose, shoulders, elbows, wrists
HAND_DIM = 21 * 2 + 21 * 3 + 1          # body-relative xy, wrist-relative xyz, presence
FEATURE_DIM = 2 * HAND_DIM + len(POSE_IDS) * 2

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".m4v"}

CAMERA_INDEX = 0
