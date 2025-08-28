import cv2
import numpy as np
import subprocess
from loguru import logger

def open_video_reader(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else -1
    return cap, w, h, fps, n

def open_video_writer(path, w, h, fps, fourcc="mp4v"):
    four = cv2.VideoWriter_fourcc(*fourcc)
    out = cv2.VideoWriter(path, four, fps, (w, h))
    if not out.isOpened():
        raise RuntimeError(f"Failed to open writer: {path}")
    return out

def draw_bbox(img, box, label, color=(0,255,0)):
    x1,y1,x2,y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
    if label:
        (tw,th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1,y1-th-6), (x1+tw+6, y1), color, -1)
        cv2.putText(img, label, (x1+3, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

def mux_original_audio(original_video, annotated_video, output_video):
    """Reattach the original audio track to the annotated video using ffmpeg CLI.
       Requires ffmpeg to be installed on the system.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", annotated_video, "-i", original_video,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "copy",
        output_video
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as e:
        logger.warning(f"ffmpeg audio mux failed ({e}). Falling back to annotated video without audio.")
        # As a fallback, copy annotated video
        import shutil
        shutil.copyfile(annotated_video, output_video)
