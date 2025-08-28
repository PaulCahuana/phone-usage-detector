import argparse
import cv2
import numpy as np
from loguru import logger
from detector import RfDetrDetector
from mp_utils import MPWrappers
from logic import SimpleTracker, phone_is_active
from video_io import open_video_reader, open_video_writer, draw_bbox, mux_original_audio
from reporting import UsageLogger

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input video path (MP4/AVI/MOV)")
    ap.add_argument("--output", required=True, help="Output annotated video path (will contain audio after mux)")
    ap.add_argument("--rfdetr_size", default="nano", choices=["nano", "small", "medium"])
    ap.add_argument("--resolution", type=int, default=672, help="RF-DETR input (multiple of 56)")
    ap.add_argument("--temp_out", default="__temp_noaudio.mp4", help="Temporary annotated video without audio")
    ap.add_argument("--device", default=None, help="YOLO device (e.g., 0 for GPU, 'cpu' for CPU)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    ap.add_argument("--conf_person", type=float, default=0.35)
    ap.add_argument("--conf_phone", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IOU")

    ap.add_argument("--report", default=None, help="Optional CSV path for per-frame logs")
    ap.add_argument("--summary", default=None, help="Optional Markdown summary path")

    # Decision params
    ap.add_argument("--iou_phone_person_gate", type=float, default=0.05)
    ap.add_argument("--person_dist_gate", type=float, default=100.0)
    ap.add_argument("--iou_phone_hand", type=float, default=0.03)
    ap.add_argument("--hand_center_px", type=float, default=120.0)
    ap.add_argument("--iou_phone_face", type=float, default=0.02)
    ap.add_argument("--face_near_k", type=float, default=0.7)
    ap.add_argument("--iou_phone_lap", type=float, default=0.02)
    ap.add_argument("--flow_mag_thresh", type=float, default=1.2)

    ap.add_argument("--min_active_frames", type=int, default=3, help="Debounce: require N consecutive frames active before showing")
    ap.add_argument("--hold_frames", type=int, default=6, help="Hold-on frames after last active to reduce flicker")
    ap.add_argument("--draw_all_phones", action="store_true", help="If set, draws non-active phones (debug)")
    return ap.parse_args()

def compute_flow_mag(prev_gray, gray):
    if prev_gray is None:
        return None, gray
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
    return mag, gray

def main():
    args = parse_args()
    det = RfDetrDetector(
    size=args.rfdetr_size,
    resolution=args.resolution,
    threshold=min(args.conf_person, args.conf_phone),
    )
    mpw = MPWrappers(hands=True, face=True, pose=True)
    tracker = SimpleTracker(iou_match=0.4, max_age=max(args.hold_frames*2, 15))
    params = {
        'iou_phone_person_gate': args.iou_phone_person_gate,
        'person_dist_gate': args.person_dist_gate,
        'iou_phone_hand': args.iou_phone_hand,
        'hand_center_px': args.hand_center_px,
        'iou_phone_face': args.iou_phone_face,
        'face_near_k': args.face_near_k,
        'iou_phone_lap': args.iou_phone_lap,
        'flow_mag_thresh': args.flow_mag_thresh,
    }

    cap, W, H, FPS, N = open_video_reader(args.input)
    out = open_video_writer(args.temp_out, W, H, FPS, fourcc="mp4v")
    logger.info(f"Input: {args.input} | {W}x{H}@{FPS:.2f}fps, frames: {N}")

    usage_logger = UsageLogger()
    prev_gray = None
    frame_idx = 0

    # state for debounce/hold per track id
    active_counts = {}  # tid -> count of consecutive frames active
    hold_counts = {}    # tid -> remaining hold frames

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow_mag_map, prev_gray = compute_flow_mag(prev_gray, gray)

        persons, phones = det.detect(frame)
        hand_boxes, face_boxes, pose_lms = mpw.process(frame)
        lap_rect = MPWrappers.hips_knees_rect(pose_lms)

        phone_boxes = [b for (b, s) in phones]
        tracks = tracker.update(phone_boxes)

        # Decide active per track
        active_ids = set()
        for tid, t in tracks.items():
            pbox = t['box']
            active, info = phone_is_active(pbox, persons, hand_boxes, face_boxes, lap_rect, flow_mag_map, params)

            # Debounce & hold
            if active:
                active_counts[tid] = active_counts.get(tid, 0) + 1
                if active_counts[tid] >= args.min_active_frames:
                    tracks[tid]['active'] = True
                    active_ids.add(tid)
                    hold_counts[tid] = args.hold_frames
            else:
                # decrement hold if exists
                if hold_counts.get(tid, 0) > 0:
                    hold_counts[tid] -= 1
                    tracks[tid]['active'] = True
                    active_ids.add(tid)
                else:
                    tracks[tid]['active'] = False
                    active_counts[tid] = 0

            # Draw
            label = None
            if tracks[tid]['active']:
                label = f"phone:active"
                draw_bbox(frame, pbox, label, color=(0,255,0))
            elif args.draw_all_phones:
                label = f"phone"
                draw_bbox(frame, pbox, label, color=(0,165,255))

        # Optionally draw persons/hands/faces (debug only – commented by default)
        # for pb, _ in persons: draw_bbox(frame, pb, "person", (255,0,0))
        # for hb, _ in hand_boxes: draw_bbox(frame, hb, "hand", (255,255,0))
        # for fb, _ in face_boxes: draw_bbox(frame, fb, "face", (255,0,255))
        # if lap_rect is not None: draw_bbox(frame, lap_rect, "lap", (0,128,255))

        out.write(frame)

        t_sec = frame_idx / max(FPS, 1e-3)
        usage_logger.log_frame(frame_idx, t_sec, active_ids)
        frame_idx += 1

    cap.release()
    out.release()

    # Mux original audio
    mux_original_audio(args.input, args.temp_out, args.output)

    # Save reports
    if args.report:
        usage_logger.save_csv(args.report)
    if args.summary:
        usage_logger.save_summary(args.summary)

    logger.info(f"Done. Video: {args.output}")
    if args.report: logger.info(f"CSV: {args.report}")
    if args.summary: logger.info(f"Summary: {args.summary}")

if __name__ == "__main__":
    main()
