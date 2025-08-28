import numpy as np
import cv2

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter + 1e-6
    return inter / denom

def center(b):
    x1,y1,x2,y2 = b
    return ((x1+x2)/2.0, (y1+y2)/2.0)

def l2(a,b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

class SimpleTracker:
    """Very small IoU-based tracker for phone boxes."""
    def __init__(self, iou_match=0.4, max_age=20):
        self.tracks = {}   # id -> dict(box, age, active, last_active)
        self.next_id = 1
        self.iou_match = iou_match
        self.max_age = max_age

    def update(self, phone_boxes):
        # phone_boxes: list of np.array([x1,y1,x2,y2])
        assigned = set()
        # Match existing tracks
        for tid, t in list(self.tracks.items()):
            t['age'] += 1
            best_j, best_iou = -1, 0.0
            for j, pb in enumerate(phone_boxes):
                if j in assigned: 
                    continue
                j_iou = iou(t['box'], pb)
                if j_iou > best_iou:
                    best_iou = j_iou
                    best_j = j
            if best_j >= 0 and best_iou >= self.iou_match:
                self.tracks[tid]['box'] = phone_boxes[best_j]
                self.tracks[tid]['age'] = 0
                assigned.add(best_j)
            elif t['age'] > self.max_age:
                del self.tracks[tid]

        # Create new tracks for unmatched
        for j, pb in enumerate(phone_boxes):
            if j not in assigned:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {'box': pb, 'age': 0, 'active': False, 'last_active': -9999}

        return {tid: dict(box=t['box'], active=t['active']) for tid, t in self.tracks.items()}

def phone_is_active(phone_box, person_boxes, hand_boxes, face_boxes, hips_knees_rect, flow_mag_map, params):
    # Gate: ignore phones far from any person
    p_center = center(phone_box)
    near_person = False
    for pb, _ in person_boxes:
        if iou(phone_box, pb) > params['iou_phone_person_gate']:
            near_person = True
            break
        # distance in pixels from phone center to closest edge of person bbox
        cx = min(max(p_center[0], pb[0]), pb[2])
        cy = min(max(p_center[1], pb[1]), pb[3])
        if l2(p_center, (cx,cy)) < params['person_dist_gate']:
            near_person = True
            break
    if not near_person:
        return False, {'reason': 'far_from_person'}

    # Strong indicator: overlap with hand
    for hb, _ in hand_boxes:
        if iou(phone_box, hb) > params['iou_phone_hand']:
            return True, {'reason': 'hand_overlap'}
        # center-to-rect distance
        hx, hy = center(hb)
        if l2(p_center, (hx,hy)) < params['hand_center_px']:
            return True, {'reason': 'hand_near'}

    # Near face
    for fb, _ in face_boxes:
        if iou(phone_box, fb) > params['iou_phone_face']:
            return True, {'reason': 'face_overlap'}
        fx1,fy1,fx2,fy2 = fb
        f_h = max(1.0, fy2-fy1)
        if l2(p_center, center(fb)) < params['face_near_k'] * f_h:
            return True, {'reason': 'face_near'}

    # On lap (hips to knees)
    if hips_knees_rect is not None:
        if iou(phone_box, hips_knees_rect) > params['iou_phone_lap']:
            return True, {'reason': 'lap_region'}

    # Fallback: motion support (avoid static-on-table false positives)
    if flow_mag_map is not None:
        x1,y1,x2,y2 = [int(v) for v in phone_box]
        x1,y1 = max(0,x1), max(0,y1)
        mag_roi = flow_mag_map[y1:y2, x1:x2]
        if mag_roi.size > 0:
            mean_mag = float(np.mean(mag_roi))
            if mean_mag > params['flow_mag_thresh']:
                return True, {'reason': 'motion_support', 'mag': mean_mag}
            else:
                return False, {'reason': 'static_low_motion', 'mag': mean_mag}

    return False, {'reason': 'no_indicator'}
