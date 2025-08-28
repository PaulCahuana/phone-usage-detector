# 📱 Handheld Phone Usage Detector

Detect **active handheld phone usage** in videos (phone in hand, on lap, or near face) and generate an annotated video with bounding boxes, confidence labels, and preserved audio.

✅ Only detects **active use** (ignores phones on a table)  
✅ **Smooth playback** at original FPS & resolution  
✅ Handles **partial occlusion** with tracking + temporal smoothing  
✅ Optional **CSV + Markdown reports** of usage segments  

---

## ⚡ Quickstart

```bash
# 1) Create environment (Python 3.9–3.11 required for MediaPipe)
conda create -n phone python=3.10 -y
conda activate phone

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run inference on a video
python -m src.infer \
  --input test/your_video.mp4 \
  --output out.mp4 \
  --report report.csv \
  --summary summary.md \
  --rfdetr_size nano \
  --resolution 672
```

### Outputs
- `out.mp4` → annotated video with original audio  
- `report.csv` → per-frame detections  
- `summary.md` → human-readable phone usage timeline  

---

## 🧠 How it works

**Two-stage logic**:
1. **Detections** with [RF-DETR](https://github.com/roboflow/rf-detr) (COCO classes: `person`, `cell phone`).  
2. **Interaction reasoning** with MediaPipe (hands, face, pose) + optical flow.  
   - Active if **hand overlap**, **near face**, or **lap region**.  
   - Ignores phones far from any person (e.g., lying on a table).  
   - Temporal smoothing + tracking avoids flicker and bridges occlusions.  

---

## 📂 Repo Layout

```
phone-usage-detector/
├─ src/
│  ├─ infer.py         # main CLI
│  ├─ detector.py      # RF-DETR wrapper
│  ├─ mp_utils.py      # MediaPipe helpers (hands/face/pose)
│  ├─ logic.py         # usage decision + simple tracker
│  ├─ video_io.py      # video I/O, drawing, audio muxing
│  ├─ reporting.py     # CSV + summary
├─ scripts/
│  └─ run_example.sh
├─ requirements.txt
├─ README.md
```

---

## 🔧 CLI Options

| Flag | Description | Default |
|------|-------------|---------|
| `--input` | Input video file | *required* |
| `--output` | Annotated output video | *required* |
| `--report` | Optional per-frame CSV log | `None` |
| `--summary` | Optional Markdown summary | `None` |
| `--rfdetr_size` | RF-DETR backbone (`nano`, `small`, `medium`) | `nano` |
| `--resolution` | Input resolution (multiple of 56) | `672` |
| `--conf_phone` | Confidence threshold for phone | `0.35` |
| `--conf_person` | Confidence threshold for person | `0.35` |
| `--min_active_frames` | Require N consecutive frames before active | `3` |
| `--hold_frames` | Keep box after last active (reduce flicker) | `6` |
| `--draw_all_phones` | Debug: show inactive phones too | `False` |

---

## ⚡ Tips

- Use `nano` + lower resolution (e.g., `560`) for near real-time CPU testing.  
- Use `small` or `medium` for better recall on tiny phones.  
- Increase `--conf_phone` to reduce false positives.  
- Increase `--hold_frames` for smoother tracks with occlusions.  

---

## 📝 Example Run

```bash
python -m src.infer \
  --input test/20250715_144536_9170ec05.mp4 \
  --output out.mp4 \
  --report report.csv \
  --summary summary.md \
  --rfdetr_size small \
  --resolution 672
```

---
