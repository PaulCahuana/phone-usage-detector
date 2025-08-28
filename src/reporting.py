import pandas as pd

class UsageLogger:
    def __init__(self):
        self.rows = []  # per-frame logs
        self.segments = []  # merged on/off segments

    def log_frame(self, frame_idx, ts, active_ids):
        self.rows.append({"frame": frame_idx, "time_s": ts, "active_ids": list(active_ids)})

    def finalize_segments(self):
        # Merge contiguous frames into segments when any ids are active
        if not self.rows:
            return []
        in_seg = False
        seg_start = None
        last_ts = None
        for r in self.rows:
            if r["active_ids"]:
                if not in_seg:
                    in_seg = True
                    seg_start = r["time_s"]
            else:
                if in_seg:
                    self.segments.append({"start_s": seg_start, "end_s": last_ts})
                    in_seg = False
            last_ts = r["time_s"]
        if in_seg and seg_start is not None:
            self.segments.append({"start_s": seg_start, "end_s": last_ts})
        return self.segments

    def save_csv(self, path):
        df = pd.DataFrame(self.rows)
        df.to_csv(path, index=False)
        return df

    def save_summary(self, path):
        self.finalize_segments()
        lines = ["# Phone Usage Summary", ""]
        if not self.segments:
            lines.append("- No active phone usage detected.")
        else:
            total = 0.0
            for i, s in enumerate(self.segments, 1):
                dur = max(0.0, (s["end_s"] - s["start_s"]))
                total += dur
                lines.append(f"- Segment {i}: {s['start_s']:.2f}s → {s['end_s']:.2f}s (duration {dur:.2f}s)")
            lines.append("")
            lines.append(f"**Total active time**: {total:.2f}s")
        with open(path, "w") as f:
            f.write("\n".join(lines))
