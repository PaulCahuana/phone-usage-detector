#!/usr/bin/env bash
set -e
python src/infer.py --input test/20250718_150650_075a44fc.mp4  --output out.mp4   --report report.csv  --summary summary.md   --rfdetr_size nano --resolution 672 --conf_phone 0.35 --conf_person 0.35
