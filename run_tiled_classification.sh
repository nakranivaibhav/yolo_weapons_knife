#!/bin/bash

VIDEO="/workspace/john_wick_end.mkv"
DETECT_MODEL="weapon_detection/weapon_detection_yolo11m_640/weights/best_fp16.engine"
CLASSIFY_MODEL="compiled_models/convnext_bs4.pt"
OUTPUT_DIR="./tiled_classify_out"

uv run python tiled_classification_realtime.py \
    --video "$VIDEO" \
    --detect_model "$DETECT_MODEL" \
    --classify_model "$CLASSIFY_MODEL" \
    --out "$OUTPUT_DIR" \
    --tile_size 640 \
    --overlap 128 \
    --conf 0.20 \
    --classify_conf 0.50 \
    --iou 0.45 \
    --camera_fps 30 \
    --max_frames 600 \
    --downscale 1.0 \
    --roi_expand 0.2 \
    --batch_tiles \
    --classify_rois \
    --track \
    --track_persist 30 \
    --min_hits 3 \
    --save_vis

