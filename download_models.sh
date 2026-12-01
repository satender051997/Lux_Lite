#!/usr/bin/env bash
# MediaPipe Tasks model files (hand landmarker + lite pose landmarker)
set -e
mkdir -p models
wget -q -O models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
wget -q -O models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
ls -lh models
