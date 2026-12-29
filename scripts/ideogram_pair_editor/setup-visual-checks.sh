#!/bin/bash
# Optional CPU landmarks for Pair Studio. Only model files and wheels are fetched.
set -euo pipefail
cd "$(dirname "$0")"
dest="$HOME/.cache/pair-studio/vision"
mkdir -p "$dest"
tmp=$(mktemp -d "$dest/.install-XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
for model in face_landmarker/face_landmarker hand_landmarker/hand_landmarker pose_landmarker/pose_landmarker_lite; do
  name="${model#*/}.task"
  curl -fsS --retry 2 --max-time 90 -o "$tmp/$name" "https://storage.googleapis.com/mediapipe-models/$model/float16/1/$name"
done
(cd "$tmp" && sha256sum -c - <<'SUMS'
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  hand_landmarker.task
59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a  pose_landmarker_lite.task
SUMS
)
../../.venv/bin/python -m pip install --only-binary=:all: --no-deps --target "$dest/packages" --upgrade mediapipe==0.10.33 sounddevice==0.5.6 flatbuffers==26.12.11
mv "$tmp"/*.task "$dest/"
../../.venv/bin/python -c 'from visual_checks import detectors; assert detectors()'
