#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ "$#" -eq 0 ]; then
  set -- "$HOME/Downloads/shelf_1.jpeg"
fi
script=detect.py
if [ "$1" = "--train" ]; then
  script=train.py
  shift
elif [ "$1" = "--prepare-source" ]; then
  script=prepare_source.py
  shift
elif [ "$1" = "--panel" ]; then
  script=panel.py
  shift
elif [ "$1" = "--yolo-to-coco" ]; then
  script=yolo_to_coco.py
  shift
elif [ "$1" = "--mobile-export" ]; then
  script=mobile_export.py
  shift
fi
existing="$HOME/services/shelf_recognition_engine/.venv"
if ! cmp -s requirements.txt .venv/installed.txt && [ -x "$existing/bin/python" ] && cmp -s requirements.txt "$existing/installed.txt"; then
  exec "$existing/bin/python" "$script" "$@"
fi
if [ ! -x .venv/bin/python ]; then
  python3.11 -m venv .venv
fi
if ! cmp -s requirements.txt .venv/installed.txt; then
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi
exec .venv/bin/python "$script" "$@"
