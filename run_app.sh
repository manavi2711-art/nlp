#!/bin/sh
# Mac / Linux: run "sh run_app.sh" to set up (first time) and start the app.
cd "$(dirname "$0")" || exit 1
exec python3 run_app.py
