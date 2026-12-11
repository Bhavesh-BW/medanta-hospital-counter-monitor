#!/usr/bin/env bash
echo "Starting Harley's - Cash Counter on http://localhost:8195..."
cd "$(dirname "$0")/backend"
python3 counter_tracker.py
