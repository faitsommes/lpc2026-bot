#!/bin/zsh
# Keep the bot connected: join every match the organizers assign, and restart
# it after each match or if the server drops it. Stop with Ctrl+C (or kill).
#   API_KEY='your-team-key' ./run_forever.sh
cd "$(dirname "$0")"
export LUCID_API_BASE_URL="${LUCID_API_BASE_URL:-https://lpc.sh}"
while true; do
  echo "=== $(date '+%H:%M:%S') starting bot"
  python3 -u main.py
  echo "=== $(date '+%H:%M:%S') bot exited with code $?; retrying in 15 s"
  sleep 15
done
