#!/usr/bin/env bash
# Start the Camouflage Net HSI app (Mac / Linux).
# First run creates a private Python environment in .venv and installs 4 small packages.
set -e
cd "$(dirname "$0")"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.9 or newer is needed. Install it from https://www.python.org/downloads/ and run this again."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up (about a minute)..."
  if ! "$PY" -m venv .venv; then
    echo "Could not create a virtual environment."
    echo "On Ubuntu/Debian run:  sudo apt install python3-venv   then try again."
    exit 1
  fi
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python app/server.py "$@"
