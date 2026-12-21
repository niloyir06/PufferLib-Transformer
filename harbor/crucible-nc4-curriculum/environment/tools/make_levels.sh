#!/bin/bash
set -euo pipefail
for a in "$@"; do
  if [ "$a" = "-h" ] || [ "$a" = "--help" ]; then
    exec python3 /opt/bench/crucible_nc4_gen.py --help
  fi
done
exec python3 /opt/bench/crucible_nc4_gen.py --exclude-bin /data/heldout_dev.bin "$@"
