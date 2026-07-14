#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LOCAL="./Desktop/thesis/thesis-project/"
REMOTE="research-user@data.example.invalid:/path/to/results"
FILTER_FILE="$SCRIPT_DIR/rsync_filter.txt"

# To dry run use -avzn in place ov -avz
rsync \
    -avz \
    --info=progress2 \
    --filter="merge $FILTER_FILE" \
    "$REMOTE" \
    "$LOCAL"
