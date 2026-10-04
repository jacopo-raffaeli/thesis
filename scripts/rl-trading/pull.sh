#!/usr/bin/env bash

set -euo pipefail

LOCAL="./Desktop/thesis/thesis-project"
REMOTE_ROOT="research-user@data.example.invalid:/path/to/results"

# Defaults
DRY_RUN=true
TICKER="fbtp"

# Parse options
while [[ $# -gt 0 ]]; do
    case "$1" in
        --apply)
            DRY_RUN=false
            shift
            ;;
        --ticker)
            TICKER="$2"

            case "$TICKER" in
                fbtp|fbts) ;;
                *)
                    echo "Error: invalid ticker '$TICKER'. Valid values are: fbtp, fbts."
                    exit 1
                    ;;
            esac

            shift 2
            ;;
        *)
            break
            ;;
    esac
done

# Remaining argument (optional)
RUN_NAME="${1:-}"

# rsync flags
RSYNC_FLAGS="-avz"
$DRY_RUN && RSYNC_FLAGS="${RSYNC_FLAGS}n"

# Determine analysis folder from the script location
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANALYSIS="$(basename "$SCRIPT_DIR")"
ANALYSIS="${ANALYSIS//_/-}"

REMOTE_RUNS="$REMOTE_ROOT/results/experiments/$TICKER/$ANALYSIS"
LOCAL_RUNS="$LOCAL/results/experiments/$TICKER/$ANALYSIS"

if [[ -z "$RUN_NAME" ]]; then

    rsync \
        $RSYNC_FLAGS \
        --info=progress2 \
        "$REMOTE_RUNS/" \
        "$LOCAL_RUNS/"

else

    rsync \
        $RSYNC_FLAGS \
        --info=progress2 \
        "$REMOTE_RUNS/$RUN_NAME/" \
        "$LOCAL_RUNS/$RUN_NAME/"

fi
