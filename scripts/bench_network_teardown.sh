#!/usr/bin/env bash
# Reverses bench_network_setup.sh exactly: removes the proteus_bench
# anchor's rules, flushes the dummynet pipe, and restores the pf
# ruleset + enabled-state this machine actually had before setup ran
# (from the backup setup.sh wrote), not an assumed default.
#
# Usage: sudo scripts/bench_network_teardown.sh

set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "error: run with sudo" >&2
    exit 1
fi

BACKUP_RULES=/tmp/proteus_pf_backup_rules.conf
BACKUP_STATE=/tmp/proteus_pf_was_enabled

echo "== removing proteus_bench anchor rules =="
pfctl -a proteus_bench -F all 2>&1 || true

echo "== flushing dummynet pipes =="
dnctl -q flush

if [ -f "$BACKUP_RULES" ]; then
    echo "== restoring the pf ruleset from before setup ran =="
    pfctl -f "$BACKUP_RULES"
    rm -f "$BACKUP_RULES"
else
    echo "== no backup found at $BACKUP_RULES -- nothing to restore, leaving pf as-is =="
fi

if [ -f "$BACKUP_STATE" ]; then
    if [ "$(cat "$BACKUP_STATE")" = "no" ]; then
        echo "== pf was not enabled before setup ran -- disabling it again =="
        pfctl -d 2>/dev/null || true
    fi
    rm -f "$BACKUP_STATE"
fi

echo "done. verify with: sudo pfctl -a proteus_bench -sr   (should print nothing)"
