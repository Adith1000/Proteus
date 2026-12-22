#!/usr/bin/env bash
# Sets up a temporary macOS dummynet pipe + pf rule that rate-limits and
# delays TCP traffic on one port, so bench_transport (src/worker/
# bench_transport.cpp) measures a real, kernel-level constrained link
# instead of the effectively-instant default loopback.
#
# macOS has no `tc netem` (that's Linux/iproute2) -- dnctl (dummynet) +
# pfctl are the real native equivalent.
#
# A pf gotcha this script exists to get right: `pfctl -a <anchor> -f -`
# loads rules INTO a named anchor, but that anchor is only ever evaluated
# against real traffic if something in the *active* ruleset calls it via
# `dummynet-anchor "<name>"`. Loading into an uncalled anchor "succeeds"
# with no error and silently shapes nothing. So this script backs up
# whatever ruleset is currently active, appends the one line needed to
# make our anchor reachable, reloads that combined ruleset, and only
# *then* loads the actual dummynet rule into the anchor.
# bench_network_teardown.sh restores the exact backed-up ruleset
# afterward, not a guess at what it might have been.
#
# Usage: sudo scripts/bench_network_setup.sh <bandwidth> <delay_ms> <port>
# Example: sudo scripts/bench_network_setup.sh 2Mbit/s 40 6400

set -euo pipefail

if [ "$EUID" -ne 0 ]; then
    echo "error: run with sudo (this configures pf/dummynet)" >&2
    exit 1
fi

BW="${1:-2Mbit/s}"
DELAY_MS="${2:-40}"
PORT="${3:-6400}"

BACKUP_RULES=/tmp/proteus_pf_backup_rules.conf
BACKUP_STATE=/tmp/proteus_pf_was_enabled
COMBINED=/tmp/proteus_pf_combined.conf

echo "== backing up the current pf ruleset (for a real restore, not a guess) =="
pfctl -sr > "$BACKUP_RULES" 2>/dev/null || : > "$BACKUP_RULES"
if pfctl -s info 2>/dev/null | grep -q "Status: Enabled"; then
    echo "yes" > "$BACKUP_STATE"
else
    echo "no" > "$BACKUP_STATE"
fi
echo "   saved to $BACKUP_RULES (was-enabled: $(cat "$BACKUP_STATE"))"

echo "== making the 'proteus_bench' dummynet anchor reachable =="
{
    cat "$BACKUP_RULES"
    echo "dummynet-anchor \"proteus_bench\""
} > "$COMBINED"
pfctl -f "$COMBINED"
pfctl -e 2>/dev/null || true

echo "== configuring dummynet pipe 1: ${BW}, ${DELAY_MS}ms delay =="
dnctl pipe 1 config bw "$BW" delay "${DELAY_MS}ms"

echo "== loading the actual shaping rule into the now-reachable anchor =="
{
    echo "dummynet out quick on lo0 proto tcp from any to any port $PORT pipe 1"
    echo "dummynet out quick on lo0 proto tcp from port $PORT to any pipe 1"
} | pfctl -a proteus_bench -f -

echo ""
echo "active. verify with: sudo pfctl -a proteus_bench -sr"
echo "and that it's reachable: sudo pfctl -sr | grep dummynet-anchor"
echo "tear down with:      sudo scripts/bench_network_teardown.sh"
