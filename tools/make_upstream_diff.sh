#!/usr/bin/env bash
# =============================================================================
# File        : make_upstream_diff.sh
# Description : Produces the full diff of this repository's tracker package
#               against the unmodified Autoware Universe package at commit
#               2512383a, so every change made for RADA-ATS can be reviewed.
# Usage       : bash tools/make_upstream_diff.sh  [output.patch]
# =============================================================================
set -euo pipefail
OUT="${1:-patches/rada_ats_vs_autoware_2512383a.patch}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
git clone --filter=blob:none --no-checkout https://github.com/autowarefoundation/autoware.universe.git "$TMP/au"
git -C "$TMP/au" checkout 2512383a -- perception/autoware_multi_object_tracker
git diff --no-index --stat "$TMP/au/perception/autoware_multi_object_tracker" "$HERE/autoware_multi_object_tracker" || true
git diff --no-index "$TMP/au/perception/autoware_multi_object_tracker" "$HERE/autoware_multi_object_tracker" > "$HERE/$OUT" || true
echo "written: $OUT"
rm -rf "$TMP"
