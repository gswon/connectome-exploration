#!/usr/bin/env bash
# Build the website and copy it to a VM (or any folder) with rsync.
#   deploy/publish.sh user@vm:/srv/flybrain/            build, check, upload
#   deploy/publish.sh user@vm:/srv/flybrain/ --no-build upload the existing site/dist
#   deploy/publish.sh /tmp/flybrain-test/ --dry-run      show what would be copied
set -euo pipefail

target="${1:?usage: deploy/publish.sh <rsync target, e.g. user@vm:/srv/flybrain/> [--no-build] [--dry-run]}"
shift
build=1
rsync_flags=(-az --delete)
for arg in "$@"; do
  case "$arg" in
    --no-build) build=0 ;;
    --dry-run) rsync_flags+=(-n -v) ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

site="$(cd "$(dirname "$0")/../site" && pwd)"
dist="$site/dist"

if [[ $build == 1 ]]; then
  (cd "$site" && npm ci --no-audit --no-fund && npm run build)
fi

# The pages, simulator files and shuffled-brain data must all be present.
for f in index.html compare.html neurons.html arena.html viewer.html coi-serviceworker.js lif.wasm \
         data/meta.json data/graph.flyg data/neurons.flyn data/skeletons.flys \
         data/nulls/strength.u16 data/nulls/histogram.u16 data/nulls/landing.json \
         data/nulls/summary.json data/nulls/actions.json; do
  [[ -s "$dist/$f" ]] || { echo "missing or empty: dist/$f (run without --no-build?)" >&2; exit 1; }
done
# Unpacked tables are for local scripts only (vite.config.js drops them); never publish them.
for f in data/graph_w3.bin data/neurons.bin; do
  [[ ! -e "$dist/$f" ]] || { echo "refusing to publish dist/$f" >&2; exit 1; }
done
# One Uint16 weight per connection of the simulated graph.
expected=$((2 * 10511038))
for f in strength histogram; do
  size=$(wc -c < "$dist/data/nulls/$f.u16" | tr -d ' ')
  [[ $size == "$expected" ]] || { echo "dist/data/nulls/$f.u16 has $size bytes, expected $expected" >&2; exit 1; }
done

echo "publishing $(du -sh "$dist" | cut -f1) to $target"
rsync "${rsync_flags[@]}" --exclude '.claude-flow' --exclude '.swarm' --exclude 'ruvector.db' "$dist/" "$target"
echo "done. Check it with: (cd site && node scripts/nulls_smoke.mjs https://<your-domain>/)"
