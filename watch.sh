#!/usr/bin/env bash
# Wait until origin/mail/cloud changes, then update this checkout and list what changed.
# usage: watch.sh [seconds to wait, default 3600] [seconds between looks, default 120]
# exit: 0 changed, 2 nothing new in that time, 1 error
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
limit=${1:-3600}; every=${2:-120}; branch=mail/cloud
seen_file=$(git rev-parse --absolute-git-dir)/mail-seen || exit 1
end=$((SECONDS + limit))
while :; do
  new=$(git ls-remote origin "refs/heads/$branch" 2>/dev/null | cut -f1)
  old=$(cat "$seen_file" 2>/dev/null || true)
  if [ -n "$new" ] && [ "$new" != "$old" ]; then
    git fetch -q origin "$branch" && git checkout -q --detach "$new" || exit 1
    echo "mail/cloud is at $new"
    if [ -n "$old" ]; then git diff --name-status "$old" "$new"; else ls README.md tasks/*; fi
    echo "$new" > "$seen_file"
    exit 0
  fi
  [ $SECONDS -ge $end ] && { echo "nothing new"; exit 2; }
  sleep "$every"
done
