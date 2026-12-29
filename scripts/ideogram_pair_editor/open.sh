#!/bin/bash
set -eu
cd "$(dirname "$0")"
if ! systemctl --user is-active --quiet ideogram-pair-editor; then
    systemd-run --user --collect --unit=ideogram-pair-editor --working-directory="$PWD" "$PWD/run.sh"
fi
for i in {1..50}; do
    if curl -fsS --max-time 2 http://127.0.0.1:8676/ -o /dev/null 2>/dev/null; then
        exec xdg-open http://127.0.0.1:8676/
    fi
    sleep 0.2
done
exit 1
