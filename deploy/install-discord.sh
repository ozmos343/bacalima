#!/usr/bin/env bash
# install/refresh the bacalima discord poller on the muse vm.
# canonical unit lives in the repo; /etc/systemd/system is ephemeral
# across vm replacement, so re-run this after a replacement.
set -euo pipefail
cd "$(dirname "$0")/.."
install -m 644 deploy/bacalima-discord.service /etc/systemd/system/bacalima-discord.service
systemctl daemon-reload
systemctl enable bacalima-discord.service
systemctl restart bacalima-discord.service
sleep 3
systemctl --no-pager --lines=5 status bacalima-discord.service
