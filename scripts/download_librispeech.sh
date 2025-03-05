#!/usr/bin/env bash
# Download a small LibriSpeech split (dev-clean ~ 337 MB).
set -euo pipefail

DEST="${1:-data/raw/LibriSpeech}"
mkdir -p "$(dirname "$DEST")"

URL="https://www.openslr.org/resources/12/dev-clean.tar.gz"
TMP="$(mktemp)"
echo "-> downloading $URL"
curl -L "$URL" -o "$TMP"
echo "-> extracting into $DEST"
tar -xzf "$TMP" -C "$(dirname "$DEST")"
rm -f "$TMP"
echo "done."
