#!/bin/sh
# Installs n2b for the current user, without root:
#   files    ~/.local/share/n2b
#   command  ~/.local/bin/n2b
# Run it again to update. To remove n2b, delete those two paths.
set -eu

URL=https://github.com/EzeLLM/n2b/releases/latest/download/n2b-x86_64-linux.tar.gz
SHARE="$HOME/.local/share"
BIN="$HOME/.local/bin"

if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo "n2b: this download is for Linux on x86-64 only" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "n2b: downloading (24 MB)"
if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$URL" -o "$tmp/n2b.tar.gz"
elif command -v wget >/dev/null 2>&1; then
    wget -q "$URL" -O "$tmp/n2b.tar.gz"
else
    echo "n2b: curl or wget is needed" >&2
    exit 1
fi
tar -xzf "$tmp/n2b.tar.gz" -C "$tmp"
[ -x "$tmp/n2b/n2b" ] && [ -f "$tmp/n2b/model.n2b" ] || { echo "n2b: the download is incomplete" >&2; exit 1; }

mkdir -p "$SHARE" "$BIN"
rm -rf "$SHARE/n2b"
mv "$tmp/n2b" "$SHARE/n2b"
ln -sf "$SHARE/n2b/n2b" "$BIN/n2b"

echo "n2b: installed in $SHARE/n2b"
case ":$PATH:" in
    *":$BIN:"*) echo "n2b: ready. Try:  n2b print my disk usage" ;;
    *) echo "n2b: $BIN is not on your PATH. Add this line to ~/.bashrc (or ~/.zshrc) and open a new terminal:"
       echo "    export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac
