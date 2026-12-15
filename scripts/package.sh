#!/bin/bash
# Build the download: one static binary + model + tokenizer + manual, in one archive.
#   scripts/package.sh <model.pt> <dataset dir> [bits=8] [name=n2b]
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=$1; DATA=$2; BITS=${3:-8}; NAME=${4:-n2b}
OUT=dist/$NAME; rm -rf "$OUT"; mkdir -p "$OUT"
# no paths of the build machine in the binary
export RUSTFLAGS="--remap-path-prefix=$HOME=~ --remap-path-prefix=$PWD=."
(cd harness && ~/.cargo/bin/cargo build --release --target x86_64-unknown-linux-musl 2>&1 | tail -1)
cp harness/target/x86_64-unknown-linux-musl/release/n2b "$OUT/n2b"
cp "$DATA/tok/tiktoken.bpe" "$DATA/tok/tiktoken.json" "$OUT/"
uv run python - "$CKPT" "$OUT" "$BITS" <<'PY'
import sys
from pathlib import Path
from n2b.model import export
from n2b.data import docs
ckpt, out, bits = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
print("model :", export.export(ckpt, out / "model.n2b", bits=bits))
print("manual:", docs.write_bundle(out / "docs.tsv"))
PY
cat > "$OUT/NOTICE.txt" <<'TXT'
n2b: say what you want, get it done in the shell.

Usage:  ./n2b            open the prompt
        ./n2b show my disk usage
Keep the files of this folder together (or copy them to ~/.local/share/n2b and put n2b on your PATH).

The bundled manual (docs.tsv) is derived from the tldr-pages project, https://github.com/tldr-pages/tldr,
copyright the tldr-pages contributors, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Changes: pages were parsed into a compact one-line-per-page format; only English pages for common and Linux tools are included.
TXT
tar -C dist -czf "dist/$NAME-x86_64-linux.tar.gz" "$NAME"
echo "--- files"; ls -l "$OUT" | awk 'NR>1 {printf "%10d  %s\n", $5, $9}'
echo "--- download: $(stat -c %s "dist/$NAME-x86_64-linux.tar.gz") bytes ($(du -h "dist/$NAME-x86_64-linux.tar.gz" | cut -f1)); unpacked: $(du -sb "$OUT" | cut -f1) bytes"
