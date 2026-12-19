#!/usr/bin/env bash
# Checks what the built archives in dist/ hold: the wheel marks the package
# typed, and the sdist uses POSIX pax tar headers (PEP 625) and carries what
# its tests need, so that distributors can run them from it.
set -euo pipefail
wheel=$(python3 -m zipfile -l dist/*.whl)
grep -q "lazy/py.typed" <<<"$wheel" || { echo "wheel lacks py.typed" >&2; exit 1; }
listing=$(tar -tzf dist/*.tar.gz)
for path in tests/lazy/conftest.py docs/models/index.md CHANGELOG.md \
    CITATION.cff; do
  grep -q "/$path$" <<<"$listing" || { echo "sdist lacks $path" >&2; exit 1; }
done
python3 - <<'PY'
import glob
import sys
import tarfile

(sdist,) = glob.glob("dist/*.tar.gz")
with tarfile.open(sdist, "r:gz") as tar:
    for member in tar:
        if member.issparse() or member.type == tarfile.CONTTYPE:
            sys.exit(f"sdist has unsupported tar member {member.name!r}")
        tar.fileobj.seek(member.offset_data - tarfile.BLOCKSIZE)
        identity = tar.fileobj.read(512)[257:265]
        if identity != b"ustar\x0000":
            sys.exit(
                f"sdist member {member.name!r} uses non-pax tar header "
                f"{identity!r}; expected b'ustar\\x0000'"
            )
PY
