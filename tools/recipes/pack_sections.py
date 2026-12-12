#!/usr/bin/env python3
"""BASA pack bölüm tablosunu okur; bölüm adlarını listeler ve seçilen bölümü dosyaya yazar.

Kullanım:
  pack_sections.py <pack>            # bölümleri listele (ad, offset, boyut)
  pack_sections.py <pack> <ad> <çık> # bir bölümü dosyaya çıkar

Bölüm tablosu kaydı: ad(64) + u64 offset + u64 boyut; adlar 64 + 128*i konumunda
(17 bölüm, stride 128; ilk denetlemede vision/mmproj offset/boyutu bu alandan doğrulandı).
"""

from __future__ import annotations

import struct
import sys


def sections(path: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    with open(path, "rb") as fh:
        i = 0
        while True:
            fh.seek(64 + 128 * i)
            buf = fh.read(80)
            if len(buf) < 80:
                break
            name, off, size = struct.unpack_from("<64sQQ", buf, 0)
            nm = name.rstrip(b"\0").decode("ascii", "replace")
            if not nm or any(
                c not in "._/-0123456789abcdefghijklmnopqrstuvwxyz" for c in nm.lower()
            ):
                break
            out.append((nm, off, size))
            i += 1
    return out


def main() -> int:
    if len(sys.argv) not in (2, 4):
        print(__doc__)
        return 2
    path = sys.argv[1]
    secs = sections(path)
    if len(sys.argv) == 2:
        for nm, off, size in secs:
            print(f"{nm:40s} {off:16d} {size:12d}")
        return 0
    want, out = sys.argv[2], sys.argv[3]
    hit = [s for s in secs if s[0] == want]
    if not hit:
        print(
            f"bölüm yok: {want} (var: {', '.join(s[0] for s in secs)})", file=sys.stderr
        )
        return 1
    _, off, size = hit[0]
    with open(path, "rb") as fh, open(out, "wb") as w:
        fh.seek(off)
        left = size
        while left:
            chunk = fh.read(min(1 << 22, left))
            if not chunk:
                break
            w.write(chunk)
            left -= len(chunk)
    print(f"yazildi: {out} ({size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
