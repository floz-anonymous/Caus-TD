#!/usr/bin/env python3
"""Stage 0: extract the OvUS-301 RAR archive into <archive folder>/extracted/<class>/.

    python scripts/00_extract_ovus.py [path/to/ovarian_ultrasound_dataset.rar]

Default path: $CAUSTD_DATA/ovarian_ultrasound_dataset/ovarian_ultrasound_dataset.rar. Uses the rarfile package, which
needs an unrar, unar, 7z or bsdtar executable on the PATH."""
import os, sys
import rarfile

src = os.path.expandvars(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else
    '$CAUSTD_DATA/ovarian_ultrasound_dataset/ovarian_ultrasound_dataset.rar'))
dst = os.path.join(os.path.dirname(src), 'extracted')
r = rarfile.RarFile(src)
n = 0
for name in r.namelist():
    if name.lower().endswith(('.jpg', '.jpeg', '.png')):
        out = os.path.join(dst, os.path.basename(os.path.dirname(name)), os.path.basename(name))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'wb') as f:
            f.write(r.read(name))
        n += 1
print(f'extracted {n} images to {dst}')
for d in sorted(os.listdir(dst)):
    print(f'  {d}: {len(os.listdir(os.path.join(dst, d)))}')
