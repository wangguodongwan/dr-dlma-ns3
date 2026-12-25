"""Confirm that the static scenarios and authors' files have not changed."""
import hashlib
import json
from pathlib import Path, PureWindowsPath

here=Path(__file__).resolve().parent
root=here.parent
for name in ('static_channels','upstream'):
    rows=json.loads((here/(name+'.json')).read_text(encoding='utf-8-sig'))
    found=set()
    for row in rows:
        path=PureWindowsPath(row['Path'])
        local=root.joinpath(*path.parts[path.parts.index('dr-dlma')+1:])
        assert local.is_relative_to(root)
        assert hashlib.sha256(local.read_bytes()).hexdigest()==row['Hash'].lower(),local
        found.add(local)
    if name=='upstream':
        current={p for p in (root/'upstream').rglob('*') if p.is_file() and '.git' not in p.parts}
        assert current==found, current^found
    print(name,len(rows),'original files unchanged')