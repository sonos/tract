"""Rewrites the NNEF archives of ../export.py so their weights are references to the tensors of
Hugging Face's model.safetensors (bf16):

    python3 export.py <model.safetensors> <out dir> <archive.nnef.tgz>...

A f32 variable whose values are those of a bf16 safetensors tensor becomes a
tract_core_named_weight of that tensor cast to f32; the other variables keep their data in the
archive."""

import hashlib
import io
import json
import os
import re
import struct
import sys
import tarfile

st_path, out_dir, archives = sys.argv[1], sys.argv[2], sys.argv[3:]

with open(st_path, 'rb') as f:
    header_len = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(header_len))
    header.pop('__metadata__', None)
    data = f.read()
by_digest = {}
for name, entry in sorted(header.items()):
    if entry['dtype'] != 'BF16':
        continue
    begin, end = entry['data_offsets']
    by_digest.setdefault(hashlib.sha1(data[begin:end]).hexdigest(), (name, entry['shape']))


def as_bf16(f32):
    """The bf16 bytes of these f32 values, if they are all exactly bf16 values."""
    halves = memoryview(f32).cast('H')
    if any(halves[0::2]):
        return None
    return bytes(halves[1::2])


VARIABLE = re.compile(r"^(\s*)(\w+) = variable<scalar>\(label = '([^']+)', shape = \[([^\]]*)\]\);$")

os.makedirs(out_dir, exist_ok=True)
for archive in archives:
    with tarfile.open(archive) as t:
        files = {m.name: t.extractfile(m).read() for m in t if m.isfile()}
    graph = files.pop('graph.nnef').decode().split('\n')
    kept, linked = {}, 0
    for i, line in enumerate(graph):
        m = VARIABLE.match(line)
        if not m:
            continue
        indent, ident, label, shape = m.groups()
        dat = files[label + '.dat']
        bits, code = struct.unpack('<II', dat[44:52])
        bf16 = as_bf16(dat[128:]) if (bits, code) == (32, 0) else None
        found = by_digest.get(hashlib.sha1(bf16).hexdigest()) if bf16 is not None else None
        if found is None or [int(d) for d in shape.split(',')] != found[1]:
            kept[label + '.dat'] = dat
            continue
        name, dims = found
        dims = ', '.join(str(d) for d in dims)
        graph[i] = (
            f'{indent}{ident}_bf16 = tract_core_named_weight(label = "{name}", shape = [{dims}], '
            f'datum_type = "BF16");\n'
            f'{indent}{ident} = tract_core_cast({ident}_bf16, to = "f32");'
        )
        linked += 1
    graph = '\n'.join(graph)
    if 'extension tract_registry tract_core;' not in graph:
        graph = graph.replace('version 1.0;', 'version 1.0;\n\nextension tract_registry tract_core;', 1)
    out = os.path.join(out_dir, os.path.basename(archive).replace('.nnef.tgz', '.nnef.tar'))
    with tarfile.open(out, 'w') as t:
        for name, content in [('graph.nnef', graph.encode())] + sorted(kept.items()):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            t.addfile(info, io.BytesIO(content))
    carried = sum(len(d) for d in kept.values())
    print(f'{out}: {linked} named, {len(kept)} carried ({carried / 1e6:.1f} MB)')
    for name in sorted(kept, key=lambda n: -len(kept[n]))[:8]:
        print(f'    {name} {len(kept[name]) / 1e6:.2f} MB')
