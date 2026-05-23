#!/usr/bin/env python3
"""
B3DParser v2 — based on joric's B3DParser with extensions:
  - SEQS (named animation sequences)
  - PIVO (pivot point)
  - ANIM data stored on nodes
  - robust error handling

Original: https://github.com/joric/io_scene_b3d  (joric)
Extended: Devin / Cognition
"""

import os
import struct


class dotdict(dict):
    """dict subclass that allows attribute-style access."""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__


class B3DParser:
    """Low-level event-driven B3D parser.  Subclasses override cb_*."""

    def __init__(self):
        self.fp = None

    # -- reading primitives --------------------------------------------------

    def gets(self):
        s = b''
        while True:
            c = self.fp.read(1)
            if c == b'\x00' or c == b'':
                return s.decode(errors='ignore')
            s += c

    def i(self, n):
        return struct.unpack(n * 'i', self.fp.read(n * 4))

    def f(self, n):
        return struct.unpack(n * 'f', self.fp.read(n * 4))

    def next_chunk(self):
        pos = self.fp.tell()
        s1, s2, s3, s4, size = struct.unpack('4ci', self.fp.read(8))
        chunk = ''.join([chr(ord(x)) for x in (s1, s2, s3, s4)])
        nxt = pos + size + 8
        return chunk, pos, size, nxt

    # -- callbacks (override in subclasses) ----------------------------------

    def cb_next(self):
        pass

    def cb_prev(self):
        pass

    def cb_data(self, chunk, data):
        pass

    def cb_result(self):
        return True

    # -- main parse loop -----------------------------------------------------

    def parse(self, filepath):
        filesize = os.stat(filepath).st_size
        self.fp = open(filepath, 'rb')
        stack = []

        while self.fp.tell() <= filesize - 8:
            while stack and stack[-1] == self.fp.tell():
                del stack[-1]
                self.cb_prev()

            chunk, pos, size, nxt = self.next_chunk()

            if chunk == 'BB3D':
                self.cb_data(chunk, {'version': self.i(1)[0]})
                continue

            if chunk == 'ANIM':
                flags, frames = self.i(2)
                fps = self.f(1)[0]
                self.cb_data(chunk, {'flags': flags, 'frames': frames, 'fps': fps})

            elif chunk == 'TEXS':
                data = []
                while self.fp.tell() < nxt:
                    name = self.gets()
                    flags, blend = self.i(2)
                    tpos = self.f(2)
                    scale = self.f(2)
                    rot = self.f(1)[0]
                    data.append(dotdict({
                        'name': name, 'flags': flags, 'blend': blend,
                        'position': tpos, 'scale': scale, 'rotation': rot,
                    }))
                self.cb_data(chunk, {'textures': data})

            elif chunk == 'BRUS':
                n_texs = self.i(1)[0]
                data = []
                while self.fp.tell() < nxt:
                    name = self.gets()
                    rgba = self.f(4)
                    shine = self.f(1)[0]
                    blend, fx = self.i(2)
                    tids = self.i(n_texs)
                    data.append(dotdict({
                        'name': name, 'rgba': rgba, 'shine': shine,
                        'blend': blend, 'fx': fx, 'tids': tids,
                    }))
                self.cb_data(chunk, {'materials': data})

            elif chunk == 'NODE':
                self.cb_next()
                stack.append(nxt)
                name = self.gets()
                p = self.f(3)
                s = self.f(3)
                r = self.f(4)
                self.cb_data(chunk, {
                    'name': name, 'position': p, 'rotation': r, 'scale': s,
                })
                continue

            elif chunk == 'BONE':
                bones = []
                while self.fp.tell() < nxt:
                    vertex_id = self.i(1)[0]
                    weight = self.f(1)[0]
                    bones.append((vertex_id, weight))
                self.cb_data(chunk, {'bones': bones})

            elif chunk == 'MESH':
                self.cb_data(chunk, {'brush_id': self.i(1)[0]})
                continue

            elif chunk == 'VRTS':
                flags, tcs, tcss = self.i(3)
                v, n, c, u = [], [], [], []
                while self.fp.tell() < nxt:
                    v.append(self.f(3))
                    if flags & 1:
                        n.append(self.f(3))
                    if flags & 2:
                        c.append(self.f(4))
                    if tcs * tcss:
                        u.append(self.f(tcs * tcss))
                self.cb_data(chunk, {
                    'vertices': v, 'normals': n, 'rgba': c, 'uvs': u,
                })

            elif chunk == 'TRIS':
                brush_id = self.i(1)[0]
                faces = []
                while self.fp.tell() < nxt:
                    vertex_id = self.i(3)
                    faces.append(vertex_id)
                self.cb_data(chunk, {'brush_id': brush_id, 'indices': faces})

            elif chunk == 'KEYS':
                flags = self.i(1)[0]
                keys = []
                while self.fp.tell() < nxt:
                    key = dotdict({'frame': self.i(1)[0]})
                    if flags & 1:
                        key['position'] = self.f(3)
                    if flags & 2:
                        key['scale'] = self.f(3)
                    if flags & 4:
                        key['rotation'] = self.f(4)
                    keys.append(key)
                self.cb_data(chunk, keys)

            # -- extensions --------------------------------------------------

            elif chunk == 'SEQS':
                sname = self.gets()
                first, last = self.i(2)
                self.cb_data(chunk, {
                    'seq_name': sname, 'seq_first': first, 'seq_last': last,
                })

            elif chunk == 'PIVO':
                if size >= 12:
                    px, py, pz = self.f(3)
                    self.cb_data(chunk, {'pivot': (px, py, pz)})
                else:
                    self.cb_data(chunk, {'pivot': (0, 0, 0)})

            self.fp.seek(nxt)

        self.fp.close()
        return self.cb_result()


# ---------------------------------------------------------------------------
# B3DTree — builds a tree of dotdicts, ready for import
# ---------------------------------------------------------------------------

class B3DTree(B3DParser):
    def __init__(self):
        B3DParser.__init__(self)
        self.index = -1
        self.data = dotdict()
        self.data.nodes = []
        self.data.sequences = []

    def cb_next(self):
        self.data.nodes.append(dotdict())
        parent = self.index
        self.index = len(self.data.nodes) - 1
        self.data.nodes[self.index].parent = parent

    def cb_prev(self):
        self.index = self.data.nodes[self.index].parent

    def cb_data(self, chunk, data):
        node = self.data.nodes[self.index] if self.index != -1 else None

        if chunk in ('NODE', 'MESH', 'VRTS', 'BONE', 'PIVO'):
            if node is not None:
                node.update(data)

        elif chunk == 'TRIS':
            if node is not None:
                if 'faces' not in node:
                    node.faces = []
                node.faces.append(dotdict(data))

        elif chunk == 'KEYS':
            if node is not None:
                if 'keys' not in node:
                    node['keys'] = []
                node['keys'].extend(data)

        elif chunk == 'ANIM':
            if node is not None:
                node['anim_flags'] = data['flags']
                node['anim_frames'] = data['frames']
                node['anim_fps'] = data['fps']
            self.data.update(data)

        elif chunk == 'SEQS':
            self.data.sequences.append(dotdict(data))

        elif chunk in ('TEXS', 'BRUS'):
            self.data.update(data)

    def cb_result(self):
        nodes = self.data.nodes
        for node in nodes:
            node.nodes = []

        for i, node in enumerate(nodes):
            if node.parent == -1:
                self.data['root_nodes'] = self.data.get('root_nodes', [])
                self.data['root_nodes'].append(node)
            else:
                nodes[node.parent].nodes.append(node)
            del node['parent']

        # also keep flat nodes list as 'all_nodes' for convenience
        self.data['all_nodes'] = nodes
        # overwrite nodes with tree roots
        self.data['nodes'] = self.data.get('root_nodes', [])

        return self.data


# ---------------------------------------------------------------------------
# Debug printer
# ---------------------------------------------------------------------------

class B3DDebugParser(B3DParser):
    def __init__(self):
        B3DParser.__init__(self)
        self.level = 0

    def cb_next(self):
        self.level += 1

    def cb_prev(self):
        self.level -= 1

    def cb_data(self, chunk, data):
        indent = '  ' * self.level
        if chunk == 'KEYS':
            print(f'{indent}KEYS  ({len(data)} keys, '
                  f'frames {data[0].frame}..{data[-1].frame})'
                  if data else f'{indent}KEYS  (empty)')
        elif chunk == 'VRTS':
            print(f'{indent}VRTS  {len(data["vertices"])} vertices')
        elif chunk == 'TRIS':
            print(f'{indent}TRIS  brush={data["brush_id"]} '
                  f'{len(data["indices"])} tris')
        else:
            print(f'{indent}{chunk}  {data}')


# ---------------------------------------------------------------------------
# Standalone usage
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python B3DParser.py <file.b3d>')
        sys.exit(0)

    filepath = sys.argv[1]
    if '--debug' in sys.argv:
        B3DDebugParser().parse(filepath)
    else:
        import json
        data = B3DTree().parse(filepath)
        # quick summary
        nodes = data.get('all_nodes', [])
        tex = data.get('textures', [])
        mat = data.get('materials', [])
        seqs = data.get('sequences', [])
        mesh_nodes = [n for n in nodes if n.get('vertices')]
        bone_nodes = [n for n in nodes if n.get('bones')]
        print(f'Textures:  {len(tex)}')
        print(f'Materials: {len(mat)}')
        print(f'Nodes:     {len(nodes)}')
        print(f'  Meshes:  {len(mesh_nodes)}')
        print(f'  Bones:   {len(bone_nodes)}')
        if mesh_nodes:
            mn = mesh_nodes[0]
            nv = len(mn.get('vertices', []))
            nf = sum(len(f.indices) for f in mn.get('faces', []))
            print(f'  Verts:   {nv}')
            print(f'  Tris:    {nf}')
        print(f'Sequences: {len(seqs)}')
        for s in seqs:
            print(f'  {s.seq_name}: [{s.seq_first}-{s.seq_last}]')
        print(f'Frames:    {data.get("frames", 0)}')
        print(f'FPS:       {data.get("fps", 0)}')
