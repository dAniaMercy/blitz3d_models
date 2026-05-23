#!/usr/bin/env python3
"""
inspect_b3d.py — просмотрщик B3D моделей SCP:CB
Использование:
    python inspect_b3d.py                   # все модели из NPC_DIR
    python inspect_b3d.py model.b3d         # одна модель
    python inspect_b3d.py --json            # вывод в JSON
    python inspect_b3d.py --missing-tex     # только модели с отсутствующими текстурами
"""

import sys
import os
import struct
import json
import argparse
from collections import Counter

NPC_DIR = r"D:\scp-server\cbmrserver\Server\GFX\NPCs"

# ---------------------------------------------------------------------------
# Minimal B3D parser (standalone, no Blender deps)
# ---------------------------------------------------------------------------

class Reader:
    def __init__(self, data):
        self._d = data
        self.p = 0

    def read(self, n):
        v = self._d[self.p:self.p+n]
        self.p += n
        return v

    def i32(self):
        v, = struct.unpack_from("<i", self._d, self.p)
        self.p += 4
        return v

    def u32(self):
        v, = struct.unpack_from("<I", self._d, self.p)
        self.p += 4
        return v

    def f32(self):
        v, = struct.unpack_from("<f", self._d, self.p)
        self.p += 4
        return v

    def vec3(self):
        return (self.f32(), self.f32(), self.f32())

    def vec4(self):
        return (self.f32(), self.f32(), self.f32(), self.f32())

    def quat(self):
        return (self.f32(), self.f32(), self.f32(), self.f32())

    def string(self):
        e = self._d.index(b'\x00', self.p)
        s = self._d[self.p:e].decode('latin-1', errors='replace')
        self.p = e + 1
        return s

    def hdr(self):
        tag = self.read(4).decode('ascii', errors='replace')
        size = self.u32()
        return tag, size, self.p + size


class B3DInfo:
    """Parsed summary of a B3D file."""
    def __init__(self, filepath):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.filesize = os.path.getsize(filepath)
        self.version = 0
        self.textures = []      # list of {'name':..., 'flags':...}
        self.brushes = []       # list of {'name':..., 'color':..., 'tex_ids':...}
        self.sequences = []     # list of {'name':..., 'first':..., 'last':...}
        self.total_vertices = 0
        self.total_triangles = 0
        self.total_nodes = 0
        self.bone_nodes = 0     # nodes with BONE chunk
        self.mesh_nodes = 0
        self.has_skeleton = False
        self.has_animation = False
        self.anim_fps = 0.0
        self.anim_total_frames = 0
        self.node_tree = []     # list of node dicts (flat with depth)
        self.error = None

    def as_dict(self):
        d = {k: v for k, v in self.__dict__.items()
             if k not in ('node_tree', 'filepath')}
        d['sequences_count'] = len(self.sequences)
        d['textures_count'] = len(self.textures)
        d['brushes_count'] = len(self.brushes)
        return d


def parse_b3d_info(filepath):
    info = B3DInfo(filepath)
    try:
        with open(filepath, 'rb') as f:
            data = f.read()
        r = Reader(data)
        tag, size, bb3d_end = r.hdr()
        if tag != 'BB3D':
            info.error = f"Not a B3D file (tag={tag!r})"
            return info
        info.version = r.i32()
        _parse_bb3d(r, bb3d_end, info)
    except Exception as e:
        info.error = str(e)
    return info


def _parse_bb3d(r, end, info):
    while r.p < end:
        tag, size, cend = r.hdr()
        if tag == 'TEXS':
            _parse_TEXS(r, cend, info)
        elif tag == 'BRUS':
            _parse_BRUS(r, cend, info)
        elif tag == 'NODE':
            _parse_NODE(r, cend, info, depth=0, parent=None)
        else:
            r.p = cend


def _parse_TEXS(r, end, info):
    while r.p < end:
        name = r.string()
        flags = r.i32()
        r.i32()           # blend
        r.f32(); r.f32()  # pos
        r.f32(); r.f32()  # scale
        r.f32()           # rot
        info.textures.append({'name': name, 'flags': flags})


def _parse_BRUS(r, end, info):
    n_texs = r.i32()
    while r.p < end:
        name = r.string()
        color = r.vec4()
        shininess = r.f32()
        blend = r.i32()
        fx = r.i32()
        tex_ids = [r.i32() for _ in range(n_texs)]
        info.brushes.append({
            'name': name,
            'color': tuple(round(c, 3) for c in color),
            'shininess': round(shininess, 2),
            'blend': blend,
            'fx': fx,
            'tex_ids': tex_ids,
        })


def _parse_NODE(r, end, info, depth, parent):
    name = r.string()
    pos = r.vec3()
    scale = r.vec3()
    rot = r.quat()
    info.total_nodes += 1

    node = {
        'name': name,
        'depth': depth,
        'pos': tuple(round(x, 3) for x in pos),
        'scale': tuple(round(x, 3) for x in scale),
        'has_mesh': False,
        'has_bone': False,
        'verts': 0,
        'tris': 0,
        'bone_influences': 0,
        'keys_count': 0,
        'children': 0,
    }
    info.node_tree.append(node)

    while r.p < end:
        tag, size, cend = r.hdr()
        if tag == 'MESH':
            v, t = _parse_MESH(r, cend, info)
            node['has_mesh'] = True
            node['verts'] = v
            node['tris'] = t
            info.mesh_nodes += 1
        elif tag == 'BONE':
            node['has_bone'] = True
            bone_count = (cend - r.p) // 8
            node['bone_influences'] = bone_count
            info.bone_nodes += 1
            info.has_skeleton = True
            r.p = cend
        elif tag == 'KEYS':
            flags = r.i32()
            stride = 4
            if flags & 1: stride += 12
            if flags & 2: stride += 12
            if flags & 4: stride += 16
            kcount = (cend - r.p) // stride
            node['keys_count'] += kcount
            r.p = cend
        elif tag == 'ANIM':
            flags = r.i32()
            frames = r.i32()
            fps = r.f32()
            info.has_animation = True
            info.anim_fps = fps
            info.anim_total_frames = frames
        elif tag == 'SEQS':
            sname = r.string()
            first = r.i32()
            last = r.i32()
            info.sequences.append({'name': sname, 'first': first, 'last': last})
            r.p = cend
        elif tag == 'NODE':
            node['children'] += 1
            _parse_NODE(r, cend, info, depth + 1, node)
            continue
        else:
            r.p = cend


def _parse_MESH(r, end, info):
    brush_id = r.i32()
    total_verts = 0
    total_tris = 0
    while r.p < end:
        tag, size, cend = r.hdr()
        if tag == 'VRTS':
            flags = r.i32()
            tc_sets = r.i32()
            tc_size = r.i32()
            stride = 12  # xyz
            if flags & 1: stride += 12  # normal
            if flags & 2: stride += 16  # argb
            stride += tc_sets * tc_size * 4
            n_verts = (cend - r.p) // stride
            total_verts += n_verts
            info.total_vertices += n_verts
        elif tag == 'TRIS':
            r.i32()  # brush_id
            n_tris = (cend - r.p) // 12
            total_tris += n_tris
            info.total_triangles += n_tris
        r.p = cend
    return total_verts, total_tris


# ---------------------------------------------------------------------------
# Text display
# ---------------------------------------------------------------------------

RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
DIM    = "\033[2m"
BLUE   = "\033[94m"
MAGENTA= "\033[95m"

USE_COLOR = sys.stdout.isatty() or os.name == 'nt'


def c(text, color):
    if not USE_COLOR:
        return text
    return f"{color}{text}{RESET}"


def fmt_size(n):
    if n < 1024: return f"{n} B"
    if n < 1024**2: return f"{n/1024:.1f} KB"
    return f"{n/1024**2:.1f} MB"


def check_texture(name, basedir):
    if not name:
        return None, 'empty'
    basename = os.path.basename(name)
    candidates = [name, os.path.join(basedir, name), os.path.join(basedir, basename)]
    for path in candidates:
        if os.path.isfile(path):
            return path, 'found'
    return None, 'missing'


def print_info(info, basedir, verbose=False):
    if info.error:
        print(c(f"  ERROR: {info.error}", RED))
        return

    # Header line
    verts_s = c(f"{info.total_vertices:,}", GREEN)
    tris_s  = c(f"{info.total_triangles:,}", GREEN)
    size_s  = c(fmt_size(info.filesize), DIM)

    flags = []
    if info.has_skeleton:
        flags.append(c(f"skel:{info.bone_nodes}bones", CYAN))
    if info.has_animation:
        flags.append(c(f"anim:{len(info.sequences)}seqs@{info.anim_fps:.0f}fps", MAGENTA))
    if not flags:
        flags.append(c("static", DIM))

    print(f"  {verts_s} verts  {tris_s} tris  {size_s}  {' '.join(flags)}")

    # Textures
    if info.textures:
        for tex in info.textures:
            name = tex['name']
            if not name:
                print(f"    {c('tex', DIM)} {c('(no name)', DIM)}")
                continue
            path, status = check_texture(name, basedir)
            basename = os.path.basename(name)
            if status == 'found':
                print(f"    {c('tex', DIM)} {c(basename, GREEN)}")
            else:
                print(f"    {c('tex', DIM)} {c(basename, RED)} {c('← missing!', RED)}")
    else:
        print(f"    {c('(no textures)', DIM)}")

    # Animation sequences
    if info.sequences:
        seqs_str = ', '.join(
            f"{s['name']}[{s['first']}-{s['last']}]" for s in info.sequences
        )
        print(f"    {c('seqs', DIM)} {c(seqs_str, MAGENTA)}")

    if verbose:
        # Node tree
        bone_nodes = [n for n in info.node_tree if n['has_bone']]
        mesh_nodes = [n for n in info.node_tree if n['has_mesh']]
        print(f"    {c('nodes', DIM)} total={info.total_nodes}  mesh_nodes={len(mesh_nodes)}  bone_nodes={len(bone_nodes)}")

        print(f"    {c('tree', DIM)}:")
        for node in info.node_tree:
            indent = '  ' * (node['depth'] + 1)
            parts = [node['name'] or '(unnamed)']
            if node['has_mesh']:
                parts.append(c(f"[MESH {node['verts']}v {node['tris']}t]", GREEN))
            if node['has_bone']:
                parts.append(c(f"[BONE {node['bone_influences']}inf]", CYAN))
            if node['keys_count'] > 0:
                parts.append(c(f"[KEYS {node['keys_count']}]", MAGENTA))
            print(f"    {indent}{' '.join(parts)}")


def print_summary_table(infos, basedir):
    """Print a compact summary table of all models."""
    header = f"{'File':<36} {'Verts':>7} {'Tris':>7} {'Bones':>6} {'Seqs':>5}  {'Textures'}"
    print(c(header, BOLD))
    print('-' * 90)

    for info in infos:
        if info.error:
            print(f"{info.filename:<36} {c('ERROR: ' + info.error, RED)}")
            continue

        missing = [t for t in info.textures
                   if t['name'] and check_texture(t['name'], basedir)[1] == 'missing']

        tex_names = ', '.join(os.path.basename(t['name']) for t in info.textures if t['name']) or '-'
        if len(tex_names) > 40:
            tex_names = tex_names[:37] + '...'

        tex_col = c(tex_names, RED) if missing else tex_names

        bones_s = str(info.bone_nodes) if info.bone_nodes else c('-', DIM)
        seqs_s  = str(len(info.sequences)) if info.sequences else c('-', DIM)

        print(f"{info.filename:<36} {info.total_vertices:>7,} {info.total_triangles:>7,} "
              f"{bones_s:>6}  {seqs_s:>5}  {tex_col}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="B3D model inspector")
    parser.add_argument('files', nargs='*', help='B3D files to inspect (default: all in NPC_DIR)')
    parser.add_argument('--dir', default=NPC_DIR, help='Directory with B3D files')
    parser.add_argument('--json', action='store_true', help='Output JSON')
    parser.add_argument('--table', action='store_true', help='Compact table output')
    parser.add_argument('--missing-tex', action='store_true', help='Show only models with missing textures')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show full node tree')
    parser.add_argument('--filter', help='Filter by filename substring')
    args = parser.parse_args()

    basedir = args.dir

    if args.files:
        filepaths = []
        for f in args.files:
            if os.path.isfile(f):
                filepaths.append(f)
            elif os.path.isfile(os.path.join(basedir, f)):
                filepaths.append(os.path.join(basedir, f))
            else:
                print(f"File not found: {f}", file=sys.stderr)
    else:
        filepaths = sorted(
            os.path.join(basedir, f)
            for f in os.listdir(basedir)
            if f.endswith('.b3d')
        )

    if args.filter:
        filepaths = [f for f in filepaths if args.filter.lower() in os.path.basename(f).lower()]

    infos = [parse_b3d_info(fp) for fp in filepaths]

    if args.missing_tex:
        infos = [i for i in infos if any(
            check_texture(t['name'], basedir)[1] == 'missing'
            for t in i.textures if t['name']
        )]

    if args.json:
        print(json.dumps([i.as_dict() for i in infos], indent=2, ensure_ascii=False))
        return

    if args.table or not args.verbose:
        print(c(f"\nB3D Models in {basedir}", BOLD))
        print(c(f"Found {len(infos)} model(s)\n", DIM))
        print_summary_table(infos, basedir)
        print()
        # Show missing textures summary
        all_missing = []
        for info in infos:
            for t in info.textures:
                if t['name'] and check_texture(t['name'], basedir)[1] == 'missing':
                    all_missing.append((info.filename, os.path.basename(t['name'])))
        if all_missing:
            print(c(f"Missing textures ({len(all_missing)}):", YELLOW))
            for fname, texname in all_missing:
                print(f"  {fname}: {c(texname, RED)}")
        else:
            print(c("All textures found.", GREEN))
        return

    # Detailed view
    for info in infos:
        print(c(f"\n{'='*60}", DIM))
        print(c(f"  {info.filename}", BOLD + CYAN) + c(f"  (v{info.version}, {fmt_size(info.filesize)})", DIM))
        print_info(info, basedir, verbose=args.verbose)

    print(c(f"\n{'='*60}", DIM))
    total_verts = sum(i.total_vertices for i in infos if not i.error)
    total_tris  = sum(i.total_triangles for i in infos if not i.error)
    print(c(f"Total: {len(infos)} models, {total_verts:,} vertices, {total_tris:,} triangles", BOLD))


if __name__ == '__main__':
    main()
