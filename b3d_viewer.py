#!/usr/bin/env python3
"""
b3d_viewer.py — просмотрщик моделей Blitz3D (.b3d)

Управление:
  ЛКМ + drag     — вращение
  ПКМ + drag     — панорама
  Колёсико       — зум
  R              — сбросить камеру
  W              — wireframe
  S              — показать/скрыть скелет
  T              — показать/скрыть текстуру
  Space          — пауза/продолжить анимацию
  ←/→            — предыдущая/следующая анимация
  Escape         — выход
"""

import os
import sys
import struct
import math
import ctypes
import argparse
import traceback

import numpy as np
import pyglet
import pyglet.window.key as key
from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram
from PIL import Image

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------

NPC_DIR = r"D:\scp-server\cbmrserver\Server\GFX\NPCs"

# ---------------------------------------------------------------------------
# B3D standalone parser (no Blender)
# ---------------------------------------------------------------------------

class Reader:
    def __init__(self, data):
        self._d = data
        self.p = 0

    def read(self, n):
        v = self._d[self.p:self.p+n]; self.p += n; return v

    def i32(self):
        v, = struct.unpack_from("<i", self._d, self.p); self.p += 4; return v

    def u32(self):
        v, = struct.unpack_from("<I", self._d, self.p); self.p += 4; return v

    def f32(self):
        v, = struct.unpack_from("<f", self._d, self.p); self.p += 4; return v

    def vec2(self): return (self.f32(), self.f32())
    def vec3(self): return np.array([self.f32(), self.f32(), self.f32()], dtype=np.float32)
    def vec4(self): return np.array([self.f32(), self.f32(), self.f32(), self.f32()], dtype=np.float32)

    def quat(self):
        w, x, y, z = self.f32(), self.f32(), self.f32(), self.f32()
        return np.array([w, x, y, z], dtype=np.float32)

    def string(self):
        e = self._d.index(b'\x00', self.p)
        s = self._d[self.p:e].decode('latin-1', errors='replace')
        self.p = e + 1; return s

    def hdr(self):
        tag = self.read(4).decode('ascii', errors='replace')
        size = self.u32()
        return tag, size, self.p + size


# ---------- data classes ----------

class Mesh:
    def __init__(self):
        self.positions  = []   # (x,y,z) raw B3D coords
        self.normals    = []
        self.uvs        = []   # (u,v)
        self.triangles  = []   # (i0,i1,i2, brush_id)
        self.has_normals = False
        self.has_color   = False
        self.tex_sets    = 0

class Bone:
    def __init__(self, name, parent_idx):
        self.name        = name
        self.parent_idx  = parent_idx   # -1 = root
        self.local_pos   = np.zeros(3, np.float32)  # B3D space
        self.local_rot   = np.array([1,0,0,0], np.float32)  # w,x,y,z
        self.local_scale = np.ones(3, np.float32)
        # vertex weights: list of (vert_idx, weight)
        self.weights     = []
        # per-seq keyframes: list of  {frame: {'pos','rot','scale'}}
        self.keys        = []   # list of dicts keyed by frame int

class Sequence:
    def __init__(self, name, first, last):
        self.name  = name
        self.first = first
        self.last  = last

class B3DModel:
    def __init__(self):
        self.mesh      = None
        self.bones     = []     # list of Bone (ordered by index)
        self.sequences = []     # list of Sequence
        self.textures  = []     # list of filename strings
        self.brushes   = []     # list of {'color', 'tex_ids'}
        self.fps       = 20.0
        self.total_frames = 0
        self.filepath  = ""

    @property
    def basedir(self):
        return os.path.dirname(self.filepath)


def parse_b3d(filepath):
    with open(filepath, 'rb') as f:
        data = f.read()
    r = Reader(data)
    tag, size, bb3d_end = r.hdr()
    if tag != 'BB3D':
        raise ValueError(f"Not a B3D file: {tag!r}")
    r.i32()  # version

    model = B3DModel()
    model.filepath = filepath

    bone_list   = []   # flat list of Bone built during traversal
    bone_by_node = {}  # id(node_dict) -> bone index

    # temporary node dict stack
    def parse_texs(end):
        while r.p < end:
            name = r.string()
            flags = r.i32(); r.i32()
            r.f32(); r.f32(); r.f32(); r.f32(); r.f32()
            model.textures.append(name)

    def parse_brus(end):
        n_texs = r.i32()
        while r.p < end:
            name  = r.string()
            color = r.vec4()
            r.f32(); r.i32(); r.i32()
            tids  = [r.i32() for _ in range(n_texs)]
            model.brushes.append({'name': name, 'color': color, 'tex_ids': tids})

    def parse_node(end, parent_bone_idx):
        name  = r.string()
        pos   = r.vec3()
        scale = r.vec3()
        rot   = r.quat()   # w,x,y,z

        bone_idx = len(bone_list)
        bone = Bone(name, parent_bone_idx)
        bone.local_pos   = pos
        bone.local_rot   = rot
        bone.local_scale = scale
        bone_list.append(bone)

        while r.p < end:
            tag, size, cend = r.hdr()
            if tag == 'MESH':
                model.mesh = parse_mesh(cend)
            elif tag == 'BONE':
                # vertex weights
                while r.p < cend:
                    vid = r.i32()
                    w   = r.f32()
                    bone.weights.append((vid, w))
            elif tag == 'KEYS':
                flags = r.i32()
                frame_dict = {}
                while r.p < cend:
                    frame = r.i32()
                    entry = {}
                    if flags & 1: entry['pos']   = r.vec3()
                    if flags & 2: entry['scale'] = r.vec3()
                    if flags & 4: entry['rot']   = r.quat()
                    frame_dict[frame] = entry
                bone.keys.append(frame_dict)
            elif tag == 'ANIM':
                r.i32()
                model.total_frames = r.i32()
                model.fps          = r.f32()
            elif tag == 'SEQS':
                sname  = r.string()
                first  = r.i32()
                last   = r.i32()
                model.sequences.append(Sequence(sname, first, last))
                r.p = cend   # skip any extra bytes
            elif tag == 'NODE':
                parse_node(cend, bone_idx)
                continue
            else:
                r.p = cend

    def parse_mesh(end):
        m = Mesh()
        r.i32()  # brush_id
        while r.p < end:
            tag, size, cend = r.hdr()
            if tag == 'VRTS':
                flags     = r.i32()
                tc_sets   = r.i32()
                tc_size   = r.i32()
                m.has_normals = bool(flags & 1)
                m.has_color   = bool(flags & 2)
                m.tex_sets    = tc_sets
                while r.p < cend:
                    m.positions.append(r.vec3())
                    if m.has_normals: m.normals.append(r.vec3())
                    if m.has_color:   r.vec4()   # skip ARGB
                    uvs = []
                    for _ in range(tc_sets):
                        u, v = r.f32(), r.f32()
                        for _ in range(tc_size - 2): r.f32()
                        uvs.append((u, v))
                    m.uvs.append(uvs[0] if uvs else (0.0, 0.0))
            elif tag == 'TRIS':
                bid = r.i32()
                while r.p < cend:
                    i0, i1, i2 = r.i32(), r.i32(), r.i32()
                    m.triangles.append((i0, i1, i2, bid))
            else:
                r.p = cend
        return m

    def parse_seqs(end):
        sname = r.string()
        first = r.i32()
        last  = r.i32()
        model.sequences.append(Sequence(sname, first, last))
        r.p = end  # skip any extra bytes

    while r.p < bb3d_end:
        tag, size, cend = r.hdr()
        if   tag == 'TEXS': parse_texs(cend)
        elif tag == 'BRUS': parse_brus(cend)
        elif tag == 'NODE': parse_node(cend, -1)
        elif tag == 'SEQS': parse_seqs(cend)
        else: r.p = cend

    model.bones = bone_list
    return model


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def mat4_identity():
    return np.eye(4, dtype=np.float32)

def mat4_translation(tx, ty, tz):
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = [tx, ty, tz]
    return m

def mat4_scale(sx, sy, sz):
    return np.diag([sx, sy, sz, 1.0]).astype(np.float32)

def quat_to_mat4(q):
    """q = [w, x, y, z]"""
    w, x, y, z = q
    m = np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w), 0],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w), 0],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y), 0],
        [            0,             0,             0,   1],
    ], dtype=np.float32)
    return m

def mat4_mul(a, b):
    return (a @ b).astype(np.float32)

def b3d_to_gl(pos):
    """B3D is already Y-up right-handed, same as OpenGL — no conversion needed."""
    x, y, z = pos
    return np.array([x, y, z], dtype=np.float32)

def b3d_quat_to_gl(q):
    """B3D quaternion (w,x,y,z) — same convention as OpenGL, no conversion needed."""
    return np.array(q, dtype=np.float32)

def node_local_mat(pos, rot, scale):
    """Build local 4x4 TRS matrix from B3D node data."""
    T = mat4_translation(pos[0], pos[1], pos[2])
    R = quat_to_mat4(rot)
    S = mat4_scale(scale[0], scale[1], scale[2])
    return mat4_mul(mat4_mul(T, R), S)

def lerp(a, b, t):
    return a + (b - a) * t

def quat_slerp(q1, q2, t):
    dot = float(np.dot(q1, q2))
    if dot < 0:
        q2 = -q2; dot = -dot
    if dot > 0.9995:
        return (q1 + t * (q2 - q1)) / np.linalg.norm(q1 + t * (q2 - q1))
    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_t = math.sin(theta)
    sin_0 = math.sin(theta_0)
    return ((math.cos(theta) - dot * sin_t / sin_0) * q1 +
            (sin_t / sin_0) * q2).astype(np.float32)

# ---------------------------------------------------------------------------
# Skinning: compute bone world matrices
# ---------------------------------------------------------------------------

def compute_bone_world_mats(model, frame=None):
    """
    Returns list of 4x4 numpy matrices (world transform for each bone).
    If frame is given, lerp between nearest keyframes.
    """
    n = len(model.bones)
    world = [None] * n
    for i, bone in enumerate(model.bones):
        # Start from rest pose
        pos   = bone.local_pos.copy()
        rot   = bone.local_rot.copy()
        scale = bone.local_scale.copy()

        # Apply keyframe animation
        if frame is not None and bone.keys:
            # Find the keys dict that covers this frame
            kd = None
            for keys_dict in bone.keys:
                frames = sorted(keys_dict.keys())
                if not frames: continue
                if frames[0] <= frame <= frames[-1]:
                    kd = keys_dict; break
                # also accept nearest dict even if frame is slightly outside
                if abs(frames[0] - frame) < 2 or abs(frames[-1] - frame) < 2:
                    kd = keys_dict

            if kd:
                frames = sorted(kd.keys())
                if frame <= frames[0]:
                    e = kd[frames[0]]
                    if 'pos'   in e: pos   = e['pos'].copy()
                    if 'rot'   in e: rot   = e['rot'].copy()
                    if 'scale' in e: scale = e['scale'].copy()
                elif frame >= frames[-1]:
                    e = kd[frames[-1]]
                    if 'pos'   in e: pos   = e['pos'].copy()
                    if 'rot'   in e: rot   = e['rot'].copy()
                    if 'scale' in e: scale = e['scale'].copy()
                else:
                    # find bracket
                    for idx in range(len(frames)-1):
                        f0, f1 = frames[idx], frames[idx+1]
                        if f0 <= frame <= f1:
                            t = (frame - f0) / max(f1 - f0, 1)
                            e0, e1 = kd[f0], kd[f1]
                            if 'pos' in e0 and 'pos' in e1:
                                pos = lerp(e0['pos'], e1['pos'], t)
                            elif 'pos' in e0:
                                pos = e0['pos'].copy()
                            if 'rot' in e0 and 'rot' in e1:
                                rot = quat_slerp(e0['rot'], e1['rot'], t)
                            elif 'rot' in e0:
                                rot = e0['rot'].copy()
                            if 'scale' in e0 and 'scale' in e1:
                                scale = lerp(e0['scale'], e1['scale'], t)
                            elif 'scale' in e0:
                                scale = e0['scale'].copy()
                            break

        local_mat = node_local_mat(pos, rot, scale)
        if bone.parent_idx >= 0:
            world[i] = mat4_mul(world[bone.parent_idx], local_mat)
        else:
            world[i] = local_mat

    return world


def compute_bind_pose_inv(model):
    """Compute inverse bind-pose matrices (rest pose)."""
    world = compute_bone_world_mats(model, frame=None)
    inv = []
    for w in world:
        try:
            inv.append(np.linalg.inv(w).astype(np.float32))
        except np.linalg.LinAlgError:
            inv.append(np.eye(4, dtype=np.float32))
    return inv


# ---------------------------------------------------------------------------
# GPU resources
# ---------------------------------------------------------------------------

VERT_SHADER_SKINNED = """
#version 330 core

in vec3 position;
in vec3 normal;
in vec2 uv;
in vec4 bone_ids;    // 4 bone indices (as floats)
in vec4 bone_weights;

uniform mat4 u_mvp;
uniform mat4 u_bones[128];
uniform bool u_has_bones;

out vec2  v_uv;
out vec3  v_normal;
out float v_light;

void main() {
    vec4 world_pos;
    vec3 world_nrm;

    if (u_has_bones) {
        world_pos = vec4(0.0);
        world_nrm = vec3(0.0);
        for (int i = 0; i < 4; i++) {
            float w = bone_weights[i];
            if (w < 0.0001) continue;
            int idx = int(bone_ids[i]);
            world_pos += w * (u_bones[idx] * vec4(position, 1.0));
            world_nrm += w * mat3(u_bones[idx]) * normal;
        }
    } else {
        world_pos = vec4(position, 1.0);
        world_nrm = normal;
    }

    gl_Position = u_mvp * world_pos;
    v_uv     = uv;
    v_normal = normalize(world_nrm);

    // Two-sided directional lighting with ambient
    vec3 light_dir = normalize(vec3(0.5, 1.0, 0.7));
    float diff = max(dot(v_normal, light_dir), 0.0);
    v_light = 0.35 + 0.65 * diff;  // ambient=0.35, diffuse=0.65
}
"""

FRAG_SHADER_SKINNED = """
#version 330 core

in vec2  v_uv;
in vec3  v_normal;
in float v_light;

uniform sampler2D u_texture;
uniform bool      u_has_texture;
uniform vec4      u_color;
uniform bool      u_wireframe;
uniform bool      u_no_light;

out vec4 frag_color;

void main() {
    vec4 base;
    if (u_has_texture) {
        base = texture(u_texture, v_uv);
        if (base.a < 0.05) discard;
    } else {
        base = u_color;
    }

    float light = u_no_light ? 1.0 : v_light;
    frag_color = vec4(base.rgb * light, base.a);

    if (u_wireframe) {
        frag_color = vec4(0.0, 1.0, 0.4, 1.0);
    }
}
"""

VERT_SHADER_LINE = """
#version 330 core
in vec3 position;
uniform mat4 u_mvp;
void main() {
    gl_Position = u_mvp * vec4(position, 1.0);
}
"""

FRAG_SHADER_LINE = """
#version 330 core
uniform vec4 u_color;
out vec4 frag_color;
void main() { frag_color = u_color; }
"""


class GPUMesh:
    """Uploads model geometry to GPU with skinning data."""

    MAX_BONES_PER_VERT = 4
    MAX_BONES = 128

    def __init__(self, model: B3DModel, shader: ShaderProgram):
        self.shader = shader
        self.index_count = 0
        self.vao = GLuint()
        self.vbo = GLuint()
        self.ebo = GLuint()
        # brush_id → (start_index, count) in index buffer
        self.brush_ranges = {}

        m = model.mesh
        if not m or not m.triangles:
            return

        nv = len(m.positions)
        # Build per-vertex bone ID / weight arrays (up to 4 per vertex)
        bone_ids     = np.zeros((nv, 4), dtype=np.float32)
        bone_weights = np.zeros((nv, 4), dtype=np.float32)

        for bi, bone in enumerate(model.bones):
            for (vid, w) in bone.weights:
                if vid >= nv: continue
                # find first zero slot
                for slot in range(self.MAX_BONES_PER_VERT):
                    if bone_weights[vid, slot] == 0.0:
                        bone_ids[vid, slot]     = float(min(bi, self.MAX_BONES - 1))
                        bone_weights[vid, slot] = w
                        break

        # Normalize weights
        row_sum = bone_weights.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        bone_weights /= row_sum

        # Convert positions and normals to GL space
        pos_gl = np.array([b3d_to_gl(p) for p in m.positions], dtype=np.float32)
        if m.has_normals and len(m.normals) == nv:
            nrm_gl = np.array([b3d_to_gl(n) for n in m.normals], dtype=np.float32)
        else:
            nrm_gl = np.zeros((nv, 3), dtype=np.float32)
            nrm_gl[:, 1] = 1.0

        uvs = np.array([(u, 1.0 - v) for (u, v) in m.uvs], dtype=np.float32)

        # Interleave: pos(3) + nrm(3) + uv(2) + bids(4) + bwts(4) = 16 floats
        data = np.concatenate([pos_gl, nrm_gl, uvs, bone_ids, bone_weights], axis=1)
        self._stride = 16 * 4  # bytes

        # Group triangles by brush_id (preserve order within each group)
        from collections import defaultdict
        brush_tris = defaultdict(list)
        for t in m.triangles:
            i0, i1, i2, bid = t
            brush_tris[bid].append((i0, i1, i2))

        # Build flat index buffer: sorted by brush_id, record ranges
        all_indices = []
        for bid in sorted(brush_tris.keys()):
            tris = brush_tris[bid]
            start = len(all_indices)
            for i0, i1, i2 in tris:
                all_indices += [i0, i1, i2]
            count = len(all_indices) - start
            self.brush_ranges[bid] = (start, count)

        indices = np.array(all_indices, dtype=np.uint32)
        self.index_count = len(indices)

        glGenVertexArrays(1, self.vao)
        glGenBuffers(1, self.vbo)
        glGenBuffers(1, self.ebo)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data.ctypes.data_as(ctypes.c_void_p), GL_STATIC_DRAW)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices.ctypes.data_as(ctypes.c_void_p), GL_STATIC_DRAW)

        stride = self._stride
        def attr(name, size, offset):
            loc = glGetAttribLocation(shader.id, name.encode())
            if loc >= 0:
                glEnableVertexAttribArray(loc)
                glVertexAttribPointer(loc, size, GL_FLOAT, GL_FALSE, stride,
                                      ctypes.c_void_p(offset))

        attr('position',     3,  0)
        attr('normal',       3, 12)
        attr('uv',           2, 24)
        attr('bone_ids',     4, 32)
        attr('bone_weights', 4, 48)

        glBindVertexArray(0)

    def draw(self):
        """Draw all geometry (ignoring brush boundaries)."""
        if self.index_count == 0:
            return
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    def draw_brush(self, brush_id):
        """Draw only triangles belonging to a specific brush_id."""
        if brush_id not in self.brush_ranges:
            return
        start, count = self.brush_ranges[brush_id]
        if count == 0:
            return
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT,
                       ctypes.c_void_p(start * 4))  # 4 bytes per uint32
        glBindVertexArray(0)

    def delete(self):
        glDeleteVertexArrays(1, self.vao)
        glDeleteBuffers(1, self.vbo)
        glDeleteBuffers(1, self.ebo)


class GPUSkeleton:
    """Renders bone skeleton as lines."""

    def __init__(self, model: B3DModel, shader: ShaderProgram):
        self.shader = shader
        self.line_count = 0
        self.vao = GLuint()
        self.vbo = GLuint()

        world = compute_bone_world_mats(model, frame=None)
        lines = []
        for i, bone in enumerate(model.bones):
            if bone.parent_idx >= 0:
                head = world[bone.parent_idx][:3, 3]
                tail = world[i][:3, 3]
                lines += [head[0], head[1], head[2],
                           tail[0], tail[1], tail[2]]

        if not lines:
            return

        data = np.array(lines, dtype=np.float32)
        self.line_count = len(lines) // 3

        glGenVertexArrays(1, self.vao)
        glGenBuffers(1, self.vbo)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data.ctypes.data_as(ctypes.c_void_p), GL_DYNAMIC_DRAW)

        loc = glGetAttribLocation(shader.id, b'position')
        if loc >= 0:
            glEnableVertexAttribArray(loc)
            glVertexAttribPointer(loc, 3, GL_FLOAT, GL_FALSE, 12, None)

        glBindVertexArray(0)

    def update(self, world_mats, model):
        """Re-upload bone line positions for current animation frame."""
        if self.line_count == 0:
            return
        lines = []
        for i, bone in enumerate(model.bones):
            if bone.parent_idx >= 0:
                head = world_mats[bone.parent_idx][:3, 3]
                tail = world_mats[i][:3, 3]
                lines += [head[0], head[1], head[2],
                           tail[0], tail[1], tail[2]]
        data = np.array(lines, dtype=np.float32)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferSubData(GL_ARRAY_BUFFER, 0, data.nbytes, data.ctypes.data_as(ctypes.c_void_p))

    def draw(self):
        if self.line_count == 0:
            return
        glBindVertexArray(self.vao)
        glLineWidth(1.5)
        glDrawArrays(GL_LINES, 0, self.line_count)
        glBindVertexArray(0)

    def delete(self):
        glDeleteVertexArrays(1, self.vao)
        glDeleteBuffers(1, self.vbo)


def load_texture(filepath, basedir):
    """Load PNG texture from disk. Returns pyglet texture or None."""
    candidates = [
        filepath,
        os.path.join(basedir, filepath),
        os.path.join(basedir, os.path.basename(filepath)),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                img = Image.open(path).convert('RGBA')
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                raw = img.tobytes()
                tex_id = GLuint()
                glGenTextures(1, tex_id)
                glBindTexture(GL_TEXTURE_2D, tex_id)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height,
                             0, GL_RGBA, GL_UNSIGNED_BYTE,
                             ctypes.c_char_p(raw))
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
                glGenerateMipmap(GL_TEXTURE_2D)
                glBindTexture(GL_TEXTURE_2D, 0)
                return tex_id
            except Exception as e:
                print(f"  texture error: {e}")
                return None
    return None


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

def mat4_perspective(fov_deg, aspect, near, far):
    # Row-major, right-handed, clip [-1,1] (OpenGL convention)
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)
    d = far - near
    return np.array([
        [f/aspect, 0,             0,              0],
        [0,        f,             0,              0],
        [0,        0, -(far+near)/d, -2*far*near/d],
        [0,        0,            -1,              0],
    ], dtype=np.float32)


def mat4_lookat(eye, center, up):
    # Standard right-handed look-at, row-major
    f = center - eye; f = f / np.linalg.norm(f)
    r = np.cross(f, up); r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    # rotation part (basis vectors as rows)
    rot = np.array([
        [ r[0],  r[1],  r[2], -np.dot(r, eye)],
        [ u[0],  u[1],  u[2], -np.dot(u, eye)],
        [-f[0], -f[1], -f[2],  np.dot(f, eye)],
        [    0,     0,     0,               1 ],
    ], dtype=np.float32)
    return rot


class Camera:
    def __init__(self):
        self.yaw   = 0.0
        self.pitch = 15.0
        self.dist  = 5.0
        self.center = np.zeros(3, np.float32)
        self.fov   = 45.0

    def orbit(self, dyaw, dpitch):
        self.yaw   = (self.yaw + dyaw) % 360
        self.pitch = max(-89, min(89, self.pitch + dpitch))

    def pan(self, dx, dy):
        r = math.radians(self.yaw)
        p = math.radians(self.pitch)
        right   = np.array([ math.cos(r), 0, -math.sin(r)], np.float32)
        up_real = np.array([-math.sin(r)*math.sin(p),
                             math.cos(p),
                             -math.cos(r)*math.sin(p)], np.float32)
        self.center -= right * dx * self.dist * 0.002
        self.center += up_real * dy * self.dist * 0.002

    def zoom(self, delta):
        self.dist = max(0.1, self.dist * (1 - delta * 0.1))

    def eye(self):
        r = math.radians(self.yaw)
        p = math.radians(self.pitch)
        x = self.dist * math.cos(p) * math.sin(r)
        y = self.dist * math.sin(p)
        z = self.dist * math.cos(p) * math.cos(r)
        return self.center + np.array([x, y, z], np.float32)

    def view_proj(self, aspect):
        eye    = self.eye()
        view   = mat4_lookat(eye, self.center, np.array([0, 1, 0], np.float32))
        proj   = mat4_perspective(self.fov, aspect, 0.01, 2000.0)
        return (proj @ view).astype(np.float32)

    def reset_to_model(self, model):
        """Fit camera to model bounding box."""
        if not model or not model.mesh or not model.mesh.positions:
            return
        pts = np.array([b3d_to_gl(p) for p in model.mesh.positions], dtype=np.float32)
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        self.center = ((mn + mx) / 2).astype(np.float32)
        size = float(np.linalg.norm(mx - mn))
        self.dist  = max(size * 1.2, 0.5)
        self.yaw   = 30.0
        self.pitch = 15.0


# ---------------------------------------------------------------------------
# Scene: owns GPU resources for one loaded model
# ---------------------------------------------------------------------------

class Scene:
    def __init__(self, model: B3DModel, mesh_shader, line_shader):
        self.model        = model
        self.gpu_mesh     = GPUMesh(model, mesh_shader)
        self.gpu_skel     = GPUSkeleton(model, line_shader)
        self.bind_inv     = compute_bind_pose_inv(model)
        self.textures     = []   # list of GLuint | None (per brush)
        self.mesh_shader  = mesh_shader
        self.line_shader  = line_shader
        self._load_textures()

    def _load_textures(self):
        m = self.model
        for brush in m.brushes:
            tex = None
            for tid in brush['tex_ids']:
                if 0 <= tid < len(m.textures):
                    name = m.textures[tid]
                    if name:
                        tex = load_texture(name, m.basedir)
                        if tex: break
            self.textures.append(tex)

    def draw(self, mvp: np.ndarray, frame, show_texture, show_skeleton, wireframe):
        # --- compute skinned bone matrices ---
        world = compute_bone_world_mats(self.model, frame)
        bone_mats = np.zeros((GPUMesh.MAX_BONES, 4, 4), dtype=np.float32)
        for i in range(min(len(world), GPUMesh.MAX_BONES)):
            bone_mats[i] = (world[i] @ self.bind_inv[i]).astype(np.float32)

        has_bones = any(len(b.weights) > 0 for b in self.model.bones)

        # --- draw mesh ---
        s = self.mesh_shader
        s.use()

        # upload MVP
        loc = glGetUniformLocation(s.id, b'u_mvp')
        glUniformMatrix4fv(loc, 1, GL_TRUE, mvp.ctypes.data_as(ctypes.POINTER(GLfloat)))

        # upload bone matrices
        loc_bones = glGetUniformLocation(s.id, b'u_bones')
        flat = bone_mats.flatten()
        glUniformMatrix4fv(loc_bones, GPUMesh.MAX_BONES, GL_TRUE,
                            flat.ctypes.data_as(ctypes.POINTER(GLfloat)))

        loc_hb = glGetUniformLocation(s.id, b'u_has_bones')
        glUniform1i(loc_hb, 1 if has_bones else 0)

        loc_wf = glGetUniformLocation(s.id, b'u_wireframe')
        glUniform1i(loc_wf, 1 if wireframe else 0)

        loc_nl = glGetUniformLocation(s.id, b'u_no_light')
        glUniform1i(loc_nl, 0)

        loc_ht  = glGetUniformLocation(s.id, b'u_has_texture')
        loc_ts  = glGetUniformLocation(s.id, b'u_texture')
        loc_col = glGetUniformLocation(s.id, b'u_color')

        if wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glUniform1i(loc_ht, 0)
            glUniform4f(loc_col, 0.0, 1.0, 0.4, 1.0)
            self.gpu_mesh.draw()
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        else:
            # Draw per-brush with correct texture per material
            brushes = self.model.brushes
            brush_ids = sorted(self.gpu_mesh.brush_ranges.keys())
            for bid in brush_ids:
                tex = None
                if show_texture and 0 <= bid < len(brushes):
                    tex = self.textures[bid] if bid < len(self.textures) else None
                if tex is not None:
                    glActiveTexture(GL_TEXTURE0)
                    glBindTexture(GL_TEXTURE_2D, tex)
                    glUniform1i(loc_ht, 1)
                    glUniform1i(loc_ts, 0)
                else:
                    glUniform1i(loc_ht, 0)
                    glUniform4f(loc_col, 0.7, 0.7, 0.75, 1.0)
                self.gpu_mesh.draw_brush(bid)
            glBindTexture(GL_TEXTURE_2D, 0)

        # --- draw skeleton ---
        if show_skeleton and self.gpu_skel.line_count > 0:
            self.gpu_skel.update(world, self.model)
            ls = self.line_shader
            ls.use()
            loc2 = glGetUniformLocation(ls.id, b'u_mvp')
            glUniformMatrix4fv(loc2, 1, GL_TRUE, mvp.ctypes.data_as(ctypes.POINTER(GLfloat)))
            loc_c = glGetUniformLocation(ls.id, b'u_color')
            glUniform4f(loc_c, 1.0, 0.9, 0.0, 1.0)
            glDisable(GL_DEPTH_TEST)
            self.gpu_skel.draw()
            glEnable(GL_DEPTH_TEST)

    def delete(self):
        self.gpu_mesh.delete()
        self.gpu_skel.delete()
        for t in self.textures:
            if t:
                glDeleteTextures(1, t)


# ---------------------------------------------------------------------------
# UI helpers (labels via pyglet.text)
# ---------------------------------------------------------------------------

def make_label(text, x, y, color=(255, 255, 255, 220), font_size=11, bold=False):
    return pyglet.text.Label(
        text, font_name='Segoe UI', font_size=font_size,
        x=x, y=y, color=color,
        anchor_x='left', anchor_y='bottom',
    )


# ---------------------------------------------------------------------------
# Main viewer window
# ---------------------------------------------------------------------------

class ViewerWindow(pyglet.window.Window):

    SIDEBAR_W = 200

    def __init__(self, start_file=None, **kwargs):
        super().__init__(
            width=1280, height=720,
            caption="B3D Viewer",
            resizable=True,
            config=pyglet.gl.Config(
                sample_buffers=1, samples=4,
                depth_size=24, double_buffer=True,
            ),
            **kwargs,
        )

        # Shaders
        self.mesh_shader = ShaderProgram(
            Shader(VERT_SHADER_SKINNED, 'vertex'),
            Shader(FRAG_SHADER_SKINNED, 'fragment'),
        )
        self.line_shader = ShaderProgram(
            Shader(VERT_SHADER_LINE, 'vertex'),
            Shader(FRAG_SHADER_LINE, 'fragment'),
        )

        # Camera
        self.camera = Camera()

        # State
        self.show_skeleton = True
        self.show_texture  = True
        self.wireframe     = False
        self.playing       = True
        self.anim_time     = 0.0   # seconds
        self.cur_seq_idx   = 0
        self.scene         = None

        # Mouse state
        self._mouse_buttons = {1: False, 4: False}
        self._last_mx = 0
        self._last_my = 0

        # Model list
        self.model_files = sorted(
            f for f in os.listdir(NPC_DIR) if f.endswith('.b3d')
        )
        self.selected_model = -1

        # Scrolling for model list
        self._list_scroll = 0  # first visible index

        # pyglet batch for UI
        self.ui_batch = pyglet.graphics.Batch()

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glClearColor(0.12, 0.12, 0.15, 1.0)

        # Load initial file
        if start_file:
            idx = None
            bn = os.path.basename(start_file)
            for i, f in enumerate(self.model_files):
                if f == bn:
                    idx = i; break
            if idx is None:
                idx = 0
                self.model_files.insert(0, bn)
                self._load_model(os.path.abspath(start_file), idx)
            else:
                self._load_model(os.path.join(NPC_DIR, self.model_files[idx]), idx)
        elif self.model_files:
            self._load_model(os.path.join(NPC_DIR, self.model_files[0]), 0)

        pyglet.clock.schedule_interval(self._update, 1/60)

    # ------------------------------------------------------------------ #

    def _load_model(self, filepath, list_idx):
        if self.scene:
            self.scene.delete()
            self.scene = None
        self.selected_model = list_idx
        self.anim_time  = 0.0
        self.cur_seq_idx = 0
        try:
            model = parse_b3d(filepath)
            self.scene = Scene(model, self.mesh_shader, self.line_shader)
            self.camera.reset_to_model(model)
            name = os.path.basename(filepath)
            seqs = ', '.join(s.name for s in model.sequences[:4])
            if len(model.sequences) > 4:
                seqs += f'… (+{len(model.sequences)-4})'
            print(f"Loaded: {name}  |  {len(model.mesh.positions)} verts"
                  f"  |  {len(model.bones)} bones"
                  f"  |  seqs: {seqs or 'none'}")
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            traceback.print_exc()

    # ------------------------------------------------------------------ #

    def _update(self, dt):
        if self.playing and self.scene:
            self.anim_time += dt

    def _current_frame(self):
        if not self.scene or not self.scene.model.sequences:
            return None
        seqs = self.scene.model.sequences
        seq  = seqs[self.cur_seq_idx % len(seqs)]
        length = max(seq.last - seq.first, 1)
        fps = max(self.scene.model.fps, 1.0)
        frame = seq.first + (self.anim_time * fps) % length
        return frame

    # ------------------------------------------------------------------ #
    # Draw
    # ------------------------------------------------------------------ #

    def on_draw(self):
        try:
            self._on_draw_impl()
        except Exception as e:
            traceback.print_exc()

    def _on_draw_impl(self):
        self.clear()
        W, H = self.width, self.height
        SW = self.SIDEBAR_W

        # --- 3D viewport ---
        vw = W - SW
        glViewport(SW, 0, vw, H)
        glEnable(GL_DEPTH_TEST)

        if self.scene:
            aspect = vw / max(H, 1)
            mvp = self.camera.view_proj(aspect)
            frame = self._current_frame()
            self.scene.draw(mvp, frame,
                            show_texture=self.show_texture,
                            show_skeleton=self.show_skeleton,
                            wireframe=self.wireframe)

        # --- Sidebar background ---
        glViewport(0, 0, W, H)
        glDisable(GL_DEPTH_TEST)
        self._draw_sidebar(SW, H)
        self._draw_hud(SW, W, H)

    def _draw_sidebar(self, sw, h):
        # dark background
        self._fill_rect(0, 0, sw, h, (0.08, 0.08, 0.10, 1.0))
        self._fill_rect(sw - 1, 0, 1, h, (0.3, 0.3, 0.3, 1.0))

        # Title
        label = make_label("B3D Models", 8, h - 24, font_size=12, bold=True,
                            color=(200, 220, 255, 255))
        label.draw()

        count_label = make_label(f"{len(self.model_files)} files", 8, h - 42,
                                  color=(120, 120, 140, 220), font_size=9)
        count_label.draw()

        # Model list items
        item_h   = 22
        list_top = h - 55
        visible  = list_top // item_h

        for i in range(visible):
            idx = self._list_scroll + i
            if idx >= len(self.model_files):
                break
            y = list_top - i * item_h
            name = self.model_files[idx]
            # strip .b3d for display
            short = name[:-4] if name.endswith('.b3d') else name
            is_sel = (idx == self.selected_model)

            if is_sel:
                self._fill_rect(0, y - 2, sw - 1, item_h,
                                (0.18, 0.38, 0.60, 1.0))

            col = (255, 220, 100, 255) if is_sel else (210, 210, 225, 230)
            label = make_label(short, 8, y, color=col, font_size=10)
            label.draw()

    def _draw_hud(self, sw, W, H):
        m = self.scene.model if self.scene else None
        lines = []

        if m:
            lines.append(f"Model: {os.path.basename(m.filepath)}")
            if m.mesh:
                lines.append(f"Verts: {len(m.mesh.positions):,}  Tris: {len(m.mesh.triangles):,}")
            lines.append(f"Bones: {len(m.bones)}")
            if m.sequences:
                seq = m.sequences[self.cur_seq_idx % len(m.sequences)]
                lines.append(f"Anim [{self.cur_seq_idx+1}/{len(m.sequences)}]: {seq.name}")
                lines.append(f"Frames: {seq.first}–{seq.last}  fps:{m.fps:.0f}")
                lines.append(f"Frame: {self._current_frame():.1f}" if self._current_frame() else "")
            else:
                lines.append("No animations")

        lines.append("")
        flags = []
        flags.append(f"[T] Texture: {'on' if self.show_texture else 'off'}")
        flags.append(f"[S] Skeleton: {'on' if self.show_skeleton else 'off'}")
        flags.append(f"[W] Wire: {'on' if self.wireframe else 'off'}")
        flags.append(f"[Space] {'Playing' if self.playing else 'Paused'}")
        lines += flags
        lines += ["", "[←/→] Prev/Next anim", "[R] Reset camera",
                  "[LMB] Orbit  [RMB] Pan  [Wheel] Zoom"]

        x = sw + 10
        y = H - 15
        for line in lines:
            if not line:
                y -= 6; continue
            lbl = make_label(line, x, y, color=(220, 220, 230, 220), font_size=10)
            lbl.draw()
            y -= 17

    def _fill_rect(self, x, y, w, h, color):
        r, g, b, a = color
        glUseProgram(0)  # fixed func for simple quad
        # Use a minimal shader instead
        prog = self.line_shader
        prog.use()
        loc_mvp = glGetUniformLocation(prog.id, b'u_mvp')
        ortho = self._ortho()
        glUniformMatrix4fv(loc_mvp, 1, GL_TRUE, ortho.ctypes.data_as(ctypes.POINTER(GLfloat)))
        loc_c = glGetUniformLocation(prog.id, b'u_color')
        glUniform4f(loc_c, r, g, b, a)

        verts = np.array([
            x,     y,     0,
            x + w, y,     0,
            x + w, y + h, 0,
            x,     y + h, 0,
        ], dtype=np.float32)
        vao = GLuint(); vbo = GLuint()
        glGenVertexArrays(1, vao)
        glGenBuffers(1, vbo)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts.ctypes.data_as(ctypes.c_void_p), GL_STREAM_DRAW)
        loc = glGetAttribLocation(prog.id, b'position')
        if loc >= 0:
            glEnableVertexAttribArray(loc)
            glVertexAttribPointer(loc, 3, GL_FLOAT, GL_FALSE, 12, None)
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4)
        glBindVertexArray(0)
        glDeleteVertexArrays(1, vao)
        glDeleteBuffers(1, vbo)

    def _ortho(self):
        # Row-major orthographic: maps [0,W]x[0,H] → NDC [-1,1]
        W, H = float(self.width), float(self.height)
        return np.array([
            [2/W,   0,  0, -1],
            [  0, 2/H,  0, -1],
            [  0,   0, -1,  0],
            [  0,   0,  0,  1],
        ], dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #

    def on_mouse_press(self, x, y, button, modifiers):
        self._mouse_buttons[button] = True
        self._last_mx = x
        self._last_my = y
        # Click on sidebar → load model
        if x < self.SIDEBAR_W:
            item_h   = 22
            list_top = self.height - 55   # y-coordinate of first item top
            # pyglet: y=0 is bottom, y=H is top
            # list items draw from y=list_top downward
            # item i is at y = list_top - i*item_h  (bottom-left anchor)
            if y <= list_top:
                idx_rel = int((list_top - y) // item_h)
                idx = self._list_scroll + idx_rel
                if 0 <= idx < len(self.model_files):
                    fp = os.path.join(NPC_DIR, self.model_files[idx])
                    self._load_model(fp, idx)

    def on_mouse_release(self, x, y, button, modifiers):
        self._mouse_buttons[button] = False

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if x < self.SIDEBAR_W:
            return
        if buttons & pyglet.window.mouse.LEFT:
            self.camera.orbit(-dx * 0.5, -dy * 0.5)
        elif buttons & pyglet.window.mouse.RIGHT:
            self.camera.pan(-dx, -dy)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if x < self.SIDEBAR_W:
            self._list_scroll = max(0, self._list_scroll - int(scroll_y))
            return
        self.camera.zoom(scroll_y)

    def on_key_press(self, symbol, modifiers):
        if symbol == key.ESCAPE:
            self.close()
        elif symbol == key.R:
            if self.scene:
                self.camera.reset_to_model(self.scene.model)
        elif symbol == key.W:
            self.wireframe = not self.wireframe
        elif symbol == key.S:
            self.show_skeleton = not self.show_skeleton
        elif symbol == key.T:
            self.show_texture = not self.show_texture
        elif symbol == key.SPACE:
            self.playing = not self.playing
        elif symbol == key.LEFT:
            if self.scene and self.scene.model.sequences:
                n = len(self.scene.model.sequences)
                self.cur_seq_idx = (self.cur_seq_idx - 1) % n
                self.anim_time = 0.0
        elif symbol == key.RIGHT:
            if self.scene and self.scene.model.sequences:
                n = len(self.scene.model.sequences)
                self.cur_seq_idx = (self.cur_seq_idx + 1) % n
                self.anim_time = 0.0

    def on_resize(self, width, height):
        glViewport(0, 0, width, height)

    def on_close(self):
        if self.scene:
            self.scene.delete()
        super().on_close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="B3D model viewer")
    parser.add_argument('file', nargs='?', help='B3D file to open on startup')
    args = parser.parse_args()

    start = args.file
    if start and not os.path.isabs(start):
        if not os.path.isfile(start):
            start = os.path.join(NPC_DIR, start)

    # Redirect stderr to log file so errors are visible
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'viewer.log')
    log = open(log_path, 'w', buffering=1)
    sys.stderr = log
    sys.stdout = log

    try:
        win = ViewerWindow(start_file=start)
        pyglet.app.run()
    except Exception:
        traceback.print_exc()
    finally:
        log.close()


if __name__ == '__main__':
    main()
