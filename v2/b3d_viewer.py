#!/usr/bin/env python3
"""
b3d_viewer v2 — Blitz3D model viewer (pyglet + OpenGL 3.3)

Based on joric's B3DParser with GPU skinning, per-brush textures, animation.

Controls:
  LMB drag     — orbit camera
  RMB drag     — pan
  Scroll       — zoom
  R            — reset camera
  W            — wireframe
  S            — show/hide skeleton
  T            — toggle texture
  Space        — play/pause
  Left/Right   — prev/next animation sequence
  Escape       — quit
"""

import os
import sys
import math
import ctypes
import argparse
import traceback
from collections import defaultdict

import numpy as np
import pyglet
import pyglet.window.key as key
from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram
from PIL import Image

from B3DParser import B3DTree, dotdict

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

NPC_DIR = r"D:\scp-server\cbmrserver\Server\GFX\NPCs"
MAX_BONES = 128
MAX_BONES_PER_VERT = 4

# ---------------------------------------------------------------------------
# B3D left-handed → OpenGL right-handed conversion
# ---------------------------------------------------------------------------

def b3d_pos(p):
    """Convert B3D position (left-handed) to OpenGL (right-handed): negate Z."""
    return (p[0], p[1], -p[2])

def b3d_quat(q):
    """Convert B3D quaternion (w,x,y,z) left→right handed: negate z component."""
    return (q[0], q[1], q[2], -q[3])

# ---------------------------------------------------------------------------
# Model wrapper — flattens B3DTree into arrays ready for GPU
# ---------------------------------------------------------------------------

class B3DModel:
    """Wraps B3DTree output into a convenient structure for rendering."""

    def __init__(self, data, filepath):
        self.filepath = filepath
        self.basedir = os.path.dirname(filepath)

        # textures / materials
        self.textures = data.get('textures', [])
        self.materials = data.get('materials', [])
        self.sequences = data.get('sequences', [])
        self.fps = data.get('fps', 20.0) or 20.0
        self.total_frames = data.get('frames', 0) or 0

        all_nodes = data.get('all_nodes', [])

        # --- find mesh node ---
        self.mesh_node = None
        for n in all_nodes:
            if n.get('vertices') and n.get('faces'):
                self.mesh_node = n
                break

        # --- build flat bone list with parent indices ---
        # every NODE is a bone in the hierarchy; rebuild parent mapping
        self.bone_nodes = []     # flat list of node dotdicts
        self.bone_parent = []    # parent index (-1 = root)
        self._build_bone_list(data.get('nodes', []), -1)

        # convenience
        self.n_bones = len(self.bone_nodes)

    def _build_bone_list(self, nodes, parent_idx):
        for node in nodes:
            idx = len(self.bone_nodes)
            self.bone_nodes.append(node)
            self.bone_parent.append(parent_idx)
            self._build_bone_list(node.get('nodes', []), idx)


def load_b3d(filepath):
    data = B3DTree().parse(filepath)
    return B3DModel(data, filepath)


# ---------------------------------------------------------------------------
# Math helpers  (row-major numpy; uploaded to GL with GL_TRUE=transpose)
# ---------------------------------------------------------------------------

def mat4_identity():
    return np.eye(4, dtype=np.float32)

def mat4_translation(x, y, z):
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = [x, y, z]
    return m

def mat4_scale(sx, sy, sz):
    return np.diag(np.array([sx, sy, sz, 1.0], dtype=np.float32))

def quat_to_mat4(q):
    """q = (w, x, y, z) -> 4x4 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w), 0],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w), 0],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y), 0],
        [                0,                 0,                  0,  1],
    ], dtype=np.float32)

def lerp_vec(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(len(a)))

def quat_slerp(q1, q2, t):
    a = np.array(q1, dtype=np.float64)
    b = np.array(q2, dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0:
        b = -b; dot = -dot
    if dot > 0.9995:
        r = a + t * (b - a)
        return tuple((r / np.linalg.norm(r)).astype(np.float32))
    theta0 = math.acos(min(dot, 1.0))
    theta = theta0 * t
    sin_t = math.sin(theta)
    sin_0 = math.sin(theta0)
    s0 = math.cos(theta) - dot * sin_t / sin_0
    s1 = sin_t / sin_0
    r = s0 * a + s1 * b
    return tuple((r / np.linalg.norm(r)).astype(np.float32))


def node_local_mat(pos, rot, scale):
    """Build local TRS matrix with B3D left→right handed conversion."""
    p = b3d_pos(pos)
    q = b3d_quat(rot)
    T = mat4_translation(p[0], p[1], p[2])
    R = quat_to_mat4(q)
    S = mat4_scale(scale[0], scale[1], scale[2])
    return (T @ R @ S).astype(np.float32)


# ---------------------------------------------------------------------------
# Bone world matrices / skinning
# ---------------------------------------------------------------------------

def _bisect_keys(keys, frame):
    """Binary search for bracketing keyframes. Returns (prev_k, next_k)."""
    lo, hi = 0, len(keys) - 1
    if keys[hi].frame <= frame:
        return keys[hi], None
    if keys[lo].frame > frame:
        return None, keys[lo]
    while lo < hi - 1:
        mid = (lo + hi) >> 1
        if keys[mid].frame <= frame:
            lo = mid
        else:
            hi = mid
    return keys[lo], keys[hi]


def compute_bone_world_mats(model, frame=None):
    """Compute world-space matrix for every bone.
    If frame is given, interpolate keyframes for that frame."""
    n = model.n_bones
    world = [None] * n
    parents = model.bone_parent

    for i in range(n):
        node = model.bone_nodes[i]
        pos = node.position
        rot = node.rotation
        scl = node.scale

        # keyframe override
        if frame is not None and 'keys' in node and node['keys']:
            keys = node['keys']
            prev_k, next_k = _bisect_keys(keys, frame)

            if prev_k is not None and next_k is not None:
                span = next_k.frame - prev_k.frame
                t = (frame - prev_k.frame) / span if span > 0 else 0.0
                if prev_k.get('position') and next_k.get('position'):
                    pos = lerp_vec(prev_k.position, next_k.position, t)
                elif prev_k.get('position'):
                    pos = prev_k.position
                if prev_k.get('rotation') and next_k.get('rotation'):
                    rot = quat_slerp(prev_k.rotation, next_k.rotation, t)
                elif prev_k.get('rotation'):
                    rot = prev_k.rotation
                if prev_k.get('scale') and next_k.get('scale'):
                    scl = lerp_vec(prev_k.scale, next_k.scale, t)
                elif prev_k.get('scale'):
                    scl = prev_k.scale
            elif prev_k is not None:
                if prev_k.get('position'):
                    pos = prev_k.position
                if prev_k.get('rotation'):
                    rot = prev_k.rotation
                if prev_k.get('scale'):
                    scl = prev_k.scale

        local = node_local_mat(pos, rot, scl)
        pi = parents[i]
        if pi >= 0 and world[pi] is not None:
            world[i] = world[pi] @ local
        else:
            world[i] = local

    return world


def compute_bind_inv(model):
    """Inverse bind-pose (rest) matrices.
    
    With proper left→right handed conversion, NODE rest transforms
    match the vertex positions, so rest pose is the correct bind pose.
    """
    world = compute_bone_world_mats(model, frame=None)
    inv = []
    for w in world:
        try:
            inv.append(np.linalg.inv(w).astype(np.float32))
        except np.linalg.LinAlgError:
            inv.append(mat4_identity())
    return inv


# ---------------------------------------------------------------------------
# Shaders
# ---------------------------------------------------------------------------

VERT_SKINNED = """
#version 330 core
in vec3 position;
in vec3 normal;
in vec2 uv;
in vec4 bone_ids;
in vec4 bone_weights;

uniform mat4 u_mvp;
uniform mat4 u_bones[128];
uniform bool u_has_bones;

out vec2  v_uv;
out float v_light;

void main() {
    vec4 wp;
    vec3 wn;
    if (u_has_bones) {
        wp = vec4(0.0);
        wn = vec3(0.0);
        for (int i = 0; i < 4; i++) {
            float w = bone_weights[i];
            if (w < 0.0001) continue;
            int idx = int(bone_ids[i]);
            wp += w * (u_bones[idx] * vec4(position, 1.0));
            wn += w * mat3(u_bones[idx]) * normal;
        }
    } else {
        wp = vec4(position, 1.0);
        wn = normal;
    }
    gl_Position = u_mvp * wp;
    v_uv = uv;
    vec3 n = normalize(wn);
    vec3 ld = normalize(vec3(0.4, 1.0, 0.6));
    float diff = max(dot(n, ld), 0.0);
    v_light = 0.35 + 0.65 * diff;
}
"""

FRAG_SKINNED = """
#version 330 core
in vec2  v_uv;
in float v_light;

uniform sampler2D u_texture;
uniform bool      u_has_texture;
uniform vec4      u_color;
uniform bool      u_wireframe;

out vec4 frag_color;

void main() {
    if (u_wireframe) {
        frag_color = vec4(0.0, 1.0, 0.4, 1.0);
        return;
    }
    vec4 base;
    if (u_has_texture) {
        base = texture(u_texture, v_uv);
        if (base.a < 0.05) discard;
    } else {
        base = u_color;
    }
    frag_color = vec4(base.rgb * v_light, base.a);
}
"""

VERT_LINE = """
#version 330 core
in vec3 position;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(position, 1.0); }
"""

FRAG_LINE = """
#version 330 core
uniform vec4 u_color;
out vec4 frag_color;
void main() { frag_color = u_color; }
"""

# ---------------------------------------------------------------------------
# GPUMesh — uploads geometry with per-brush index ranges
# ---------------------------------------------------------------------------

class GPUMesh:
    def __init__(self, model, shader):
        self.shader = shader
        self.index_count = 0
        self.vao = GLuint()
        self.vbo = GLuint()
        self.ebo = GLuint()
        self.brush_ranges = {}  # brush_id -> (start, count)

        mn = model.mesh_node
        if mn is None:
            return

        verts = mn.get('vertices', [])
        normals = mn.get('normals', [])
        uvs_raw = mn.get('uvs', [])
        faces_list = mn.get('faces', [])
        nv = len(verts)
        if nv == 0:
            return

        # bone weights
        bone_ids = np.zeros((nv, 4), dtype=np.float32)
        bone_wts = np.zeros((nv, 4), dtype=np.float32)

        for bi, bnode in enumerate(model.bone_nodes):
            bdata = bnode.get('bones')
            if not bdata:
                continue
            for vid, w in bdata:
                if vid >= nv:
                    continue
                for slot in range(MAX_BONES_PER_VERT):
                    if bone_wts[vid, slot] == 0.0:
                        bone_ids[vid, slot] = float(min(bi, MAX_BONES - 1))
                        bone_wts[vid, slot] = w
                        break

        # normalize
        rs = bone_wts.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        bone_wts /= rs

        # positions: B3D left-handed → OpenGL right-handed (negate Z)
        pos_arr = np.array(verts, dtype=np.float32)
        pos_arr[:, 2] *= -1.0

        if normals and len(normals) == nv:
            nrm_arr = np.array(normals, dtype=np.float32)
            nrm_arr[:, 2] *= -1.0
        else:
            nrm_arr = np.zeros((nv, 3), dtype=np.float32)
            nrm_arr[:, 1] = 1.0

        if uvs_raw and len(uvs_raw) == nv:
            uv_arr = np.array([(uv[0], 1.0 - uv[1]) if len(uv) >= 2
                               else (0.0, 0.0) for uv in uvs_raw],
                              dtype=np.float32)
        else:
            uv_arr = np.zeros((nv, 2), dtype=np.float32)

        # interleave: pos(3) nrm(3) uv(2) bids(4) bwts(4) = 16 floats
        data = np.concatenate([pos_arr, nrm_arr, uv_arr, bone_ids, bone_wts],
                              axis=1).astype(np.float32)
        stride = 16 * 4

        # group triangles by brush_id (reverse winding for left→right handed)
        brush_tris = defaultdict(list)
        for face in faces_list:
            bid = face.brush_id
            for tri in face.indices:
                brush_tris[bid].append((tri[0], tri[2], tri[1]))

        all_idx = []
        for bid in sorted(brush_tris.keys()):
            tris = brush_tris[bid]
            start = len(all_idx)
            for tri in tris:
                all_idx.extend(tri)
            self.brush_ranges[bid] = (start, len(all_idx) - start)

        indices = np.array(all_idx, dtype=np.uint32)
        self.index_count = len(indices)

        # upload
        glGenVertexArrays(1, self.vao)
        glGenBuffers(1, self.vbo)
        glGenBuffers(1, self.ebo)
        glBindVertexArray(self.vao)

        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes,
                     data.ctypes.data_as(ctypes.c_void_p), GL_STATIC_DRAW)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes,
                     indices.ctypes.data_as(ctypes.c_void_p), GL_STATIC_DRAW)

        def attr(name, sz, off):
            loc = glGetAttribLocation(shader.id, name.encode())
            if loc >= 0:
                glEnableVertexAttribArray(loc)
                glVertexAttribPointer(loc, sz, GL_FLOAT, GL_FALSE, stride,
                                      ctypes.c_void_p(off))

        attr('position', 3, 0)
        attr('normal', 3, 12)
        attr('uv', 2, 24)
        attr('bone_ids', 4, 32)
        attr('bone_weights', 4, 48)

        glBindVertexArray(0)

    def draw_all(self):
        if self.index_count == 0:
            return
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    def draw_brush(self, bid):
        if bid not in self.brush_ranges:
            return
        start, count = self.brush_ranges[bid]
        if count == 0:
            return
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT,
                       ctypes.c_void_p(start * 4))
        glBindVertexArray(0)

    def delete(self):
        if self.index_count > 0:
            glDeleteVertexArrays(1, self.vao)
            glDeleteBuffers(1, self.vbo)
            glDeleteBuffers(1, self.ebo)


# ---------------------------------------------------------------------------
# GPUSkeleton
# ---------------------------------------------------------------------------

class GPUSkeleton:
    def __init__(self, model, shader):
        self.shader = shader
        self.vao = GLuint()
        self.vbo = GLuint()
        self.line_verts = 0
        self.model = model

        n = model.n_bones
        if n < 2:
            return

        # count lines
        nlines = sum(1 for i in range(n) if model.bone_parent[i] >= 0)
        if nlines == 0:
            return

        glGenVertexArrays(1, self.vao)
        glGenBuffers(1, self.vbo)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        # allocate enough for nlines * 2 verts * 3 floats
        glBufferData(GL_ARRAY_BUFFER, nlines * 6 * 4, None, GL_DYNAMIC_DRAW)

        loc = glGetAttribLocation(shader.id, b'position')
        if loc >= 0:
            glEnableVertexAttribArray(loc)
            glVertexAttribPointer(loc, 3, GL_FLOAT, GL_FALSE, 12, None)

        glBindVertexArray(0)
        self.line_verts = nlines * 2

    def update(self, world_mats):
        if self.line_verts == 0:
            return
        m = self.model
        lines = []
        for i in range(m.n_bones):
            pi = m.bone_parent[i]
            if pi >= 0:
                head = world_mats[pi][:3, 3]
                tail = world_mats[i][:3, 3]
                lines.extend([head[0], head[1], head[2],
                              tail[0], tail[1], tail[2]])
        data = np.array(lines, dtype=np.float32)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferSubData(GL_ARRAY_BUFFER, 0, data.nbytes,
                        data.ctypes.data_as(ctypes.c_void_p))

    def draw(self):
        if self.line_verts == 0:
            return
        glBindVertexArray(self.vao)
        glLineWidth(1.5)
        glDrawArrays(GL_LINES, 0, self.line_verts)
        glBindVertexArray(0)

    def delete(self):
        if self.line_verts > 0:
            glDeleteVertexArrays(1, self.vao)
            glDeleteBuffers(1, self.vbo)


# ---------------------------------------------------------------------------
# Texture loading
# ---------------------------------------------------------------------------

def load_texture(name, basedir):
    """Try to find and load texture file. Returns GLuint or None."""
    basename = os.path.basename(name)
    candidates = [
        name,
        os.path.join(basedir, name),
        os.path.join(basedir, basename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                img = Image.open(path).convert('RGBA')
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                raw = img.tobytes()
                tex = GLuint()
                glGenTextures(1, tex)
                glBindTexture(GL_TEXTURE_2D, tex)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height,
                             0, GL_RGBA, GL_UNSIGNED_BYTE,
                             ctypes.c_char_p(raw))
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                                GL_LINEAR_MIPMAP_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
                                GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
                glGenerateMipmap(GL_TEXTURE_2D)
                glBindTexture(GL_TEXTURE_2D, 0)
                return tex
            except Exception as e:
                print(f"  tex load error {path}: {e}")
    return None


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

class Scene:
    def __init__(self, model, mesh_shader, line_shader):
        self.model = model
        self.gpu_mesh = GPUMesh(model, mesh_shader)
        self.gpu_skel = GPUSkeleton(model, line_shader)
        self.mesh_shader = mesh_shader
        self.line_shader = line_shader

        # precompute bind_inv as stacked numpy array for fast batch multiply
        bind_inv_list = compute_bind_inv(model)
        nb = min(len(bind_inv_list), MAX_BONES)
        self.bind_inv = np.zeros((nb, 4, 4), dtype=np.float32)
        for i in range(nb):
            self.bind_inv[i] = bind_inv_list[i]

        self.has_bones = any(n.get('bones') for n in model.bone_nodes)

        # preallocate bone_mats buffer
        self._bone_mats = np.zeros((MAX_BONES, 4, 4), dtype=np.float32)

        # cache uniform locations
        s = mesh_shader
        s.use()
        self._u_mvp = glGetUniformLocation(s.id, b'u_mvp')
        self._u_bones = glGetUniformLocation(s.id, b'u_bones')
        self._u_has_bones = glGetUniformLocation(s.id, b'u_has_bones')
        self._u_wireframe = glGetUniformLocation(s.id, b'u_wireframe')
        self._u_has_texture = glGetUniformLocation(s.id, b'u_has_texture')
        self._u_texture = glGetUniformLocation(s.id, b'u_texture')
        self._u_color = glGetUniformLocation(s.id, b'u_color')

        ls = line_shader
        ls.use()
        self._u_line_mvp = glGetUniformLocation(ls.id, b'u_mvp')
        self._u_line_color = glGetUniformLocation(ls.id, b'u_color')

        # per-brush textures
        self.brush_textures = {}  # brush_id -> GLuint | None
        self._load_textures()

    def _load_textures(self):
        m = self.model
        for i, mat in enumerate(m.materials):
            tex = None
            tids = mat.get('tids', ())
            for tid in tids:
                if 0 <= tid < len(m.textures):
                    tname = m.textures[tid].get('name', '')
                    if tname:
                        tex = load_texture(tname, m.basedir)
                        if tex:
                            break
            self.brush_textures[i] = tex

    def draw(self, mvp, frame, show_tex, show_skel, wireframe):
        world = compute_bone_world_mats(self.model, frame)

        # batch bone_mats: world[i] @ bind_inv[i] using numpy einsum
        nb = self.bind_inv.shape[0]
        world_arr = np.array(world[:nb], dtype=np.float32)
        self._bone_mats[:nb] = np.einsum('bij,bjk->bik',
                                          world_arr, self.bind_inv)

        s = self.mesh_shader
        s.use()

        mvp_ptr = mvp.ctypes.data_as(ctypes.POINTER(GLfloat))
        glUniformMatrix4fv(self._u_mvp, 1, GL_TRUE, mvp_ptr)

        flat = self._bone_mats.ravel()
        glUniformMatrix4fv(self._u_bones, MAX_BONES, GL_TRUE,
                           flat.ctypes.data_as(ctypes.POINTER(GLfloat)))

        glUniform1i(self._u_has_bones, 1 if self.has_bones else 0)
        glUniform1i(self._u_wireframe, 1 if wireframe else 0)

        if wireframe:
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glUniform1i(self._u_has_texture, 0)
            glUniform4f(self._u_color, 0.0, 1.0, 0.4, 1.0)
            self.gpu_mesh.draw_all()
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        else:
            for bid in sorted(self.gpu_mesh.brush_ranges.keys()):
                tex = self.brush_textures.get(bid) if show_tex else None
                if tex is not None:
                    glActiveTexture(GL_TEXTURE0)
                    glBindTexture(GL_TEXTURE_2D, tex)
                    glUniform1i(self._u_has_texture, 1)
                    glUniform1i(self._u_texture, 0)
                else:
                    glUniform1i(self._u_has_texture, 0)
                    glUniform4f(self._u_color, 0.7, 0.7, 0.75, 1.0)
                self.gpu_mesh.draw_brush(bid)
            glBindTexture(GL_TEXTURE_2D, 0)

        # skeleton
        if show_skel and self.gpu_skel.line_verts > 0:
            self.gpu_skel.update(world)
            self.line_shader.use()
            glUniformMatrix4fv(self._u_line_mvp, 1, GL_TRUE, mvp_ptr)
            glUniform4f(self._u_line_color, 1.0, 0.9, 0.0, 1.0)
            self.gpu_skel.draw()

    def delete(self):
        self.gpu_mesh.delete()
        self.gpu_skel.delete()
        for t in self.brush_textures.values():
            if t:
                glDeleteTextures(1, t)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

def mat4_perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)
    d = far - near
    return np.array([
        [f / aspect, 0,              0,               0],
        [0,          f,              0,               0],
        [0,          0, -(far + near) / d, -2 * far * near / d],
        [0,          0,             -1,               0],
    ], dtype=np.float32)


def mat4_lookat(eye, center, up):
    fwd = center - eye
    fwd = fwd / np.linalg.norm(fwd)
    r = np.cross(fwd, up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, fwd)
    return np.array([
        [r[0],    r[1],    r[2],   -np.dot(r, eye)],
        [u[0],    u[1],    u[2],   -np.dot(u, eye)],
        [-fwd[0], -fwd[1], -fwd[2], np.dot(fwd, eye)],
        [0,       0,       0,       1],
    ], dtype=np.float32)


class Camera:
    def __init__(self):
        self.yaw = 30.0
        self.pitch = 15.0
        self.dist = 5.0
        self.center = np.zeros(3, np.float32)
        self.fov = 45.0

    def orbit(self, dyaw, dpitch):
        self.yaw = (self.yaw + dyaw) % 360
        self.pitch = max(-89, min(89, self.pitch + dpitch))

    def pan(self, dx, dy):
        r = math.radians(self.yaw)
        p = math.radians(self.pitch)
        right = np.array([math.cos(r), 0, -math.sin(r)], np.float32)
        up_real = np.array([-math.sin(r) * math.sin(p),
                             math.cos(p),
                            -math.cos(r) * math.sin(p)], np.float32)
        self.center -= right * dx * self.dist * 0.002
        self.center += up_real * dy * self.dist * 0.002

    def zoom(self, delta):
        self.dist = max(0.1, self.dist * (1 - delta * 0.1))

    def eye(self):
        r = math.radians(self.yaw)
        p = math.radians(self.pitch)
        return self.center + np.array([
            self.dist * math.cos(p) * math.sin(r),
            self.dist * math.sin(p),
            self.dist * math.cos(p) * math.cos(r),
        ], np.float32)

    def view_proj(self, aspect):
        e = self.eye()
        view = mat4_lookat(e, self.center, np.array([0, 1, 0], np.float32))
        proj = mat4_perspective(self.fov, aspect, 0.01, 5000.0)
        return (proj @ view).astype(np.float32)

    def reset_to_model(self, model):
        mn = model.mesh_node
        if mn is None or not mn.get('vertices'):
            return
        pts = np.array(mn['vertices'], dtype=np.float32)
        pts[:, 2] *= -1.0  # B3D left→right handed
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        self.center = ((lo + hi) / 2).astype(np.float32)
        size = float(np.linalg.norm(hi - lo))
        self.dist = max(size * 1.2, 0.5)
        self.yaw = 30.0
        self.pitch = 15.0


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class ViewerWindow(pyglet.window.Window):

    SIDEBAR_W = 200

    def __init__(self, start_file=None, **kw):
        super().__init__(
            width=1280, height=720, caption="B3D Viewer v2",
            resizable=True, vsync=False,
            config=pyglet.gl.Config(
                sample_buffers=1, samples=4,
                depth_size=24, double_buffer=True),
            **kw)

        self.mesh_shader = ShaderProgram(
            Shader(VERT_SKINNED, 'vertex'),
            Shader(FRAG_SKINNED, 'fragment'))
        self.line_shader = ShaderProgram(
            Shader(VERT_LINE, 'vertex'),
            Shader(FRAG_LINE, 'fragment'))

        self.camera = Camera()
        self.show_skeleton = False
        self.show_texture = True
        self.wireframe = False
        self.playing = True
        self.anim_time = 0.0
        self.cur_seq = 0
        self.scene = None

        self.model_files = sorted(
            f for f in os.listdir(NPC_DIR) if f.endswith('.b3d'))
        self.selected = -1
        self._scroll = 0

        self._fps_clock = pyglet.clock.Clock()
        self._fps_display = 0.0
        self._fps_timer = 0.0

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glClearColor(0.12, 0.12, 0.15, 1.0)

        if start_file:
            bn = os.path.basename(start_file)
            idx = next((i for i, f in enumerate(self.model_files) if f == bn),
                       None)
            if idx is None:
                idx = 0
                self.model_files.insert(0, bn)
                self._load(os.path.abspath(start_file), idx)
            else:
                self._load(os.path.join(NPC_DIR, self.model_files[idx]), idx)
        elif self.model_files:
            self._load(os.path.join(NPC_DIR, self.model_files[0]), 0)

        pyglet.clock.schedule_interval(self._tick, 1 / 60)

    # -- model loading -------------------------------------------------------

    def _load(self, path, idx):
        if self.scene:
            self.scene.delete()
            self.scene = None
        self.selected = idx
        self.anim_time = 0.0
        self.cur_seq = 0
        try:
            model = load_b3d(path)
            self.scene = Scene(model, self.mesh_shader, self.line_shader)
            self.camera.reset_to_model(model)
            name = os.path.basename(path)
            mn = model.mesh_node
            nv = len(mn['vertices']) if mn else 0
            nt = sum(len(f.indices) for f in mn.get('faces', [])) if mn else 0
            seqs = ', '.join(s.seq_name for s in model.sequences[:4])
            if len(model.sequences) > 4:
                seqs += f' (+{len(model.sequences) - 4})'
            print(f"Loaded: {name} | {nv} verts | {nt} tris | "
                  f"{model.n_bones} bones | seqs: {seqs or 'none'}")
        except Exception as e:
            print(f"Error loading {path}: {e}")
            traceback.print_exc()

    # -- animation -----------------------------------------------------------

    def _tick(self, dt):
        if self.playing and self.scene:
            self.anim_time += dt
        self._fps_timer += dt
        if self._fps_timer >= 0.5:
            self._fps_display = 1.0 / max(dt, 1e-6)
            self._fps_timer = 0.0

    def _current_frame(self):
        if not self.scene:
            return None
        m = self.scene.model
        seqs = m.sequences
        if not seqs:
            return None
        seq = seqs[self.cur_seq % len(seqs)]
        first, last = seq.seq_first, seq.seq_last
        length = max(last - first, 1)
        fps = max(m.fps, 1.0)
        return first + (self.anim_time * fps) % length

    # -- drawing -------------------------------------------------------------

    def on_draw(self):
        try:
            self._draw()
        except Exception:
            traceback.print_exc()

    def _draw(self):
        self.clear()
        W, H = self.width, self.height
        SW = self.SIDEBAR_W
        vw = W - SW

        # 3D viewport
        glViewport(SW, 0, vw, H)
        glEnable(GL_DEPTH_TEST)
        if self.scene:
            aspect = vw / max(H, 1)
            mvp = self.camera.view_proj(aspect)
            frame = self._current_frame()
            self.scene.draw(mvp, frame,
                            self.show_texture, self.show_skeleton,
                            self.wireframe)

        # UI
        glViewport(0, 0, W, H)
        glDisable(GL_DEPTH_TEST)
        self._draw_sidebar(SW, H)
        self._draw_hud(SW, W, H)

    def _draw_sidebar(self, sw, h):
        self._quad(0, 0, sw, h, (0.08, 0.08, 0.10, 1.0))
        self._quad(sw - 1, 0, 1, h, (0.3, 0.3, 0.3, 1.0))

        self._label("B3D Models", 8, h - 24, 12, (200, 220, 255, 255))
        self._label(f"{len(self.model_files)} files", 8, h - 42, 9,
                    (120, 120, 140, 220))

        item_h = 22
        top = h - 55
        vis = top // item_h

        for i in range(vis):
            idx = self._scroll + i
            if idx >= len(self.model_files):
                break
            y = top - i * item_h
            name = self.model_files[idx]
            short = name[:-4] if name.endswith('.b3d') else name
            sel = idx == self.selected
            if sel:
                self._quad(0, y - 2, sw - 1, item_h,
                           (0.18, 0.38, 0.60, 1.0))
            col = (255, 220, 100, 255) if sel else (210, 210, 225, 230)
            self._label(short, 8, y, 10, col)

    def _draw_hud(self, sw, W, H):
        m = self.scene.model if self.scene else None
        lines = []
        if m:
            lines.append(f"Model: {os.path.basename(m.filepath)}")
            mn = m.mesh_node
            if mn:
                nv = len(mn.get('vertices', []))
                nt = sum(len(f.indices) for f in mn.get('faces', []))
                lines.append(f"Verts: {nv:,}  Tris: {nt:,}")
            lines.append(f"Bones: {m.n_bones}")
            seqs = m.sequences
            if seqs:
                seq = seqs[self.cur_seq % len(seqs)]
                lines.append(
                    f"Anim [{self.cur_seq+1}/{len(seqs)}]: {seq.seq_name}")
                lines.append(
                    f"Frames: {seq.seq_first}-{seq.seq_last}  fps:{m.fps:.0f}")
                cf = self._current_frame()
                if cf is not None:
                    lines.append(f"Frame: {cf:.1f}")
            else:
                lines.append("No animations")

        lines.append("")
        lines.append(f"FPS: {self._fps_display:.0f}")
        lines.append(f"[T] Texture: {'on' if self.show_texture else 'off'}")
        lines.append(f"[S] Skeleton: {'on' if self.show_skeleton else 'off'}")
        lines.append(f"[W] Wire: {'on' if self.wireframe else 'off'}")
        lines.append(f"[Space] {'Playing' if self.playing else 'Paused'}")
        lines += ["", "[Left/Right] Prev/Next anim", "[R] Reset camera",
                  "[LMB] Orbit  [RMB] Pan  [Wheel] Zoom"]

        x, y = sw + 10, H - 15
        for line in lines:
            if not line:
                y -= 6
                continue
            self._label(line, x, y, 10, (220, 220, 230, 220))
            y -= 17

    # -- helpers for UI drawing ----------------------------------------------

    def _label(self, text, x, y, size, color):
        lbl = pyglet.text.Label(
            text, font_name='Segoe UI', font_size=size,
            x=x, y=y, color=color,
            anchor_x='left', anchor_y='bottom')
        lbl.draw()

    def _ensure_quad_buf(self):
        """Lazily create a reusable VAO/VBO for quad drawing."""
        if hasattr(self, '_quad_vao'):
            return
        self._quad_vao = GLuint()
        self._quad_vbo = GLuint()
        glGenVertexArrays(1, self._quad_vao)
        glGenBuffers(1, self._quad_vbo)
        glBindVertexArray(self._quad_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._quad_vbo)
        glBufferData(GL_ARRAY_BUFFER, 48, None, GL_STREAM_DRAW)  # 4 verts * 3 floats * 4 bytes
        ploc = glGetAttribLocation(self.line_shader.id, b'position')
        if ploc >= 0:
            glEnableVertexAttribArray(ploc)
            glVertexAttribPointer(ploc, 3, GL_FLOAT, GL_FALSE, 12, None)
        glBindVertexArray(0)
        # cache uniform locations for line shader
        self._quad_u_mvp = glGetUniformLocation(self.line_shader.id, b'u_mvp')
        self._quad_u_color = glGetUniformLocation(self.line_shader.id, b'u_color')

    def _quad(self, x, y, w, h, color):
        self._ensure_quad_buf()
        r, g, b, a = color
        self.line_shader.use()
        ortho = self._ortho()
        glUniformMatrix4fv(self._quad_u_mvp, 1, GL_TRUE,
                           ortho.ctypes.data_as(ctypes.POINTER(GLfloat)))
        glUniform4f(self._quad_u_color, r, g, b, a)

        verts = np.array([x, y, 0, x+w, y, 0, x+w, y+h, 0, x, y+h, 0],
                         dtype=np.float32)
        glBindBuffer(GL_ARRAY_BUFFER, self._quad_vbo)
        glBufferSubData(GL_ARRAY_BUFFER, 0, verts.nbytes,
                        verts.ctypes.data_as(ctypes.c_void_p))
        glBindVertexArray(self._quad_vao)
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4)
        glBindVertexArray(0)

    def _ortho(self):
        W, H = float(self.width), float(self.height)
        return np.array([
            [2/W, 0,   0, -1],
            [0,   2/H, 0, -1],
            [0,   0,  -1,  0],
            [0,   0,   0,  1],
        ], dtype=np.float32)

    # -- input ---------------------------------------------------------------

    def on_mouse_press(self, x, y, button, mods):
        if x < self.SIDEBAR_W:
            item_h = 22
            top = self.height - 55
            if y <= top:
                idx = self._scroll + int((top - y) // item_h)
                if 0 <= idx < len(self.model_files):
                    fp = os.path.join(NPC_DIR, self.model_files[idx])
                    self._load(fp, idx)

    def on_mouse_drag(self, x, y, dx, dy, buttons, mods):
        if x < self.SIDEBAR_W:
            return
        if buttons & pyglet.window.mouse.LEFT:
            self.camera.orbit(-dx * 0.5, -dy * 0.5)
        elif buttons & pyglet.window.mouse.RIGHT:
            self.camera.pan(-dx, -dy)

    def on_mouse_scroll(self, x, y, sx, sy):
        if x < self.SIDEBAR_W:
            self._scroll = max(0, self._scroll - int(sy))
            return
        self.camera.zoom(sy)

    def on_key_press(self, symbol, mods):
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
            self._change_seq(-1)
        elif symbol == key.RIGHT:
            self._change_seq(1)

    def _change_seq(self, d):
        if self.scene and self.scene.model.sequences:
            n = len(self.scene.model.sequences)
            self.cur_seq = (self.cur_seq + d) % n
            self.anim_time = 0.0

    def on_resize(self, w, h):
        glViewport(0, 0, w, h)

    def on_close(self):
        if self.scene:
            self.scene.delete()
        super().on_close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="B3D Viewer v2")
    parser.add_argument('file', nargs='?', help='B3D file to open')
    args = parser.parse_args()

    start = args.file
    if start and not os.path.isabs(start):
        if not os.path.isfile(start):
            start = os.path.join(NPC_DIR, start)

    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'viewer.log')
    log = open(log_path, 'w', encoding='utf-8', buffering=1)
    sys.stderr = log
    sys.stdout = log

    try:
        ViewerWindow(start_file=start)
        pyglet.app.run()
    except Exception:
        traceback.print_exc()
    finally:
        log.close()


if __name__ == '__main__':
    main()
