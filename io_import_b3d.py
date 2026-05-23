# SPDX-License-Identifier: GPL-2.0-or-later
# Blender B3D Importer — полный импорт Blitz3D .b3d файлов
# Поддерживает: геометрию, UV-развёртки, текстуры, материалы,
#               скелет (арматуру), веса костей, анимации (keyframes),
#               SEQS (именованные анимации → NLA треки)

bl_info = {
    "name": "Blitz3D B3D Format",
    "author": "Generated for blitz3d_models project",
    "version": (1, 3, 0),
    "blender": (3, 0, 0),
    "location": "File > Import > Blitz3D (.b3d)",
    "description": "Import Blitz3D B3D models with meshes, textures, skeleton and animations",
    "category": "Import-Export",
}

import bpy
import bmesh
import os
import struct
import math
from mathutils import Matrix, Vector, Quaternion
from bpy.props import StringProperty, BoolProperty, FloatProperty
from bpy_extras.io_utils import ImportHelper


# ---------------------------------------------------------------------------
# Binary reader helper
# ---------------------------------------------------------------------------

class Reader:
    """Thin wrapper around bytes for sequential reading."""

    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    @property
    def pos(self):
        return self._pos

    @pos.setter
    def pos(self, value):
        self._pos = value

    def remaining(self):
        return len(self._data) - self._pos

    def read(self, n: int) -> bytes:
        chunk = self._data[self._pos:self._pos + n]
        self._pos += n
        return chunk

    def u8(self) -> int:
        v, = struct.unpack_from("<B", self._data, self._pos)
        self._pos += 1
        return v

    def u16(self) -> int:
        v, = struct.unpack_from("<H", self._data, self._pos)
        self._pos += 2
        return v

    def i32(self) -> int:
        v, = struct.unpack_from("<i", self._data, self._pos)
        self._pos += 4
        return v

    def u32(self) -> int:
        v, = struct.unpack_from("<I", self._data, self._pos)
        self._pos += 4
        return v

    def f32(self) -> float:
        v, = struct.unpack_from("<f", self._data, self._pos)
        self._pos += 4
        return v

    def vec2(self):
        return (self.f32(), self.f32())

    def vec3(self):
        return (self.f32(), self.f32(), self.f32())

    def vec4(self):
        return (self.f32(), self.f32(), self.f32(), self.f32())

    def quat(self):
        # B3D quaternion order: w, x, y, z
        w = self.f32()
        x = self.f32()
        y = self.f32()
        z = self.f32()
        return Quaternion((w, x, y, z))

    def string(self) -> str:
        """Null-terminated string."""
        end = self._data.index(b'\x00', self._pos)
        s = self._data[self._pos:end].decode('latin-1', errors='replace')
        self._pos = end + 1
        return s

    def chunk_header(self):
        """Returns (tag: str, size: int, end_pos: int)."""
        tag = self.read(4).decode('ascii', errors='replace')
        size = self.u32()
        return tag, size, self._pos + size


# ---------------------------------------------------------------------------
# B3D chunk data structures
# ---------------------------------------------------------------------------

class B3DTexture:
    __slots__ = ('name', 'flags', 'blend', 'pos', 'scale', 'rot')

    def __init__(self):
        self.name = ""
        self.flags = 0
        self.blend = 0
        self.pos = (0.0, 0.0)
        self.scale = (1.0, 1.0)
        self.rot = 0.0


class B3DBrush:
    __slots__ = ('name', 'color', 'shininess', 'blend', 'fx', 'texture_ids')

    def __init__(self):
        self.name = ""
        self.color = (1.0, 1.0, 1.0, 1.0)  # RGBA
        self.shininess = 0.0
        self.blend = 1
        self.fx = 0
        self.texture_ids = []  # list of int indices into textures list


class B3DVertex:
    __slots__ = ('co', 'normal', 'argb', 'uvs')

    def __init__(self):
        self.co = (0.0, 0.0, 0.0)
        self.normal = (0.0, 0.0, 0.0)
        self.argb = (1.0, 1.0, 1.0, 1.0)
        self.uvs = []  # list of (u,v) per tex set


class B3DTriangle:
    __slots__ = ('v0', 'v1', 'v2', 'brush_id')

    def __init__(self, v0, v1, v2, brush_id):
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.brush_id = brush_id


class B3DBone:
    __slots__ = ('vertex_ids', 'weights')

    def __init__(self):
        self.vertex_ids = []
        self.weights = []


class B3DKeys:
    __slots__ = ('flags', 'frames', 'first_frame', 'last_frame')

    def __init__(self):
        self.flags = 0
        # frames: dict frame_int -> dict with 'pos','scale','rot'
        self.frames = {}
        self.first_frame = 0
        self.last_frame = 0


class B3DSequence:
    """Represents a SEQS chunk — a named animation sequence."""
    __slots__ = ('name', 'first', 'last')

    def __init__(self, name, first, last):
        self.name = name
        self.first = first
        self.last = last


class B3DNode:
    __slots__ = (
        'name', 'position', 'scale', 'rotation',
        'pivot',              # Vector — PIVO offset (usually zero)
        'mesh', 'keys_list', 'anim',
        'children', 'parent',
        'bone_index',            # index in parent armature's bone list
        'bl_bone_name',          # name of Blender bone
        '_bone_data',            # B3DBone if this node carries a BONE chunk
    )

    def __init__(self):
        self.name = ""
        self.position = Vector((0, 0, 0))
        self.scale = Vector((1, 1, 1))
        self.rotation = Quaternion((1, 0, 0, 0))
        self.pivot = Vector((0, 0, 0))
        self.mesh = None       # B3DMesh | None
        self.keys_list = []    # list of B3DKeys (one per animation sequence)
        self.anim = None       # dict | None
        self.children = []
        self.parent = None
        self.bone_index = -1
        self.bl_bone_name = ""
        self._bone_data = None  # set during parse if this NODE has a BONE chunk


class B3DMesh:
    __slots__ = ('brush_id', 'vertices', 'triangles', 'bones', 'tex_coord_sets', 'has_normals', 'has_color')

    def __init__(self):
        self.brush_id = -1
        self.vertices = []
        self.triangles = []
        self.bones = []          # list of (B3DNode, B3DBone) — wired up after full parse
        self.tex_coord_sets = 0
        self.has_normals = False
        self.has_color = False


# ---------------------------------------------------------------------------
# B3D parser
# ---------------------------------------------------------------------------

class B3DParser:

    def __init__(self, filepath: str):
        with open(filepath, 'rb') as f:
            self._raw = f.read()
        self.r = Reader(self._raw)
        self.textures = []    # list of B3DTexture
        self.brushes = []     # list of B3DBrush
        self.sequences = []   # list of B3DSequence (from SEQS chunks)
        self.root_nodes = []  # list of B3DNode (top-level)
        self._all_nodes = []  # flat list for indexing
        self._filepath = filepath

    def parse(self):
        r = self.r
        tag, size, end = r.chunk_header()
        if tag != "BB3D":
            raise ValueError(f"Not a B3D file (got '{tag}')")
        _version = r.i32()
        while r.pos < end:
            self._parse_top_chunk(end)
        # Post-process: wire BONE nodes to the nearest ancestor mesh
        for node in self._all_nodes:
            if node._bone_data is not None:
                mesh_node = self._find_ancestor_mesh(node)
                if mesh_node:
                    mesh_node.mesh.bones.append((node, node._bone_data))

    def _find_ancestor_mesh(self, node: 'B3DNode'):
        """Walk up the node tree to find the first ancestor that has a mesh."""
        cur = node.parent
        while cur is not None:
            if cur.mesh is not None:
                return cur
            cur = cur.parent
        return None

    def _parse_top_chunk(self, bb3d_end):
        r = self.r
        if r.pos >= bb3d_end:
            return
        tag, size, chunk_end = r.chunk_header()
        if tag == "TEXS":
            self._parse_TEXS(chunk_end)
        elif tag == "BRUS":
            self._parse_BRUS(chunk_end)
        elif tag == "NODE":
            node = self._parse_NODE(chunk_end, None)
            self.root_nodes.append(node)
        else:
            r.pos = chunk_end

    # ---- TEXS ----

    def _parse_TEXS(self, end):
        r = self.r
        while r.pos < end:
            tex = B3DTexture()
            tex.name = r.string()
            tex.flags = r.i32()
            tex.blend = r.i32()
            tex.pos = r.vec2()
            tex.scale = r.vec2()
            tex.rot = r.f32()
            self.textures.append(tex)

    # ---- BRUS ----

    def _parse_BRUS(self, end):
        r = self.r
        n_texs = r.i32()
        while r.pos < end:
            brush = B3DBrush()
            brush.name = r.string()
            brush.color = r.vec4()  # r,g,b,a
            brush.shininess = r.f32()
            brush.blend = r.i32()
            brush.fx = r.i32()
            brush.texture_ids = [r.i32() for _ in range(n_texs)]
            self.brushes.append(brush)

    # ---- NODE ----

    def _parse_NODE(self, end, parent_node):
        r = self.r
        node = B3DNode()
        node.parent = parent_node
        node.name = r.string()
        node.position = Vector(r.vec3())
        node.scale = Vector(r.vec3())
        node.rotation = r.quat()
        self._all_nodes.append(node)

        while r.pos < end:
            tag, size, chunk_end = r.chunk_header()
            if tag == "MESH":
                node.mesh = self._parse_MESH(chunk_end)
            elif tag == "BONE":
                node._bone_data = self._parse_BONE(chunk_end)
            elif tag == "KEYS":
                node.keys_list.append(self._parse_KEYS(chunk_end))
            elif tag == "ANIM":
                node.anim = self._parse_ANIM(chunk_end)
            elif tag == "SEQS":
                self.sequences.append(self._parse_SEQS(chunk_end))
            elif tag == "PIVO":
                node.pivot = self._parse_PIVO(chunk_end, size)
            elif tag == "NODE":
                child = self._parse_NODE(chunk_end, node)
                node.children.append(child)
            else:
                r.pos = chunk_end

        return node

    # ---- MESH ----

    def _parse_MESH(self, end):
        r = self.r
        mesh = B3DMesh()
        mesh.brush_id = r.i32()

        while r.pos < end:
            tag, size, chunk_end = r.chunk_header()
            if tag == "VRTS":
                self._parse_VRTS(mesh, chunk_end)
            elif tag == "TRIS":
                self._parse_TRIS(mesh, chunk_end)
            else:
                r.pos = chunk_end

        return mesh

    # ---- VRTS ----

    def _parse_VRTS(self, mesh: B3DMesh, end):
        r = self.r
        flags = r.i32()
        tex_coord_sets = r.i32()
        tex_coord_size = r.i32()
        mesh.tex_coord_sets = tex_coord_sets
        mesh.has_normals = bool(flags & 1)
        mesh.has_color = bool(flags & 2)

        while r.pos < end:
            v = B3DVertex()
            v.co = r.vec3()
            if mesh.has_normals:
                v.normal = r.vec3()
            if mesh.has_color:
                # ARGB as 4 floats
                v.argb = r.vec4()
            v.uvs = []
            for _ in range(tex_coord_sets):
                if tex_coord_size >= 2:
                    uv = (r.f32(), r.f32())
                    for _ in range(tex_coord_size - 2):
                        r.f32()
                else:
                    uv = (0.0, 0.0)
                v.uvs.append(uv)
            mesh.vertices.append(v)

    # ---- TRIS ----

    def _parse_TRIS(self, mesh: B3DMesh, end):
        r = self.r
        brush_id = r.i32()
        while r.pos < end:
            v0 = r.i32()
            v1 = r.i32()
            v2 = r.i32()
            mesh.triangles.append(B3DTriangle(v0, v1, v2, brush_id))

    # ---- BONE ----

    def _parse_BONE(self, end):
        r = self.r
        bone = B3DBone()
        while r.pos < end:
            vid = r.i32()
            w = r.f32()
            bone.vertex_ids.append(vid)
            bone.weights.append(w)
        return bone

    # ---- KEYS ----

    def _parse_KEYS(self, end):
        r = self.r
        keys = B3DKeys()
        keys.flags = r.i32()
        frame_list = []
        while r.pos < end:
            frame = r.i32()
            entry = {}
            if keys.flags & 1:
                entry['pos'] = Vector(r.vec3())
            if keys.flags & 2:
                entry['scale'] = Vector(r.vec3())
            if keys.flags & 4:
                entry['rot'] = r.quat()
            keys.frames[frame] = entry
            frame_list.append(frame)
        if frame_list:
            keys.first_frame = frame_list[0]
            keys.last_frame = frame_list[-1]
        return keys

    # ---- ANIM ----

    def _parse_ANIM(self, end):
        r = self.r
        flags = r.i32()
        frames = r.i32()
        fps = r.f32()
        return {'flags': flags, 'frames': frames, 'fps': fps}

    # ---- SEQS ----

    def _parse_SEQS(self, end):
        """SEQS chunk: null-terminated name, int32 first_frame, int32 last_frame."""
        r = self.r
        name = r.string()
        first = r.i32()
        last = r.i32()
        # skip any extra bytes
        r.pos = end
        return B3DSequence(name, first, last)

    # ---- PIVO ----

    def _parse_PIVO(self, end, size):
        """PIVO chunk: optional vec3 pivot offset. Often empty (size=0)."""
        r = self.r
        if size >= 12:
            pv = Vector(r.vec3())
            r.pos = end
            return pv
        r.pos = end
        return Vector((0, 0, 0))


# ---------------------------------------------------------------------------
# Blender builder — coordinate system conversion
# ---------------------------------------------------------------------------
#
# B3D uses right-handed Y-up (like OpenGL / DirectX with Y up).
# Blender uses right-handed Z-up.
#
# Position conversion:  (x, y, z)_b3d  →  (x, z, -y)_bl
# Quaternion conversion: the rotation axis lives in the same space as the
#   position, so axis components transform the same way:
#   (w, qx, qy, qz)_b3d  →  (w, qx, qz, -qy)_bl
#
# Scale conversion: scale.y and scale.z are swapped (same axis re-mapping).

def b3d_co(x, y, z):
    """Convert B3D position/vector to Blender coordinate."""
    return Vector((x, z, -y))


def b3d_normal(x, y, z):
    return Vector((x, z, -y))


def b3d_quat(q: Quaternion) -> Quaternion:
    """Convert B3D quaternion (w,x,y,z in Y-up) to Blender Z-up.

    The rotation axis components transform identically to positions:
    (x,y,z) → (x, z, -y).  w (scalar part) is unchanged.
    """
    w, qx, qy, qz = q.w, q.x, q.y, q.z
    return Quaternion((w, qx, qz, -qy))


def b3d_mat4(node: B3DNode) -> Matrix:
    """Local transform matrix for a node in Blender space."""
    T = Matrix.Translation(b3d_co(*node.position))
    R = b3d_quat(node.rotation).to_matrix().to_4x4()
    # Scale axes re-map: B3D y→Blender z, B3D z→Blender -y (magnitude only)
    sx, sy, sz = node.scale.x, node.scale.y, node.scale.z
    S = Matrix.Diagonal(Vector((sx, sz, sy, 1.0)))
    return T @ R @ S


class B3DBuilder:

    def __init__(self, parser: B3DParser, filepath: str,
                 import_textures: bool = True,
                 import_anim: bool = True,
                 global_scale: float = 1.0):
        self.parser = parser
        self.filepath = filepath
        self.basedir = os.path.dirname(filepath)
        self.import_textures = import_textures
        self.import_anim = import_anim
        self.global_scale = global_scale

        self._bl_materials = []   # per brush_id
        self._bl_images = {}      # name -> bpy.types.Image
        self._armature_obj = None
        self._armature_data = None
        self._bone_node_map = {}  # bl_bone_name -> B3DNode

    def build(self):
        context = bpy.context
        coll = context.collection

        # Build materials from brushes/textures
        self._build_materials()

        # Walk root nodes
        for root in self.parser.root_nodes:
            self._build_node_tree(root, coll, None)

        return {'FINISHED'}

    # ------------------------------------------------------------------ #
    # Materials                                                            #
    # ------------------------------------------------------------------ #

    def _load_image(self, name: str):
        if name in self._bl_images:
            return self._bl_images[name]
        candidates = [
            name,
            os.path.join(self.basedir, name),
            os.path.join(self.basedir, os.path.basename(name)),
        ]
        for path in candidates:
            if os.path.isfile(path):
                img = bpy.data.images.load(path, check_existing=True)
                self._bl_images[name] = img
                return img
        img = bpy.data.images.new(os.path.basename(name), 1, 1)
        img.filepath = name
        self._bl_images[name] = img
        return img

    def _build_materials(self):
        for brush in self.parser.brushes:
            mat = bpy.data.materials.new(name=brush.name or "B3D_Material")
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            links = mat.node_tree.links
            nodes.clear()

            out = nodes.new('ShaderNodeOutputMaterial')
            bsdf = nodes.new('ShaderNodeBsdfPrincipled')
            out.location = (400, 0)
            bsdf.location = (0, 0)
            links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

            r, g, b, a = brush.color
            bsdf.inputs['Base Color'].default_value = (r, g, b, 1.0)
            bsdf.inputs['Alpha'].default_value = a
            if a < 1.0:
                mat.blend_method = 'BLEND'

            shininess = max(0.0, min(brush.shininess, 128.0))
            roughness = 1.0 - (shininess / 128.0) ** 0.5
            bsdf.inputs['Roughness'].default_value = roughness

            if self.import_textures:
                tex_x = -400
                for slot, tid in enumerate(brush.texture_ids):
                    if tid < 0 or tid >= len(self.parser.textures):
                        continue
                    b3d_tex = self.parser.textures[tid]
                    if not b3d_tex.name:
                        continue
                    img = self._load_image(b3d_tex.name)
                    tex_node = nodes.new('ShaderNodeTexImage')
                    tex_node.image = img
                    tex_node.location = (tex_x, 300 - slot * 280)
                    uv_node = nodes.new('ShaderNodeUVMap')
                    uv_node.uv_map = f"UVMap{slot}" if slot > 0 else "UVMap"
                    uv_node.location = (tex_x - 200, 300 - slot * 280)
                    links.new(uv_node.outputs['UV'], tex_node.inputs['Vector'])
                    if slot == 0:
                        links.new(tex_node.outputs['Color'], bsdf.inputs['Base Color'])
                        links.new(tex_node.outputs['Alpha'], bsdf.inputs['Alpha'])

            self._bl_materials.append(mat)

    # ------------------------------------------------------------------ #
    # Node tree → Blender objects                                          #
    # ------------------------------------------------------------------ #

    def _build_node_tree(self, node: B3DNode, collection, parent_obj):
        """Recursively convert B3DNode tree to Blender objects."""

        mesh_nodes = []
        bone_nodes = []
        self._collect_nodes(node, mesh_nodes, bone_nodes)

        has_skeleton = len(bone_nodes) > 0

        arm_obj = None
        if has_skeleton:
            arm_obj = self._build_armature(node, bone_nodes, collection, parent_obj)

        for mn in mesh_nodes:
            self._build_mesh_object(mn, collection, arm_obj if has_skeleton else parent_obj, arm_obj)

        if not has_skeleton and not mesh_nodes and node.children:
            obj = self._make_empty(node, collection, parent_obj)
            for child in node.children:
                self._build_node_tree(child, collection, obj)
        elif not has_skeleton and not mesh_nodes:
            pass

    def _collect_nodes(self, node: B3DNode, mesh_nodes, bone_nodes):
        if node.mesh:
            mesh_nodes.append(node)
        if node.mesh and node.mesh.bones:
            bone_nodes.extend([bn for bn, _ in node.mesh.bones])
        for child in node.children:
            self._collect_nodes(child, mesh_nodes, bone_nodes)

    def _make_empty(self, node: B3DNode, collection, parent_obj):
        empty = bpy.data.objects.new(node.name or "Node", None)
        empty.empty_display_type = 'ARROWS'
        collection.objects.link(empty)
        mat = b3d_mat4(node)
        mat.translation *= self.global_scale
        empty.matrix_local = mat
        if parent_obj:
            empty.parent = parent_obj
        return empty

    # ------------------------------------------------------------------ #
    # Armature                                                             #
    # ------------------------------------------------------------------ #

    def _build_armature(self, root_node: B3DNode, bone_nodes, collection, parent_obj):
        arm_data = bpy.data.armatures.new(root_node.name + "_Armature")
        arm_data.display_type = 'STICK'
        arm_obj = bpy.data.objects.new(root_node.name + "_Armature", arm_data)
        collection.objects.link(arm_obj)
        if parent_obj:
            arm_obj.parent = parent_obj
        arm_obj.matrix_world = Matrix.Identity(4)

        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode='EDIT')

        self._create_edit_bones(root_node, arm_data, Matrix.Identity(4))

        bpy.ops.object.mode_set(mode='OBJECT')

        if self.import_anim:
            self._build_armature_animation(root_node, arm_obj)

        return arm_obj

    def _node_local_mat(self, node: B3DNode) -> Matrix:
        return b3d_mat4(node)

    def _create_edit_bones(self, node: B3DNode, arm_data, parent_world: Matrix):
        local_mat = self._node_local_mat(node)
        world_mat = parent_world @ local_mat

        bone_name = node.name or f"Bone_{len(arm_data.edit_bones)}"
        node.bl_bone_name = bone_name
        self._bone_node_map[bone_name] = node

        eb = arm_data.edit_bones.new(bone_name)

        head = world_mat.to_translation()

        # Default tail direction: along the bone's local Y axis in world space
        rot_mat = world_mat.to_3x3().normalized()
        bone_y_world = rot_mat @ Vector((0.0, 1.0, 0.0))
        bone_length = 0.1 * self.global_scale

        # Point bone toward first child if available
        # Use world_mat (current bone's world) to compute child world position
        if node.children:
            child_world_mat = world_mat @ self._node_local_mat(node.children[0])
            child_head = child_world_mat.to_translation()
            diff = child_head - head
            if diff.length > 1e-5:
                bone_y_world = diff.normalized()
                bone_length = diff.length

        tail = head + bone_y_world * max(bone_length, 0.001 * self.global_scale)

        eb.head = head
        eb.tail = tail

        if node.parent and node.parent.bl_bone_name in arm_data.edit_bones:
            eb.parent = arm_data.edit_bones[node.parent.bl_bone_name]
            eb.use_connect = False

        for child in node.children:
            self._create_edit_bones(child, arm_data, world_mat)

    # ------------------------------------------------------------------ #
    # Mesh                                                                 #
    # ------------------------------------------------------------------ #

    def _build_mesh_object(self, node: B3DNode, collection, parent_obj, arm_obj):
        b3d_mesh = node.mesh
        verts_b3d = b3d_mesh.vertices
        tris = b3d_mesh.triangles

        if not verts_b3d or not tris:
            return

        coords = [b3d_co(*v.co) * self.global_scale for v in verts_b3d]

        me = bpy.data.meshes.new(node.name or "Mesh")
        obj = bpy.data.objects.new(node.name or "Mesh", me)
        collection.objects.link(obj)

        if parent_obj:
            obj.parent = parent_obj

        obj.matrix_local = self._node_local_mat(node)

        brush_ids = sorted(set(t.brush_id for t in tris))
        brush_to_slot = {bid: i for i, bid in enumerate(brush_ids)}

        bm = bmesh.new()

        for co in coords:
            bm.verts.new(co)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()

        uv_layers = []
        for uv_idx in range(b3d_mesh.tex_coord_sets):
            name = "UVMap" if uv_idx == 0 else f"UVMap{uv_idx}"
            uv_layers.append(bm.loops.layers.uv.new(name))

        if b3d_mesh.has_color:
            vc_layer = bm.loops.layers.color.new("Col")
        else:
            vc_layer = None

        for tri in tris:
            try:
                face = bm.faces.new([
                    bm.verts[tri.v0],
                    bm.verts[tri.v1],
                    bm.verts[tri.v2],
                ])
            except ValueError:
                continue
            face.smooth = True
            slot = brush_to_slot.get(tri.brush_id, 0)
            face.material_index = slot

            for loop, vi in zip(face.loops, (tri.v0, tri.v1, tri.v2)):
                v = verts_b3d[vi]
                for uv_idx, uv_layer in enumerate(uv_layers):
                    if uv_idx < len(v.uvs):
                        u, vv = v.uvs[uv_idx]
                        loop[uv_layer].uv = (u, 1.0 - vv)  # B3D flips V
                if vc_layer:
                    a, r, g, b_ = v.argb  # B3D order: A,R,G,B
                    loop[vc_layer] = (r, g, b_, a)

        bm.to_mesh(me)
        bm.free()

        if b3d_mesh.has_normals:
            normals = [b3d_normal(*v.normal) for v in verts_b3d]
            if hasattr(me, 'normals_split_custom_set_from_vertices'):
                # Blender 3.x
                me.normals_split_custom_set_from_vertices(normals)
                if hasattr(me, 'use_auto_smooth'):
                    me.use_auto_smooth = True
            else:
                # Blender 4.1+ — use attributes
                attr = me.attributes.new("custom_normal", 'FLOAT_VECTOR', 'POINT')
                for i, n in enumerate(normals):
                    attr.data[i].vector = n

        for bid in brush_ids:
            if 0 <= bid < len(self._bl_materials):
                obj.data.materials.append(self._bl_materials[bid])
            else:
                default_mat = bpy.data.materials.new("B3D_Default")
                obj.data.materials.append(default_mat)

        if arm_obj and b3d_mesh.bones:
            mod = obj.modifiers.new("Armature", 'ARMATURE')
            mod.object = arm_obj
            for (bone_node, bone_data) in b3d_mesh.bones:
                vg_name = bone_node.bl_bone_name or bone_node.name
                if not vg_name:
                    continue
                vg = obj.vertex_groups.new(name=vg_name)
                for vid, w in zip(bone_data.vertex_ids, bone_data.weights):
                    vg.add([vid], w, 'REPLACE')

    # ------------------------------------------------------------------ #
    # Animation                                                            #
    # ------------------------------------------------------------------ #

    def _build_armature_animation(self, root_node: B3DNode, arm_obj):
        """Build one Blender action per SEQS sequence and push each to NLA."""
        anim_info = self._find_anim(root_node)
        fps = 24.0
        if anim_info:
            fps = max(1.0, anim_info.get('fps', 24.0))
        bpy.context.scene.render.fps = int(round(fps))

        arm_obj.animation_data_create()
        adata = arm_obj.animation_data

        sequences = self.parser.sequences
        if not sequences:
            # No SEQS defined — build a single action with all keyframes
            action = bpy.data.actions.new(name=arm_obj.name + "_Action")
            fcurve_source = self._setup_action(action, adata, arm_obj)
            self._insert_bone_keyframes_all(root_node, fcurve_source)
            self._finalize_fcurves(fcurve_source)
            return

        # Build one action per sequence
        actions_built = []
        for seq in sequences:
            aname = f"{arm_obj.name}_{seq.name}"
            action = bpy.data.actions.new(name=aname)
            # Set action frame range
            action.frame_range = (seq.first, seq.last)
            fcurve_source = self._setup_action_no_assign(action, arm_obj)
            self._insert_bone_keyframes_seq(root_node, fcurve_source, seq.first, seq.last)
            self._finalize_fcurves(fcurve_source)
            actions_built.append((seq, action))

        if not actions_built:
            return

        # Push all actions to NLA, leave the first one active
        first_seq, first_action = actions_built[0]
        self._assign_action(first_action, adata, arm_obj)

        # Create NLA tracks for all sequences
        for seq, action in actions_built:
            track = adata.nla_tracks.new()
            track.name = seq.name
            # Place strip at the sequence's own start frame
            strip = track.strips.new(action.name, int(seq.first), action)
            strip.action_frame_start = seq.first
            strip.action_frame_end = seq.last
            strip.frame_start = seq.first
            strip.frame_end = seq.last

        # Mute all NLA tracks by default (so pose editor works with base action)
        for track in adata.nla_tracks:
            track.mute = True

    def _setup_action_no_assign(self, action, arm_obj):
        """
        Prepare the action's channel container (layered or legacy) WITHOUT
        assigning it to animation_data yet. Returns the fcurve_source.
        """
        try:
            slot  = action.slots.new('OBJECT', arm_obj.name)
            layer = action.layers.new(name="Layer")
            strip = layer.strips.new(type='KEYFRAME')
            bag   = strip.channelbag(slot, ensure=True)
            # Store slot on action so we can assign later
            action['_slot_handle'] = slot.handle
            return bag
        except Exception:
            return action

    def _assign_action(self, action, adata, arm_obj):
        """Assign action to animation_data, handling both APIs."""
        adata.action = action
        # Layered API: also assign slot
        handle = action.get('_slot_handle')
        if handle is not None:
            try:
                adata.action_slot_handle = handle
            except Exception:
                try:
                    for slot in action.slots:
                        adata.action_slot = slot
                        break
                except Exception:
                    pass

    @staticmethod
    def _setup_action(action, adata, arm_obj):
        """
        Wire action to arm_obj.animation_data and return the fcurve container.
        Tries layered API first (Blender 4.4+ / 5.x), falls back to legacy.
        """
        try:
            slot  = action.slots.new('OBJECT', arm_obj.name)
            layer = action.layers.new(name="Layer")
            strip = layer.strips.new(type='KEYFRAME')
            bag   = strip.channelbag(slot, ensure=True)
            adata.action = action
            try:
                adata.action_slot = slot
            except Exception:
                try:
                    adata.action_slot_handle = slot.handle
                except Exception:
                    pass
            return bag
        except Exception:
            pass

        adata.action = action
        return action

    def _find_anim(self, node: B3DNode):
        if node.anim:
            return node.anim
        for child in node.children:
            a = self._find_anim(child)
            if a:
                return a
        return None

    def _insert_bone_keyframes_all(self, node: B3DNode, fcurve_source):
        """Insert ALL keyframes from all KEYS chunks (no sequence filtering)."""
        if node.bl_bone_name and node.keys_list:
            bone_name = node.bl_bone_name
            path_loc = f'pose.bones["{bone_name}"].location'
            path_rot = f'pose.bones["{bone_name}"].rotation_quaternion'
            path_sca = f'pose.bones["{bone_name}"].scale'
            for keys in node.keys_list:
                self._insert_keys_into_source(fcurve_source, keys, path_loc, path_rot, path_sca)
        for child in node.children:
            self._insert_bone_keyframes_all(child, fcurve_source)

    def _insert_bone_keyframes_seq(self, node: B3DNode, fcurve_source, seq_first, seq_last):
        """Insert only keyframes that belong to the given sequence range."""
        if node.bl_bone_name and node.keys_list:
            bone_name = node.bl_bone_name
            path_loc = f'pose.bones["{bone_name}"].location'
            path_rot = f'pose.bones["{bone_name}"].rotation_quaternion'
            path_sca = f'pose.bones["{bone_name}"].scale'
            for keys in node.keys_list:
                # Match KEYS chunk to sequence by frame range overlap
                if keys.first_frame > seq_last or keys.last_frame < seq_first:
                    continue
                self._insert_keys_into_source(fcurve_source, keys, path_loc, path_rot, path_sca,
                                               frame_min=seq_first, frame_max=seq_last)
        for child in node.children:
            self._insert_bone_keyframes_seq(child, fcurve_source, seq_first, seq_last)

    def _insert_keys_into_source(self, fcurve_source, keys: B3DKeys,
                                  path_loc, path_rot, path_sca,
                                  frame_min=None, frame_max=None):
        """Write keyframe_points into fcurves. Optionally filter by frame range."""
        for frame_int, data in sorted(keys.frames.items()):
            if frame_min is not None and frame_int < frame_min:
                continue
            if frame_max is not None and frame_int > frame_max:
                continue
            frame_f = float(frame_int)

            if 'pos' in data:
                pos_bl = b3d_co(*data['pos']) * self.global_scale
                for i, val in enumerate(pos_bl):
                    fc = self._get_or_create_fcurve(fcurve_source, path_loc, i)
                    fc.keyframe_points.insert(frame_f, val, options={'FAST'})

            if 'rot' in data:
                q_bl = b3d_quat(data['rot'])
                for i, val in enumerate(q_bl):  # w,x,y,z
                    fc = self._get_or_create_fcurve(fcurve_source, path_rot, i)
                    fc.keyframe_points.insert(frame_f, val, options={'FAST'})

            if 'scale' in data:
                sx, sy, sz = data['scale']
                sc_bl = Vector((sx, sz, sy))  # Y↔Z swap
                for i, val in enumerate(sc_bl):
                    fc = self._get_or_create_fcurve(fcurve_source, path_sca, i)
                    fc.keyframe_points.insert(frame_f, val, options={'FAST'})

    @staticmethod
    def _finalize_fcurves(fcurve_source):
        """Set LINEAR interpolation and call update() on every fcurve."""
        for fc in fcurve_source.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()

    @staticmethod
    def _get_or_create_fcurve(fcurve_source, data_path, index):
        """Works on both action.fcurves (legacy) and channelbag.fcurves (layered)."""
        for fc in fcurve_source.fcurves:
            if fc.data_path == data_path and fc.array_index == index:
                return fc
        return fcurve_source.fcurves.new(data_path=data_path, index=index)


# ---------------------------------------------------------------------------
# Blender Operator
# ---------------------------------------------------------------------------

class ImportB3D(bpy.types.Operator, ImportHelper):
    """Import a Blitz3D B3D model file"""
    bl_idname = "import_scene.b3d"
    bl_label = "Import B3D"
    bl_options = {'PRESET', 'UNDO'}

    filename_ext = ".b3d"
    filter_glob: StringProperty(default="*.b3d", options={'HIDDEN'})

    import_textures: BoolProperty(
        name="Import Textures",
        description="Load and assign textures referenced in the file",
        default=True,
    )
    import_anim: BoolProperty(
        name="Import Animations",
        description="Import keyframe animation data",
        default=True,
    )
    global_scale: FloatProperty(
        name="Scale",
        description="Global scale factor applied to the imported model",
        min=0.001, max=1000.0,
        default=1.0,
    )

    def execute(self, context):
        filepath = self.filepath
        try:
            parser = B3DParser(filepath)
            parser.parse()
        except Exception as e:
            self.report({'ERROR'}, f"Failed to parse B3D file: {e}")
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}

        try:
            builder = B3DBuilder(
                parser, filepath,
                import_textures=self.import_textures,
                import_anim=self.import_anim,
                global_scale=self.global_scale,
            )
            result = builder.build()
        except Exception as e:
            self.report({'ERROR'}, f"Failed to build Blender objects: {e}")
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}

        n_seqs = len(parser.sequences)
        seq_info = f", {n_seqs} animation sequences" if n_seqs else ""
        self.report({'INFO'}, f"B3D import finished: {os.path.basename(filepath)}{seq_info}")
        return result


# ---------------------------------------------------------------------------
# Menu integration
# ---------------------------------------------------------------------------

def menu_func_import(self, context):
    self.layout.operator(ImportB3D.bl_idname, text="Blitz3D (.b3d)")


# ---------------------------------------------------------------------------
# Register / Unregister
# ---------------------------------------------------------------------------

def register():
    bpy.utils.register_class(ImportB3D)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)


def unregister():
    bpy.utils.unregister_class(ImportB3D)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)


if __name__ == "__main__":
    register()
