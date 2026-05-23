#!/usr/bin/env python3
"""
import_b3d v2 — Blender importer for .b3d files.

Geometry & armature based on joric's io_scene_b3d.
Animation (KEYS → fcurves) and SEQS → NLA added.
Rewritten armature/animation for Blender 4.4+/5.x layered Action API.
"""

import os
import bpy
import mathutils
from bpy_extras.image_utils import load_image

from .B3DParser import B3DTree, dotdict


# ---------------------------------------------------------------------------
# Coordinate conversion: B3D (Y-up, left-handed) → Blender (Z-up, right-handed)
# ---------------------------------------------------------------------------

def flip3(v):
    """(x, y, z) → (x, z, y)"""
    return (v[0], v[2], v[1])

def flip4(v):
    """Quaternion (w, x, y, z) → (w, x, z, y)"""
    return (v[0], v[1], v[3], v[2])

def flip_tri(tri):
    """Reverse winding: (a, b, c) → (a, c, b)"""
    return (tri[0], tri[2], tri[1])


def _node_local_matrix(node):
    """Build a 4x4 local transform matrix from a B3D node (in Blender space)."""
    loc = mathutils.Vector(flip3(node.position))
    rot = mathutils.Quaternion(flip4(node.rotation))
    scl = mathutils.Vector(flip3(node.scale))
    mat_loc = mathutils.Matrix.Translation(loc)
    mat_rot = rot.to_matrix().to_4x4()
    mat_scl = mathutils.Matrix.Diagonal((*scl, 1.0))
    return mat_loc @ mat_rot @ mat_scl


# ---------------------------------------------------------------------------
# Global state for one import
# ---------------------------------------------------------------------------

ctx = None
material_mapping = {}
weighting = {}
_anim_data = {}          # node_name → list of key dicts
_rest_pose = {}          # node_name → (position, rotation, scale) from NODE
_import_animation = True
_import_seqs_as_nla = True
_sequences = []
_fps = 20.0
_total_frames = 0


# ---------------------------------------------------------------------------
# Mesh import
# ---------------------------------------------------------------------------

def import_mesh(node):
    mesh = bpy.data.meshes.new(node.name)

    faces = []
    face_brush = []
    for face in node.faces:
        for tri in face.indices:
            faces.append(flip_tri(tri))
            face_brush.append(face.brush_id)

    verts = [flip3(v) for v in node.vertices]
    mesh.from_pydata(verts, [], faces)

    if node.get('normals') and len(node.normals) == len(node.vertices):
        flat = []
        for n in node.normals:
            flat.extend(flip3(n))
        mesh.vertices.foreach_set('normal', flat)

    ob = bpy.data.objects.new(node.name, mesh)

    # UV
    bpymesh = ob.data
    raw_uvs = node.get('uvs', [])
    if raw_uvs and len(raw_uvs) == len(node.vertices):
        uvs = [(uv[0], 1.0 - uv[1]) if len(uv) >= 2 else (0, 0)
               for uv in raw_uvs]
    else:
        uvs = [(0, 0)] * len(node.vertices)

    uvlist = []
    for poly in bpymesh.polygons:
        for vidx in poly.vertices:
            uvlist.extend(uvs[vidx])
    uv_layer = bpymesh.uv_layers.new()
    uv_layer.data.foreach_set('uv', uvlist)

    for key in sorted(material_mapping.keys()):
        mat_name = material_mapping[key]
        ob.data.materials.append(bpy.data.materials[mat_name])

    for i, bid in enumerate(face_brush):
        if 0 <= bid < len(ob.data.materials):
            ob.data.polygons[i].material_index = bid

    return ob


# ---------------------------------------------------------------------------
# Collect skeleton data from parsed node tree (no Blender objects yet)
# ---------------------------------------------------------------------------

def _collect_skeleton(node, parent_name=None, bone_list=None, is_under_mesh=False):
    """Walk the parsed node tree and collect bone info.
    
    Returns list of dicts: {name, parent_name, position, rotation, scale, weights, keys}
    A node is a "bone" if it has 'bones' (vertex weights) OR is a descendant
    of such a node under a mesh.
    """
    if bone_list is None:
        bone_list = []

    has_mesh = bool(node.get('vertices') and node.get('faces'))
    has_bones = node.get('bones') is not None

    if has_mesh:
        # This is the mesh node; its children may be bones
        for child in node.get('nodes', []):
            _collect_skeleton(child, parent_name=None, bone_list=bone_list,
                              is_under_mesh=True)
        return bone_list

    if is_under_mesh:
        # Every node under the mesh becomes a bone
        bone_info = {
            'name': node.name,
            'parent_name': parent_name,
            'position': node.position,
            'rotation': node.rotation,
            'scale': node.scale,
        }
        if has_bones:
            bone_info['weights'] = node.bones
        else:
            bone_info['weights'] = []
        if node.get('keys'):
            bone_info['keys'] = node['keys']
        bone_list.append(bone_info)

        for child in node.get('nodes', []):
            _collect_skeleton(child, parent_name=node.name,
                              bone_list=bone_list, is_under_mesh=True)
    else:
        # Not under mesh yet, keep searching
        for child in node.get('nodes', []):
            _collect_skeleton(child, parent_name=parent_name,
                              bone_list=bone_list, is_under_mesh=False)

    return bone_list


def _find_mesh_node(node):
    """Find the first mesh node in the tree."""
    if node.get('vertices') and node.get('faces'):
        return node
    for child in node.get('nodes', []):
        result = _find_mesh_node(child)
        if result:
            return result
    return None


# ---------------------------------------------------------------------------
# Build armature from collected skeleton data
# ---------------------------------------------------------------------------

def _build_armature(mesh_ob, bone_list):
    """Create armature with proper rest pose from bone_list."""
    if not bone_list:
        return None

    arm_data = bpy.data.armatures.new('armature')
    arm_obj = bpy.data.objects.new('armature', arm_data)
    ctx.scene.collection.objects.link(arm_obj)

    arm_obj.show_in_front = True
    arm_obj.data.display_type = 'OCTAHEDRAL'

    # Compute world matrices for each bone
    bone_world = {}  # name → 4x4 world matrix
    bone_local = {}  # name → local matrix (for rest pose)
    bone_map = {b['name']: b for b in bone_list}

    for b in bone_list:
        loc = mathutils.Vector(flip3(b['position']))
        rot = mathutils.Quaternion(flip4(b['rotation']))
        scl = mathutils.Vector(flip3(b['scale']))
        mat_loc = mathutils.Matrix.Translation(loc)
        mat_rot = rot.to_matrix().to_4x4()
        mat_scl = mathutils.Matrix.Diagonal((*scl, 1.0))
        local_mat = mat_loc @ mat_rot @ mat_scl
        bone_local[b['name']] = local_mat

        if b['parent_name'] and b['parent_name'] in bone_world:
            bone_world[b['name']] = bone_world[b['parent_name']] @ local_mat
        else:
            bone_world[b['name']] = local_mat

    # Create edit bones
    for i in bpy.context.selected_objects:
        i.select_set(state=False)
    arm_obj.select_set(state=True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT', toggle=False)

    BONE_LEN = 0.1
    edit_bones = {}
    for b in bone_list:
        ebone = arm_obj.data.edit_bones.new(b['name'])
        world_mat = bone_world[b['name']]
        head = world_mat.to_translation()
        # tail along local Y (Blender bone axis)
        tail_dir = world_mat.to_3x3() @ mathutils.Vector((0, BONE_LEN, 0))
        ebone.head = head
        ebone.tail = head + tail_dir
        if b['parent_name'] and b['parent_name'] in edit_bones:
            ebone.parent = edit_bones[b['parent_name']]
            ebone.use_connect = False
        edit_bones[b['name']] = ebone

    bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    # Parent armature to mesh
    arm_obj.parent = mesh_ob

    # Armature modifier
    mod = mesh_ob.modifiers.new(type="ARMATURE", name="armature")
    mod.object = arm_obj

    # Vertex groups
    for b in bone_list:
        if b['weights']:
            group = mesh_ob.vertex_groups.new(name=b['name'])
            for vert_id, weight in b['weights']:
                group.add([vert_id], weight, 'REPLACE')

    mesh_ob.data.update()

    # Collect anim data and rest pose
    for b in bone_list:
        if b.get('keys'):
            _anim_data[b['name']] = b['keys']
        _rest_pose[b['name']] = (b['position'], b['rotation'], b['scale'])

    print(f"[B3D] Armature bones: {len(arm_obj.data.bones)}")

    return arm_obj


# ---------------------------------------------------------------------------
# Animation import
# ---------------------------------------------------------------------------

def _import_armature_animation(arm_obj):
    """Create Actions with fcurves from keyframe data."""
    if _import_seqs_as_nla and _sequences:
        _import_animation_nla(arm_obj)
    else:
        _import_animation_single(arm_obj)


def _import_animation_single(arm_obj):
    """Import all keyframes as one Action."""
    action = bpy.data.actions.new('b3d_action')
    action.use_fake_user = True

    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    bpy.context.scene.render.fps = int(max(_fps, 1))
    bpy.context.scene.render.fps_base = 1
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = max(_total_frames - 1, 1)

    _bake_keys_to_action(arm_obj, action, frame_offset=0)


def _import_animation_nla(arm_obj):
    """Create one Action per SEQS, push each to an NLA track."""
    arm_obj.animation_data_create()

    bpy.context.scene.render.fps = int(max(_fps, 1))
    bpy.context.scene.render.fps_base = 1

    for seq in _sequences:
        sname = seq.seq_name
        first = seq.seq_first
        last = seq.seq_last

        action = bpy.data.actions.new(sname)
        action.use_fake_user = True

        # fcurve_ensure_for_datablock requires the action to be assigned
        arm_obj.animation_data.action = action

        _bake_keys_to_action(arm_obj, action,
                             frame_offset=-first,
                             frame_min=first, frame_max=last)

        # un-assign before pushing to NLA
        arm_obj.animation_data.action = None

        # push to NLA track
        track = arm_obj.animation_data.nla_tracks.new()
        track.name = sname
        strip = track.strips.new(sname, start=first, action=action)
        strip.frame_start = first
        strip.frame_end = last
        strip.action_frame_start = 0
        strip.action_frame_end = last - first

    # set first sequence as active
    if _sequences:
        bpy.context.scene.frame_start = _sequences[0].seq_first
        bpy.context.scene.frame_end = _sequences[0].seq_last


def _get_fcurve(action, arm_obj, data_path, index, group_name):
    """Get or create an FCurve, compatible with both legacy and layered Action API."""
    if hasattr(action, 'fcurve_ensure_for_datablock'):
        return action.fcurve_ensure_for_datablock(
            arm_obj, data_path, index=index, group_name=group_name)
    fc = action.fcurves.new(data_path=data_path, index=index)
    if hasattr(action, 'groups'):
        grp = action.groups.get(group_name)
        if grp is None:
            grp = action.groups.new(name=group_name)
        fc.group = grp
    return fc


def _bake_keys_to_action(arm_obj, action, frame_offset=0,
                         frame_min=None, frame_max=None):
    """Write keyframes from _anim_data into an Action's fcurves.
    
    Edit bones are placed at world-space positions computed from the B3D rest
    pose hierarchy. Blender's pose bone transforms are deltas on top of this
    rest pose. So we need:
        pose_loc = key_loc - rest_loc
        pose_rot = rest_rot.inverted() @ key_rot
        pose_scl = key_scl / rest_scl
    """
    matched = 0
    for bone in arm_obj.pose.bones:
        keys = _anim_data.get(bone.name, [])
        if not keys:
            continue

        if frame_min is not None:
            keys = [k for k in keys
                    if frame_min <= k.frame <= (frame_max or 999999)]

        if not keys:
            continue

        # Rest pose (in B3D space, before flip)
        rest = _rest_pose.get(bone.name)
        if rest:
            rest_pos, rest_rot_raw, rest_scl = rest
            rest_rot_q = mathutils.Quaternion(flip4(rest_rot_raw))
            rest_rot_inv = rest_rot_q.inverted()
            rest_loc = mathutils.Vector(flip3(rest_pos))
            rest_scale = mathutils.Vector(flip3(rest_scl))
        else:
            rest_rot_inv = mathutils.Quaternion((1, 0, 0, 0))
            rest_loc = mathutils.Vector((0, 0, 0))
            rest_scale = mathutils.Vector((1, 1, 1))

        dp_loc = f'pose.bones["{bone.name}"].location'
        dp_rot = f'pose.bones["{bone.name}"].rotation_quaternion'
        dp_scl = f'pose.bones["{bone.name}"].scale'

        has_pos = any(k.get('position') for k in keys)
        has_rot = any(k.get('rotation') for k in keys)
        has_scl = any(k.get('scale') for k in keys)

        if has_pos:
            curves_loc = [_get_fcurve(action, arm_obj, dp_loc, i, bone.name)
                          for i in range(3)]
        if has_rot:
            curves_rot = [_get_fcurve(action, arm_obj, dp_rot, i, bone.name)
                          for i in range(4)]
        if has_scl:
            curves_scl = [_get_fcurve(action, arm_obj, dp_scl, i, bone.name)
                          for i in range(3)]

        matched += 1
        for k in keys:
            fr = k.frame + frame_offset

            if k.get('position') and has_pos:
                key_loc = mathutils.Vector(flip3(k.position))
                delta_loc = key_loc - rest_loc
                for i in range(3):
                    curves_loc[i].keyframe_points.insert(fr, delta_loc[i])

            if k.get('rotation') and has_rot:
                key_rot = mathutils.Quaternion(flip4(k.rotation))
                delta_rot = rest_rot_inv @ key_rot
                for i in range(4):
                    curves_rot[i].keyframe_points.insert(fr, delta_rot[i])

            if k.get('scale') and has_scl:
                key_scl = mathutils.Vector(flip3(k.scale))
                delta_scl = mathutils.Vector((
                    key_scl.x / rest_scale.x if rest_scale.x else 1,
                    key_scl.y / rest_scale.y if rest_scale.y else 1,
                    key_scl.z / rest_scale.z if rest_scale.z else 1,
                ))
                for i in range(3):
                    curves_scl[i].keyframe_points.insert(fr, delta_scl[i])

    print(f"[B3D] _bake_keys_to_action: {matched} bones matched, "
          f"action={action.name}")


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def load(operator, context, filepath="",
         use_image_search=True,
         import_animation=True,
         import_seqs_as_nla=True):

    global ctx, material_mapping, weighting
    global _anim_data, _rest_pose
    global _import_animation, _import_seqs_as_nla
    global _sequences, _fps, _total_frames

    ctx = context
    material_mapping = {}
    weighting = {}
    _anim_data = {}
    _rest_pose = {}
    _import_animation = import_animation
    _import_seqs_as_nla = import_seqs_as_nla

    # parse
    data = B3DTree().parse(filepath)

    _sequences = data.get('sequences', [])
    _fps = data.get('fps', 20.0) or 20.0
    _total_frames = data.get('frames', 0) or 0

    # load images
    dirname = os.path.dirname(filepath)
    images = {}
    for i, texture in enumerate(data.get('textures', [])):
        tname = os.path.basename(texture.get('name', ''))
        if tname:
            img = load_image(tname, dirname,
                             check_existing=True, place_holder=False,
                             recursive=use_image_search)
            if img:
                images[i] = (tname, img)

    # create materials
    material_mapping = {}
    for i, mat in enumerate(data.get('materials', [])):
        material = bpy.data.materials.new(mat.name)
        material_mapping[i] = material.name
        material.diffuse_color = mat.rgba
        if mat.rgba[3] < 1.0 and hasattr(material, 'blend_method'):
            material.blend_method = 'BLEND'

        tid = mat.tids[0] if mat.get('tids') and len(mat.tids) else -1
        if tid in images:
            tname, image = images[tid]
            material.use_nodes = True
            bsdf = material.node_tree.nodes["Principled BSDF"]
            tex_node = material.node_tree.nodes.new('ShaderNodeTexImage')
            tex_node.image = image
            material.node_tree.links.new(
                bsdf.inputs['Base Color'], tex_node.outputs['Color'])

    # Find mesh node and create mesh object
    for root_node in data.get('nodes', []):
        mesh_node = _find_mesh_node(root_node)
        if mesh_node is None:
            continue

        mesh_ob = import_mesh(mesh_node)
        ctx.scene.collection.objects.link(mesh_ob)

        # Collect skeleton
        bone_list = _collect_skeleton(root_node)
        print(f"[B3D] Collected {len(bone_list)} bones")

        # Build armature
        arm_obj = _build_armature(mesh_ob, bone_list)

        # Import animation
        if arm_obj and _import_animation and _anim_data:
            print(f"[B3D] _anim_data keys: {len(_anim_data)}")
            print(f"[B3D] _sequences: {len(_sequences)}")
            _import_armature_animation(arm_obj)
            print("[B3D] Animation import done.")

    return {'FINISHED'}
