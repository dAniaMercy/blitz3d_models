"""
io_import_b3d v2 — Blender plugin for importing Blitz3D .b3d files.

Based on joric's io_scene_b3d, extended with:
  - Full skeletal animation import (keyframes → Blender Actions)
  - SEQS → NLA tracks (named sub-animations)
  - Per-material textures with Principled BSDF nodes
  - Robust handling of all 50 SCP:CB NPC models

Install:  Edit > Preferences > Add-ons > Install > select this folder (v2)
          or zip the v2 folder and install the .zip

Original geometry/armature code: joric (https://github.com/joric/io_scene_b3d)
Animation/SEQS extensions: Devin / Cognition
"""

bl_info = {
    "name": "Import Blitz3D (.b3d) v2",
    "author": "joric, Devin/Cognition",
    "version": (2, 0, 0),
    "blender": (3, 0, 0),
    "location": "File > Import > Blitz3D (.b3d)",
    "description": "Import Blitz3D .b3d files with animation & SEQS",
    "category": "Import-Export",
}

import bpy
from bpy.props import StringProperty, BoolProperty, FloatProperty
from bpy_extras.io_utils import ImportHelper


class ImportB3D(bpy.types.Operator, ImportHelper):
    """Import a Blitz3D .b3d file"""
    bl_idname = "import_scene.b3d_v2"
    bl_label = "Import B3D v2"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".b3d"
    filter_glob: StringProperty(default="*.b3d", options={'HIDDEN'})

    use_image_search: BoolProperty(
        name="Image Search",
        description="Search subdirectories for textures",
        default=True)

    import_animation: BoolProperty(
        name="Import Animation",
        description="Import skeletal animation keyframes",
        default=True)

    import_seqs_as_nla: BoolProperty(
        name="SEQS → NLA Tracks",
        description="Create separate NLA tracks for each SEQS sequence",
        default=True)

    def execute(self, context):
        from . import import_b3d
        return import_b3d.load(self, context,
                               filepath=self.filepath,
                               use_image_search=self.use_image_search,
                               import_animation=self.import_animation,
                               import_seqs_as_nla=self.import_seqs_as_nla)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "use_image_search")
        layout.prop(self, "import_animation")
        layout.prop(self, "import_seqs_as_nla")


def menu_func_import(self, context):
    self.layout.operator(ImportB3D.bl_idname, text="Blitz3D (.b3d) v2")


def register():
    bpy.utils.register_class(ImportB3D)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    bpy.utils.unregister_class(ImportB3D)


if __name__ == "__main__":
    register()
