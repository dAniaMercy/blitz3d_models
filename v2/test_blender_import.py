"""
Run this in Blender's Scripting tab to test B3D import with diagnostics.
Open Blender > Scripting tab > Open this file > Run Script
"""
import sys
import os

# Add v2 to path
sys.path.insert(0, r'D:\proj\blitz3d_models')

from v2.B3DParser import B3DTree

filepath = r'D:\scp-server\cbmrserver\Server\GFX\NPCs\Chaos_m.b3d'
data = B3DTree().parse(filepath)

print("=" * 60)
print("B3D IMPORT DIAGNOSTICS")
print("=" * 60)
print(f"File: {filepath}")
print(f"Frames: {data.get('frames')}")
print(f"FPS: {data.get('fps')}")
print(f"Sequences: {len(data.get('sequences', []))}")

nodes = data.get('all_nodes', [])
keyed = [n for n in nodes if n.get('keys')]
bone_nodes = [n for n in nodes if n.get('bones') is not None]

print(f"Total nodes: {len(nodes)}")
print(f"Bone nodes: {len(bone_nodes)}")
print(f"Nodes with keys: {len(keyed)}")

if keyed:
    n = keyed[0]
    print(f"\nFirst keyed node: {n.name}")
    print(f"  Keys count: {len(n['keys'])}")
    print(f"  First key: {n['keys'][0]}")
    print(f"  Last key: {n['keys'][-1]}")

# Now try the actual import
print("\n--- Running import ---")
import bpy
from v2 import import_b3d

result = import_b3d.load(
    operator=None,
    context=bpy.context,
    filepath=filepath,
    use_image_search=True,
    import_animation=True,
    import_seqs_as_nla=True,
)
print(f"Import result: {result}")

# Check what was created
print("\n--- Post-import check ---")
for obj in bpy.data.objects:
    print(f"Object: {obj.name}, type={obj.type}")
    if obj.type == 'ARMATURE':
        print(f"  Bones: {len(obj.data.bones)}")
        ad = obj.animation_data
        if ad:
            print(f"  Animation data: YES")
            print(f"  Action: {ad.action}")
            print(f"  NLA tracks: {len(ad.nla_tracks)}")
            for t in ad.nla_tracks:
                print(f"    Track: {t.name}, strips: {len(t.strips)}")
                for s in t.strips:
                    print(f"      Strip: {s.name}, frames {s.frame_start}-{s.frame_end}")
                    if s.action:
                        print(f"      Action: {s.action.name}, fcurves: {len(s.action.fcurves)}")
        else:
            print(f"  Animation data: NONE!")

for action in bpy.data.actions:
    print(f"\nAction: {action.name}")
    print(f"  FCurves: {len(action.fcurves)}")
    if action.fcurves:
        fc = action.fcurves[0]
        print(f"  First fcurve: {fc.data_path}[{fc.array_index}], {len(fc.keyframe_points)} keys")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
