"""
Диагностический скрипт — запустить в Blender через Scripting вкладку.
Покажет точно какой Action API доступен в этой версии Blender.
"""
import bpy

print("\n" + "="*60)
print(f"Blender version: {bpy.app.version_string}")
print("="*60)

# Создаём тестовый action
a = bpy.data.actions.new("__test_diag__")

print(f"Action attrs available:")
for attr in ('fcurves', 'layers', 'slots', 'is_action_legacy', 'is_action_layered'):
    has = hasattr(a, attr)
    val = getattr(a, attr, "N/A") if has else "MISSING"
    print(f"  {attr:25s}: has={has}  value={val}")

print()

if hasattr(a, 'slots'):
    print("-> LAYERED API detected")
    print("   Testing slots.new()...")
    # Попробуем разные id_type
    for id_type in ('OBJECT', 'ARMATURE', 'OB', 'AR'):
        try:
            s = a.slots.new(id_type, 'TestSlot')
            print(f"   slots.new({id_type!r}) -> OK: {s}")
            a.slots.remove(s)
            break
        except Exception as e:
            print(f"   slots.new({id_type!r}) -> ERROR: {e}")

    print("   Testing layers.new()...")
    try:
        layer = a.layers.new(name="L")
        print(f"   layers.new() -> OK: {layer}")
        print("   Testing strips.new()...")
        strip = layer.strips.new(type='KEYFRAME')
        print(f"   strips.new(KEYFRAME) -> OK: {strip}")
    except Exception as e:
        print(f"   ERROR: {e}")
else:
    print("-> LEGACY API detected — using action.fcurves directly")
    try:
        fc = a.fcurves.new('location', index=0)
        print(f"   fcurves.new() -> OK: {fc}")
    except Exception as e:
        print(f"   fcurves.new() ERROR: {e}")

# Удаляем тестовый action
bpy.data.actions.remove(a)
print("\nDiagnostics complete.")
print("="*60 + "\n")
