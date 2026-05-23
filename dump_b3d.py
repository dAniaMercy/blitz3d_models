"""
Дамп структуры B3D файла — запускать из командной строки:
  python dump_b3d.py path/to/file.b3d

Выводит все чанки, трансформы нод и первые несколько вершин.
"""
import struct, sys, os

class R:
    def __init__(self, data):
        self.d = data; self.p = 0
    def read(self, n):
        v = self.d[self.p:self.p+n]; self.p+=n; return v
    def i32(self):
        v,=struct.unpack_from('<i',self.d,self.p); self.p+=4; return v
    def f32(self):
        v,=struct.unpack_from('<f',self.d,self.p); self.p+=4; return v
    def str(self):
        e=self.d.index(b'\x00',self.p); s=self.d[self.p:e].decode('latin-1'); self.p=e+1; return s
    def hdr(self):
        tag=self.read(4).decode('ascii','replace'); size=struct.unpack_from('<I',self.d,self.p)[0]; self.p+=4
        return tag,size,self.p+size
    def vec3(self): return self.f32(),self.f32(),self.f32()
    def vec4(self): return self.f32(),self.f32(),self.f32(),self.f32()

def dump(path):
    with open(path,'rb') as f: data=f.read()
    r=R(data)
    tag,size,end=r.hdr()
    print(f"Root chunk: {tag}  size={size}")
    if tag!='BB3D': print("NOT a B3D file!"); return
    ver=r.i32(); print(f"Version: {ver}")

    def indent(n): return '  '*n

    def parse(end, depth=1):
        while r.p < end:
            tag,size,cend=r.hdr()
            pre=indent(depth)
            if tag=='TEXS':
                print(f"{pre}TEXS:")
                while r.p<cend:
                    name=r.str(); flags=r.i32(); blend=r.i32()
                    pos=(r.f32(),r.f32()); scale=(r.f32(),r.f32()); rot=r.f32()
                    print(f"{pre}  tex: name={name!r} flags={flags}")
            elif tag=='BRUS':
                n_texs=r.i32(); print(f"{pre}BRUS (n_texs={n_texs}):")
                while r.p<cend:
                    name=r.str()
                    col=(r.f32(),r.f32(),r.f32(),r.f32())
                    shin=r.f32(); blend=r.i32(); fx=r.i32()
                    tids=[r.i32() for _ in range(n_texs)]
                    print(f"{pre}  brush: name={name!r} color={tuple(f'{x:.2f}' for x in col)} tids={tids}")
            elif tag=='NODE':
                name=r.str()
                pos=(r.f32(),r.f32(),r.f32())
                scale=(r.f32(),r.f32(),r.f32())
                # quat: w,x,y,z
                w,x,y,z=r.f32(),r.f32(),r.f32(),r.f32()
                print(f"{pre}NODE: name={name!r}")
                print(f"{pre}  pos={tuple(f'{v:.3f}' for v in pos)}")
                print(f"{pre}  scale={tuple(f'{v:.3f}' for v in scale)}")
                print(f"{pre}  rot(w,x,y,z)=({w:.3f},{x:.3f},{y:.3f},{z:.3f})")
                parse(cend, depth+1)
            elif tag=='MESH':
                brush_id=r.i32()
                print(f"{pre}MESH brush_id={brush_id}")
                parse(cend, depth+1)
            elif tag=='VRTS':
                flags=r.i32(); tc_sets=r.i32(); tc_size=r.i32()
                has_norm=bool(flags&1); has_col=bool(flags&2)
                print(f"{pre}VRTS flags={flags} tc_sets={tc_sets} tc_size={tc_size} normals={has_norm} color={has_col}")
                # read all verts to advance pointer, print first 3
                verts=[]
                while r.p<cend:
                    co=(r.f32(),r.f32(),r.f32())
                    nm=(r.f32(),r.f32(),r.f32()) if has_norm else None
                    cl=(r.f32(),r.f32(),r.f32(),r.f32()) if has_col else None
                    uvs=[]
                    for _ in range(tc_sets):
                        u,v=r.f32(),r.f32()
                        for _ in range(tc_size-2): r.f32()
                        uvs.append((u,v))
                    verts.append((co,nm,cl,uvs))
                print(f"{pre}  vertex count: {len(verts)}")
                for i,v in enumerate(verts[:3]):
                    co,nm,cl,uvs=v
                    print(f"{pre}  v[{i}] co={tuple(f'{x:.3f}' for x in co)}" +
                          (f" nm={tuple(f'{x:.3f}' for x in nm)}" if nm else "") +
                          (f" uv={uvs}" if uvs else ""))
            elif tag=='TRIS':
                brush_id=r.i32()
                tris=[]
                while r.p<cend:
                    tris.append((r.i32(),r.i32(),r.i32()))
                print(f"{pre}TRIS brush_id={brush_id} count={len(tris)}")
            elif tag=='BONE':
                pairs=[]
                while r.p<cend:
                    pairs.append((r.i32(),r.f32()))
                print(f"{pre}BONE influences={len(pairs)}" +
                      (f" first={pairs[:3]}" if pairs else ""))
            elif tag=='KEYS':
                flags=r.i32()
                frames={}
                while r.p<cend:
                    fr=r.i32(); e={}
                    if flags&1: e['pos']=(r.f32(),r.f32(),r.f32())
                    if flags&2: e['scale']=(r.f32(),r.f32(),r.f32())
                    if flags&4: e['rot']=(r.f32(),r.f32(),r.f32(),r.f32())
                    frames[fr]=e
                flist=sorted(frames)
                print(f"{pre}KEYS flags={flags} frames={len(frames)} range=[{flist[0] if flist else '-'},{flist[-1] if flist else '-'}]")
                if flist:
                    f0=frames[flist[0]]
                    print(f"{pre}  frame[{flist[0]}]: {f0}")
            elif tag=='ANIM':
                flags=r.i32(); nframes=r.i32(); fps=r.f32()
                print(f"{pre}ANIM flags={flags} frames={nframes} fps={fps}")
                r.p=cend
            else:
                print(f"{pre}{tag} (skipped, size={size})")
                r.p=cend

    parse(end)

if __name__=='__main__':
    if len(sys.argv)<2:
        print("Usage: python dump_b3d.py file.b3d")
        sys.exit(1)
    dump(sys.argv[1])
