"""Optional reference rerun with the exact tested build of the VC3D converter."""
from pathlib import Path
import json
import subprocess
import tempfile
from hashlib import sha256
import numpy as np
from PIL import Image
from tifbridge import check

ARGS = ['--keep=100','--inpaint']
BINARY = '89af7e6fb68fdeccff28d2b8bdb7e62f157dcf027264631778a7f91ad0e66028'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decode(obj):
    # The converter uses matching 1-based v/vt/vn indices. Verify all three.
    xyz, uv, normals, triangles = [], [], [], []
    with obj.open('rb') as stream:
        for line in stream:
            kind, data = line.rstrip().split(b' ',1)
            if kind == b'v':
                xyz.append(data)
            elif kind == b'vt':
                uv.append(data)
            elif kind == b'vn':
                normals.append(data)
            elif kind == b'f':
                triangles.append(data)
            else:
                raise ValueError('unknown OBJ record')
    def arr(lines, w, dtype):
        raw = b' '.join(lines)
        if w == 9:
            raw = raw.replace(b'/',b' ')
        a = np.fromstring(raw.decode('ascii'), dtype=dtype, sep=' ')
        require(a.size==len(lines)*w and a.size>0 and np.isfinite(a).all(), 'OBJ numbers')
        return a.reshape(-1,w)
    p = arr(xyz,3,np.float64)
    t = arr(uv,2,np.float64)
    n = arr(normals,3,np.float64)
    f = arr(triangles,9,np.int64).reshape(-1,3,3)
    require(len(p)==len(t)==len(n) and np.all(f == f[:,:,:1]), 'index streams')
    require(f.min()>=1 and f.max()<=len(p),'reference outside OBJ')
    return p,t,n,f[:,:,0]-1


def audit(obj, grid, valid, quads, scale):
    p,t,n,f = decode(obj)
    h,w = valid.shape
    uv = t * np.array(scale)
    col,row = np.rint(uv).astype('int64').T
    require(np.max(np.abs(uv - np.rint(uv))) < 1e-5, 'scaled UV')
    require(row.min()>=0 and row.max()<h and col.min()>=0 and col.max()<w, 'off grid')
    require(valid[row,col].all() and np.unique(row*w+col).size == len(p), 'duplicate or invalid point')
    # Each component was printed to six decimal places.
    err = np.max(abs(grid[row,col].astype('float64')-p))
    require(err < 5.1e-7,'changed geometry')
    require(np.max(abs(np.linalg.norm(n,axis=-1)-1)) < 3e-6, 'vertex normals')
    r,c = row[f],col[f]
    require(np.all(np.ptp(r,axis=1)==1) and np.all(np.ptp(c,axis=1)==1), 'nonlocal face')
    rr,cc = r.min(axis=1),c.min(axis=1)
    require(quads[rr,cc].all(),'crossed an invalid quad')
    area = (c[:,1]-c[:,0])*(r[:,2]-r[:,0]) - (c[:,2]-c[:,0])*(r[:,1]-r[:,0])
    require(np.all(area==1),'orientation or degenerate UV triangle')
    # A unit grid cell needs precisely two triangles, with opposite corners omitted.
    missing = 6 - ((r-rr[:,None])*2 + c-cc[:,None]).sum(axis=1)
    qidx = rr*(w-1)+cc
    order = qidx.argsort()
    expect = np.flatnonzero(quads.ravel())
    require(np.array_equal(qidx[order], np.repeat(expect,2)), 'quad coverage')
    omit = np.sort(missing[order].reshape(-1,2),axis=1)
    require((omit.sum(axis=1)==3).all(), 'noncomplementary triangles')
    diagonal = np.full(quads.shape,-1,np.int8)
    diagonal[quads] = omit[:,0]
    used = np.zeros_like(valid)
    used[r,c] = True
    need = np.zeros_like(valid)
    for y in (0,1):
        for x in (0,1):
            need[y:y+h-1,x:x+w-1] |= quads
    require(np.array_equal(need,used), 'quad vertex coverage')
    return dict(vertices=len(p), referenced_points=int(used.sum()),unused_valid_points=int((valid & ~used).sum()),
                triangles=len(f), covered_quads=len(expect),max_axis_roundoff_voxel=float(err),
                obj_sha256=digest(obj)), diagonal, used


def native(tool, masked, scale):
    missing = check(masked)
    known = masked[~missing]
    with tempfile.TemporaryDirectory() as temp:
        td = Path(temp)
        src = td / 'control'
        src.mkdir()
        for k,c in enumerate('xyz'):
            Image.fromarray(np.ascontiguousarray(masked[:,:,k],dtype='<f4')).save(src/(c+'.tif'),compression='raw')
        meta=dict(type='seg',format='tifxyz',uuid=src.name,scale=scale,
                  bbox=[known.min(0).tolist(),known.max(0).tolist()])
        (src/'meta.json').write_text(json.dumps(meta, allow_nan=False))
        obj = td/'out.obj'
        cmd = subprocess.run([tool,src,obj,*ARGS],cwd=td,timeout=20,check=True,capture_output=True,
            env={'PATH':'/usr/bin:/bin','HOME':temp,'TMPDIR':temp,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        log = cmd.stderr.decode().strip()
        p,uv,n,f = decode(obj)
        x,y = np.rint(uv*scale).astype(int).T
        pred = np.full_like(masked, np.nan, dtype=np.float64)
        require(x.min()>=0 and y.min()>=0 and x.max()<masked.shape[1] and y.max()<masked.shape[0], 'invalid UV')
        pred[y,x] = p
        require(np.isfinite(pred).all(), 'incomplete fill')
        require(np.max(abs(pred[~missing]-known))<5.1e-7,'native moved known coordinate')
        v = np.ones_like(missing)
        audit(obj,pred,v,v[:-1,:-1],scale)
        return pred[missing],log




import shutil
from tifbridge import load_mesh
FLAGS = ['--keep=100','--no-inpaint']


def run_one(tool, surface):
    folder, grid, valid, quads = surface
    with tempfile.TemporaryDirectory() as temp:
        src = Path(temp)/folder.name
        shutil.copytree(folder,src)
        obj = Path(temp)/'surface.obj'
        meta = json.loads((src/'meta.json').read_text())
        r = subprocess.run([tool,src,obj,*FLAGS],cwd=temp,check=True,capture_output=True,
                           timeout=120,env={'PATH':'/usr/bin:/bin','HOME':temp,
                               'TMPDIR':temp,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        require(not r.stderr.strip(),'unexpected converter diagnostics')
        result, diag, used = audit(obj,grid,valid,quads,meta['scale'])
        result['converter_log']=r.stdout.decode().strip().splitlines()
        return result, diag, used



def compare_surfaces(tool, folder, preview):
    """Check original and repaired triangulations with inpainting disabled."""
    def surface(p):
        xyz, _ = load_mesh(p)
        v = ~check(xyz)
        q = v[:-1,:-1] & v[:-1,1:] & v[1:,:-1] & v[1:,1:]
        return p, xyz, v, q
    before = surface(folder)
    after = surface(preview)
    a,diag,old = run_one(tool,before)
    b,new,seen = run_one(tool,after)
    added = after[2] & ~before[2]
    require(seen[old].all() and seen[added].all(), 'lost or unreferenced vertex')
    require(not ((diag>=0)&(new!=diag)).any(), 'triangulation drift')
    return dict(retained_triangles=a['triangles'],extra_triangles=b['triangles']-a['triangles'],
                new_points_used=int(added.sum()))
