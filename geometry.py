"""Local candidate bridge for a compact, possibly nonrectangular hole. Numpy only."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=64)
def system(h,w,bits):
    hole=np.frombuffer(bits,dtype=np.bool_).reshape(h,w)
    ii=np.flatnonzero(hole.ravel())
    stencil=np.zeros((len(ii),w*h))
    rows=np.arange(len(ii))
    stencil[rows,ii]=20
    for delta in (1,-1,w,-w):
        stencil[rows,ii+delta]=-8
        stencil[rows,ii+2*delta]=1
    for delta in (w+1,w-1,-w+1,-w-1):
        stencil[rows,ii+delta]=2
    fixed=np.flatnonzero(~hole.ravel())
    return ii,fixed,np.linalg.solve(stencil[:,ii],-stencil[:,fixed])


def coons(x):
    u=np.linspace(0,1,x.shape[1]-2)[None,1:-1,None]
    v=np.linspace(0,1,x.shape[0]-2)[1:-1,None,None]
    z=x[1:-1,1:-1]
    both=(1-u)*z[1:-1,:1]+u*z[1:-1,-1:]+(1-v)*z[:1,1:-1]+v*z[-1:,1:-1]
    corners=(1-v)*((1-u)*z[0,0]+u*z[0,-1])+v*((1-u)*z[-1,0]+u*z[-1,-1])
    return both-corners


def patch(tile):
    x=np.asarray(tile,dtype=np.float64)
    if x.ndim!=3 or x.shape[-1]!=3 or min(x.shape[:2])<5 or max(x.shape[:2])>19:
        raise ValueError('shape')
    hole=(x==-1).all(axis=-1)
    if not np.isfinite(x).all() or (x[~hole]<0).any():
        raise ValueError('inconsistent coordinates')
    core=hole[2:-2,2:-2]
    if not core.any() or hole.sum()!=core.sum():
        raise ValueError('incomplete rim or empty target')
    h,w=hole.shape
    pos,fixed,weights=system(h,w,hole.tobytes())
    # Preserve measured data inside L-shaped holes as Dirichlet constraints.
    out=x.copy(order='C')
    a=out.reshape(-1,3)
    a[pos]=weights @ a[fixed]
    # Original 50:50 mix only for entirely missing rectangles.
    if core.all():
        a[pos]=(a[pos]+coons(x).reshape(-1,3))*0.5
    if not np.isfinite(out).all() or (a[pos]<0).any():
        raise ValueError('invalid prediction')
    steps=np.concatenate([np.linalg.norm(np.diff(out,axis=d),axis=2).ravel() for d in (0,1)])
    unit=np.median(steps)
    if unit<=0 or steps.min()<0.3*unit or steps.max()>2.5*unit:
        raise ValueError('spacing')
    tl=out[:-1,:-1]; br=out[1:,1:]; tr=out[:-1,1:]; bl=out[1:,:-1]
    normals=np.stack([np.cross(tr-tl,bl-tl),np.cross(bl-br,tr-br)])
    if (normals@normals.mean(axis=(0,1,2))<=0).any():
        raise ValueError('fold')
    return out,hole.copy()

def gaps(mask):
    """Run-length connected components. Include diagonal exits, reject edge gaps."""
    h, w = mask.shape
    bounds = []
    parent = []
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    prev = []
    for r, line in enumerate(mask):
        runs = np.flatnonzero(np.diff(line, prepend=False, append=False)).reshape(-1,2)
        cur = []
        j = 0
        for l, e in runs.tolist():
            i = len(parent)
            parent.append(i)
            bounds.append((r, l, e))
            cur.append((i,l,e))
            while j<len(prev) and prev[j][2]<l:
                j+=1
            for p,a,b in prev[j:]:
                if a>e:
                    break
                parent[find(p)] = find(i)
        prev = cur
    boxes = {}
    for i,(r,l,e) in enumerate(bounds):
        k = find(i)
        a,b,c,d,n = boxes.get(k,(r,l,r+1,e,0))
        boxes[k] = min(a,r),min(b,l),max(c,r+1),max(d,e),n+e-l
    return sorted((a,b,c,d,n) for a,b,c,d,n in boxes.values() if a*b>0 and c<h and d<w)

def classify(mask):
    groups=gaps(mask)
    valid=[]
    for r,c,b,d,n in groups:
        h,w=mask.shape
        if min(r,c)<2 or b+2>h or d+2>w:continue
        if max(b-r,d-c)>15:continue
        sub=mask[r-2:b+2,c-2:d+2]
        if sub.sum()!=n:continue
        valid.append((r,c,b,d,n))
    return groups,valid
