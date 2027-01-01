"""Preview repairs to compact TIFXYZ gaps. Input folder is strictly read-only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import uuid
import numpy as np
from PIL import Image
from geometry import classify,patch

FILES={'meta.json','x.tif','y.tif','z.tif'}
def check(values):
    hole=(values==-1).all(-1)
    measured=(values[:,:,:2]>=0).all(-1)&(values[:,:,2]>0)
    if not np.isfinite(values).all() or not (hole|measured).all() or not measured.any():
        raise ValueError('require finite XYZ, valid depth, or a triple -1')
    return hole

def load_mesh(path):
    if path.is_symlink() or not path.is_dir() or {p.name for p in path.iterdir()}!=FILES:
        raise ValueError('expected only x/y/z.tif and meta.json; masks and side channels need independent handling')
    if any(p.is_symlink() or not p.is_file() for p in path.iterdir()):
        raise ValueError('not regular data files')
    meta=json.loads((path/'meta.json').read_text())
    scale=np.asarray(meta['scale'])
    if (meta.get('format')!='tifxyz' or meta.get('type')!='seg' or scale.shape!=(2,)
        or scale.dtype.kind not in 'fiu' or not np.isfinite(scale).all() or min(scale)<=0
        or meta.get('channels')):
        raise ValueError('invalid scale or unsupported metadata')
    values=[]
    for axis in 'xyz':
        with Image.open(path/(axis+'.tif')) as im:
            if (im.format!='TIFF' or im.mode!='F' or im.n_frames!=1 or im.width*im.height>5000000
                    or im.tag_v2.get(274,1)!=1):
                raise ValueError('unsupported input plane')
            values.append(np.array(im,dtype='<f4'))
    a=np.stack(values,axis=-1)
    check(a)
    return a,meta

def bridge(a):
    missing=check(a)
    all_gaps,chosen=classify(missing)
    result=a.copy()
    history=[]
    for i,(y,x,Y,X,n) in enumerate(chosen,1):
        sl=np.s_[y-2:Y+2,x-2:X+2]
        fragment=a[sl]
        try:
            values,m=patch(fragment)
        except ValueError as e:
            status=str(e)
            if status not in ('spacing','fold','invalid prediction'):raise
        else:
            if m.sum()!=n or not np.array_equal(m,missing[sl]) or not np.all(result[sl][m]==-1):
                raise ValueError('inconsistent or overlapping repair')
            result[sl][m]=values[m].astype('<f4')
            status='preview'
        history.append(dict(case=i,box=[y,x,Y,X],n=n,status=status))
    remaining=check(result)
    delta=missing&~remaining
    if not np.array_equal(a[~delta].view('<u4'),result[~delta].view('<u4')):
        raise ValueError('source values changed')
    return result,dict(enclosed=len(all_gaps),evaluated=len(chosen),preview=sum(t['status']=='preview' for t in history),
                       added=int(delta.sum()),original_valid=int((~missing).sum()),retained_missing=int(remaining.sum()),gaps=history)

def digests(folder):
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}

def xyz_digest(array):
    """SHA-256 over row-major interleaved little-endian float32 XYZ."""
    return sha256(np.asarray(array, dtype='<f4').tobytes(order='C')).hexdigest()


def subset(a,out,doc,receipt,cases,fingerprint):
    """Pin each choice to a prior preview of these exact source bytes and cases."""
    if receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size>16*1024**2:
        raise ValueError('expected a regular preview report')
    raw=receipt.read_bytes()
    prior=json.loads(raw)
    if (prior.get('input_sha256')!=fingerprint or prior.get('gaps')!=doc['gaps']
        or 'selection' in prior):
        raise ValueError('source or candidate list has changed, run a full preview again')
    expected = prior.get('xyz_sha256')
    if not expected or xyz_digest(out) != expected:
        raise ValueError('preview geometry changed or absent, generate and review a new preview')
    if prior.get('uuid') != doc.get('full_uuid'):
        raise ValueError('full preview identity changed')
    preview_dir = receipt.parent / doc['full_uuid']
    approved, _ = load_mesh(preview_dir)
    if digests(preview_dir) != prior.get('output_sha256') or xyz_digest(approved) != expected:
        raise ValueError('reviewed surface on disk has changed')
    if not cases or any(type(k)!=int for k in cases) or len(set(cases))!=len(cases):
        raise ValueError('specify distinct candidate numbers')
    available={e['case'] for e in doc['gaps'] if e['status']=='preview'}
    if not set(cases)<=available:raise ValueError('case absent or rejected by geometry checks')
    selected=a.copy()
    count=0
    for e in doc['gaps']:
        if e['status']!='preview':continue
        if e['case'] not in cases:
            e['status']='deferred'
            continue
        y,x,Y,X=e['box']
        sl=np.s_[y:Y,x:X]
        t=(a[sl]==-1).all(-1)
        if t.sum()!=e['n']:raise ValueError('inconsistent selection footprint')
        selected[sl][t]=out[sl][t]
        count+=e['n']
    remaining=check(selected)
    if check(a).sum()-remaining.sum()!=count:raise ValueError('unexpected selection size')
    doc.update(selection=sorted(cases),prior_report_sha256=sha256(raw).hexdigest(),
               preview=len(cases),added=count,retained_missing=int(remaining.sum()))
    return selected


def identity(src, out):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, 'tifbridge/1/'+src.name+'/'+xyz_digest(out)))


def export(src,dest,*,receipt=None,cases=None):
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    if src.resolve() in dest.resolve().parents:raise ValueError('cannot write into source')
    a,meta=load_mesh(src)
    fingerprint=digests(src)
    out,doc=bridge(a)
    if (cases is None)!=(receipt is None):
        raise ValueError('use --review and --only together')
    doc['full_uuid'] = identity(src, out)
    if cases is not None:
        out=subset(a,out,doc,receipt,cases,fingerprint)
    if not doc['added']:raise ValueError('no admissible gap; no version written')
    valid=out[~check(out)]
    # Deterministic *new* identity per geometry and source directory; never copy area or growth flags.
    key=identity(src, out)
    doc['xyz_sha256'] = xyz_digest(out)
    if key==meta.get('uuid'):raise ValueError('conflicting identity')
    fresh=dict(uuid=key,type='seg',format='tifxyz',scale=meta['scale'],
               bbox=[valid.min(0).tolist(),valid.max(0).tolist()])
    # The sidecar stays outside the actual surface, so the reader sees no unexpected channel.
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.staging-') as td:
        build=Path(td)/'export'; stage=build/key
        stage.mkdir(parents=True)
        for j,axis in enumerate('xyz'):
            Image.fromarray(np.ascontiguousarray(out[:,:,j],dtype='<f4')).save(stage/(axis+'.tif'),compression='raw')
        (stage/'meta.json').write_text(json.dumps(fresh,indent=2,allow_nan=False)+'\n')
        reread,md=load_mesh(stage)
        if md!=fresh or not np.array_equal(out.view('<u4'),reread.view('<u4')) or digests(src)!=fingerprint:
            raise ValueError('round trip or source integrity failed')
        doc.update(input_sha256=fingerprint,source_uuid=meta.get('uuid'),output_sha256=digests(stage),uuid=key)
        (build/'review.json').write_text(json.dumps(doc,indent=2)+'\n')
        dest.mkdir(mode=0o700)
        for p in build.iterdir():p.rename(dest/p.name)
    return doc

if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('new_directory',type=Path)
    ap.add_argument('--review',type=Path,help='Prior full review.json for this exact input')
    ap.add_argument('--only',nargs='+',type=int,help='Keep only these preview case numbers')
    args=ap.parse_args()
    report=export(args.source,args.new_directory,receipt=args.review,cases=args.only)
    print('Preview only.',report['preview'],'of',report['evaluated'],'gaps.',report['added'],'estimated points.')

