"""Replay 171 local comparisons. No network calls. See README.md for data layout."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
import tempfile
import numpy as np

import geometry
import tifbridge
from vc3d_check import native, require, BINARY, digest, compare_surfaces

PLAN = Path(__file__).with_name('plan.json')
SCROLLS = ('PHerc0814', 'PHerc1447', 'PHerc0009B')
TOL = 1e-5


def read_plan(path=PLAN):
    data = json.loads(path.read_text(encoding='utf8'))
    sources, holes, trials = (data[k] for k in ('sources','holes','trials'))
    require(len(sources) == 9 and Counter(s['scroll'] for s in sources.values()) ==
            Counter({name: 3 for name in SCROLLS}), 'nine named inputs')
    for name, record in sources.items():
        require(len(name) == 14 and name.isascii() and name.isdecimal(), 'unexpected segment ID')
        require(set(record['sha256']) == tifbridge.FILES, 'manifest file set')
    require(len(holes) == 57 and len(trials) == 171, 'incomplete trial table')
    require([h['id'] for h in holes] == list(range(1,58)), 'mask order')
    expected = {(scroll,k) for scroll in SCROLLS for k in range(1,58)}
    require({(sources[r['target']]['scroll'],r['id']) for r in trials} == expected, 'one trial per shape per scroll')
    for h in holes:
        require(sources[h['source']]['scroll'] == SCROLLS[0], 'mask origin')
        y,x,b,d = h['box']
        require(min(y,x)>=2 and 0<b-y<=15 and 0<d-x<=15 and 0<h['n']<=(b-y)*(d-x), 'invalid mask box')
    for row in trials:
        require(min(row['yx'])>=0 and all(np.isfinite(row[k]) and row[k]>=0 for k in ('bridge','vc3d')), 'trial data')
    return data


def describe(plan):
    for roll in SCROLLS:
        rows = [r for r in plan['trials'] if plan['sources'][r['target']]['scroll']==roll]
        a = np.array([r['bridge'] for r in rows])
        b = np.array([r['vc3d'] for r in rows])
        s = np.array([r['target'] for r in rows])
        w = np.array([plan['holes'][r['id']-1]['n'] for r in rows])
        wins = int((a < b).sum())
        worst = int(np.argmax(a-b))
        print(f"{roll}  n={len(a)}  bridge {a.mean():.6f}  VC3D {b.mean():.6f}  lower {wins}  "
              f"drop per mask {1-a.mean()/b.mean():.2%}  per point {1-(a@w)/(b@w):.2%}  "
              f"largest increase {rows[worst]['id']} ({(a-b)[worst]:+.3f})")
        for seg in sorted(set(s)):
            pick = s == seg
            print(f"  {seg}  n={pick.sum():2}  drop {1-a[pick].mean()/b[pick].mean():+.2%}  "
                  f"without this segment {1-a[~pick].mean()/b[~pick].mean():+.2%}")


def check_choices(folder, original, expected, tool, surfaces):
    """Round-trip every choice, including rejected ones, in fresh temporary directories."""
    count = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        review = Path(tmp)/'full'
        report = tifbridge.export(folder,review)
        full,_ = tifbridge.load_mesh(review/report['uuid'])
        require(report['gaps']==expected, 'enumeration drift')
        if tool is not None:
            surfaces.update(compare_surfaces(tool,folder,review/report['uuid']))
        missing = tifbridge.check(original)
        count['enclosed'] += report['enclosed']
        for g in expected:
            case = g['case']
            with tempfile.TemporaryDirectory(dir=tmp) as stage:
                dest = Path(stage)/'one'
                try:
                    doc = tifbridge.export(folder,dest,receipt=review/'review.json',cases=[case])
                except ValueError as error:
                    if g['status']=='preview' or 'case absent or rejected' not in str(error) or dest.exists():
                        raise
                    count['refused']+=1
                    continue
                out,_ = tifbridge.load_mesh(dest/doc['uuid'])
                require(g['status']=='preview' and doc['selection']==[case], 'unexpected selected case')
                y,x,b,d = g['box']
                changed = np.zeros_like(missing)
                changed[y:b,x:d] = missing[y:b,x:d]
                require(changed.sum()==g['n']==doc['added'] and not tifbridge.check(out)[changed].any(), 'footprint')
                require(np.array_equal(out[~changed].view('<u4'),original[~changed].view('<u4')), 'source bit change')
                require(np.array_equal(out[changed].view('<u4'),full[changed].view('<u4')), 'choice bit change')
                count['isolated']+=1
                count['points']+=g['n']
    return count


def replay(plan,root,tool=None,choices=False):
    if tool is not None:
        require(tool.is_file() and not tool.is_symlink() and digest(tool)==BINARY, 'expected the tested converter')
        tool = tool.resolve()
    inputs = {}
    paths = {}
    for name,record in plan['sources'].items():
        folder = root/record['scroll']/name
        inputs[name] = tifbridge.load_mesh(folder)
        require(tifbridge.digests(folder)==record['sha256'], 'input hashes '+name)
        paths[name] = folder
    occupied = {s:tifbridge.check(a) for s,(a,_) in inputs.items()}
    counts = Counter()
    surfaces = Counter()
    for name in inputs:
        local = [h for h in plan['holes'] if h['source']==name]
        if not local:
            continue
        expected = [{k:h[k] for k in ('case','box','n','status')} for h in local]
        a = inputs[name][0]
        if choices:
            counts += check_choices(paths[name],a,expected,tool,surfaces)
        else:
            require(tifbridge.bridge(a)[1]['gaps']==expected,'enumeration drift')
    if choices:
        require(counts==Counter(enclosed=93,isolated=48,refused=9,points=2988), 'choice totals')
        print('Full export checks',dict(counts),flush=True)
        if tool is not None:
            require(surfaces==Counter(retained_triangles=689678,extra_triangles=7800,new_points_used=2988), 'mesh totals')
            print('Native full-surface comparisons',dict(surfaces),flush=True)
    totals = Counter()
    for r in plan['trials']:
        h = plan['holes'][r['id']-1]
        y,x,b,d = h['box']
        gap = tifbridge.check(inputs[h['source']][0][y-2:b+2,x-2:d+2])
        require(gap.shape==(b-y+4,d-x+4) and gap.sum()==h['n'], 'gap extent')
        i,j = r['yx']
        target = r['target']
        data,meta = inputs[target]
        sl = np.s_[i:i+gap.shape[0],j:j+gap.shape[1]]
        truth = data[sl].astype(np.float64)
        require(truth.shape[:2]==gap.shape and not occupied[target][sl].any(), 'target overlap or missing data')
        occupied[target][sl] = True
        masked = truth.copy()
        masked[gap] = -1
        guess,which = geometry.patch(masked)
        require(np.array_equal(which,gap), 'wrong predicted footprint')
        predictions = {'bridge':guess[gap]}
        if tool is not None:
            predictions['vc3d'] = native(tool,masked,meta['scale'])[0]
        for kind,xyz in predictions.items():
            value = float(np.linalg.norm(xyz.astype('<f4')-truth[gap],axis=1).mean())
            require(abs(r[kind]-value)<=TOL, f"{kind} {target} mask {r['id']} expected {r[kind]} computed {value}")
            totals[kind] += 1
            r[kind] = value
    for k,path in paths.items():
        require(tifbridge.digests(path)==plan['sources'][k]['sha256'], 'changed source '+k)
    print('Recomputed',dict(totals))
    if tool is None:
        print('VC3D values from archive. No converter was run.')


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', help='Root with SCROLL/SEGMENT subdirectories')
    parser.add_argument('--choices', action='store_true',help='Re-export every suggested fill individually')
    parser.add_argument('--vc3d',type=Path,help='Explicitly run the matching vc_tifxyz2obj binary in a temporary folder')
    args=parser.parse_args()
    plan=read_plan()
    if args.directory:
        replay(plan,args.directory,args.vc3d,args.choices)
    elif args.choices or args.vc3d:
        parser.error('both options require a data directory')
    else:
        print('Archived comparisons only. Supply the nine source folders to recompute.')
    describe(plan)


if __name__=='__main__':
    main()
