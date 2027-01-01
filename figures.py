"""Reproduce both figures from the CLI's synthetic input and the 171 recorded pairs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from html import escape
import json
import sys
import numpy as np
from PIL import Image

from replay import read_plan, SCROLLS
from tifbridge import export, load_mesh, check


class Sheet:
    def __init__(self, height, title):
        self.rows=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="{height}" viewBox="0 0 1050 {height}" role="img">',
                   f'<title>{escape(title)}</title>']
        self.rect(0,0,1050,height,'#112c32',16)

    def rect(self,x,y,w,h,c,r=0):
        self.rows.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{c}"/>')

    def text(self,x,y,s,sz=18,col='#eef6ed',bold=400):
        self.rows.append(f'<text x="{x}" y="{y}" font-weight="{bold}" fill="{col}" font-size="{sz}" font-family="Arial, Helvetica, sans-serif">{escape(s)}</text>')

    def write(self,p):
        with p.open('x',encoding='utf8') as file:
            file.write('\n'.join(self.rows+['</svg>'])+'\n')


def demo(folder):
    sheet=Sheet(360,'Synthetic surface with gaps, all previews, and only cases 1 and 3 exported.')
    sheet.text(32,39,'Keep two repairs. Leave the middle one open.',26,bold=700)
    sheet.text(32,69,'Synthetic plane   /   each square is one sample in the TIFXYZ grid',18,'#acbfbc')
    with TemporaryDirectory() as tmp:
        base=Path(tmp)
        src=base/'source'
        src.mkdir()
        y,x=np.indices((17,31),dtype='f4')
        a=np.stack([x*10,y*10,100+x+y],-1)
        a[4:10,4:8]=-1
        a[6:11,14:17]=-1
        a[7:13,23:26]=-1
        (src/'meta.json').write_text(json.dumps(dict(format='tifxyz',type='seg',uuid='demo',scale=[0.1,0.1])))
        for j,axis in enumerate('xyz'):
            Image.fromarray(a[:,:,j]).save(src/(axis+'.tif'))
        f=export(src,base/'full')
        s=export(src,base/'subset',receipt=base/'full'/'review.json',cases=[1,3])
        b=load_mesh(base/'full'/f['uuid'])[0]
        c=load_mesh(base/'subset'/s['uuid'])[0]
        orig=check(a)
        for col,(label,pts) in enumerate([('01   Original',a),('02   All candidates',b),('03   Selected export',c)]):
            ox=32+col*339
            sheet.text(ox,113,label,20,bold=600)
            miss=check(pts)
            for i,j in np.ndindex(miss.shape):
                fill='#254247' if miss[i,j] else '#7ce6c8' if orig[i,j] else '#94aead'
                sheet.rect(ox+9.9*j,132+9.9*i,7.7,7.7,fill,1.6)
    for x,label,clr in [(32,'Measured','#94aead'),(222,'Missing','#254247'),(379,'Estimated','#7ce6c8')]:
        sheet.rect(x,321,14,14,clr,3)
        sheet.text(x+22,335,label,17)
    sheet.write(folder/'choice.svg')


def trials(folder):
    plan=read_plan()
    sheet=Sheet(478,'All paired errors in voxel units, in the same mask order across all three scrolls.')
    sheet.text(32,39,'57 shapes, three scrolls',26,bold=700)
    sheet.text(32,68,'Each bar is one masked test. Its height shows the difference in mean error, in voxels.',17,'#c2d1cf')
    peak=max(abs(r['bridge']-r['vc3d']) for r in plan['trials'])
    factor=84/peak
    for i,scroll in enumerate(SCROLLS):
        rs=sorted([r for r in plan['trials'] if plan['sources'][r['target']]['scroll']==scroll],key=lambda r:r['id'])
        ox=34+i*338
        sheet.text(ox,113,scroll,22,bold=700)
        win=sum(r['bridge']<r['vc3d'] for r in rs)
        sheet.text(ox,141,f'{win} lower    /    {len(rs)-win} higher',17,'#bfd3cf')
        sheet.rect(ox,245,306,1,'#779996')
        for j,r in enumerate(rs):
            delta=r['bridge']-r['vc3d']
            h=max(0.75,abs(delta)*factor)
            sheet.rect(ox+j*5.37,245-h if delta>0 else 246,4.25,h,'#ffb38c' if delta>0 else '#7ce6c8')
        sheet.text(ox,361,'1',15,'#b7cbc7')
        sheet.text(ox+109,361,'Mask ID',15,'#b7cbc7')
        sheet.text(ox+286,361,'57',15,'#b7cbc7')
    sheet.text(34,403,'Below zero    Tifbridge closer',18,'#7ce6c8',700)
    sheet.text(370,403,'Above zero    VC3D closer',18,'#ffb38c',700)
    sheet.text(34,443,f'Common scale across panels. Largest absolute difference {peak:.3f} voxels. Traced points serve as references.',16,'#c2d1cf')
    sheet.write(folder/'paired.svg')


if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    demo(out)
    trials(out)
