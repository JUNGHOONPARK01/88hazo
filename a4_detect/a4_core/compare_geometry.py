"""Run from the parent workspace. Pass --package for a relocated reproduction package."""
from pathlib import Path
import argparse, csv, json, os, sys, time
import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
RATIO=297/210

def geometry(q,w,h,focus=None,bounds=(.65,.85)):
    unit=np.float32([[0,0],[1,0],[1,1],[0,1]])
    mat=cv.getPerspectiveTransform(unit,np.float32(q))
    f=np.array([focus]) if focus is not None else np.geomspace(*bounds,60)*max(w,h)
    c=mat[:,:2]
    m=np.concatenate(((c[:2]-np.array([w/2,h/2])[:,None]*c[2])/f[:,None,None],
                      np.broadcast_to(c[2],(len(f),1,2))),axis=1)
    n=np.linalg.norm(m,axis=1)
    with np.errstate(all='ignore'):
        cos=np.clip(np.abs((m[:,:,0]*m[:,:,1]).sum(axis=1))/n.prod(axis=1),0,1)
        angle=np.degrees(np.arcsin(cos)); r=n[:,0]/n[:,1]
        err=np.hypot(angle/45,np.abs(np.abs(np.log(r))-np.log(RATIO))/np.log(RATIO))
    if not np.isfinite(err).any(): return (float('inf'),None,None,None)
    k=int(np.nanargmin(err))
    return tuple(float(x) for x in (err[k],angle[k],r[k],f[k]/max(w,h)))

def exif_focal(path,w,h):
    try:
        with Image.open(path) as im:
            f=float(im.getexif().get_ifd(0x8769).get(0xA405,0))
            return f*np.hypot(w,h)/43.27 if f>0 else None
    except (ValueError,TypeError,OSError): return None

def detect(image, mode, focus=None):
    start=time.perf_counter()
    prev=base.src
    try:
        if mode.startswith('unbounded'):
            old='p=p[convex&(area>.085)&(area<.34)]'
            if prev.count(old)!=1: raise RuntimeError('Expected exactly one LSD area restriction')
            base.src=prev.replace(old,'p=p[convex]')
        pool=candidates(image)
    finally: base.src=prev
    qs=list({tuple(np.rint(q/3).ravel()):q for q in pool}.values())
    h,w=image.shape[:2]
    n=len(qs)
    geom=None
    if mode!='baseline':
        bounds=(.45,3.0) if mode.endswith('wide') else (.65,.85)
        geom=[geometry(q,w,h,focus,bounds) for q in qs]
        pairs=[(q,g) for q,g in zip(qs,geom) if g[0]<.2]
        qs=[q for q,g in pairs]; geom=[g for q,g in pairs]
    result=dict(n=n,eligible=len(qs),passed=False,q=None,reason='no_geometry_candidate' if n else 'no_candidate')
    if qs:
        qs=np.array(qs)
        chunks=[base.metric(qs[i:i+256],image) for i in range(0,len(qs),256)]
        scores=np.concatenate([a[0] for a in chunks]); cov=np.concatenate([a[1] for a in chunks])
        k=int(np.argsort(scores)[::-1][0])
        result.update(q=qs[k].tolist(),score=float(scores[k]),cov=cov[k].tolist())
        result['passed']=base.gate(result)
        result['reason']='pass' if result['passed'] else 'edge_support'
        if geom is not None: result['geometry']=geom[k]
    result['ms']=round((time.perf_counter()-start)*1000,2)
    return result

MODES=['baseline','bounded_phone','unbounded_wide','unbounded_phone']
def init(package):
    global base, cv, candidates, F, ORDERS
    os.chdir(package)
    sys.path.insert(0,str(package/'a4_light'))
    from run import base, cv, candidates, F, ORDERS
    cv.setNumThreads(1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,default=HERE.parent/'a4_repro')
    args=p.parse_args();init(args.package.resolve())
    rows=[]
    for g,group in enumerate(ORDERS,1):
        canvas=Image.new('RGB',(5*245,6*180),'#17202a'); draw=ImageDraw.Draw(canvas)
        for i,idx in enumerate(group,1):
            path=next((Path('a4_canny_compare')/str(idx)).glob('*.jpg'))
            im=F.resize_image(F.read_image(path))
            h,w=im.shape[:2]
            focal=exif_focal(path,w,h)
            results={m:detect(im,m,focal) for m in MODES}
            rows.append(dict(id=f'{g}-{i}',index=idx,name=path.name,focal_px=focal,results=results))
            print(g,i,[(m,d['n'],d['eligible'],d['passed']) for m,d in results.items()],flush=True)
            for j,m in enumerate(['input']+MODES):
                z=None if m=='input' else results[m]
                a=im.copy(); x=j*245; y=(i-1)*180
                s=min(234/w,155/h)
                a=cv.resize(a,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)
                if z and z['q'] is not None:
                    color=(30,240,30) if z['passed'] else (0,125,255)
                    q=np.rint(s*np.array(z['q'])).astype('int32')
                    cv.polylines(a,[q],True,color,2,cv.LINE_AA)
                    for pt in q: cv.circle(a,tuple(pt),2,(255,255,255),-1)
                label=f'{g}-{i} {m}' + (f" {'PASS' if z['passed'] else 'REJECT'}" if z else '')
                draw.text((x+4,y+4),label,fill='white')
                canvas.paste(Image.fromarray(cv.cvtColor(a,cv.COLOR_BGR2RGB)),(x+(245-a.shape[1])//2,y+19))
        canvas.save(HERE/f'set{g}_comparison.jpg',quality=96)
    (HERE/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    with (HERE/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        a=csv.writer(f);a.writerow(['id','name','method','auto_pass','reason','candidates','eligible','ms','geometry_error','angle_deviation_deg','side_ratio','focal_relative'])
        for r in rows:
            for m,z in r['results'].items():
                a.writerow([r['id'],r['name'],m,z['passed'],z['reason'],z['n'],z['eligible'],z['ms'],*z.get('geometry',[None]*4)])

if __name__=='__main__': main()
