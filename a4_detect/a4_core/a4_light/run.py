from pathlib import Path
import sys,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,'a4_canny_compare')
import base
F,cv=base.F,base.cv
P=Path('a4_light');C=Path('a4_canny_compare')
ORDERS=[[7,8,9,10,12,11],[15,16,14,13,17,18],[1,2,5,6,3,4]]
def illumination(im):
 u=im.astype(np.float32)/255
 v=np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4)
 l=np.maximum(v@np.float32([.0722,.7152,.2126]),.013)
 scale=.075*min(l.shape)
 broad=cv.GaussianBlur(np.log(l),(0,0),scale,borderType=cv.BORDER_REFLECT)
 target=np.median(broad)
 gain=np.clip(np.exp(.85*(target-broad)),.68,1.65)
 y=np.clip(v*gain[:,:,None],0,1)
 w=np.where(y<=.0031308,y*12.92,1.055*y**(1/2.4)-.055)
 return np.rint(np.clip(w,0,1)*255).astype(np.uint8),gain
def candidates(im):
 found=[];ns=vars(F).copy();ns.update(found=found,local_segment=base.local_segment)
 exec(base.src,ns);ns['detect_a4'](im,max_lines=16);found.extend(F._candidate_contours(im))
 return [F.order_quad(q) for q in found if cv.isContourConvex(q.astype(np.float32))]
def rank(qs,im):
 qs=np.array(list({tuple(np.rint(q/3).ravel()):q for q in qs}.values()))
 if not len(qs):return dict(q=None,cov=None,n=0,passed=False)
 a=[base.metric(qs[i:i+256],im) for i in range(0,len(qs),256)]
 z=np.concatenate([x[0] for x in a]);cov=np.concatenate([x[1] for x in a]);k=np.argsort(z)[::-1][0]
 r=dict(q=qs[k].tolist(),cov=cov[k].tolist(),n=len(qs),score=float(z[k]));r['passed']=base.gate(r);return r
def compare(job):
 g,i,p=job;im=F.resize_image(F.read_image(p));ic,gain=illumination(im)
 corrected=P/f'S{g:01}_{i:02}_corrected.jpg';cv.imwrite(str(corrected),ic,[cv.IMWRITE_JPEG_QUALITY,96])
 a=candidates(im);b=candidates(ic)
 # Control: raw only. Intervention: corrected-only, and supplemental candidates checked on original.
 z=rank(a,im); d=rank(b,ic); c=rank(b+a,im)
 return dict(g=g,i=i,name=p.name,path=str(p),corrected=str(corrected),gain=[float(np.min(gain)),float(np.max(gain))],base=z,corr=d,union=c)
if __name__=='__main__':
 jobs=[(j,i,next((C/str(k)).glob('*.jpg'))) for j,a in enumerate(ORDERS,1) for i,k in enumerate(a,1)]
 cv.setNumThreads(1)
 with ProcessPoolExecutor(4) as e:r=list(e.map(compare,jobs))
 (P/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
