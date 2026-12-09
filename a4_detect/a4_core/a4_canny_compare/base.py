from pathlib import Path
import sys,inspect,numpy as np
sys.path.insert(0,'foot_compare_1128/original')
import FootFrame as F
cv=F.cv2;cv.setNumThreads(1)
src=inspect.getsource(F.detect_a4).replace('contrast = signed_edge_support(gray, p)','contrast = local_segment(gray, p)').replace('if contrast < 9:', 'if contrast < .035:')
src=src[:src.index('    for ia, a in enumerate(hs):')]+'''
    pairs = [[intersect(a,c) for c in vs] for a in hs]
    points = np.array([[p if p is not None else [np.nan,np.nan] for p in row] for row in pairs])
    ay = np.array([np.mean(a[1::2]) for a in hs])
    n,m=len(hs),len(vs)
    aa,bb,cc,dd=np.indices((n,n,m,m))
    ok=(aa!=bb)&(cc!=dd)&(ay[aa]+min(h,w)*0.1<=ay[bb])
    aa,bb,cc,dd=(z[ok] for z in (aa,bb,cc,dd))
    p=np.stack([points[aa,cc], points[aa,dd], points[bb,dd], points[bb,cc]],axis=1)
    keep=(p[:,:,0].min(axis=1)>=w*.015)&(p[:,:,0].max(axis=1)<=w*.985)&(p[:,:,1].min(axis=1)>=h*.015)&(p[:,:,1].max(axis=1)<=h*.985)
    p=p[keep]
    z=p.astype(np.float32).astype(float)
    delta=np.roll(z,-1,axis=1)-z;nextd=np.roll(delta,-1,axis=1)
    cr=delta[:,:,0]*nextd[:,:,1]-delta[:,:,1]*nextd[:,:,0]
    convex=(cr>0).all(axis=1)|(cr<0).all(axis=1)
    x,y=z[:,:,0],z[:,:,1]
    area=np.abs((x*np.roll(y,-1,axis=1)-y*np.roll(x,-1,axis=1)).sum(axis=1))*.5/(h*w)
    p=p[convex&(area>.085)&(area<.34)]
    le=np.linalg.norm(p-np.roll(p,-1,axis=1),axis=2)
    opp=np.maximum(le[:,0],le[:,2])/np.minimum(le[:,0],le[:,2])
    opp2=np.maximum(le[:,1],le[:,3])/np.minimum(le[:,1],le[:,3])
    ratio=.5*(le[:,0]+le[:,2])/np.maximum(.5*(le[:,1]+le[:,3]),1)
    found.extend(p[(opp<=1.9)&(opp2<=1.9)&(ratio>.38)&(ratio<2.6)])
    return found
'''
def local_segment(g,seg):
 a,b,_,n,_=F.line_geom(seg)
 c=a+(b-a)*np.linspace(.1,.9,25)[:,None]
 va=F._safe_bilinear(g,c+6*n);vb=F._safe_bilinear(g,c-6*n)
 return float(np.median(abs(va-vb)/(va+vb+16.)))
def metric(qs,im):
 g=cv.GaussianBlur(cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32),(5,5),0)
 vec=np.roll(qs,-1,axis=1)-qs
 nr=np.stack([-vec[:,:,1],vec[:,:,0]],axis=-1)
 nr/=np.maximum(1,np.linalg.norm(nr,axis=-1,keepdims=True))
 if (clockwise:=np.sum(nr*(qs.mean(axis=1)[:,None,:]-qs),axis=-1).mean(axis=-1)<0).any():nr[clockwise]*=-1
 samples=qs[:,:,None,:]+vec[:,:,None,:]*np.linspace(.10,.90,49)[None,None,:,None]
 def fetch(k):
  ps=samples+k*nr[:,:,None,:]
  return F._safe_bilinear(g,ps.reshape(-1,2)).reshape(len(qs),4,49)
 specs=[]
 for k in [4,7,11]:
  ia=fetch(k);oa=fetch(-k);specs.append((ia-oa)/(ia+oa+16))
 r=np.median(specs,axis=0);support=(r>.045).mean(-1);s=np.mean(np.clip(r,0,.30),axis=-1)
 vals=.65*support+.35*s/.30
 return .7*vals.mean(axis=1)+.23*np.min(vals,axis=1)+.07*np.sort(vals,axis=1)[:,1],support
def gate(r):
 c=r.get('cov')
 return bool(c and sum(x>=.35 for x in c)>=3 and min(c)>=.15)
