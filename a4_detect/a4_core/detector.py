"""A4 refinement with observed edges, camera model and occlusion evidence."""
import numpy as np
from itertools import combinations
from time import perf_counter
import compare_geometry as g

def mask_fast(im):
    cv=g.cv
    lab=cv.cvtColor(im,cv.COLOR_BGR2LAB).astype('float32')
    a,b=lab[:,:,1]-128,lab[:,:,2]-128
    # A seed independent of the paper candidate. Flooring is not assumed to be wood or any color.
    seed=np.uint8((a>3)&(a>.29*np.maximum(b,0)+1)&(lab[:,:,0]>24)&(lab[:,:,0]<232))
    seed=cv.morphologyEx(seed,cv.MORPH_CLOSE,np.ones((11,11),np.uint8))
    n,ids,stats,_=cv.connectedComponentsWithStats(seed)
    if n<2:return np.zeros(seed.shape,np.uint8)
    best=1+stats[1:,4].argmax()
    if stats[best,4]<.007*seed.size:return np.zeros(seed.shape,np.uint8)
    return np.uint8(ids==best)

def paper_gray(im):
    cv=g.cv
    lab=cv.cvtColor(im,cv.COLOR_BGR2LAB).astype(float)
    gray=np.uint8(np.clip(cv.GaussianBlur(lab[:,:,0]+1.2*(128-lab[:,:,2]),(7,7),0),0,255))
    return gray

def prep(im):
    gray=paper_gray(im)
    return gray,g.cv.createLineSegmentDetector(g.cv.LSD_REFINE_STD).detect(gray)[0]

def detect_segments(im,mask=None):
    gray,raw=prep(im); h,w=gray.shape
    if raw is None:return np.zeros((0,3))
    picks=[]
    cv=g.cv
    chrom=cv.GaussianBlur(cv.cvtColor(im,cv.COLOR_BGR2LAB)[:,:,2],(5,5),0)
    br=cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(chrom)[0]
    if br is not None:raw=np.concatenate([raw,br],axis=0)
    ds=None if mask is None or not mask.any() else cv.distanceTransform(1-mask,cv.DIST_L2,3)
    for seg in raw.reshape(-1,4):
        a,b,ang,n,L=g.F.line_geom(seg)
        if L<.045*min(w,h):continue
        c=max(g.base.local_segment(gray,seg),g.base.local_segment(chrom,seg))
        if c<.027:continue
        x,y=np.rint((a+b)/2).astype(int); distance=0 if ds is None else ds[min(h-1,max(0,y)),min(w-1,max(0,x))]
        picks.append((L*c/(1+3*(distance/(.20*min(w,h)))**2),a,b,L))
    # Merge near-collinear visible pieces without requiring a fixed image orientation.
    groups=[]
    for score,a,b,L in sorted(picks,key=lambda f:-f[0])[:60]:
        d=(b-a)/L; n=np.array([-d[1],d[0]])
        for k,(_,l,pts) in enumerate(groups):
            if abs(l[:2]@n)>.997 and abs(l[:2]@a+l[2])<5 and abs(l[:2]@b+l[2])<5:
                p=np.vstack([pts,a,b]);c=p.mean(axis=0)
                v=np.linalg.svd(p-c,full_matrices=False)[2][0]; l=np.r_[-v[1],v[0], v[1]*c[0]-v[0]*c[1]]
                groups[k]=(score+groups[k][0],l,p)
                break
        else:groups.append((score,np.r_[n,-n@a],np.array([a,b])))
    return np.array([e[1] for e in sorted(groups,key=lambda z:-z[0])[:23]]).reshape(-1,3)

def intersections(a,b):
    x=np.cross(a,b)
    return x[:2]/x[2] if abs(x[2])>1e-8 else None

def pose_candidates(lines,w,h,fp=None):
    """Two long-side image lines + front-edge image line. Infer the rear plane edge."""
    out=[]
    fs=[fp] if fp else np.array([.65,.75,.85])*max(w,h)
    p0=np.array([w/2,h/2])
    # Projective diagonal can be weakly determined on nearly fronto-parallel images.
    for i,j in combinations(range(len(lines)),2):
        left,right=lines[i],lines[j]
        if abs(left[:2]@right[:2])<.75: continue
        vp=np.cross(left,right)
        if np.linalg.norm(vp)<1e-6:continue
        for k,front in enumerate(lines):
            if k in (i,j) or max(abs(front[:2]@left[:2]),abs(front[:2]@right[:2]))>.86:continue
            a,b=intersections(left,front),intersections(right,front)
            if a is None or b is None or not (0<=a[0]<w and 0<=b[0]<w and 0<=a[1]<h and 0<=b[1]<h):continue
            d=b-a
            if not .095*min(h,w)<np.linalg.norm(d)<.90*max(h,w):continue
            for f in fs:
                rr=np.r_[(a-p0)/f,1.]; ss=np.r_[(b-p0)/f,1.]
                v=np.r_[(vp[:2]-p0*vp[2])/f,vp[2]];v/=np.linalg.norm(v)
                dot0=rr@v;dot1=ss@v
                scale=dot0/dot1 if abs(dot1)>.015 else 1.
                if not .5<scale<2.:continue
                # When the direction puts both dot products near zero, the represented plane is near frontal.
                A=rr; B=ss*scale
                scale_m=g.RATIO*np.linalg.norm(A-B)
                for s in (-1,1):
                    C=B+s*scale_m*v;D=A+s*scale_m*v
                    if min(C[2],D[2])<=.15:continue
                    q=np.array([a,b,C[:2]/C[2]*f+p0,D[:2]/D[2]*f+p0])
                    if (q.min()<-1 or q[:,0].max()>w or q[:,1].max()>h):continue
                    if g.cv.contourArea(q.astype('float32'))<.025*w*h:continue
                    out.append(g.F.order_quad(q))
    for ids in combinations(range(len(lines)),4):
        # Three cyclic arrangements per four unoriented lines; require opposing pairs broadly aligned.
        a,b,c,d=[lines[i] for i in ids]
        for p,r,q,s in [(a,b,c,d),(a,c,b,d),(a,d,b,c)]:
            if min(abs(p[:2]@r[:2]),abs(q[:2]@s[:2]))<.75:continue
            pts=[intersections(x,y) for x,y in [(p,q),(p,s),(r,s),(r,q)]]
            if any(x is None for x in pts):continue
            t=np.asarray(pts)
            if t.min()<1 or t[:,0].max()>w-1 or t[:,1].max()>h-1:continue
            if not g.cv.isContourConvex(t.astype('float32')) or g.cv.contourArea(t.astype('float32'))<.025*w*h:continue
            out.append(g.F.order_quad(t))
    return out

def region_candidates(im):
    cv=g.cv;h,w=im.shape[:2]
    lab=cv.cvtColor(im,cv.COLOR_BGR2LAB)
    L,a,b=cv.split(cv.GaussianBlur(lab,(7,7),0))
    floor=cv.GaussianBlur(L,(0,0),25)
    out=[]
    bc=[int(np.percentile(b,t)) for t in (12,25,40)]
    masks=[(b<=thr)&(L>=np.percentile(L,38)) for thr in sorted(set(bc))]
    masks.extend([(abs(a.astype(int)-128)<=7)&(b<=128)&(L>135),
                  (L.astype(float)-floor>=5)&(abs(a.astype(int)-128)<11)])
    for mk in masks:
        mk=cv.morphologyEx(np.uint8(mk),cv.MORPH_CLOSE,np.ones((11,11),np.uint8))
        cnt,_=cv.findContours(mk,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnt,key=cv.contourArea,reverse=True)[:7]:
            if cv.contourArea(c)<.013*w*h:continue
            hull=cv.convexHull(c);peri=cv.arcLength(hull,True)
            for e in (.012,.022,.035):
                ap=cv.approxPolyDP(hull,e*peri,True)
                if len(ap)==4:out.append(g.F.order_quad(ap))
            if cv.contourArea(hull)>.55*cv.contourArea(cv.boxPoints(cv.minAreaRect(c))):
                out.append(g.F.order_quad(cv.boxPoints(cv.minAreaRect(c))))
    return out

def supports(im,mask,q):
    cv=g.cv
    v=np.roll(q,-1,axis=0)-q
    L=np.linalg.norm(v,axis=1)
    n=np.stack([-v[:,1],v[:,0]],axis=1)/np.maximum(1,L[:,None])
    if np.mean(np.sum(n*(q.mean(axis=0)-q),axis=1))<0:n=-n
    s=q[:,None,:]+v[:,None,:]*np.linspace(.035,.965,57)[None,:,None]
    def f(a,p):return g.F._safe_bilinear(a,p.reshape(-1,2)).reshape(4,57)
    gray=paper_gray(im).astype('float32')
    pairs=[]
    for k in [4,7,11]:
        i=f(gray,s+k*n[:,None,:]);o=f(gray,s-k*n[:,None,:]);pairs.append((i-o)/(i+o+16))
    edge=np.median(pairs,axis=0)>.045
    mm=cv.dilate(mask,np.ones((7,7),np.uint8)).astype('float32')
    occ=f(mm,s)>.6
    visible=(~occ).sum(axis=1)
    obs=(edge&~occ).sum(axis=1)
    return (obs/np.maximum(visible,1)),occ.mean(axis=1),obs,edge.mean(axis=1)

# Inside the A4, a mask pixel whose colour (Lab a, b) is within PAPER_CHROMA of the paper's own
# colour is "paper-like". Tinted paper next to the foot (reflected skin light, warm shadows) passes
# the skin seed in mask_fast and can spread the outline over the sheet.
PAPER_CHROMA=8.0
# Paper-like regions larger than this share of the sheet, or reaching the sheet border and larger
# than EDGE_FRAC, are removed. Small ones (toenails, toe gaps, the blend at the outline) are kept.
BIG_FRAC=.02
EDGE_FRAC=.002

def refine_on_paper(im,mask,q):
    """Drop regions of the foot mask that are really tinted paper. Pixels outside the sheet are untouched."""
    if im is None or q is None:return mask
    cv=g.cv; m=np.asarray(mask)>0; h,w=m.shape
    poly=np.zeros((h,w),np.uint8); cv.fillConvexPoly(poly,np.rint(np.asarray(q,dtype=np.float64)).astype(np.int32),1)
    inside=poly>0; area=int(inside.sum())
    if area<1000:return mask
    core=cv.erode(poly,np.ones((7,7),np.uint8))>0
    paper=core&~m
    if paper.sum()<.05*area:return mask
    lab=cv.cvtColor(im,cv.COLOR_BGR2LAB).astype(np.float32)
    ref=np.median(lab[paper],axis=0)
    weak=np.uint8(m&inside&(np.hypot(lab[...,1]-ref[1],lab[...,2]-ref[2])<PAPER_CHROMA))
    n,ids,st,_=cv.connectedComponentsWithStats(weak,connectivity=8)
    if n<2:return mask
    touch=np.zeros(n,bool); touch[np.unique(ids[inside&~core&(weak>0)])]=True
    size=st[:,cv.CC_STAT_AREA]
    drop=(size>BIG_FRAC*area)|(touch&(size>EDGE_FRAC*area)); drop[0]=False
    if not drop.any():return mask
    return np.uint8(m&~drop[ids])

def foot_axis_angle(xin,yy):
    """Angle between the A4 long side and the line from the heel centre to the forefoot centre.
    The middle of the outline is not used: a foot that widens more on one side tilts that part
    even when the foot itself is parallel to the sheet."""
    if len(xin)<100:return None
    L=float(np.percentile(xin,99.6))
    def centre(a,b):
        sel=(xin>=a*L)&(xin<=b*L)
        if sel.sum()<30:return None
        cols=xin[sel].astype(int); n=np.bincount(cols); s=np.bincount(cols,weights=yy[sel])
        ok=n>0
        return float(np.mean(np.nonzero(ok)[0])),float(np.mean(s[ok]/n[ok]))
    heel,fore=centre(.03,.12),centre(.80,.90)
    if heel is None or fore is None or fore[0]-heel[0]<20:return None
    return float(np.degrees(np.arctan2(abs(fore[1]-heel[1]),fore[0]-heel[0])))

def pose_check(im,mask,q):
    cv=g.cv; mask=refine_on_paper(im,mask,q); h,w=mask.shape
    # Build canonical paper with x along the long axis.
    rr=g.geometry(q,w,h)[2]
    s=q if rr>1 else np.roll(q,-1,axis=0)
    dest=np.float32([[0,0],[296,0],[296,209],[0,209]])
    tr=cv.getPerspectiveTransform(s.astype('float32'),dest)
    y,x=np.where(mask)
    if not len(x):return dict(foot_status='uncertain',rear_edge=None)
    # Foot pixels on the paper must form a substantial connected region, not a stray floor patch.
    m=cv.warpPerspective(mask,tr,(297,210),flags=cv.INTER_NEAREST)
    n,l,st,_=cv.connectedComponentsWithStats(m)
    if n<2 or st[1:,4].max()<900:return dict(foot_status='outside_or_uncertain',rear_edge=None)
    m=np.uint8(l==1+st[1:,4].argmax())
    hit=[float(m[:,0:6].sum()),float(m[:,-6:].sum())]
    if max(hit)<35 or min(hit)>.55*max(hit):return dict(foot_status='orientation_uncertain',rear_edge=None)
    rear=int(hit[1]>hit[0]);ei=1 if rear else 3
    first=np.where(np.all(np.isclose(q,s[ei]),axis=1))[0][0]
    yy,xx=np.where(m)
    span=float(np.ptp(xx)); coverage=float(m.mean())
    # Keep the visible lower silhouette for measurements; these are plane estimates, not physical validation.
    xin=(296-xx) if rear else xx
    ang=foot_axis_angle(xin,yy)
    near_heel=int((xin<5).sum())
    physical=bool(95<=span<=287 and .045<coverage<.68)
    x99=np.percentile(xin,99.6)
    widths=[]
    for xx0 in range(int(.45*x99),int(.85*x99)+1):
        z=yy[abs(xin-xx0)<=1]
        if len(z)>=8:widths.append(float(np.percentile(z,98)-np.percentile(z,2)))
    return dict(foot_status='plausible' if physical else 'outside_or_uncertain',rear_edge=int(first),
        heel_contact=near_heel>=30,parallel_deg=ang,parallel_pass=bool(ang is not None and ang<=15),
        footprint_px=int(m.sum()), plane_length_mm=float(x99*297/296), plane_width_mm=max(widths,default=None))

def detect(im,view='unknown',focus=None,mask_provider=None,paper_provider=None,manual=None,mask_sink=None):
    t=perf_counter();cv=g.cv;h,w=im.shape[:2]
    old=g.detect(im,'unbounded_phone',focus)
    mask=mask_fast(im) if mask_provider is None else mask_provider(im)
    def pose(z):return pose_check(im,mask,np.asarray(z))
    prior=pose(old['q']) if old['q'] is not None else dict(foot_status='uncertain',rear_edge=None)
    ans={**old,**prior,'route':'geometry_v1','old_pass':old['passed'],'view':view}
    if manual is not None:
        q=g.F.order_quad(manual)
        if not cv.isContourConvex(q.astype('float32')) or cv.contourArea(q.astype('float32'))<.015*w*h or q.min()<0 or q[:,0].max()>=w or q[:,1].max()>=h:
            raise ValueError('점 네 개는 화면 안의 볼록한 종이 모서리여야 합니다.')
        ans.update(q=q.tolist(),passed=True,route='manual_corners',reason='manual_unverified',**pose(q))
    elif not old['passed']:
        candidates=region_candidates(im)+pose_candidates(detect_segments(im,mask),w,h,focus)
        if paper_provider is not None:
            paper=np.uint8(paper_provider(im)>0);cnt,_=cv.findContours(paper,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            for c in sorted(cnt,key=cv.contourArea,reverse=True)[:4]:
                hull=cv.convexHull(c);peri=cv.arcLength(hull,True)
                for e in [.015,.025,.04]:
                    approx=cv.approxPolyDP(hull,e*peri,True)
                    if len(approx)==4:candidates.append(g.F.order_quad(approx))
        if old['q'] is not None:candidates.append(np.asarray(old['q']))
        pool=list({tuple(np.rint(q/5).ravel()):q for q in candidates}.values())
        pairs=[(q,g.geometry(q,w,h,focus)) for q in pool]
        pairs=[(q,z) for q,z in pairs if z[0]<.2]
        ans['extra_candidates']=len(pool);ans['extra_geometry_pass']=len(pairs)
        if pairs:
            a=np.array([q for q,_ in pairs]); rankim=cv.cvtColor(paper_gray(im),cv.COLOR_GRAY2BGR); metric=[g.base.metric(a[k:k+192],rankim) for k in range(0,len(a),192)]
            scores=np.concatenate([z[0] for z in metric]); cov=np.concatenate([z[1] for z in metric])
            # Highest minimum evidence on the three best supported edges, not on the hidden fourth edge.
            rank=np.argsort(-(0.35*scores+.65*np.sort(cov,axis=1)[:,1:].mean(axis=1)))[:30]
            selected=[]
            for k in rank:
                q,geom=pairs[k]; meta=pose(q);rear=meta['rear_edge']
                if rear is None or meta['foot_status']!='plausible' or (view=='top' and not meta.get('parallel_pass')):continue
                vis,occ,n,raw=supports(im,mask,q)
                ix=[i for i in range(4) if i!=rear]
                if min(raw[ix])<.47 or min(vis[ix])<.55 or min(n[ix])<19:continue
                # Known occlusion is necessary, and visible residual edge must support restoration.
                if not ((occ[rear]>=.28 and vis[rear]>=.26 and n[rear]>=6) or min(raw)>=.31):continue
                sc=.5*raw[ix].mean()+.25*min(raw[ix])+.15*vis[rear]+.1*(1-geom[0])
                selected.append((sc,q,geom,meta,raw,vis,occ))
            if selected:
                _,q,z,meta,raw,vis,occ=max(selected,key=lambda v:v[0])
                ans.update(q=q.tolist(),passed=True,route='visible_edges_pose',reason='pass_inferred_edge',geometry=z,
                           cov=raw.tolist(),visible_cov=vis.tolist(),occlusion=occ.tolist(),**meta)
    # Avoid turning uncertain masks into hard negatives on the validated legacy path.
    # A suspect footprint blocks exporting metric measurements independently of A4-only pass.
    ans['metric_ready']=bool(ans['passed'] and ans['foot_status']=='plausible' and ans.get('heel_contact') and (view!='top' or ans.get('parallel_pass')))
    if not ans['passed']:
        ans['advice']='A4 네 모서리와 발끝이 화면 안에 오게 하고, 다리가 가린 쪽의 양끝이 보이게 다시 찍어 주세요. 또는 모서리 4점을 직접 지정하세요.'
    elif not ans['metric_ready']:
        ans['advice']='발 검출 또는 자세를 확인하지 못했습니다. 뒤꿈치를 짧은 변에 맞추고 발을 A4 긴 변과 평행하게 놓은 뒤 다시 찍어 주세요.'
    else:ans['advice']=None
    # Hand over the same paper-cleaned mask that the measurements used for the final sheet.
    if mask_sink is not None: mask_sink(refine_on_paper(im,mask,ans.get('q')) if ans.get('q') is not None else mask)
    ans['ms']=round((perf_counter()-t)*1000,2)
    return ans
