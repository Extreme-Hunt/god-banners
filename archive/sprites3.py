import cv2,numpy as np
src=open('render.py').read()
head,body=src.split('def run(name):'); exec(head)
cut=body.split('    # ---- cloth silhouette')[0]+'    return A,es,I\n'
exec('def extract(name):'+cut)
LONG=1000   # working size of the longest side
def grade(L,stops):
    ks=[k for k,_ in stops]; o=np.zeros(L.shape+(3,),np.float32)
    for c in range(3): o[...,2-c]=np.interp(L,ks,[v[c]/255 for _,v in stops])
    return o
def ramp(c,hi=None):
    c=np.array(c,float); w=np.array([255,250,240.]); return [(0,c*.16),(.35,c*.62),(.65,c+(w-c)*.12),(1,c+(w-c)*.72)]
def crop(A,*r):
    ys,xs=np.where(A>.5); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; p=6
    A=np.pad(A,p); r=[np.pad(q,((p,p),(p,p),(0,0)) if q.ndim==3 else p,mode='edge') for q in r]
    s=(slice(y0,y1+2*p),slice(x0,x1+2*p)); return [A[s]]+[q[s] for q in r]
def fit(A,*r):
    f=LONG/max(A.shape); d=(round(A.shape[1]*f),round(A.shape[0]*f)); return [cv2.resize(q.astype(np.float32),d,interpolation=cv2.INTER_CUBIC if f>1 else cv2.INTER_AREA) for q in(A,)+r]
def relief(full,groove,stops,seed=4):
    rng=np.random.default_rng(seed); H,W=full.shape
    d=edt(full>.5); d2=edt((full>.5)&~(groove>.5)); h=G(np.minimum(d,52)*.5+np.minimum(d2,52)*.75,2.6)
    gy,gx=np.gradient(h); n=np.dstack([-gx,-gy,np.full_like(gx,.9)]); n/=np.linalg.norm(n,axis=2,keepdims=True)
    l=np.array([-.45,-.75,.55]); l/=np.linalg.norm(l); sh=np.clip((n*l).sum(2),0,1)
    L=.14+.66*sh+.04*noise(rng,H,W,30)+.03*noise(rng,H,W,8)-.18*groove*(full>.5)
    return grade(np.clip(L*np.linspace(1.08,.88,H)[:,None],0,1),stops)
def save(n,A,C):
    cv2.imwrite(f'spr/{n}.png',np.dstack([np.clip(C,0,1)*255,np.clip(A,0,1)*255]).round().astype(np.uint8)); print(n,A.shape,flush=True)
for n in():
    A,es,_=extract(n); A,es=crop(A,es); save(n,*fit(A,es))
FLAT={'Seren':((205,222,236),0),'Godless':((222,112,24),1),'Guthix':((34,196,142),0),'Sliske':((92,206,58),1),'Tumeken':((92,92,100),0),'Elidinis':((74,160,196),0),
 'Icthlarin':((214,180,56),0),'Amascut':((108,186,44),0),'Tuska':((22,176,126),0),'V':((222,142,40),1),'Marimbo':((214,196,40),0),'Brassica':((216,150,72),0)}
FN={'V':'V_Symbol','Brassica':'Brassica_Prime_symbol'}
for n,(c,g) in FLAT.items():
    if n not in('Marimbo','Tumeken'): continue
    r=cv2.imread(f"gods/{FN.get(n,n+'_symbol')}.png",-1).astype(np.float32)/255
    al=r[...,3]; V=r[...,:3].max(2)*al; k=1400/max(V.shape); V=np.clip(cv2.resize(V,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC),0,2); V=G(V,k*.42)
    m=np.percentile(V[V>.12],80); full=(V>.33*m)
    N,lab,st,_=cv2.connectedComponentsWithStats(full.astype(np.uint8)); full=np.isin(lab,[i for i in range(1,N) if st[i,4]>3000])
    if n in('Marimbo','Tumeken'):
        a2=np.pad(cv2.resize(al,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC),0); full=edt(G(a2,k*.4)>.93)>k*{'Marimbo':2.6,'Tumeken':4.2}[n]
        if n=='Marimbo': full=full|(V>.33*m)
    sm=max(k*.55,3); full=(G(full.astype(np.float32),sm)>.5)
    groove=(ss(((.62 if n=='Sliske' else .80)-V/m)/.12) if g else np.zeros_like(V))
    if n=='Sliske':          # keep eyes/mouth as dark carved recesses, not holes
        inv=(~full).astype(np.uint8); N,lab,st,_=cv2.connectedComponentsWithStats(inv); bg=lab[0,0]; groove=np.where(lab*(inv>0)*(lab!=bg)>0,1,groove); full=full|((inv>0)&(lab!=bg))
    if n=='Seren':
        z=1400; full=np.zeros((z,z),np.uint8); q=lambda R:np.array([[z/2,z/2-R],[z/2+R,z/2],[z/2,z/2+R],[z/2-R,z/2]],np.int32)
        cv2.fillPoly(full,[q(600)],1); full=cv2.dilate(full,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(61,61))); cv2.fillPoly(full,[q(385)],0); full=full>0; groove=np.zeros((z,z),np.float32)
    A=ss((G(full.astype(np.float32),2)-.5)*2+.5); A,groove=crop(A,groove.astype(np.float32)); A,groove=fit(A,groove)
    C=relief(A,np.clip(G(groove,1.5),0,1),ramp(c))
    if n=='Sliske': C*=(1-.72*ss(G(groove,2)))[...,None]
    save(n,A,C)
for n in():
    u=cv2.imread(f'up2/{n}.png').astype(np.float32)/255; al=cv2.imread(f'gods/{n}_symbol.png',-1)[...,3].astype(np.float32)/255
    al=cv2.resize(al,(u.shape[1],u.shape[0]),interpolation=cv2.INTER_CUBIC); A=ss((G(al,2.5)-.5)*2+.5)
    core=(al>.97).astype(np.float32); core=cv2.erode(core,np.ones((9,9))); f=G(u*core[...,None],8)/np.maximum(G(core,8),1e-3)[...,None]; u=np.where(core[...,None]>.5,u,f)
    save(n,*fit(*crop(A,u)))
TH={'Het':.36,'Crondis':.30,'Scabaras':.26,'Apmeken':.26}
for n in('Het','Crondis','Scabaras','Apmeken'):
    z=LONG; u=cv2.imread(f'up2/{n}.png').astype(np.float32)/255; u=cv2.resize(u,(z,z),interpolation=cv2.INTER_CUBIC); v=u.mean(2)
    yy,xx=np.mgrid[:z,:z]; r=np.hypot(xx-z/2+.5,yy-z/2+.5); R=z/2-8
    w_=(r<R*.80).astype(np.float32); v=np.where(w_>0,v,np.median(v[w_>0])); d=v-G(v,45); hi=np.percentile(d[w_>0],98.5); line=ss((G(d,2)/hi-TH[n]+.12)/.24)*w_; lb=(G(line,2.5)>.5)
    N,lab,st,_=cv2.connectedComponentsWithStats(lb.astype(np.uint8)); lb=np.isin(lab,[i for i in range(1,N) if st[i,4]>350])
    la=ss((G(lb.astype(np.float32),2)-.5)*1.6+.5)
    rng=np.random.default_rng(3); disc=np.clip(.17+.05*noise(rng,z,z,90)+.02*noise(rng,z,z,7)+.10*(1-(xx+yy)/z)+.03*noise(rng,z,z,2,40),.05,.5)[...,None]*np.array([1.06,1.,.97])
    rim=np.clip(1-np.abs(r-R*.955)/(R*.045),0,1); prof=np.sqrt(1-(1-rim)**2); prof[rim<=0]=0
    ldir=-((xx-z/2)*.45+(yy-z/2)*.8)/np.maximum(r,1)*np.sign(r-R*.955)*(1-rim)
    cop=grade(np.clip(.42+.38*ldir+.1*prof,0,1),ramp((212,136,86))); ra=ss(rim*8)[...,None]
    disc=disc*(1-.55*G((np.abs(r-R*.9)<8).astype(np.float32),8))[...,None]*(1-.6*np.roll(G(la,6),(6,5),(0,1)))[...,None]
    U=cv2.imread(f'up2/{n}.png').astype(np.float32)/255; h_=U.shape[0]; m_=U.max(2)-U.min(2); q=np.argwhere(G(m_,2)>.18); (ya,xa),(yb,xb)=q.min(0),q.max(0)
    U=cv2.resize(U[ya:yb+1,xa:xb+1],(z,z),interpolation=cv2.INTER_CUBIC); g=G(U,1.2).mean(2); inside=(r<R*.86).astype(np.float32)
    bgk=G(np.where(inside>0,np.minimum(g,.42),0),70)/np.maximum(G(inside,70),.02); t=np.clip(g-bgk,-.3,.7)
    li=ss((t-.03)/.17); dk=ss((-t-.05)/.12)
    base=.205+.035*noise(rng,z,z,60)+.018*noise(rng,z,z,6)+.02*noise(rng,z,z,2,40)+.07*(1-(xx+yy)/z)
    val=base*(1-.75*dk); hl=light(G(li,3)*16); sil=np.clip(.34+.46*np.clip(t,0,.5)/.4+.16*np.clip(hl,-1,1)+.03*noise(rng,z,z,5),0,.88)
    val=(val*(1-li)+sil*li)*inside+base*(1-inside)
    val*=1-.55*G((np.abs(r-R*.9)<8).astype(np.float32),8)
    C=np.clip(val,0,1)[...,None]*np.array([1.05,1.,.965]); C=C*(1-ra)+cop*ra
    save(n,ss((R-r)/2+.5),C)
