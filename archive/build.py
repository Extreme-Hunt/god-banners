import cv2, numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter as G
P='banners/'
Z=cv2.imread(P+'Zaros_banner.jpeg').astype(np.float32)/255
H,W=Z.shape[:2]
yy,xx=np.mgrid[:H,:W].astype(np.float32)
poly=np.array([[107,0],[401,0],[401,789],[254,826],[107,789]],np.int32)
cloth=np.zeros((H,W),np.uint8); cv2.fillPoly(cloth,[poly],255)
cloth=cv2.GaussianBlur(cloth,(3,3),0).astype(np.float32)/255
# --- blank cloth: rebuild the area behind the Zaros symbol
Y=Z.mean(2)
hole=((np.abs(xx-254)<122)&(yy>285)&(yy<553))
ok=((cloth>.99)&~hole&(np.abs(xx-254)<128)).astype(np.float32)
lum=G(Y*ok,(14,10))/np.maximum(G(ok,(14,10)),1e-4)     # local tone where known
base=lum.copy()
a,b=265,573
t=np.clip((yy-a)/(b-a),0,1); t=t*t*(3-2*t)
band=(yy>a)&(yy<b)
ra=lum[a-12:a].mean(0); rb=lum[b:b+12].mean(0)
ra=G(ra,8);rb=G(rb,8)
base=np.where(band,ra[None]*(1-t)+rb[None]*t,base)
detail=Y/np.maximum(lum,.02)
up=np.roll(detail,155,0); dn=np.roll(detail,-155,0)
s=np.clip((yy-400)/38,0,1); fill=(up*(1-s)+dn*s)*base
def ss(v): v=np.clip(v,0,1); return v*v*(3-2*v)
m=ss((126-np.abs(xx-254))/14)*ss((yy-275)/18)*ss((563-yy)/18)
B=Y*(1-m)+fill*m
def grade(L,stops):
    ks=[k for k,_ in stops]; out=np.zeros(L.shape+(3,),np.float32)
    for c in range(3): out[...,2-c]=np.interp(L,ks,[v[c]/255 for _,v in stops])
    return out
def height_godless(size):
    r=cv2.imread('refs/r8.png',-1).astype(np.float32)/255
    k=16; r=cv2.resize(r,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)
    red=G(r[...,2]*r[...,3],k*.45)
    return red>.27, red>.66
def height_seren(size):
    n=2048; m=np.zeros((n,n),np.uint8)
    c=n/2
    for r,v,rd in((930,255,60),(560,0,18)):
        q=np.zeros((n,n),np.uint8); d=r-rd
        pts=np.array([[c,c-d],[c+d,c],[c,c+d],[c-d,c]],np.int32); cv2.fillPoly(q,[pts],255)
        if rd: q=cv2.dilate(q,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rd+1,)*2))
        m[q>0]=v
    return m>0,m>0
def make(name,cst,wst,sym,sst,glow,size,cy=419):
    c=grade(B,cst); g=c.mean(2,keepdims=True); c=(g+(c-g)*.8)*np.interp(yy,[250,789],[.95,.72])[...,None]
    img=c.astype(np.float32)*cloth[...,None]
    img+=grade(Y,wst)*(1-cloth[...,None])
    full,top=sym(size)
    ys,xs=np.where(full); full=full[ys.min():ys.max()+1,xs.min():xs.max()+1]; top=top[ys.min():ys.max()+1,xs.min():xs.max()+1]
    f=size*4/full.shape[0]; dim=(round(full.shape[1]*f),size*4)
    full=cv2.resize(full.astype(np.float32),dim,interpolation=cv2.INTER_AREA)>.5
    top=cv2.resize(top.astype(np.float32),dim,interpolation=cv2.INTER_AREA)>.5
    pad=40; full=np.pad(full,pad); top=np.pad(top,pad)
    d=edt(full); d2=edt(top)
    hgt=np.minimum(d,46)*.45+np.minimum(d2,46)*.75      # ridge, with grooves at overlaps
    hgt=G(hgt,2.2); gy,gx=np.gradient(hgt)
    n=np.dstack([-gx,-gy,np.ones_like(gx)*.9]); n/=np.linalg.norm(n,axis=2,keepdims=True)
    l=np.array([-.45,-.75,.55]); l/=np.linalg.norm(l)
    sh=np.clip((n*l).sum(2),0,1)
    rng=np.random.default_rng(4)
    noise=G(rng.standard_normal(sh.shape),7); noise/=noise.std(); fine=G(rng.standard_normal(sh.shape),2); fine/=fine.std()
    L=np.clip(.16+.68*sh+.035*noise+.03*fine-.16*(full&~top),0,1)
    L*=np.linspace(1.08,.86,L.shape[0])[:,None]
    hh,ww=full.shape; dm=(ww//4,hh//4)
    al=cv2.resize(full.astype(np.float32),dm,interpolation=cv2.INTER_AREA); Ls=cv2.resize(L.astype(np.float32),dm,interpolation=cv2.INTER_AREA)
    y0=cy-dm[1]//2; x0=254-dm[0]//2
    A=np.zeros((H,W),np.float32); A[y0:y0+dm[1],x0:x0+dm[0]]=al
    LL=np.zeros((H,W),np.float32); LL[y0:y0+dm[1],x0:x0+dm[0]]=Ls
    tex=np.clip(detail,.8,1.2)
    halo=np.maximum(G(A,13)*.55,G(A,5)*.35)*cloth
    img+=halo[...,None]*np.array(glow[::-1],np.float32)/255*.55*tex[...,None]
    sd=G(np.roll(A,(4,2),(0,1)),2.5); img*=(1-.6*sd*(1-A))[...,None]
    img=img*(1-A[...,None])+grade(LL,sst)*A[...,None]
    cv2.imwrite(name.split('_')[0]+'_mask.png',(A*255).astype(np.uint8))
    cv2.imwrite(name,(np.clip(img,0,1)*255+.5).astype(np.uint8))
make('Seren_banner.png',
 [(0,(0,0,0)),(.13,(10,50,62)),(.25,(26,98,116)),(.45,(84,178,196)),(.7,(170,232,240)),(1,(255,255,255))],
 [(0,(0,0,0)),(.06,(8,29,35)),(.12,(20,58,68)),(.4,(80,150,160)),(1,(255,255,255))],
 height_seren,[(0,(48,66,92)),(.35,(128,152,182)),(.65,(206,222,236)),(1,(255,255,255))],(190,240,255),196)
make('Godless_banner.png',
 [(0,(0,0,0)),(.13,(56,42,6)),(.25,(112,86,14)),(.45,(196,160,52)),(.7,(242,218,130)),(1,(255,255,255))],
 [(0,(0,0,0)),(.06,(30,23,8)),(.12,(60,46,18)),(.4,(150,120,60)),(1,(255,255,255))],
 height_godless,[(0,(44,16,2)),(.35,(132,56,8)),(.65,(214,104,20)),(1,(255,196,110))],(255,190,80),212)
