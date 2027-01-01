import sys,cv2,numpy as np
from scipy.ndimage import distance_transform_edt as edt
P='banners/'
def G(a,s): 
    a=a.astype(np.float32)
    if s>12:  # fast wide blur
        k=int(s//5); h,w=a.shape[:2]; q=cv2.resize(a,(max(w//k,1),max(h//k,1)),interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(q,(0,0),s/k),(w,h),interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(a,(0,0),s)
def ss(v): v=np.clip(v,0,1); return v*v*(3-2*v)
def noise(rng,H,W,s,sy=None):
    sy=sy or s; h,w=int(H/sy)+4,int(W/s)+4
    n=cv2.resize(rng.standard_normal((h,w)).astype(np.float32),(int(w*s),int(h*sy)),interpolation=cv2.INTER_CUBIC)[:H,:W]
    return n/n.std()
def light(h,kx=-.5,ky=-.85): # directional slope lighting, light from top-left
    gy,gx=np.gradient(h); return -(gx*-kx*-1+gy*ky*-1)*-1 if False else (gx*-kx+gy*-ky)
def run(name):
    rng=np.random.default_rng(sum(map(ord,name)))
    new=name in('Seren','Godless'); zf=new or name=='Zaros'
    src=cv2.imread(f'{name}_banner.png' if new else P+f'{name}_banner.'+('jpeg' if zf else 'jpg'))
    f=2 if zf else 4
    s0=cv2.fastNlMeansDenoisingColored(src,None,2,4,5,15)
    I=cv2.resize(s0,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
    H,W=I.shape[:2]; yy,xx=np.mgrid[:H,:W].astype(np.float32)
    L,R,E,T=(214,802,1578,1652) if zf else (228,856,1636,1708); C=(L+R)/2; hw=(R-L)/2
    es=cv2.imread(f'up/{name}.png'); es=cv2.resize(es,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255; es=es**1.6
    # ---- symbol mask
    if new: A=cv2.resize(cv2.imread(name+'_mask.png',0),(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
    else:
        b,g,r=[es[...,i] for i in range(3)]; mx=es.max(2)+.02
        m={'Saradomin':(r-b)/mx-.2,'Armadyl':(b-r)/mx-.30,'Bandos':(r-b)/mx-.24,'Zamorak':.30-(r-g)/mx,'Zaros':(b-g)/mx-.36}[name]
        A=G(ss(G(m,2)/.10+.5),1.2)
    box=(np.abs(xx-C)<hw*.80)&(yy>H*.25)&(yy<H*.57); A=A*box
    n,lab,st,_=cv2.connectedComponentsWithStats((A>.5).astype(np.uint8)); keep=np.isin(lab,[i for i in range(1,n) if st[i,4]>2500])
    inv=(~keep).astype(np.uint8); n,lab,st,_=cv2.connectedComponentsWithStats(inv); keep|=np.isin(lab,[i for i in range(1,n) if st[i,4]<500])
    kf=keep.astype(np.float32)
    if name=='Zaros':   # emblem is 8-fold symmetric: vote out glow-induced bumps
        yc,xc=np.where(keep); cx,cy=(xc.min()+xc.max())/2,(yc.min()+yc.max())/2; r=240; g=np.arange(-r,r+1,dtype=np.float32); gx_,gy_=np.meshgrid(g,g)
        t=cv2.remap(kf,gx_+np.float32(cx),gy_+np.float32(cy),cv2.INTER_LINEAR); v=[np.rot90(q_,k) for q_ in(t,t[:,::-1]) for k in range(4)]
        t=np.median(np.stack(v),0); t=(G(t,3)>.5).astype(np.float32); kf[:]=0; x0,y0=int(round(cx))-r,int(round(cy))-r; kf[y0:y0+2*r+1,x0:x0+2*r+1]=t
    if name=='Bandos':
        el=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23)); kf=cv2.morphologyEx(kf,cv2.MORPH_CLOSE,el); kf=(G(kf,3.5)>.5).astype(np.float32)
    A=ss((G(kf,2.2)-.5)*2.2+.5)
    if not new:         # pull emblem colour outwards so no background shows at the rim
        core=cv2.erode((kf*keep).astype(np.float32),np.ones((9,9))); es0=es
        for sg in(3,7,16): 
            n_=G(core,sg)[...,None]; ext=G(es0*core[...,None],sg)/np.maximum(n_,1e-4); z=(core[...,None]<.5)&(n_>.02)
            es=np.where(z,ext,es); 
            es0=es; core=np.maximum(core,(n_[...,0]>.02).astype(np.float32))
    cv2.imwrite(f'dbg_{name}.png',(A*255).astype(np.uint8))
    # ---- cloth silhouette with slightly irregular edge
    wob=noise(rng,H,W,60)*1.2+noise(rng,H,W,9)*.5
    tip=E+(T-E)*(1-np.abs(xx-C)/hw)
    d=np.minimum(np.minimum(xx-L,R-xx),(tip-yy)*.97)+wob        # distance inwards from hem
    cl=np.clip(d+.5,0,1)
    ins=((xx>L+3)&(xx<R-3)&(yy<tip-4)).astype(np.float32)
    # ---- clean tone for cloth (stitches and symbol removed) and wall
    es_st=np.minimum(np.minimum(xx-L,R-xx),tip-yy); hole=cv2.dilate((A>.03).astype(np.uint8),np.ones((13,13)))
    ok=ins*(1-hole)*((es_st<8)|(es_st>42)|(yy>E-50)&(es_st>42))
    num=G(I*ok[...,None],9); den=G(ok,9)[...,None]; num2=G(I*ok[...,None],40); den2=G(ok,40)[...,None]
    w=np.clip(den*3,0,1); ct=num/np.maximum(den,1e-3)*w+num2/np.maximum(den2,1e-3)*(1-w)
    wo=((es_st<-14)).astype(np.float32); wt=G(I*wo[...,None],5)/np.maximum(G(wo,5),1e-3)[...,None]
    wt2=G(I*wo[...,None],45)/np.maximum(G(wo,45),1e-3)[...,None]; q=np.clip(G(wo,5)*2,0,1)[...,None]; wt=wt*q+wt2*(1-q)
    # ---- folds: long soft vertical drapes
    u=(xx-C)/hw; dr=noise(rng,H,W,900,700)*.10
    fold=np.zeros_like(u)
    for k,a in((2.3,1.),(4.1,.55),(7.3,.28)):
        fold+=a*np.sin(np.pi*k*(u+dr*(1+.3*k/4))+rng.uniform(0,6.28))
    fold=fold/1.2*ss(.45+yy/H)+.25*noise(rng,H,W,260,520)
    # ---- weave
    per=8.0; bx=xx+fold*3+noise(rng,H,W,120)*1.3; by=yy+4*np.sin(u*2.2)+noise(rng,H,W,120)*1.3+fold*2
    ix=np.floor(bx/per); iy=np.floor(by/per); fx=bx/per-ix-.5; fy=by/per-iy-.5
    tj=rng.standard_normal(4096).astype(np.float32); vx=tj[(ix.astype(int))%4096]; vy=tj[(iy.astype(int)+1777)%4096]
    over=((ix+iy)%2==0)
    hwarp=np.sqrt(np.clip(1-(fx*2)**2,0,1))*(.62+.38*np.cos(np.pi*fy)); hweft=np.sqrt(np.clip(1-(fy*2)**2,0,1))*(.62+.38*np.cos(np.pi*fx))
    wv=np.where(over,hwarp,hweft); fib=np.where(over,noise(rng,H,W,1.5,7),noise(rng,H,W,7,1.5))
    weave=(wv-.62)*.62+.07*fib+np.where(over,vx,vy)*.055
    slub=np.clip(noise(rng,H,W,60,3)-2.1,0,2)*.10+np.clip(noise(rng,H,W,3,60)-2.1,0,2)*.10
    # ---- tone-on-tone damask lattice
    p=hw*2/5; du=(xx-C)/p; dv=(yy-E)/p*.72
    a1=(du+dv)%1-.5; a2=(du-dv)%1-.5
    lat=np.minimum(.5-np.abs(a1),.5-np.abs(a2)); line=ss((.055-lat)/.02)+ss(1-np.abs(lat-.10)/.012)*.7
    ca=np.abs(a1)+np.abs(a2); q4=np.hypot(a1,a2); th=np.arctan2(a2,a1); petal=ss((.20*np.abs(np.cos(2*th))+.045-q4)/.02)-ss((.05-q4)/.015)*.8
    dam=np.clip(line+petal,0,1)*ss((es_st-66)/8)*(1-ss(G(A,16)*3))
    wear=ss(.62+.30*noise(rng,H,W,150)); dam*=wear
    damH=G(dam,1.6)
    # ---- hem: rolled cord, inner braid, cross stitches
    cord=np.sqrt(np.clip(1-((d-7)/7)**2,0,1)); tw=.5+.5*np.sin((xx+yy+np.where(xx>C,-2*xx,0))*2*np.pi/15); cordS=cord*(.55+.45*tw)
    bd=np.abs(es_st-54); braid=np.clip(1-(bd/6)**2,0,1)*(.45+.55*np.abs(np.sin((np.where(yy>E-54,xx,yy))*np.pi/13+np.sign(es_st-54)*.8)))
    X=np.zeros((H,W),np.float32); Xh=np.zeros((H,W),np.float32); step=26.4 if zf else 28.
    pts=[]
    y=E-28
    while y>-20: pts+=[(L+27,y,0),(R-27,y,0)]; y-=step
    nb=int(hw/step)
    for i in range(1,2*nb): 
        px=L+27+(2*hw-54)*i/(2*nb); pts.append((px,E+(T-E)*(1-abs(px-C)/hw)-29,1))
    for px,py,_ in pts:
        a=rng.normal(0,.07); rad=9.5+rng.normal(0,.5); y0,y1,x0,x1=int(max(py-18,0)),int(max(py+18,0)),int(px-18),int(px+18)
        if y1<=y0: continue
        dx=xx[y0:y1,x0:x1]-px; dy=yy[y0:y1,x0:x1]-py; rx=dx*np.cos(a)+dy*np.sin(a); ry=-dx*np.sin(a)+dy*np.cos(a)
        for kk,(s_,t_) in enumerate(((rx,ry),(ry,rx))):
            wd=3.5*(1-.35*(np.abs(s_)/rad)**2); hh=np.sqrt(np.clip(1-(t_/wd)**2,0,1))*(np.abs(s_)<rad)
            strand=.75+.25*np.sin((s_+t_*1.4)*2*np.pi/4.2)
            v=hh*(1+.35*kk)*(1-.35*(np.abs(s_)/rad)**2); better=v>Xh[y0:y1,x0:x1]
            Xh[y0:y1,x0:x1]=np.where(better,v,Xh[y0:y1,x0:x1]); X[y0:y1,x0:x1]=np.where(better,ss(hh*3)*strand,X[y0:y1,x0:x1])
    # ---- cloth shading
    relief=light(fold*26)*.52+light(damH*3.2)*.12+light(cord*7)*.20+light(G(braid,1)*3)*.25
    sh=1+weave*(1-.7*ss(cord*2))+slub+np.clip(relief,-.45,.5)+.24*damH+.05*noise(rng,H,W,45)
    cc=ct*sh[...,None]
    tint=ct/np.maximum(ct.mean(2,keepdims=True),1e-3)
    lum=ct.mean(2)
    cc=cc*(1-cord[...,None]*.9)+cord[...,None]*.9*(ct*(.55+1.0*cordS+.0*tw)[...,None])
    br=np.clip(braid*1.3,0,1)[...,None]; cc=cc*(1-br*.8)+br*.8*ct*(.75+.85*braid)[...,None]
    cc*= (1-.45*np.roll(G((Xh>.1).astype(np.float32),2.5),(3,2),(0,1)))[...,None]
    xm=np.clip(X*1.6,0,1)[...,None]; thr=(ct*.8+lum[...,None]*.9+.012)*(.55+.65*X+.25*Xh)[...,None]
    cc=cc*(1-xm)+thr*xm
    # ---- wall
    fr=sum(noise(rng,H,W,s)*a for s,a in((420,9),(170,6),(70,3.2),(28,1.5),(11,.75),(4.5,.38),(2,.16)))
    bw,bh=560,300; jx=noise(rng,H,W,160)*7+noise(rng,H,W,35)*2.5; jy=noise(rng,H,W,160)*7+noise(rng,H,W,35)*2.5
    row=np.floor((yy+jy+110)/bh); off=(row*37%3)*bw*.33+(row%2)*bw*.5; fxb=(xx+jx+off)%bw; fyb=(yy+jy+110)%bh
    jd=np.minimum(np.minimum(fxb,bw-fxb),np.minimum(fyb,bh-fyb)); worn=ss(.52+.42*noise(rng,H,W,330)); groove=-(1-ss(jd/13))*7*worn
    col=np.floor((xx+jx+off)/bw); btone=tj[((row*31+col*7).astype(int)+900)%4096]*.05*worn
    pits=-np.clip(noise(rng,H,W,13)-1.75,0,1.2)*3.2-np.clip(noise(rng,H,W,34)-2.0,0,1)*5
    cr=np.zeros((H,W),np.uint8)
    def crack(x,y,a,n,t):
        aa=a
        for i in range(n):
            a+=rng.normal(0,.5); l=rng.uniform(6,17); X2,Y2=x+np.cos(a)*l,y+np.sin(a)*l
            cv2.line(cr,(int(x*8),int(y*8)),(int(X2*8),int(Y2*8)),255,max(1,round(t*(1-i/n)+.4)),cv2.LINE_AA,3); x,y=X2,Y2
            a+=(aa-a)*.22; aa+=rng.normal(0,.06)
            if t>1.2 and rng.random()<.07: crack(x,y,a+rng.choice([-1,1])*rng.uniform(.5,1.1),n//3,t*.55)
    for _ in range(20):
        a0=rng.uniform(0,6.28); crack(rng.uniform(R+20,W*.95),rng.uniform(H*.06,H*.84),a0,int(rng.integers(14,60)),rng.uniform(1.2,4.2))
    crk=G(cr.astype(np.float32)/255,.8)
    hW=fr+groove+pits-crk*4
    shw=1+np.clip(light(hW)*.42,-.55,.75)+btone-.6*crk-.30*(1-ss(jd/7))*worn+.05*noise(rng,H,W,90)+.04*noise(rng,H,W,1.6)
    ww=wt*np.clip(shw,.1,2.2)[...,None]*1.06
    sil=G(cl,16); sil=np.roll(sil,(14,16),(0,1)); ww*=(1-.62*sil*(1-0*cl))[...,None]
    out=ww*(1-cl[...,None])+cc*cl[...,None]
    # ---- glow behind the symbol as in the original
    gl=np.clip(G(np.where((hole>0)[...,None],0,I-ct),4),0,1)*ss(1-(np.hypot((xx-C)/hw,(yy-H*.42)/hw)-.75)/.2)[...,None]*(es_st>60)[...,None]
    halo=(G(A,26)*.6+G(A,9)*.4)
    prox=G(A,3)>.002
    out+=gl*(1+weave)[...,None]*.9
    if new or name in('Zaros','Bandos','Saradomin'): 
        gc={'Seren':(255,235,185),'Godless':(70,170,240),'Zaros':(150,190,190),'Bandos':(150,190,190),'Saradomin':(215,195,140)}[name]
        out+=(halo*.20*(1+weave*1.4)*cl)[...,None]*np.array(gc,np.float32)/255*(.35+1.6*ct.mean(2,keepdims=True))
    # ---- symbol: crisp upscaled art plus hammered metal, worn edge
    out*=(1-.65*np.roll(G(A,8),(10,6),(0,1))*(1-A)-.0)[...,None]
    dd=edt(A>.5).astype(np.float32); bev=G(np.minimum(dd,9),1.3)
    ham=G(noise(rng,H,W,22),2)*1.1+noise(rng,H,W,8)*.35+noise(rng,H,W,3)*.12
    scr=np.zeros((H,W),np.uint8)
    for _ in range(170):
        x=rng.uniform(L,R);y=rng.uniform(H*.25,H*.56);a=rng.normal(.7,.5);l=rng.uniform(12,60); cv2.line(scr,(int(x*8),int(y*8)),(int((x+np.cos(a)*l)*8),int((y+np.sin(a)*l)*8)),int(rng.integers(60,200)),1,cv2.LINE_AA,3)
    scr=scr.astype(np.float32)/255
    ln=np.exp(-((dd-15)/1.9)**2)                           # engraved line following the outline
    ms=1+np.clip(light(ham)*.34,-.28,.34)+np.clip(light(bev)*.38,-.38,.5)+light(-ln*3)*.22-.22*ln+np.clip(light(-scr*2),-.2,.25)*.5
    sy=G(es,.8)
    syh=sy*ms[...,None]+(np.clip(light(bev),0,1)*.10*np.exp(-dd/6))[...,None]
    out=out*(1-A[...,None])+syh*A[...,None]
    # ---- keep the original global light
    o=np.clip(out,0,1); kk=np.clip((I.max(2,keepdims=True)-.004)/.03,0,1); o=I*(1-kk)*.9+o*kk
    corr=(G(I,60)+.004)/(G(o,60)+.004); o=o*np.clip(corr,.75,1.35)
    o+=rng.normal(0,.0022,(H,W,1)).astype(np.float32)
    cv2.imwrite(f'out/{name}_banner_detailed.png',(np.clip(o,0,1)*255+.5).astype(np.uint8)); print(name,W,H,flush=True)
for n in sys.argv[1:]: run(n)
