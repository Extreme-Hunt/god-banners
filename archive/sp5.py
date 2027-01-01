exec(open('sprites.py').read().split("for n in('Saradomin'")[0])
def load(n):
    r=cv2.imread(f'osrs/{n}_symbol.png',-1).astype(np.float32)/255; print(n,r.shape,'alpha pct',np.percentile(r[...,3][r[...,3]>.02],[5,50,95]).round(2)); return r
for n in('Ralos','Ranul'):
    r=np.pad(load(n),((20,20),(20,20),(0,0))); al=r[...,3]/np.percentile(r[...,3][r[...,3]>.02],60); al=np.clip(al,0,1)
    A=ss((G((al>.5).astype(np.float32),2.5)-.5)*2+.5); core=cv2.erode((al>.9).astype(np.float32),np.ones((5,5)))[...,None]
    f=G(r[...,:3]*core,5)/np.maximum(G(core[...,0],5),1e-3)[...,None]; C=np.where(core>.5,r[...,:3],f)
    A,C=fit(*crop(A,C)); m=C.mean(2,keepdims=True); C=np.clip((m+(C-m)*1.25-.45)*1.2+.50,0,1)
    rng=np.random.default_rng(5); h,w=A.shape; bev=G(np.minimum(edt(A>.5),16)*1.,2.5)
    C*=(1+np.clip(light(bev)*.38,-.35,.4)+.03*noise(rng,h,w,30)+.02*noise(rng,h,w,6))[...,None]; save(n,A,C)
for n,c in(('Xeric',(134,186,92)),('Marimbo',(176,112,96)),('Zaros',(136,78,188))):
    r=load(n); al=np.clip(r[...,3]/np.percentile(r[...,3][r[...,3]>.02],60),0,1); k=1400/max(al.shape); al=np.pad(al,3)
    if n=='Zaros':
        V=np.pad(r[...,:3].max(2)*r[...,3],3); V=G(np.clip(cv2.resize(V,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC),0,2),k*.5); m=np.percentile(V[V>.12],80); full=V>.36*m
        full=(G(cv2.morphologyEx(full.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9))),8)>.5).astype(np.float32)
        ys,xs=np.where(full>0); cx,cy=(xs.min()+xs.max())/2,(ys.min()+ys.max())/2; R=730; g=np.arange(-R,R+1,dtype=np.float32); gx_,gy_=np.meshgrid(g,g)
        t=cv2.remap(full,gx_+np.float32(cx),gy_+np.float32(cy),cv2.INTER_LINEAR); full=np.mean([np.rot90(q,j) for q in(t,t[:,::-1]) for j in range(4)],0); full=(G(full,4)>.5).astype(np.float32)
    else: full=(G(cv2.resize(al,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC if k>1 else cv2.INTER_AREA),3)>.5).astype(np.float32)
    A=ss((G(full,2)-.5)*2+.5); A,=fit(*crop(np.pad(A,20))); nm=n if n=='Xeric' else n+'_osrs'; save(nm,A,relief(A,np.zeros_like(A),ramp(c)))
