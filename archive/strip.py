import sys; sys.argv=['x']
exec(open('render.py').read())
rng=np.random.default_rng(11)
im=cv2.imread('up/God2.png'); H,W=im.shape[:2]
src=cv2.imread('in/God.png'); src=cv2.resize(src,(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
fl=im
for _ in range(3): fl=cv2.bilateralFilter(fl,15,38,7)
F=(cv2.addWeighted(fl,1.25,cv2.GaussianBlur(fl,(0,0),2),-.25,0).astype(np.float32)/255)**1.6; I=src**1.6
yy,xx=np.mgrid[:H,:W].astype(np.float32)
B=[ # back to front: polygon, thread guide edge
 ([(300,0),(390,0),(378,180),(372,240),(322,314),(295,270)],[(390,0),(378,180),(372,240),(372,384)]),
 ([(240,0),(325,0),(327,140),(316,239),(297,262),(234,323),(223,280)],[(325,0),(327,140),(316,239),(310,384)]),
 ([(170,0),(252,0),(251,163),(244,227),(227,277),(180,341),(146,303)],[(252,0),(251,163),(244,227),(222,384)]),
 ([(55,0),(175,0),(175,163),(170,221),(154,280),(99,375),(80,384),(67,384),(19,306),(44,146)],[(175,0),(175,163),(170,221),(130,384)]),
 ([(619,0),(690,0),(690,280),(706,295),(697,318),(644,278),(630,204),(630,102)],[(619,0),(630,102),(630,204),(665,384)]),
 ([(689,0),(766,0),(772,60),(760,190),(775,306),(767,332),(697,287),(693,268),(687,146)],[(689,0),(687,146),(693,268),(712,384)]),
 ([(766,0),(859,0),(843,140),(845,204),(861,306),(847,348),(776,314),(764,253),(758,189),(771,52)],[(766,0),(771,52),(758,189),(764,253),(790,384)]),
 ([(859,0),(973,0),(973,150),(982,330),(985,384),(910,384),(875,346),(857,285),(844,204),(842,140)],[(859,0),(842,140),(844,204),(857,285),(885,384)])]
tex=np.zeros((H,W),np.float32); M=np.zeros((H,W),np.float32); edge=np.zeros((H,W),np.float32)
tj=rng.standard_normal(4096).astype(np.float32); per=9.
f1=noise(rng,H,W,1.6,8); f2=noise(rng,H,W,8,1.6); wa=noise(rng,H,W,110); wb=noise(rng,H,W,110)
from scipy.interpolate import PchipInterpolator as PC
for i,(pl,e) in enumerate(B):
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.round(np.array(pl)*4).astype(np.int32)],255); m=G(m.astype(np.float32)/255,1)
    e=np.array(e,float)*4; c=PC(e[:,1],e[:,0])(np.arange(H)); c=cv2.GaussianBlur(c.astype(np.float32).reshape(-1,1),(1,0) if 0 else (1,121),25).ravel()
    bx=xx-c[:,None]+4000+wa*1.4; by=yy+np.gradient(c)[:,None]*-(xx-c[:,None])*.6+4000+wb*1.4
    ix=np.floor(bx/per);iy=np.floor(by/per);fx=bx/per-ix-.5;fy=by/per-iy-.5; ov=(ix+iy)%2==0
    v=np.where(ov,np.sqrt(np.clip(1-(fx*2)**2,0,1))*(.62+.38*np.cos(np.pi*fy)),np.sqrt(np.clip(1-(fy*2)**2,0,1))*(.62+.38*np.cos(np.pi*fx)))
    t=(v-.62)*.72+.08*np.where(ov,f1,f2)+.06*np.where(ov,tj[(ix.astype(int)+i*97)%4096],tj[(iy.astype(int)+i*53)%4096])
    tex=tex*(1-m)+t*m; M=np.maximum(M,m)
ref=cv2.imread('refs/r8.png',-1).astype(np.float32)/255; al=(ref[...,2]*ref[...,3]); rh,rw=al.shape
sx=lambda x:(x-917)/3.65; sy=lambda y:(y-444)/3.65
p0=np.float32([[sx(1078),sy(470)],[sx(940),sy(590)],[sx(1245),sy(640)],[sx(1010),sy(845)],[sx(1150),sy(838)]])
p1=np.float32([[3215,786],[3125,885],[3343,873],[3227,1106],[3337,1089]])
A_=np.linalg.lstsq(np.c_[p0,np.ones(5)],p1,rcond=None)[0].T.astype(np.float32)
gm=ss((G(cv2.warpAffine(al,A_,(W,H),flags=cv2.INTER_CUBIC),2)-.5)*4+.5)
rim=np.clip(G(gm,3)-gm,0,1)
fw=fl.astype(np.float32); fw=fw*(1-gm[...,None]*np.array([.42,.30,.22],np.float32))*(1-.35*rim[...,None]); fl=fw
F=F*(1-gm[...,None]*np.array([.52,.40,.29],np.float32))*(1-.4*rim[...,None])
lumF=G((fl.astype(np.float32)/255).mean(2),1.5)
emb=np.clip(light(lumF*9),-.35,.45)            # raised applique/trim edges
cloth=F*(1+tex+emb*.8+.05*noise(rng,H,W,50))[...,None]
fr=sum(noise(rng,H,W,s)*a for s,a in((300,8),(130,5),(60,2.8),(26,1.5),(11,.7),(4.5,.36),(2,.15)))
pits=-np.clip(noise(rng,H,W,14)-1.7,0,1.2)*3
cr=np.zeros((H,W),np.uint8)
for _ in range(9):
    st=[(rng.uniform(1550,2450),rng.uniform(250,1400),rng.uniform(0,6.28),int(rng.integers(20,50)),rng.uniform(1.5,3.5))]
    while st:
        x,y,a,n,t=st.pop(); aa=a
        for k in range(n):
            a+=rng.normal(0,.5)+(aa-a)*.22; l=rng.uniform(6,16); X,Y=x+np.cos(a)*l,y+np.sin(a)*l
            cv2.line(cr,(int(x*8),int(y*8)),(int(X*8),int(Y*8)),255,max(1,round(t*(1-k/n)+.4)),cv2.LINE_AA,3); x,y=X,Y
            if t>1.2 and rng.random()<.07: st.append((x,y,a+rng.choice([-1,1])*.8,n//3,t*.5))
crk=G(cr.astype(np.float32)/255,.8)
wall=G(I,3)*np.clip(1+np.clip(light(fr+pits-crk*4)*.42,-.5,.7)-.55*crk+.04*noise(rng,H,W,1.6),.1,2)[...,None]
o=np.clip(cloth*M[...,None]+wall*(1-M[...,None]),0,1)
corr=(G(I,50)+.004)/(G(o,50)+.004); o*=np.clip(corr,.75,1.35)
o+=rng.normal(0,.002,(H,W,1)).astype(np.float32)
cv2.imwrite('out/God_Emissaries_banner_detailed.png',(np.clip(o,0,1)*255+.5).astype(np.uint8))
