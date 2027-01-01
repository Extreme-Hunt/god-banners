exec(open('sprites.py').read().split("for n in('Saradomin'")[0])
from scipy.interpolate import PchipInterpolator as PC
K=4; Z=600*K
def poly(M,p,ox):
    cv2.fillPoly(M,[np.round((np.array(p,float)-[ox,4])*K*16).astype(np.int32)],255,cv2.LINE_AA,4)
def stroke(M,p,w,ox):
    p=(np.array(p,float)-[ox,4])*K; t=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; from scipy.interpolate import CubicSpline as CS
    u=np.linspace(0,t[-1],1500); x,y=CS(t,p[:,0])(u),CS(t,p[:,1])(u); ww=np.interp(u/t[-1],np.linspace(0,1,len(w)),w)*K/2
    for a,b,c in zip(x,y,ww): cv2.circle(M,(int(a*16),int(b*16)),int(c*16),255,-1,cv2.LINE_AA,4)
T={}
def new(): return np.zeros((Z,Z),np.uint8)
o=4;M=new()
poly(M,[(222,85),(428,86),(250,119),(287,134),(342,181),(468,192),(352,212),(354,268),(372,284),(464,292),(374,306),(360,320),(362,362),(376,377),(462,384),(374,394),(361,405),(364,452),(376,465),(440,473),(346,481),(336,330),(327,205),(316,176),(290,155),(250,147),(224,161),(204,194),(190,226),(170,198),(176,180),(213,140)],o)
poly(M,[(188,228),(127,305),(157,319),(168,329),(163,350),(162,366),(184,384),(172,425),(164,444),(252,450),(263,461),(268,495),(285,526),(285,458),(272,439),(242,432),(190,429),(196,400),(206,380),(184,364),(177,348),(196,326),(180,310),(155,296),(206,232)],o)
poly(M,[(200,234),(224,240),(240,262),(250,382),(258,345),(267,292),(306,291),(264,246),(271,232),(299,214),(270,202),(232,192),(204,192),(186,212),(186,230)],o); T['Het']=(M,o)
o=612;M=new()
poly(M,[(680,286),(682,262),(696,240),(735,226),(870,219),(900,196),(950,152),(990,139),(1035,148),(1070,175),(1110,228),(1070,197),(1030,172),(1025,180),(1025,205),(1010,214),(970,212),(968,180),(955,180),(890,233),(870,242),(780,248),(752,262),(768,282),(733,339),(709,314),(704,291)],o)
poly(M,[(745,264),(850,269),(960,282),(1124,306),(1045,319),(1005,343),(957,356),(880,385),(910,394),(1104,397),(1100,427),(790,428),(710,421),(770,402),(771,350),(805,380),(833,376),(838,336),(880,363),(913,358),(922,318),(952,348),(1030,316),(1008,300),(958,306),(935,292),(905,290),(880,317),(850,292),(822,290),(800,338),(780,288),(764,284)],o); T['Crondis']=(M,o)
o=1220;M=new();c=1521
def sym(half,closed=True):
    r=[(c+a,b) for a,b in half]; l=[(c-a,b) for a,b in half]
    if closed: poly(M,r,o); poly(M,l,o)
    else: poly(M,r+l[::-1],o)
def arc(p,n=40):
    p=np.array(p,float); t=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; from scipy.interpolate import CubicSpline as CS
    u=np.linspace(0,t[-1],n); return list(zip(CS(t,p[:,0])(u),CS(t,p[:,1])(u)))
sym(arc([(0,90),(38,100),(60,126),(68,162)])+arc([(68,162),(36,141),(0,134)]),False)
sym(arc([(0,158),(48,167),(80,202),(89,236)])+arc([(89,236),(48,236),(0,264)]),False)
sym([(9,294)]+arc([(9,294),(42,268),(76,260),(88,266)])+arc([(88,266),(90,330),(86,392),(56,428),(9,442)]))
sym([(104,212),(162,192),(112,242)]);sym([(108,304),(166,326),(108,344)]);sym([(80,428),(114,402),(138,458)]); T['Scabaras']=(M,o)
o=1828;M=new()
stroke(M,[(2038,206),(2046,170),(2080,135),(2130,119),(2188,122),(2224,146),(2238,185),(2243,246)],[20,25,25,24,20],o)
stroke(M,[(2042,212),(2022,240),(2006,262)],[18,14],o); stroke(M,[(2006,262),(2014,288)],[14,14],o)
stroke(M,[(2014,288),(1976,308),(1952,336),(1953,375),(1968,412)],[14,22,20,18],o)
poly(M,[(1962,398),(1946,438),(1996,424),(1978,404)],o)
stroke(M,[(1968,412),(2004,426),(2032,462),(2080,480),(2122,470),(2154,434),(2170,392),(2174,350)],[14,18,20,18,14,7],o)
poly(M,arc([(2038,204),(2060,215),(2104,219),(2120,234),(2106,264),(2070,262),(2062,238),(2034,226)],60),o)
poly(M,arc([(2146,280),(2150,252),(2174,238),(2235,236),(2240,254),(2192,262),(2168,284),(2146,280)],60),o)
stroke(M,[(2230,246),(2278,254),(2301,288),(2300,326),(2280,355),(2246,363),(2210,349),(2195,322),(2207,299),(2234,288),(2258,293)],[16,18,17,16,20,18,7],o); T['Apmeken']=(M,o)
for n,(M,o) in T.items():
    g=cv2.cvtColor(cv2.resize(cv2.imread(f'gg_{n}.png',0),(900,900)),cv2.COLOR_GRAY2BGR); m=cv2.resize(M,(900,900),interpolation=cv2.INTER_AREA)
    cs_,_=cv2.findContours((m>127).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); cv2.drawContours(g,cs_,-1,(0,60,255),2); cv2.imwrite(f'ov_{n}.png',g)
    A=(G(M.astype(np.float32)/255,5)>.5).astype(np.float32); A=ss((G(A,2)-.5)*2+.5); A,=crop(A); A,=fit(A)
    save(n+'_rs3',A,relief(A,np.zeros_like(A),ramp((198,204,214))))
# --- Sliske: flat smooth mask, simple dark cut-outs
r=cv2.imread('gods/Sliske_symbol.png',-1).astype(np.float32)/255; al=r[...,3]; V=r[...,1]*al; k=11
V=G(np.clip(cv2.resize(np.pad(V,3),None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC),0,2),k*.5); V/=np.percentile(V[V>.12],80)
full=(V>.33).astype(np.uint8); N,lab,st,_=cv2.connectedComponentsWithStats(full); full=np.isin(lab,[i for i in range(1,N) if st[i,4]>6000]).astype(np.uint8)
inv=1-full; N,lab,st,_=cv2.connectedComponentsWithStats(inv); bg=lab[0,0]; cuts=np.isin(lab,[i for i in range(1,N) if i!=bg and st[i,4]>900]).astype(np.uint8); full=((full>0)|((inv>0)&(lab!=bg))).astype(np.uint8)
cuts=np.zeros(full.shape,np.uint8)
def fr_(p): return np.round((np.array(p,float)/7.03+3)*k*16).astype(np.int32)
for sg in(1,-1):
    X0=350
    brow=[(38,216),(75,197),(106,174),(130,160),(150,158),(166,168),(175,192),(173,230),(164,212),(152,198),(134,193),(106,202),(75,212)]
    eye=arc([(48,330),(66,276),(108,254),(168,288)])+arc([(168,288),(120,290),(80,304),(48,330)])
    for sh_ in(brow,eye): cv2.fillPoly(cuts,[fr_([(X0+sg*u,v) for u,v in sh_])],1,cv2.LINE_8,4)
m_=arc([(218,384),(280,430),(350,446),(420,430),(482,384)])+arc([(482,384),(440,482),(350,530),(260,482),(218,384)])
cv2.fillPoly(cuts,[fr_(m_)],1,cv2.LINE_8,4)
full=cv2.morphologyEx(full,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
full=(G(full,9)>.5).astype(np.float32); cuts=(G(cuts,4.5)>.5).astype(np.float32)
def sym_(m,cx): 
    X_=np.arange(m.shape[1],dtype=np.float32); mp=np.tile(2*cx-X_,(m.shape[0],1)).astype(np.float32); return np.maximum(0,m*.5+.5*cv2.remap(m,mp,np.tile(np.arange(m.shape[0],dtype=np.float32)[:,None],(1,m.shape[1])),cv2.INTER_LINEAR))
xs=np.where(full.max(0)>0)[0]; cx=(xs[0]+xs[-1])/2
full=(G(sym_(full,cx),7)>.5).astype(np.float32)
A=ss((G(full,2)-.5)*2+.5); A,cuts=crop(A,cuts); A,cuts=fit(A,cuts); cuts=np.clip(cuts,0,1)
rng=np.random.default_rng(4); h_,w_=A.shape; de=edt(A>.5); hh=G(np.minimum(de,20)*1.1,3); 
face=.56+.10*(np.linspace(.6,-.7,h_)[:,None])+.022*noise(rng,h_,w_,60)+.012*noise(rng,h_,w_,8)+np.clip(light(hh)*.34,-.32,.3)
C=grade(np.clip(face,0,1),ramp((104,206,74))); cc=ss((G(cuts,1.5)-.5)*2+.5)[...,None]
rimc=np.clip(light(G(cuts,2.5)*-9),-.4,.4)*(1-cc[...,0]); C=C*(1+rimc*.55)[...,None]
C=C*(1-cc)+np.array([20,26,18],np.float32)/255*cc*(1+.6*np.clip(np.roll(1-cuts,(9,5),(0,1)),0,1)[...,None]*0)
save('Sliske_simple',A,C)
