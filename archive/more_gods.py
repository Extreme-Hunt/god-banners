"""Draws the symbols of thirteen gods and other powers, and the compass stars of the dragonkin."""
import cv2,numpy as np
from runescape_banners.files import read_symbol,write_image; from runescape_banners.settings import SYMBOLS; from runescape_banners.symbols import SIZE,cut_symbol
S=2
def new(): return np.zeros((1000*S,1000*S),np.uint8)
def poly(m,p,v=255): cv2.fillPoly(m,[np.round(np.array(p,float)*S*16).astype(np.int32)],v,cv2.LINE_AA,4); return m
def disc(m,x,y,r,v=255): cv2.circle(m,(round(x*S*16),round(y*S*16)),round(r*S*16),v,-1,cv2.LINE_AA,4); return m
def mir(p): return [(1000-x,y) for x,y in p]
def both(m,p,v=255): poly(m,p,v); poly(m,mir(p),v); return m
def bez(p,n=60):
    t=np.linspace(0,1,n)[:,None]; a,b,c,d=map(np.array,p); return (1-t)**3*a+3*t*(1-t)**2*b+3*t*t*(1-t)*c+t**3*d
def almond(x,y,w,h): # eye shape from two arcs
    t=np.linspace(-1,1,80); top=[(x+w*a,y-h*(1-a*a)) for a in t]; return top+[(x+w*a,y+h*(1-a*a)) for a in t[::-1]]
def limb(m,p,r0,r1,v=255,s=1):
    for i,(x,y) in enumerate(bez(p,160)): disc(m,x,y,r0+(r1-r0)*(i/159)**s,v)
def save(n,main,c,extra=None,c2=None):
    full=main if extra is None else np.maximum(main,extra); im=lambda m:np.dstack([m.astype(np.float32)/255]*4); out=cut_symbol(im(full),c)
    if extra is not None:
        o2=cut_symbol(im(full),c2); ys,xs=np.where(full>127); e=extra[ys.min():ys.max()+1,xs.min():xs.max()+1]; f=(SIZE-12)/max(e.shape); e=np.pad(cv2.resize(cv2.dilate(e,np.ones((7,7))),None,fx=f,fy=f,interpolation=cv2.INTER_AREA),6)[...,None]/255.
        out[...,:3]=(out[...,:3]*(1-e)+o2[...,:3]*e).round()
    write_image(SYMBOLS/f'{n}.png',out)
def savem(n,parts): # several colours: [(mask,colour)]
    full=np.max([p[0] for p in parts],0); im=np.dstack([full.astype(np.float32)/255]*4); ys,xs=np.where(full>127); f=(SIZE-12)/max(np.ptp(ys)+1,np.ptp(xs)+1); out=None
    for m,c in parts:
        o=cut_symbol(im,c)
        if out is None: out=o; continue
        e=cv2.dilate(m,np.ones((7,7)))[ys.min():ys.max()+1,xs.min():xs.max()+1]; e=np.pad(cv2.resize(e,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),6)[...,None]/255.; out[...,:3]=(out[...,:3]*(1-e)+o[...,:3]*e).round()
    write_image(SYMBOLS/f'{n}.png',out)
def gap(a,b,px): return np.where(cv2.dilate(b,np.ones((px*S*2+1,px*S*2+1)))>127,0,a).astype(np.uint8)
STONE,WOOD,LEAF=[126,150,132],[196,140,84],[72,170,108]
# Hanalan: eye in a sun
m=new()
for k in range(12):
    a=k*np.pi/6; r1,wd=(492,.17) if k%2==0 else (430,.13); q=lambda r,o:(500+r*np.sin(a+o),500-r*np.cos(a+o)); poly(m,[q(335,-wd),q(335,wd),q(r1,0)])
poly(m,almond(500,500,300,205)); poly(m,almond(500,500,212,138),0); disc(m,500,500,92); save('Hanalan',m,[236,132,40])
# Birman: eye in a moon
m=disc(new(),500,500,490); disc(m,612,478,408,0); e=poly(new(),almond(640,492,262,170)); poly(e,almond(640,492,178,106),0); disc(e,640,492,72); save('Birman',np.maximum(m,e),[142,186,226])
# the sharp points got rounded off, so cut the empty edges again to keep it in the middle
c=cv2.imread(str(SYMBOLS/'Birman.png'),-1); ys,xs=np.where(c[...,3]>127); write_image(SYMBOLS/'Birman.png',c[ys.min()-6:ys.max()+7,xs.min()-6:xs.max()+7])
# Queen of Ashes: crown with embers
m=poly(new(),[(150,985),(120,470),(262,690),(330,330),(430,650),(500,230),(570,650),(670,330),(738,690),(880,470),(850,985)]); poly(m,[(140,838),(860,838),(858,866),(142,866)],0)
e=new()
for x,y,r in ((500,110,72),(330,222,50),(670,222,50),(120,372,42),(880,372,42)): poly(e,[(x,y-r*1.45),(x+r*.72,y),(x,y+r),(x-r*.72,y)])
save('Queen_of_Ashes',m,[150,148,152],e,[240,104,40])
# Loarnab: three-headed hydra
m=new()
limb(m,[(500,960),(470,700),(540,560),(500,300)],78,50); 
for s in (0,1):
    g=(lambda p:mir(p)) if s else (lambda p:p); limb(m,g([(455,960),(330,760),(420,560),(250,420)]),74,44)
    h=[(330,400),(250,330),(150,340),(20,440),(128,452),(60,530),(200,520),(300,480)]; poly(m,g(h)); disc(m,*(g([(196,398)])[0]),17,0)
poly(m,[(500,372),(405,250),(392,110),(442,150),(500,20),(558,150),(608,110),(595,250)]); both(m,[(432,216),(478,246),(470,268),(438,250)],0); poly(m,[(300,990),(700,990),(590,820),(410,820)]); save('Loarnab',m,[98,150,104])
# Death: skull
m=disc(new(),500,400,390); poly(m,[(150,560),(850,560),(800,720),(738,770),(720,985),(280,985),(262,770),(200,720)]); 
for x in (330,670): disc(m,x,470,112,0)
poly(m,[(500,570),(560,690),(500,668),(440,690)],0)
for x in (390,500,610): poly(m,[(x-15,820),(x+15,820),(x+15,990),(x-15,990)],0)
save('Death',m,[222,216,196])
# Dragonkin: the Stone of Jas and half of the compass star, measured from the symbol in the game
m=disc(new(),500,500,490); disc(m,500,500,446,0); inner=disc(new(),500,500,430); h=new()
Z=lambda p:[((x-470)*(1.01 if x<470 else .975)+500,(y-470)*(1.01 if x<470 else .975)+500) for x,y in p]
def updown(p): poly(h,Z(p)); poly(h,Z([(x,940-y) for x,y in p]))
poly(h,Z([(232,353),(325,408),(325,532),(232,587),(150,532),(150,408)])); poly(h,Z([(363,406),(448,383),(448,557),(363,534)])); poly(h,Z([(20,372),(111,420),(111,520),(20,568)]))
updown([(366,182),(448,220),(448,339),(346,374),(252,320),(270,222)]); updown([(140,166),(231,216),(208,322),(127,390),(20,336),(40,240)]); updown([(150,128),(255,186),(356,140),(425,20),(250,10)]); updown([(396,150),(448,68),(448,178)])
updown([(504,282),(548,428),(504,452)]); updown([(560,356),(803,196),(642,434),(560,434)]); poly(h,Z([(516,470),(559,442),(730,470),(559,498)]))
m=np.maximum(m,np.minimum(h,inner)); poly(m,[(488,45),(504,45),(504,955),(488,955)]); save('Dragonkin',m,[214,172,74])
# the four dragonkin factions and the dragonkin as a whole: the full compass star, as carved in stone in Old School RuneScape
m=new()
for k in range(4):
    a=k*np.pi/2; T=lambda p:[(500+(x*np.cos(a)-y*np.sin(a)),500+(x*np.sin(a)+y*np.cos(a))) for x,y in p]
    poly(m,T([(18,0),(82,-64),(402,0),(82,64)])); poly(m,T([(91,-204),(445,-445),(204,-91),(91,-91)]))
for n,c in (('compass',[214,172,74]),('Dactyl',[122,138,186]),('Necrosyrtes',[186,104,58]),('Nodon',[184,36,46]),('Aughra',[206,178,106])): save(f'Dragonkin_{n}',m,c)
# Lowerniel Drakan: the blood drop and seven arrows on the Drakan banner in Old School RuneScape, set straight
Z=lambda p:[((x-793)*.56+500,(y-889)*.56+500) for x,y in p]; sym=lambda p:[(793-x,y) for x,y in p]+[(793+x,y) for x,y in p[::-1]]; mid=lambda p:[(793-x,y) for x,y in p]
ring=poly(new(),Z(sym(mid([(793,285),(692,305),(585,330),(361,441),(252,539),(188,675),(128,865),(130,1117),(197,1337),(288,1441),(367,1532),(566,1639),(717,1700),(793,1712)])))); poly(ring,Z(sym(mid([(793,400),(677,405),(592,421),(415,505),(352,554),(278,659),(207,894),(197,1093),(280,1291),(342,1382),(417,1451),(592,1565),(734,1615),(793,1625)]))),0)
drop=poly(new(),Z(sym([(0,25),(249,1060),(249,1118),(233,1175),(190,1268),(95,1335)]))); core=poly(new(),Z(sym([(0,300),(162,1085),(162,1130),(145,1185),(95,1238),(20,1252)]))); a=new(); low=new(); e=new()
for p in ([(618,616),(399,530),(421,576),(157,545),(203,615),(167,660),(422,629),(391,702)],[(566,863),(272,846),(328,905),(10,932),(82,1005),(49,1049),(328,961),(307,1014)],[(600,1095),(353,1203),(393,1228),(168,1379),(229,1406),(233,1477),(430,1284),(429,1341)]):
    both(a,Z(p)); x,y=np.mean([p[3],p[5]],0)*.66+np.mean([p[2],p[6]],0)*.34; both(e,Z([(x,y-27),(x+17,y),(x,y+24),(x-17,y)]))
for t in (a,low): poly(t,Z([(793,1178),(714,1542),(770,1492),(734,1757),(793,1697),(852,1757),(816,1492),(872,1542)]))
both(low,Z(p)); poly(e,Z([(793,1608),(810,1638),(793,1660),(776,1638)]))
def off(m,b,px): k=px*S*2+1; return np.where(cv2.dilate(b,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))>127,0,m).astype(np.uint8)
core_=off(core,low,8); m=np.maximum(np.maximum(off(off(drop,core,9),low,8),off(off(ring,a,10),drop,11)),np.where(e>127,0,a)).astype(np.uint8)
savem('Lowerniel_Drakan',[(m,[84,102,112]),(core_,[255,66,48])])
# Skargaroth: beast face
m=poly(new(),[(500,70),(690,90),(820,210),(880,420),(820,600),(840,760),(700,930),(500,985),(300,930),(160,760),(180,600),(120,420),(180,210),(310,90)])
both(m,[(215,400),(440,480),(425,565),(300,545),(235,480)],0); both(m,[(500,600),(560,655),(540,690),(500,675)],0); poly(m,[(290,745),(500,715),(710,745),(690,850),(500,880),(310,850)],0)
both(m,[(320,870),(405,872),(372,660)]); both(m,[(500,185),(585,210),(560,330),(500,300)],0); save('Skargaroth',m,STONE)
# Karamjan gods: stone idol
m=poly(new(),[(270,15),(730,15),(770,180),(752,560),(770,760),(700,985),(300,985),(230,760),(248,560),(230,180)])
both(m,[(290,255),(455,255),(455,330),(305,345)],0); both(m,[(478,255),(440,600),(455,255)],0); both(m,[(500,612),(600,612),(600,636),(500,636)],0); poly(m,[(365,740),(635,740),(610,800),(390,800)],0); both(m,[(160,300),(215,300),(215,620),(175,580)]); save('Karamjan_gods',m,[150,150,136])
# Kharazi, Shaika and Raharni: each with something green
m=new(); t=np.linspace(0,2*np.pi,90); el=lambda y,a,b:[(500+a*np.cos(u),y+b*np.sin(u)) for u in t] # Kharazi: drum
poly(m,[(165,250),(835,250),(700,900),(300,900)]); poly(m,el(900,200,80)); poly(m,el(230,362,150),0); top=poly(new(),el(200,345,135)); poly(top,el(200,262,86),0); poly(top,el(200,225,66)); m=gap(m,top,12)
z=new(); P=[(238,560),(325,430),(412,560),(500,430),(588,560),(675,430),(762,560)]; 
band=[(x,y-36) for x,y in P]+[(x,y+36) for x,y in P[::-1]]; poly(z,band); z=np.minimum(z,cv2.dilate(m,np.ones((3,3)))); m=gap(m,z,10); savem('Kharazi',[(np.maximum(m,top),WOOD),(z,LEAF)])
m=new() # Shaika: bow and arrow, upwards
q=bez([(60,700),(160,230),(840,230),(940,700)],120); q2=bez([(60,700),(250,345),(750,345),(940,700)],120); poly(m,list(map(tuple,q))+list(map(tuple,q2[::-1])))
poly(m,[(60,690),(85,676),(500,850),(500,884)]); poly(m,[(940,690),(915,676),(500,850),(500,884)]); a=poly(new(),[(478,200),(522,200),(522,985),(478,985)]); poly(a,[(500,5),(600,225),(500,180),(400,225)]); m=gap(m,a,14)
g=new(); both(g,[(540,800),(640,720),(640,870),(540,960)]); m=gap(m,g,14); savem('Shaika',[(np.maximum(m,a),WOOD),(g,LEAF)])
m=poly(new(),[(500,300),(620,290),(800,60),(880,340),(900,560),(780,780),(600,935),(500,965),(400,935),(220,780),(100,560),(120,340),(200,60),(380,290)]) # Raharni: wildcat
both(m,[(190,500),(390,580),(400,640),(300,640),(215,580)],0); poly(m,[(425,700),(575,700),(500,785)],0); both(m,[(500,810),(600,860),(590,885),(500,845)],0); both(m,[(215,190),(330,320),(215,370)],0)
both(m,[(120,690),(235,705),(240,725),(135,730)],0); g=poly(new(),[(500,330),(560,430),(545,540),(500,620),(455,540),(440,430)]); m=gap(m,g,16); savem('Raharni',[(m,WOOD),(g,LEAF)])
# Gara-Dul: the face of the Karamjan idols, with its hood and the three studs on the forehead
ST,GO=[86,122,160],[222,160,66]; cs=lambda a,r,cx=500,cy=500:(cx+r*np.sin(a),cy-r*np.cos(a))
m=poly(new(),[(400,112),(600,112),(700,190),(745,330),(735,480),(675,590),(668,760),(640,900),(570,985),(430,985),(360,900),(332,760),(325,590),(265,480),(255,330),(300,190)])
for x in (372,628): disc(m,x,395,92,0); disc(m,x,395,50)
both(m,[(478,430),(405,640),(425,672),(452,640)],0); both(m,[(500,690),(452,690),(440,668),(500,668)],0)
poly(m,[(365,752),(635,752),(612,885),(388,885)],0)
for x in (410,470,530,590): poly(m,[(x-24,745),(x+24,745),(x+10,806),(x-10,806)]); poly(m,[(x-22,892),(x+22,892),(x+10,836),(x-10,836)])
h=new()
for k in range(-4,5): # hood of stone blocks
    a=k*.40; poly(h,[cs(a-.18,318,500,395),cs(a+.18,318,500,395),cs(a+.18,392,500,395),cs(a-.18,392,500,395)])
h=gap(h,m,12); s=new(); [disc(s,500,y,r) for y,r in ((180,30),(258,34),(344,38))]; m=gap(m,s,12); savem('Gara-Dul',[(np.maximum(m,h),ST),(s,GO)])
