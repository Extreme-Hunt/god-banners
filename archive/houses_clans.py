"""The symbols of the vampyre houses and the elven clans, from pictures of the two wikis in `wiki`.

Small pictures in one colour (the houses, and the RS3 stag of Cadarn) are traced, so that their edges are smooth.
"""
import cv2,numpy as np
from scipy.ndimage import gaussian_filter1d
from runescape_banners.files import read_symbol,write_image; from runescape_banners.settings import SYMBOLS; from runescape_banners.symbols import SIZE,cut_symbol
S=2
def savem(n,parts): # several colours: [(mask,colour)]
    full=np.max([p[0] for p in parts],0); im=np.dstack([full.astype(np.float32)/255]*4); ys,xs=np.where(full>127); f=(SIZE-12)/max(np.ptp(ys)+1,np.ptp(xs)+1); out=None
    for m,c in parts:
        o=cut_symbol(im,c)
        if out is None: out=o; continue
        e=cv2.dilate(m,np.ones((7,7)))[ys.min():ys.max()+1,xs.min():xs.max()+1]; e=np.pad(cv2.resize(e,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),6)[...,None]/255.; out[...,:3]=(out[...,:3]*(1-e)+o[...,:3]*e).round()
    write_image(SYMBOLS/f'{n}.png',out)
def trace(f,pad,zoom,blur,cut,keep,far,near,a0,a1):
    """Every outline in the picture, smoothed but with its points kept sharp."""
    a=read_symbol(f)[...,3]; a=cv2.GaussianBlur(cv2.resize(np.pad(a,pad),None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC),(0,0),blur)
    cs,h=cv2.findContours((a>cut).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); out=[]
    for i,c in enumerate(cs):
        if len(c)<keep: continue
        p=c[:,0].astype(float); g=lambda s:gaussian_filter1d(p,s,axis=0,mode='wrap'); s,n=g(far),g(near)
        w=gaussian_filter1d(np.clip((np.linalg.norm(s-n,axis=1,keepdims=True)-a0)/a1,0,1),6,axis=0,mode='wrap'); par=h[0][i][3]; out.append((par>=0,par if par>=0 else i,np.round((s*(1-w)+n*w)*16).astype(np.int32)))
    return a.shape,sorted(out,key=lambda o:o[0]),max(range(len(cs)),key=lambda i:cv2.contourArea(cs[i]))
def fill(shape,lines):
    m=np.zeros(shape,np.uint8)
    for hole,_,p in lines: cv2.fillPoly(m,[p],0 if hole else 255,cv2.LINE_AA,4)
    return m
for n in 'Alzeph Drakan Ghrazi Jovkai Myrmel Pyrah Shadum Vitur'.split():
    shape,lines,_=trace(f'wiki/{n}_symbol.png',6,12,10,.38,120,26,9,5,9); m=fill(shape,lines)
    write_image(SYMBOLS/f'House_{n}.png',cut_symbol(np.dstack([m.astype(np.float32)/255]*4),[214,160,66]))
# Cadarn (RS3): a white stag, the largest part, in a green ring
shape,lines,stag=trace('wiki/Cadarn_Clan_icon@2x.png',5,18,8,.5,100,24,9,4,8)
savem('Clan_Cadarn_rs3',[(fill(shape,[o for o in lines if (o[1]==stag)==s]),c) for s,c in ((True,[236,238,234]),(False,[92,190,96]))])
for n in 'Amlodd Cadarn Crwys Cywir Hefin Iorwerth Ithell Meilyr Trahaearn'.split(): write_image(SYMBOLS/f"Clan_{n}{'_osrs' if n=='Cadarn' else ''}.png",cut_symbol(read_symbol(f'wiki/{n}_Clan.png')))
# the sharp points got rounded off, so cut the empty edges again to keep it in the middle
c=cv2.imread(str(SYMBOLS/'Clan_Ithell.png'),-1); ys,xs=np.where(c[...,3]>127); write_image(SYMBOLS/'Clan_Ithell.png',c[ys.min()-6:ys.max()+7,xs.min()-6:xs.max()+7])
# the RS3 wiki has a larger picture with the same name as the house symbol above
