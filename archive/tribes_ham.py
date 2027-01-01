"""The symbols of the twelve goblin tribes and of Humans Against Monsters, from pictures of the two wikis in `wiki`."""
import cv2,numpy as np
from runescape_banners.files import read_symbol,write_image; from runescape_banners.settings import SYMBOLS; from runescape_banners.symbols import SIZE,cut_symbol
BONE,IRON=[214,202,164],[84,86,82]
for n in 'Dorgeshuun Drogokishuun Ekeleshuun Garagorshuun Horogothgar Huzamogaarb Idithuun Narogoshuun Rekeshuun Saragorgak Thorobshuun Yurkolgokh'.split():
    write_image(SYMBOLS/f'Tribe_{n}.png',cut_symbol(read_symbol(f'wiki/{n}_symbol.png'),IRON if n in ('Saragorgak','Yurkolgokh') else BONE))
# H.A.M. (RS3): the emblem of the banner, lighter so that it stands out on the cloth; the fist is painted again over its own edges
LIGHT=[[(137,142),(194,154),(220,132),(275,128),(290,136),(324,178),(324,188),(389,190),(410,219),(405,268),(329,265),(305,299),(292,288),(271,240),(302,246),(313,237),(285,205),(283,180),(236,164),(217,209),(206,208),(196,200),(196,191),(144,184),(123,165),(123,159)],
 [(119,205),(126,200),(196,204),(196,223),(214,231),(254,203),(243,226),(133,247),(130,230)],[(138,259),(245,242),(249,253),(158,288),(124,264)],[(164,299),(247,273),(253,287),(187,313)]]
SHINE=[[(137,142),(194,154),(185,167),(123,159)],[(220,132),(275,128),(290,136),(324,178),(313,186),(271,143),(232,143)],[(331,197),(389,190),(410,219),(345,222),(329,214)]]
# lines between the fingers and the palm, so that the fist does not become one lump in thread and metal
GAPS=[[(104,187),(196,198),(207,215),(222,215),(240,201),(256,201),(266,214),(270,240),(277,275),(284,312)],[(118,252),(268,230)],[(136,300),(274,259)]]
Z=4; fixed=lambda p:[np.round(np.array(p)*Z*16).astype(np.int32)]; bgr=lambda c:np.array(c[::-1])/255
d=read_symbol('wiki/HAM_banner.png'); d=cv2.resize(d,None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC).clip(0,1); d[...,:3]=np.clip(d[...,:3]*1.7,0,1); fist,cut=np.zeros((2,*d.shape[:2]),np.uint8)
fist[122*Z:323*Z,100*Z:412*Z]=255; cv2.fillPoly(fist,[np.array([(100,330),(185,326),(228,310),(262,307),(292,307),(340,330)])*Z],0)
c=np.zeros((*fist.shape,3),np.float32); c[:]=bgr([82,38,52])
for ps,colour in (LIGHT,[150,72,92]),(SHINE,[192,116,132]):
    for p in ps: cv2.fillPoly(c,fixed(p),bgr(colour).tolist(),cv2.LINE_8,4)
d[...,:3]=np.where(fist[...,None]>0,cv2.GaussianBlur(c,(0,0),2),d[...,:3])
for p in GAPS: cv2.polylines(cut,fixed(p),False,255,26,cv2.LINE_AA,4)
d[...,3]*=1-cut/255.; write_image(SYMBOLS/'HAM_rs3.png',cut_symbol(d))
# H.A.M. (OSRS): the three letters as blocks, redrawn from the logo, with a gap between the two colours
F=3.2
def shape(*ps):
    m=np.zeros((2000,740),np.uint8)
    for p in ps: cv2.fillPoly(m,[np.round((np.array(p,float)*F+25)*16).astype(np.int32)],255,cv2.LINE_AA,4)
    return m
box=lambda x0,y0,x1,y1:[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
green=shape(box(0,28,213,184),[(106.5,264),(209,394),(4,394)],box(0,454,213,607)); red=shape(box(47,0,166,69),box(47,137,166,230),[(4,428),(209,428),(106.5,591)])
green[cv2.dilate(red,np.ones((29,29)))>127]=0; full=np.maximum(green,red); im=np.dstack([full.astype(np.float32)/255]*4); ys,xs=np.where(full>127)
out=cut_symbol(im,[24,150,112]); o=cut_symbol(im,[222,58,38]); e=cv2.dilate(red,np.ones((9,9)))[ys.min():ys.max()+1,xs.min():xs.max()+1]; f=(SIZE-12)/max(e.shape)
e=np.pad(cv2.resize(e,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),6)[...,None]/255.; out[...,:3]=(out[...,:3]*(1-e)+o[...,:3]*e).round(); write_image(SYMBOLS/'HAM_osrs.png',out)
