exec(open('sprites.py').read().split("for n in('Saradomin'")[0])
z=1000; yy,xx=np.mgrid[:z,:z]; r=np.hypot(xx-z/2,yy-z/2); R=z/2
E_=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
for n in('Het','Crondis','Scabaras','Apmeken'):
    U=cv2.imread(f'up2/{n}.png').astype(np.float32)/255; m=U.max(2)-U.min(2); q=np.argwhere(G(m,2)>.18); (a,b),(c,d)=q.min(0),q.max(0)
    g=G(cv2.resize(U[a:c+1,b:d+1],(z,z),interpolation=cv2.INTER_CUBIC),3).mean(2); ins=r<R*.87
    g=np.where(ins,g,np.median(g[ins]))
    th=g-cv2.morphologyEx(g,cv2.MORPH_OPEN,E_(75)); bg=G(cv2.medianBlur((np.clip(g,0,1)*255).astype(np.uint8),201).astype(np.float32)/255,20)
    M=((th>.085)|(g-bg>.17))&ins
    N,lab,st,_=cv2.connectedComponentsWithStats(M.astype(np.uint8)); M=np.isin(lab,[i for i in range(1,N) if st[i,4]>900])
    cv2.imwrite(f'ln_{n}.png',M*255.); cv2.imwrite(f'gg_{n}.png',g*255*1.3)
