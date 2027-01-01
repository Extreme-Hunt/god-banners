exec(open('sprites.py').read().split("for n in('Saradomin'")[0])
for n in('Het','Crondis','Scabaras','Apmeken'):
    al=cv2.imread(f'osrs/{n}_symbol.png',-1)[...,3].astype(np.float32)/255; k=1400/max(al.shape)
    a=np.pad(cv2.resize(al,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC),20); full=(G(a,3.5)>.5).astype(np.float32)
    A=ss((G(full,2)-.5)*2+.5); A,=crop(A); A,=fit(A); save(n+'_osrs',A,relief(A,np.zeros_like(A),ramp((226,186,72))))
