import json, numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
m=json.loads(Path('model.json').read_text())
z=np.array([x['z'] for x in m['items']]); zz=z/np.array(m['zstd'])
# Diverse real held-out specimens, max-min in whitened latent coordinates.
first=max(range(len(z)),key=lambda i:np.linalg.norm(zz[i]))
ids=[first]; best=np.linalg.norm(zz-zz[first],axis=1)
for _ in range(23):
    k=int(np.argmax(best));ids.append(k);best=np.minimum(best,np.linalg.norm(zz-zz[k],axis=1))
w0,b0,w1,b1=[np.array(x) for x in m['decoder']]
basis=np.array(m['basis']);center=np.array(m['center'])
def norm(a):return a/np.maximum(1e-8,np.linalg.norm(a,axis=-1,keepdims=True))
def cat(a,b,c,d,t):return .5*(2*b+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t)
def up(x,axis,n=5):
    x=np.moveaxis(x,axis,0);t=np.arange(n).reshape(1,n,1,1)/n
    a,b,c,d=[np.roll(x,i,axis=0)[:,None] for i in [1,0,-1,-2]]
    return np.moveaxis(cat(a,b,c,d,t).reshape((-1,*x.shape[1:])),0,axis)
out=Path('plates');out.mkdir(exist_ok=True)
for k,i,bronze in [(k,i,False) for k,i in enumerate(ids)]+[(5,ids[5],True)]:
    p=(center+(np.tanh(z[i]@w0+b0)@w1+b1)*m['scale']@basis).reshape(32,16,3)
    p=up(up(p,0),1)
    n=norm(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.roll(p,-1,axis=0)-np.roll(p,1,axis=0)))
    a=.35+.12*(k%5);b=-.65
    R=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    S=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])
    p=p@R.T@S.T;n=n@R.T@S.T
    view=norm(np.array([0,0,4.6])-p);r=2*(view*n).sum(-1,keepdims=True)*n-view
    def light(v):return np.maximum(0,(n*norm(np.array(v))).sum(-1))[...,None]
    def refl(v,width):return np.exp(((r*norm(np.array(v))).sum(-1)-1)*width)[...,None]
    base=np.array([.38,.20,.095]) if bronze else np.array([.79,.76,.69])
    color=base*(.24+.85*light([-.68,.88,.72])+.23*light([.76,-.26,.55]))
    color+=np.array([1,.88,.72])*light([.35,.8,-.85])*.13
    color+=np.array([1,.89,.72])*refl([-.7,.65,.75],17 if bronze else 8)*(.58 if bronze else .10)
    color=np.uint8(np.clip(color,0,1)**.92*255)
    p2=p[...,:2]/(4.6-p[...,2:3])*2.5
    scale=900*.43/max(.65,np.abs(p2).max());q=p2*scale;q[...,1]*=-1;q+=450
    u,v=p.shape[:2];idx=np.arange(u*v).reshape(u,v);a=idx.ravel();b=np.roll(idx,-1,1).ravel();c=np.roll(idx,-1,0).ravel();d=np.roll(np.roll(idx,-1,0),-1,1).ravel();tri=np.concatenate([np.stack([a,b,c],1),np.stack([b,d,c],1)])
    depth=p.reshape(-1,3)[tri,2].mean(1);xy=q.reshape(-1,2)[tri];colors=color.reshape(-1,3)[tri].mean(1).astype(int)
    im=Image.new('RGBA',(900,900));dr=ImageDraw.Draw(im)
    for j in np.argsort(depth):dr.polygon([tuple(x) for x in xy[j]],fill=tuple(colors[j])+(255,))
    im.resize((720,720) if k in (0,5,9) else (420,420),Image.Resampling.LANCZOS).save(out/('cover-bronze.webp' if bronze else f'{i}.webp'),quality=88)
Path('plates.json').write_text(json.dumps(ids))
print('Rendered',len(ids),'actual decoded held-out plates')
