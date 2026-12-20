"""Reproducible phase-one study. NumPy network with Adam; sklearn PCA only on training.
No external training data. All meshes use a periodic toroidal correspondence.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import json, pathlib, time, numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
SEED=2718
rng=np.random.default_rng(SEED)
U,V=32,16
N_TRAIN,N_VAL,N_TEST=4800,600,600
D=8
names=["ring radius","tube thickness","lobing","vertical wave","cross-section","twist","asymmetry"]
u=np.arange(U)[None,:,None]*2*np.pi/U
v=np.arange(V)[None,None,:]*2*np.pi/V
def meshes(f):
    f=f.astype(np.float32)
    def col(i): return f[:,i,None,None]
    ring=.83+.23*col(0)
    thick=.18+.18*col(1)
    lobes=.19*col(2)
    wave=.35*col(3)
    ellipse=.45*col(4)
    tw=2*np.pi*col(5)
    asym=.14*(2*col(6)-1)
    rad=ring*(1+lobes*np.cos(3*u+.3)+asym*np.sin(u+.7))
    zc=wave*np.sin(2*u+.2)+.06*np.sin(3*u)
    # Periodic orientation, varying rather than discontinuous twist.
    theta=tw*.52*np.sin(2*u)+.24*np.sin(u)
    a=thick*(1+ellipse)*(1+.12*np.cos(3*u))
    b=thick*(1-ellipse)*(1-.12*np.cos(3*u))
    rr=a*np.cos(v)*np.cos(theta)-b*np.sin(v)*np.sin(theta)
    zz=a*np.cos(v)*np.sin(theta)+b*np.sin(v)*np.cos(theta)
    x=(rad+rr)*np.cos(u)
    y=zc+zz
    z=(rad+rr)*np.sin(u)
    return np.stack([x,y,z],axis=-1).astype(np.float32).reshape(len(f),-1)
f=rng.uniform(0,1,(N_TRAIN+N_VAL+N_TEST,len(names))).astype(np.float32)
x=meshes(f)
train,val,test=x[:N_TRAIN],x[N_TRAIN:N_TRAIN+N_VAL],x[-N_TEST:]
# Linear preprocessing retains the coordinate structure and avoids a large browser model.
pca=PCA(n_components=36,svd_solver="randomized",random_state=SEED)
tr=pca.fit_transform(train).astype(np.float32); va=pca.transform(val).astype(np.float32); te=pca.transform(test).astype(np.float32)
scale=float(np.sqrt(np.mean(tr**2)))
tr/=scale;va/=scale;te/=scale
params=[]
for i,j in zip([36,72,D,72],[72,D,72,36]):
    params += [(rng.normal(size=(i,j))*np.sqrt(2/(i+j))).astype(np.float32),np.zeros(j,np.float32)]
def forward(x,ps):
    a=np.tanh(x@ps[0]+ps[1]);z=a@ps[2]+ps[3];b=np.tanh(z@ps[4]+ps[5]);y=b@ps[6]+ps[7]
    return a,z,b,y
def decode(z,ps):return np.tanh(z@ps[4]+ps[5])@ps[6]+ps[7]
def score(x,ps):return float(np.mean((forward(x,ps)[-1]-x)**2))
mom=[np.zeros_like(p) for p in params];vel=[np.zeros_like(p) for p in params];step=0
best=float('inf');best_params=None;hist=[];last=0
for epoch in range(180):
    for inds in np.array_split(rng.permutation(N_TRAIN),38):
        xx=tr[inds];a,z,b,y=forward(xx,params)
        dy=(y-xx)*(2/y.size)
        db=(dy@params[6].T)*(1-b*b);dz=db@params[4].T;da=(dz@params[2].T)*(1-a*a)
        grads=[xx.T@da,da.sum(0),a.T@dz,dz.sum(0),z.T@db,db.sum(0),b.T@dy,dy.sum(0)]
        step+=1
        lr=.002*(.45+.55*(1-epoch/180))
        for k,g in enumerate(grads):
            mom[k]=.9*mom[k]+.1*g;vel[k]=.999*vel[k]+.001*g*g
            params[k]-=lr*(mom[k]/(1-.9**step))/(np.sqrt(vel[k]/(1-.999**step))+1e-8)
    loss=score(va,params)
    if loss<best:
        best=loss;best_params=[p.copy() for p in params];last=epoch
    if epoch%10==0:hist.append([epoch,score(tr,params),loss]);print(epoch,loss,flush=True)
    if epoch-last>26:break
params=best_params
zt=forward(tr,params)[1];zv=forward(va,params)[1];ze=forward(te,params)[1]
recon=pca.inverse_transform(decode(ze,params)*scale)
base=pca.mean_+ (te[:,:D]*scale)@pca.components_[:D]
rmse=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))
projection=PCA(n_components=2,random_state=SEED).fit(zt)
proj=projection.transform(ze)
zmean=zt.mean(0);zstd=zt.std(0)
probe=Ridge(alpha=1).fit(zt,f[:N_TRAIN])
r2=r2_score(f[-N_TEST:],probe.predict(ze),multioutput='raw_values')
cor=np.corrcoef(zt.T,f[:N_TRAIN].T)[:D,D:]
# Representative held-out objects, all displayed geometry decoded from z.
def val(x):return np.round(x.astype(float),6).tolist()
ids=np.arange(N_TEST)
items=[dict(id=int(i)+1,z=val(ze[i]),uv=val(proj[i]),f=val(f[-N_TEST+i]),error=round(rmse(test[i],recon[i]),5)) for i in ids]
out=dict(version="prototype-01",grid=[U,V],factors=names,latent_dim=D,scale=scale,
         center=val(pca.mean_),basis=val(pca.components_),decoder=[val(p) for p in params[4:]],encoder=[val(p) for p in params[:4]],
         zmean=val(zmean),zstd=val(zstd),correlation=val(cor),items=items,
         metrics=dict(train=N_TRAIN,validation=N_VAL,test=N_TEST,epochs=epoch+1,selected_epoch=last+1,seed=SEED,ae_rmse=rmse(test,recon),pca_rmse=rmse(test,base),preprocess_variance=float(pca.explained_variance_ratio_.sum()),projection_variance=float(projection.explained_variance_ratio_.sum()),factor_r2=val(r2),history=hist))
root=pathlib.Path(__file__).resolve().parent.parent
(root/'model.json').write_text(json.dumps(out,separators=(',',':')))
np.savez_compressed(root/'training'/'weights.npz',mean=pca.mean_,basis=pca.components_,scale=scale,**{f'p{i}':p for i,p in enumerate(params)})
print(json.dumps(out['metrics'],indent=2),flush=True)
