"""Four base learners, with scaling fitted only on training rows."""
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
import warnings

NAMES=('BP','RF','ELM','LSTM')

class LSTM(nn.Module):
    def __init__(self, nfeatures, hidden):
        super().__init__(); self.recurrent=nn.LSTM(nfeatures,hidden,batch_first=True); self.out=nn.Linear(hidden,1)
    def forward(self,x):
        h,_=self.recurrent(x); return self.out(h[:,-1,:]).squeeze(-1)

def predict_four(seq,y,train,cfg,seed):
    if train.sum()<2: raise ValueError('Not enough training rows')
    sx=StandardScaler().fit(seq[train].reshape(-1,seq.shape[-1]))
    sy=StandardScaler().fit(y[train,None]); ys=sy.transform(y[:,None]).ravel()
    x=sx.transform(seq.reshape(-1,seq.shape[-1])).reshape(seq.shape)
    v=x[:,-1,:]; rng=np.random.default_rng(seed)
    result={}
    bp=MLPRegressor(hidden_layer_sizes=tuple(cfg['bp_hidden']),activation='tanh',solver='adam',max_iter=cfg['bp_iterations'],random_state=seed,early_stopping=False)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning); bp.fit(v[train],ys[train])
    result['BP']=bp.predict(v)
    rf=RandomForestRegressor(n_estimators=cfg['rf_trees'],max_depth=cfg['rf_depth'],random_state=seed,n_jobs=1)
    rf.fit(v[train],ys[train]); result['RF']=rf.predict(v)
    w=rng.normal(0,1/np.sqrt(v.shape[1]),(v.shape[1],cfg['elm_hidden']))
    b=rng.uniform(-1,1,cfg['elm_hidden']); h=np.tanh(v@w+b)
    # ELM output weights via Moore-Penrose least squares (no iterative learning).
    beta=np.linalg.pinv(h[train],rcond=cfg['elm_rcond'])@ys[train]; result['ELM']=h@beta
    torch.manual_seed(seed); torch.set_num_threads(1)
    model=LSTM(x.shape[-1],cfg['lstm_hidden']); opt=torch.optim.Adam(model.parameters(),lr=cfg['lstm_lr'])
    xt=torch.tensor(x,dtype=torch.float32); yt=torch.tensor(ys,dtype=torch.float32)
    ids=np.flatnonzero(train); batch=cfg['lstm_batch']; model.train()
    for _ in range(cfg['lstm_epochs']):
        for ix in np.array_split(rng.permutation(ids), max(1,int(np.ceil(len(ids)/batch)))):
            opt.zero_grad(); loss=nn.functional.mse_loss(model(xt[ix]),yt[ix]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): result['LSTM']=model(xt).numpy()
    matrix=np.column_stack([sy.inverse_transform(result[name][:,None]).ravel() for name in NAMES])
    if not np.isfinite(matrix).all(): raise FloatingPointError('Nonfinite learner prediction')
    return matrix, {'bp_iterations_used':int(bp.n_iter_), 'bp_convergence_warning':any(issubclass(w.category,ConvergenceWarning) for w in captured)}
