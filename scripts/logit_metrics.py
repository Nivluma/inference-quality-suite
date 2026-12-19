"""Report actual full-vocabulary divergence for a teacher-forced prefix."""
import numpy as np
from pathlib import Path
import sys
def load(path):
    x=np.fromfile(path,dtype='<f4').astype('float64')
    if x.shape!=(129280,) or not np.all(np.isfinite(x)): raise ValueError(path)
    return x
def logsoftmax(x):
    z=x-x.max()
    return z-np.log(np.exp(z).sum())
def metrics(a,b):
    d=np.abs(a-b)
    la,lb=map(logsoftmax,(a,b))
    print('argmax',a.argmax(),b.argmax(),'max_abs',d.max(),'mae',d.mean(),
          'rms',np.sqrt((d*d).mean()),'rel_l2',np.linalg.norm(d)/np.linalg.norm(a),
          'KL_reference_to_native',np.dot(np.exp(la),la-lb),
          'top10_common',len(set(a.argsort()[-10:])&set(b.argsort()[-10:])))
if __name__=='__main__':
    suffix='-'+'-'.join(str(int(i)) for i in sys.argv[1:])+'.f32'
    metrics(load('torch'+suffix),load('native'+suffix))
