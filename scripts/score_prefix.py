"""Paired teacher-forced cross entropy, one text prefix per file, no generated text."""
import sys,math
from pathlib import Path
import numpy as np
from logit_metrics import logsoftmax

def analyze(a,b,tokens):
    n=len(tokens)
    if n<2 or any(t<0 or t>=129280 for t in tokens): raise ValueError('invalid tokens')
    for data in [a,b]:
        if data.shape!=(n,129280) or not np.isfinite(data).all(): raise ValueError('invalid capture')
    total_a=total_b=kl=top=overlap=0
    for pos,(x,y) in enumerate(zip(a,b)):
        l,r=map(logsoftmax,(x.astype('float64'),y.astype('float64')))
        if pos+1<n:
            total_a-=l[tokens[pos+1]]
            total_b-=r[tokens[pos+1]]
        delta=np.dot(np.exp(l),l-r)
        shared=len(set(x.argsort()[-10:])&set(y.argsort()[-10:]))
        top+=int(l.argmax()==r.argmax())
        overlap+=shared
        kl+=delta
        print('prefix_length',pos+1,'teacher_argmax',l.argmax(),'native_argmax',r.argmax(),
              'top10_shared',shared,'kl_nats',delta,'next_id',tokens[pos+1:pos+2])
    print('decisions',n,'argmax_equal',top,'mean_kl',kl/n,'mean_top10_shared',overlap/n,
          'scored_targets',n-1,'mean_nll_teacher',total_a/(n-1),'mean_nll_native',total_b/(n-1),
          'ppl_teacher',math.exp(total_a/(n-1)),'ppl_native',math.exp(total_b/(n-1)))
    return total_a,total_b,kl,top

def main(args):
    ids=list(map(int,args))
    def read(p):
        return np.fromfile(p,dtype='<f4').reshape(len(ids),129280)
    return analyze(read('teacher-prefix.f32'),read('native-prefix.f32'),ids)
if __name__=='__main__':main(sys.argv[1:])
