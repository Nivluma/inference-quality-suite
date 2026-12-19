"""Summarize only fully scored answers with a valid frozen prompt, labels and EOS."""
import math,sys
from pathlib import Path
import os
DATA = Path(os.environ.get("INFERENCE_QUALITY_DATA", Path(__file__).resolve().parents[1] / "data"))
from validate_metrics import validate
def main(names):
    if not names or len(set(names))!=len(names):raise ValueError('need distinct case names')
    rows=[]
    kl=0.
    for name in names:
        if name not in {'code','copy','math','json'}:raise ValueError('unexpected case name')
        log=DATA/'logs'/('verify-compare-'+name+'.log')
        case=validate(DATA/'experiments'/('chat-'+name+'.json'),log)
        if case.case!=name:raise ValueError('case name mismatch')
        rows.append(case)
        print(name,'first live equality',case.first_hash_equal,'visible correct',*case.hits,
              'of',case.visible,'EOS correct',*case.eos_hits)
        kl+=math.fsum(float(line.split()[11]) for line in log.read_text().splitlines()
                      if line.startswith('decision ') and int(line.split()[1])<case.visible)
    n=sum(c.visible for c in rows)
    print('visible decisions',n,'argmax matches',sum(c.argmax_matches for c in rows),
          'answer PPL teacher, metal',*[math.exp(math.fsum(c.nll[i] for c in rows)/n) for i in (0,1)],
          'mean KL',kl/n)
if __name__=='__main__':main(sys.argv[1:])
