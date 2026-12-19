"""Deterministic task checks for our fixed smoke tests. Never execute generated code."""
import ast,json,re,sys
from pathlib import Path
from chat_cases import tok,cases,encode

def score(name,s):
    if name=='math': return s=='221'
    if name=='copy': return s=='pine violet 37'
    if name=='json':
        try: return json.loads(s,object_pairs_hook=lambda pairs:pairs)==[('capital','Tokyo')]
        except ValueError: return False
    if name=='code':
        try:
            body=ast.parse(s.strip()).body
            if len(body)!=1 or not isinstance(body[0],ast.Return):return False
            v=body[0].value
            return any(ast.dump(v)==ast.dump(ast.parse(z,mode='eval').body) for z in ('n*n','n**2','pow(n,2)'))
        except (SyntaxError,TypeError):return False
    return None

def assess(name,path):
    raw=Path(path).read_text()
    rows=re.findall(r'^output (\d+) id=(\d+) ',raw,re.M)
    ids=[int(v) for i,v in rows]
    prompt=[int(x) for x in re.search(r'prompt=([0-9,]+) greedy',raw)[1].strip(',').split(',')]
    text,n=cases[name]
    if (not 1<=len(ids)<=n or [int(i) for i,v in rows]!=list(range(len(rows))) or
        any(not 0<=i<129280 for i in ids) or 1 in ids[:-1] or
        not (ids[-1]==1 or len(ids)==n) or prompt!=encode(text)):
        raise ValueError('incomplete or wrong case')
    expected=2 if 'M6 nodes 1/2 ' in raw else 1
    if re.findall(r'^guard exit=(-?\d+)\b',raw,re.M)!=['0']*expected or 'failed:' in raw:
        raise ValueError('guard')
    eos=ids[-1]==1
    output=tok.backend_tokenizer.decode(ids[:-1] if eos else ids,skip_special_tokens=False)
    result=score(name,output)
    print(json.dumps(dict(case=name,path=path,prompt=text,generated=output,ids=ids,eos=eos,
                          passes=(result and eos) if result is not None else None),ensure_ascii=False))
if __name__=='__main__': assess(*sys.argv[1:])
