"""Generate and score controlled retrieval prompts in the pinned 1214 chat format.
This is an accuracy workload. Its repeated record structure is unsuitable for
estimating throughput on ordinary prose.
"""
import argparse,hashlib,json,random,re
from pathlib import Path
from chat_cases import encode_messages,tokenize_prompt,tok
sizes=(128,129,256,512,1024,4096,8192,16384,32768,65536,131072,262144,524288,1048576)
def encode(text):
    return tokenize_prompt(encode_messages([dict(role='user',content=text)],thinking_mode='chat'),tok)
def query(size,depth,control=False):
    if size not in sizes or depth not in (10,50,90):raise ValueError('case')
    if control and (size,depth)!=(512,50):raise ValueError('control requires 512 50')
    rng=random.Random(121400000+size*101+depth)
    adjectives='silver blue calm orange golden hidden leafy green wild red bright quiet old young grey deep'.split()
    nouns='orchard owl fern willow bear trail tulip pine violet valley cloud fox moon flower brook sparrow'.split()
    def code():
        return ' '.join([rng.choice(adjectives),rng.choice(nouns),str(rng.randint(100,999))])
    secret=code()
    prefix='Read the archive and remember the exact code for the north gate.\n'
    end='\nWhat is the north gate code? Return only the code.'
    target='North gate code: '+secret+'\n'
    lines=[]
    while len(lines)<max(20,size//8):
        decoy=code()
        if decoy!=secret:lines.append(f'Box {len(lines)+1} code: {decoy}\n')
    def build(n,extra=''):
        i=n*depth//100
        return prefix+''.join(lines[:i])+target+''.join(lines[i:n])+extra+end
    lo,hi=0,len(lines)
    while hi-lo>1:
        mid=(lo+hi)//2
        if len(encode(build(mid)))<=size:lo=mid
        else:hi=mid
    text=build(lo)
    start=len(encode(text))
    # Vary only a short delimiter to reach the exact framed length.
    for k in range(max(0,size-start-3),size-start+9):
        text=build(lo,' .'*k)
        ids=encode(text)
        if len(ids)==size:break
    if len(ids)!=size or ids[0]!=0 or 129264 in ids or text.count(secret)!=1:
        raise ValueError('cannot realize exact prompt')
    if control:
        # Remove just the repeated word pair from the near distractor.
        old='Box 42 code: quiet trail 922\n'
        if text.count(old)!=1:raise ValueError('missing control record')
        text=text.replace(old,'Box 42 code: golden fox 922\n')
        new=encode(text)
        changes=[(i,a,b) for i,(a,b) in enumerate(zip(ids,new)) if a!=b]
        if len(new)!=size or changes!=[(447,12426,22471),(448,19868,46012)]:
            raise ValueError('control changed unexpected tokens')
        ids=new
    before=text.split(target)[0]
    pos=len(tok.backend_tokenizer.encode(before,add_special_tokens=False).ids)
    return dict(size=size,depth=depth,secret=secret,text=text,ids=ids,
                user_tokens_before_target=pos,sha=hashlib.sha256(text.encode()).hexdigest())
def score(case,path):
    raw=Path(path).read_text()
    if raw.count('guard exit=0')!=2 or 'failed:' in raw:raise ValueError('guard')
    ids=list(map(int,re.search(r'prompt=([0-9,]+) greedy',raw)[1].strip(',').split(',')))
    if ids!=case['ids']:raise ValueError('wrong prompt or truncation')
    answer=[int(i) for i in re.findall(r'^output \d+ id=(\d+)',raw,re.M)]
    if not answer:raise ValueError('missing output')
    eos=answer[-1]==1
    s=tok.backend_tokenizer.decode(answer[:-1] if eos else answer,False)
    return dict(sha=case['sha'],expected=case['secret'],response=s,eos=eos,exact=eos and s==case['secret'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('size',type=int,choices=sizes)
    parser.add_argument('depth',type=int,choices=(10,50,90))
    parser.add_argument('--log')
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    case=query(args.size,args.depth,args.control)
    if args.log:case=score(case,args.log)
    elif not args.full:
        del case['text'],case['ids']
    print(json.dumps(case))
