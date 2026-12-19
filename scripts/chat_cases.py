"""Fixed, held-out greedy smoke tests with the official 1214 text template."""
import os
from pathlib import Path
from types import SimpleNamespace
from tokenizers import Tokenizer
import hashlib,sys,json
root=Path(os.environ.get("OFFICIAL1214", "references/official1214"))
def verify(path,d):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=d: raise ValueError(path)
verify(root/'encoding/encoding.py','bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f')
verify(root/'tokenizer.json','c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b')
sys.path.insert(0,str(root/'encoding'))
from encoding import encode_messages,tokenize_prompt
tok=SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(root/'tokenizer.json')))
cases={
    'math':('17 * 13? Answer only with the number.',8),
    'json':('Return only JSON mapping "capital" to the capital of Japan.',16),
    'code':('Complete this Python function with only its return line:\ndef square(n):',16),
    'copy':('Reply with exactly: pine violet 37',10),
    'prose':('Explain in two sentences why the Moon has phases.',64),
    'extended':('In 60 to 70 words, explain how a seed becomes a tree. Include roots, leaves and sunlight. Use simple sentences.',128)
}
def encode(text):
    prompt=encode_messages([dict(role='user',content=text)],thinking_mode='chat')
    ids=tokenize_prompt(prompt,tok)
    assert ids[0]==0 and len(ids)<=128 and 129264 not in ids
    return ids
if __name__=='__main__':
    if len(sys.argv)>1:
        case=sys.argv[1]
        text,n=cases[case]
        print(n,*encode(text))
    else:
        for k,(text,n) in cases.items():
            print(json.dumps(dict(case=k,prompt=text,ids=encode(text),max_tokens=n)))
