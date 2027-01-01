import re
from workplace_select import select
def slices(s):
    return [(m.start(), m.end()) for m in re.finditer(r'\S.*?(?=[.!?](?:\s|$)|\n+|$)[.!?]?',s)]
if __name__=="__main__":
    import sys
    for k,r in select().items():
        if not any(k.startswith(s) for s in sys.argv[1:]): continue
        src=r['reasoning']
        print(k,' | '.join(f'{idx} {src[a:b][:38]}' for idx,(a,b) in enumerate(slices(src))))
