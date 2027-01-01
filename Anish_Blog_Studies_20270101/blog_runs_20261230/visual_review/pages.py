from PIL import Image
from pathlib import Path
import subprocess,sys
folder=Path(__file__).resolve().parent
root=folder/'rendered'
root.mkdir(exist_ok=True)
name=sys.argv[1] if len(sys.argv)>1 else 'proof'
path=folder/(name+'.pdf')
subprocess.run(['pdftoppm','-scale-to','1000','-png',str(path),str(root/(name+'-page'))],check=True)
fs=sorted(root.glob(name+'-page-??.png'),key=lambda f:int(f.stem.split('page-')[-1]))
for j in range(0,len(fs),6):
    thumb=Image.new('RGB',(1040,3*343),'#BDD2D9')
    for i,f in enumerate(fs[j:j+6]):
        im=Image.open(f);im.thumbnail((510,332));thumb.paste(im,(5+520*(i%2),6+343*(i//2)))
    thumb.save(root/(name+str(j//6)+'.png'))
