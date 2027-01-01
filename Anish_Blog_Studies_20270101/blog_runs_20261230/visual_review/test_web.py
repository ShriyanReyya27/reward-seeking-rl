from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(os.environ['LOCALAPPDATA'])/'SPAR/dashboard-local'))
from playwright.sync_api import sync_playwright
root=Path(__file__).parent.resolve()
prod='--final' in sys.argv
file=root/('Explore.html' if prod else 'example.html')
errs=[]
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True,args=['--disable-gpu','--disable-background-networking','--no-first-run','--disable-sync'])
    page=b.new_page(viewport={'width':1100,'height':1000})
    page.on('pageerror',lambda ex:errs.append(str(ex)))
    page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('file:') else route.abort())
    page.goto(file.as_uri())
    for i in range(3):
        page.locator('button').nth(i).click()
        assert page.locator('table').count()
        page.screenshot(path=str(root/'rendered'/f'panel{i}.png'),full_page=True)
        if prod:
            points=page.evaluate("""() => {const sets = [...document.querySelectorAll('select')];let n=0;function step(i){if(i===sets.length){render();if(/NaN|undefined|Infinity/.test(document.body.innerText))throw Error('Bad render');n++;return};const sel=sets[i];for(let item of sel.options){sel.value=item.value;step(i+1)}}step(0);return n}""")
            print('Checked',points,'combinations')
        page.set_viewport_size({'width':390,'height':900})
        assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth'),i
        page.set_viewport_size({'width':1100,'height':1000})
    b.close()
assert not errs,errs
from PIL import Image
im=Image.new('RGB',(1446,560),'#ebf1f1')
for i in range(3):
    s=Image.open(root/'rendered'/f'panel{i}.png')
    s.thumbnail((478,560))
    im.paste(s,(i*482,0))
im.save(root/'rendered/webcheck.png')
print('Validated',file.name)
