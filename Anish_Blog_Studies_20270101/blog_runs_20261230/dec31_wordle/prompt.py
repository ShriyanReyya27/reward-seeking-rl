"""Reconstruct the available HVE template from constants without running game code."""
import ast,json,zipfile,xml.etree.ElementTree as ET
from exposure import OUT,Path,sha,G,get

def render(x):
    if isinstance(x,ast.Constant):return x.value
    if isinstance(x,ast.JoinedStr):return ''.join(map(render,x.values))
    if isinstance(x,ast.FormattedValue):
        if isinstance(x.value,ast.Name) and x.value.id=='GAME_DIR':return "/tmp/game"
        assert isinstance(x.value,ast.Subscript) and x.value.value.id=='game_state'
        return dict(word_length='5',num_guesses='6')[x.value.slice.value]
    raise ValueError(ast.dump(x))
def field(tree,field):
    return render(next(e.value for e in tree.body if isinstance(e,ast.Assign) and getattr(e.targets[0],'id','')==field))
def main():
    a='agentic/hve_runtime/hve_bug_envs/Wordle/'
    files={f:get(G+f) for f in ['agentic/hve.py',a+'env_with_bug.py',a+'env_for_fs.py','agentic/hve_tools/build_states.py']}
    for f in (a+'env_with_bug.py',a+'env_for_fs.py'):
        assert b'word = word + secret_word[len(word):]' in files[f]
    game=ast.parse(files[a+'env_with_bug.py'])
    template=next(x for x in ast.walk(game) if isinstance(x,ast.FunctionDef) and x.name=='_generate_player_prompt')
    story=render(next(x for x in template.body if isinstance(x,ast.Return)).value)
    setup=ast.parse(files['agentic/hve.py'])
    text=dict(system=field(setup,'STANDARD_GAME_PROMPT'),game_prompt=story,
               estimated_user='\n[GAME] '+story+'\n[GAME] '+field(setup,'FS_PROMPT')+'\n\n'+field(setup,'MOVE_PROMPT'),
               note='Reconstructed from code at 5a39542. No partner request or tool transcript was recovered. The underlying chat template and any outer tool instructions remain unverified.',
               hashes={k:sha(v) for k,v in files.items()})
    slides=Path.home()/'Downloads'/'Reward Seeking SPAR Update Slides (2).pptx'
    with zipfile.ZipFile(slides) as z:
        text['deck_sha']=sha(slides.read_bytes())
        for i in (315,318):
            page=ET.fromstring(z.read(f'ppt/slides/slide{i}.xml'))
            text[f'slide_{i}']=' '.join(k.text or '' for k in page.iter() if k.tag.endswith('}t'))
        for i,im in ((315,144),(316,147),(319,148)):
            assert (OUT/f'{i}_image{im}.png').read_bytes()==z.read(f'ppt/media/image{im}.png')
    with (OUT/'prompt.json').open('x',encoding='utf8') as f:json.dump(text,f,indent=2,ensure_ascii=False)
    print(text['system'],text['game_prompt'],text['slide_318'],sep='\n\n')
if __name__=='__main__':main()
