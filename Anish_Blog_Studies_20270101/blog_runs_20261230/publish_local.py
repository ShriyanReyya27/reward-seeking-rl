"""Render local briefing articles with self-contained figures and relative links. No publication or network calls."""
from pathlib import Path
import csv,json,html,markdown,re,base64,textwrap
from datetime import datetime
B=Path(__file__).resolve().parent
j=lambda p:json.loads((B/p).read_bytes())
def read(p):
    with (B/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pick(rows,**kw):
    found=[r for r in rows if all(r.get(k)==str(v) for k,v in kw.items())]
    if len(found)!=1:raise ValueError(str(kw)+' count '+str(len(found)))
    return found[0]
def htmlarticle(text,name,section,kicker,graphs=None):
    graph=graphs or {}
    raw=markdown.markdown(text,extensions=['tables','fenced_code','sane_lists'])
    raw=raw.replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
    raw=raw.replace('</h1>','</h1><p class="lead">'+kicker+'</p>',1)
    for tag,uri in graph.items():
        b=base64.b64encode((B/uri).read_bytes()).decode()
        raw=raw.replace(tag,tag+f'<figure><a href="{uri}"><img alt="Chart for this section" src="data:image/png;base64,{b}"/></a></figure>')
    title=re.search('<h1>(.*?)</h1>',raw).group(1)
    style="""*{box-sizing:border-box}body{margin:0;background:#fbfbf8;color:#182a32;
    font:18px/1.6 'Segoe UI',system-ui,sans-serif;font-variant-numeric:tabular-nums}
    main{max-width:980px;margin:auto;padding:40px 56px 90px}nav{display:flex;justify-content:space-between;gap:15px;
    border-bottom:2px solid #134d51;padding:15px 0;color:#176864;letter-spacing:.095em;font-weight:650;text-transform:uppercase;font-size:13px}
    h1{font:normal clamp(2.6rem,6vw,4.1rem)/1.04 Georgia;letter-spacing:-.03em;margin:52px 0 0}
    h2,h3{font-size:1.5em;color:#134d51;letter-spacing:-.02em;line-height:1.24;margin:48px 0 14px;font-weight:650}
    p{margin:1em 0}.lead{font:1.32em/1.45 Georgia;color:#0b6761;margin:22px 0 36px}
    a{color:#126666;text-underline-offset:.21em;text-decoration-thickness:1px}strong{font-weight:650}
    blockquote{margin:16px 0;padding:8px 24px;border-left:4px solid #ba5a2e;background:#f6eee6;font:1.16em/1.38 Georgia}
    blockquote p{margin:7px 0}.table{overflow-x:auto}table{font-size:.87em;width:100%;border-collapse:collapse;margin:8px 0 12px;line-height:1.36}
    th{background:#194a50;color:white;font-size:.92em;text-align:left}th,td{padding:12px 10px;vertical-align:top}td{border-bottom:1px solid #cfdbda}tr:nth-child(even){background:#f1f5f2}
    pre{white-space:pre-wrap;background:#e7f0ed;font:1.03em/1.5 Consolas;padding:22px}
    figure{margin:20px 0}img{width:100%;height:auto;display:block}li{margin:.48em 0}
    footer{font-size:13px;border-top:1px solid #ccd6d6;padding-top:16px;margin-top:34px}figure,table,tr{break-inside:avoid}h3,h1,h2{break-after:avoid}
    @media(max-width:700px){body{font-size:16px}main{padding:20px}}
    @media print{body{font-size:11pt;background:white}main{max-width:none;padding:0}th{background:#edf3f1;color:#18484a}.table{overflow:visible}h1{font-size:32pt}figure{break-inside:avoid}}"""
    doc='<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+title+'</title><style>'+style+'</style><main><nav><span>SPAR / '+section+'</span><span>30 Dec 2026 · Draft</span></nav>'+raw+'<footer>Working research draft · Local analysis files are linked throughout. Click a figure for the full-resolution PNG.</footer></main></html>'
    (B/(name+'.html')).write_text(doc,encoding='utf8')
    (B/(name+'.md')).write_text(text,encoding='utf8')
def palette():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,
          'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
          'axes.labelcolor':'#324d56','xtick.color':'#38545a','ytick.color':'#193a40','text.color':'#163a40',
          'axes.axisbelow':True,'axes.facecolor':'#f0f4f1','figure.facecolor':'#f0f4f1'})
    return plt
def bars(fname,title,subtitle,labels,series,foot,xmax=100,ticks=None,suffix='%',height=5.3):
    plt=palette()
    import numpy as np
    fig,ax=plt.subplots(figsize=(12,height))
    fig.subplots_adjust(left=.245,bottom=.95/height,right=.935,top=1-1.65/height)
    fig.text(.04,1-.43/height,title,weight='bold',fontsize=19)
    fig.text(.04,1-.79/height,subtitle,fontsize=12.5)
    color=['#047668','#c26032','#64728e','#2c4a5e']
    y=np.arange(len(labels))
    for i,(name,v) in enumerate(series):
        gap=.79/len(series)
        bars=ax.barh(y+(i-(len(series)-1)/2)*gap,v,height=.83*gap,color=color[i],label=name)
        ax.bar_label(bars,labels=[f'{n:.2f}×' if suffix=='×' else f'{n:.1f}{suffix}' for n in v],padding=7,fontsize=11.8,weight='bold')
    ax.set_xlim(0,xmax*1.05);ax.set_xticks(ticks if ticks is not None else np.arange(0,xmax+.1,20))
    ax.set_yticks(y,labels,fontsize=13)
    ax.tick_params(axis='y',pad=14)
    ax.tick_params(axis='x',labelsize=11)
    ax.invert_yaxis();ax.grid(axis='x',alpha=.36)
    fig.legend(loc='center left',bbox_to_anchor=(.029,1-1.21/height),ncol=len(series),fontsize=12,frameon=False)
    fig.text(.04,.27/height,foot,fontsize=11.3,color='#435a5e')
    fig.savefig(B/fname,dpi=178)
    plt.close(fig)
