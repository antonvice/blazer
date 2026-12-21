"""Make the public carousel from the two frozen 4-bit M4 studies."""
from pathlib import Path
from statistics import median
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import json, random, subprocess, zipfile

here = Path(__file__).resolve().parent
out = here / 'output'
(out / 'pdf').mkdir(parents=True, exist_ok=True)
def rows(study, name):
    src = here.parent / ('affine-' + study) / (name+'.jsonl')
    return [json.loads(l) for l in src.read_text().splitlines()]

warm = [t for t in rows('tile','chats') if t['bits']==4 and 'index' in t]
def arm(key):
    return {t['index']:t for t in warm if t['arm']==key}
old, new, mlx = map(arm,['gemv','tiled','mlx'])
assert len(old)==12 and old.keys()==new.keys()==mlx.keys()
assert all(len(x['tokens'])==32 for x in warm)
assert all(old[k]['ids']==new[k]['ids']==mlx[k]['ids'] for k in old)
before,after = [round(median(a['first'] for a in x.values())) for x in [old,new]]
fast = sum(new[k]['first']<old[k]['first'] for k in old)
savings = [median(100*(1-new[k][m]/old[k][m]) for k in old) for m in ['first','ms']]
assert (before,after,fast)==(844,397,11) and [round(n,1) for n in savings]==[53,17.3]
assert sum(new[k]['ms']<mlx[k]['ms'] for k in old)==4
assert sum(new[k]['ms']<old[k]['ms'] for k in old)==10
stage = [r['ms'] for r in rows('decode','stages') if r['count']==1]
times = {k:median(r[k] for r in stage) for k in stage[0]}
pct = {k:100*ms/sum(times.values()) for k,ms in times.items()}
roles=['up','in','down','head','out']
share = sum(pct[k] for k in roles)
assert len(stage)==96 and round(share,1)==88.8
replay = [r for r in rows('decode','replay') if r['step']]
wins = [r['new']['ms']<r['old']['ms'] for r in replay]
step_gain = median(100*(1-r['new']['ms']/r['old']['ms']) for r in replay)
pair = rows('decode','pair')
gains=[]
for u,v in zip(pair[::2],pair[1::2]):
    a,b = (v,u) if u['candidate'] else (u,v)
    assert a['index']==b['index'] and a['tokens']==b['tokens'] and len(a['tokens'])==48
    gains.append(100*((a['ms']-a['first'])/(b['ms']-b['first'])-1))
assert (len(replay),sum(wins),len(gains),sum(t>0 for t in gains))==(96,66,18,9)
assert round(step_gain,1)==10.7 and round(median(gains),2)==0.14
print(before,after,savings,share,step_gain,median(gains))

for face,ttc,i in [('reg','HelveticaNeue',0),('bold','HelveticaNeue',1),('med','HelveticaNeue',10),('mono','Menlo',0),('monob','Menlo',1)]:
    fm.registerFont(TTFont(face,'/System/Library/Fonts/'+ttc+'.ttc',subfontIndex=i))
W,H=1080,1350
pdf=out/'pdf'/'Qwen-on-M4.pdf'
c=canvas.Canvas(str(pdf),pagesize=(W,H),pageCompression=1,invariant=1)
c.setTitle('Building a local inference engine in Mojo | Qwen on Apple M4')
c.setAuthor('Local inference research')
ink,paper,orange,ember,grey,slate,line='#101820','#F5F3EB','#FF6434','#C53B16','#ADB8BE','#4A5962','#C6CBC8'
def color(s): return HexColor(s)
def text(x,y,s,size,font='reg',fill=None,align='left',track=0):
    width=fm.stringWidth(s,font,size)+track*(len(s)-1)
    x-=width*{'left':0,'center':.5,'right':1}[align]
    if x<0 or x+width>W: raise ValueError((x,x+width,s))
    if x<50 or x+width>1030: print('edge',x,x+width,s)
    t=c.beginText(x,H-y)
    t.setFont(font,size); t.setCharSpace(track); t.setFillColor(color(fill or fg))
    t.textOut(s);c.drawText(t)
def lines(x,y,ss,size,step,font='reg',fill=None,track=0):
    for i,s in enumerate(ss):text(x,y+i*step,s,size,font,fill,track=track)
def rect(x,y,w,h,col):
    c.setFillColor(color(col)); c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def dot(x,y,r,col):
    c.setFillColor(color(col));c.circle(x,H-y,r,stroke=0,fill=1)
def path(pts,col,stroke=1,fill=None,closed=False):
    p=c.beginPath()
    p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    if closed:p.close()
    if fill:c.setFillColor(color(fill))
    c.setStrokeColor(color(col)); c.setLineWidth(stroke)
    c.drawPath(p,stroke=bool(stroke),fill=bool(fill))
def ln(x,y,X,Y,col,w=1):path([(x,y),(X,Y)],col,w)
def arrow(x,y,X,Y,col,w=4,head=14):
    ln(x,y,X,Y,col,w)
    path([(X-head,Y-head),(X,Y),(X-head,Y+head)],col,w)
def page(i,topic,bg):
    global fg,dim,accent,rule,background
    background=bg
    fg=paper if bg==ink else ink
    dim=grey if bg==ink else slate if bg==paper else ink
    accent=orange if bg==ink else ember if bg==paper else ink
    rule='#45535F' if bg==ink else line if bg==paper else '#AD4225'
    rect(0,0,W,H,bg)
    for j in range(3):
        x=72+15*j
        path([(x,83),(x+10,55),(x+20,55),(x+10,83)],fg,0,fg if bg==orange else orange,True)
    text(146,79,topic,26,'monob',track=.8)
    text(1008,79,f'0{i} / 05',25,'mono',dim,'right')
    ln(72,111,1008,111,rule,2)
def end(i):
    ln(72,1241,1008,1241,rule,2)
    text(72,1300,'QWEN3.5-4B   /   4-BIT   /   APPLE M4',26,'monob',dim,track=.65)
    if i<5:arrow(914,1291,1002,1291,accent,4,17)
    else:
        for j in range(5):rect(890+25*j,1280,18,18,orange)
    c.showPage()

def chip():
    # Three exploded matrix planes with routed traces and a floating mosaic.
    rng=random.Random(21)
    X=540; A=342; B=152
    def point(x,y,z):return (X+(x-y)*A,z+(x+y-1)*B)
    def plate(u,v,w,h,z,size,top,left,right,stroke=None):
        a,b,d,e=[point(i,j,z) for i,j in [(u,v),(u+w,v),(u+w,v+h),(u,v+h)]]
        lower=lambda p:(p[0],p[1]+size)
        path([e,d,lower(d),lower(e)],ink,1,left,True)
        path([b,d,lower(d),lower(b)],ink,1,right,True)
        path([a,b,d,e],stroke or ink,1.5,top,True)
    for x in range(-12,1092,27):
        for y in range(405,975,27):
            if abs(y-698)<205 or abs(x-540)<418:dot(x,y,1.35,'#34424E')
    for sign in [-1,1]:
        for i in range(18):
            x=sign*(123+i*11)+X;y=560+i*14
            x1=X+sign*(374+(i%5)*15)
            y1=y+(i-8)*9
            y2=y1+(i-8)*4
            col=('#F26538' if i in (3,7,11,13) else '#4C6575')
            path([(x,y),(x1-70*sign,y),(x1,y1),(X+495*sign,y1),(X+555*sign,y2)],col,2 if col=='#F26538' else 1.5)
            if i%3==0:dot(x1,y1,4,col)
    for z in [781,687]:
        plate(0,0,1,1,z,25,'#1A2936','#304453','#233744','#628090')
        for i in range(1,16):
            t=i/16
            for p,q in [((0,t),(1,t)),((t,0),(t,1))]:
                path([point(*p,z),point(*q,z)],'#516572',1.4)
            for u,v in [(1,t),(t,1)]:
                x,y=point(u,v,z); ln(x,y+4,x,y+20,orange if i%3==1 else '#59717E',3)
    for u,v in [(0,1),(1,1),(1,0),(.25,1),(1,.25)]:
        x,y=point(u,v,591)
        for j in range(0,190,12):ln(x,y+j,x,y+j+6,'#FFA584',1.8)
    palette=['#FD572B','#FF713A','#FF9867','#FF6A33','#FF8050']
    n=10
    for i in range(n):
        for j in range(n):
            highlight=3<=i<=6 and 3<=j<=6
            z=590-(23 if highlight else 0)
            plate(i/n,j/n,.096,.096,z,23,'#FFE3B5' if highlight else rng.choice(palette),
                  '#F7834B' if highlight else '#CE401C','#FFD19B' if highlight else '#923624')
    for i in [0,1,2,3]:
        a=point(1,(i+1.5)/10,781)
        dot(a[0],a[1]+12,2.6,paper)

page(1,'LOCAL INFERENCE IN MOJO',ink)
lines(68,235,['Half the wait for','Qwen’s first token.'],110,111,'bold',track=-4.5)
chip()
text(68,1112,f'{before}',146,'bold',track=-3)
text(334,1111,'ms',61,'med')
arrow(465,1068,577,1068,grey,7,24)
text(624,1112,f'{after}',146,'bold',orange,track=-3)
text(890,1111,'ms',61,'med',orange)
text(72,1175,'PREVIOUS BUILD',26,'monob',dim,track=1)
text(632,1175,'TILED BUILD',26,'monob',orange,track=1)
text(72,1215,'Median time to first token across 12 matched chats.',28,'reg',grey)
end(1)
page(2,'PROMPT PROCESSING',paper)
lines(68,223,['We read the same','weights too often.'],104,106,'bold',track=-4)
lines(72,413,['Our first kernel loaded the same block of model','weights again for every token in the prompt.'],40,51,'reg',track=-.7)

def matrix(x,y,d,col):
    for u in range(4):
        for v in range(4):
            gap=3 if d<90 else 5
            w=(d+gap)/4
            rect(x+u*w,y+v*w,w-gap,w-gap,col)
def token(x,y,num,col):
    rect(x,y,78,63,col)
    text(x+39,y+44,'T'+str(num),30,'monob',paper,'center')
x0,x1=72,587
ln(540,534,540,971,line,2)
for x,shared in [(x0,False),(x1,True)]:
    col=ember if shared else ink
    text(x,565,'TILED KERNEL' if shared else 'PREVIOUS KERNEL',26,'monob',col,track=1)
    for j in range(4):
        y=613+j*91
        token(x+330,y,j+1,col)
        if not shared:
            matrix(x,y,63,col)
            arrow(x+90,y+31,x+301,y+31,slate,3,13)
        else:
            arrow(x+215,y+31,x+301,y+31,col,3,13)
    if shared:
        ln(x+215,644,x+215,917,col,3)
        ln(x+143,780,x+215,780,col,3)
        dot(x+215,780,7,col)
        matrix(x,718,125,col)
    text(x,1042,'1 shared load' if shared else '4 loads',51,'bold',col,track=-1.2)
lines(72,1140,['Our Mojo GPU kernel can now reuse one load','across up to 32 prompt tokens at a time.'],40,51,'med',track=-.85)
end(2)

page(3,'TIME TO FIRST TOKEN',paper)
lines(68,222,['11 of 12 chats','started sooner.'],107,107,'bold',track=-4)
text(72,409,'Each line compares the same prompt on both builds.',37,'reg',slate,track=-.7)
dot(86,488,11,ink);text(111,500,'Previous',33,'med')
dot(352,488,11,ember);text(377,500,'Tiled',33,'med')
text(1008,497,'LOWER IS BETTER',25,'monob',slate,'right')
lx,rx=252,965
def coord(ms):return lx+(rx-lx)*ms/2400
for t in range(0,2401,600):
    x=coord(t)
    ln(x,579,x,1045,line,2)
    text(x,562,str(t),26,'mono',slate,'center')
text(72,562,'TOKENS',24,'monob',slate)
for idx,k in enumerate(sorted(old,key=lambda k:old[k]['input'])):
    x=coord(old[k]['first']);z=coord(new[k]['first'])
    y=603+idx*38.5
    text(155,y+9,str(old[k]['input']),27,'monob',ink,'right')
    ln(min(x,z),y,max(x,z),y,'#8D999D',6)
    dot(x,y,10,ink);dot(z,y,10,ember)
    if z>x:text(z+26,y+9,'slower',26,'med',ember)
text(72,1092,'Input length at left. Time in milliseconds across the top.',28,'reg',slate)
text(72,1160,'Median time saved on a 32-token reply',43,'bold',track=-1.1)
text(72,1209,'was 17.3% across the 12 pairs.',43,'bold',track=-1.1)
end(3)

page(4,'GENERATING THE NEXT TOKEN',orange)
text(57,339,f'{share:.1f}%',218,'bold',track=-3)
lines(72,424,['of measured GPU time went to multiplying','activations by model weights.'],50,60,'bold',track=-1.55)
items=[('FFN gate and up',pct['up']),('Attention inputs',pct['in']),('FFN down',pct['down']),
       ('Vocabulary',pct['head']),('Attention outputs',pct['out']),('All other work',100-share)]
for i,(name,value) in enumerate(items):
    y=598+79*i
    text(72,y,name,36,'med',track=-.75)
    rect(424,y-32,value*12.25,34,ink if i<5 else '#FFECD7')
    text(1008,y,f'{value:.1f}%',34,'monob',ink,'right')
ln(72,1044,1008,1044,rule,2)
lines(72,1105,['We profiled 96 steps on three short prompts.','The feed-forward network (FFN) alone used','almost half of that time.'],36,46,'med',track=-.6)
end(4)

page(5,'THE DECODE EXPERIMENT',ink)
lines(68,220,['A speedup we kept','off by default.'],100,103,'bold',track=-4)
lines(72,410,['We fused GPU operations and prepared the next','step while the current one was still running.'],39,49,'reg',track=-.55)
def win_grid(outcomes,cols,x,y,side,gap,dy=None):
    for i,win in enumerate(outcomes):
        xx=x+(side+gap)*(i%cols);yy=y+(side+(dy if dy is not None else gap))*(i//cols)
        rect(xx,yy,side,side,orange if win else '#42525F')
text(72,551,'ORANGE = NEW BUILD WAS FASTER',25,'monob',orange,track=.7)
ln(72,579,1008,579,rule,2)
for i,(a,b,name,metric) in enumerate([(sum(wins),96,'Replayed steps','Median time fell 10.7%'),
                                    (sum(t>0 for t in gains),18,'Decode in full chats','Median speed rose 0.14%')]):
    y=704+i*239
    text(68,y,str(a)+' / '+str(b),93,'bold',track=-3)
    text(72,y+58,name,39,'med',track=-.7)
    text(72,y+107,metric,32,'reg',dim,track=-.35)
win_grid(wins,16,536,628,24,6)
win_grid([t>0 for t in gains],6,536,867,61,21,7)
ln(72,845,1008,845,rule,2)
lines(72,1138,['All 18 replies matched token for token.','Next, can one pass give us two tokens?'],42,54,'med',track=-1)
end(5)
c.save()
from pypdf import PdfReader
from PIL import Image
reader = PdfReader(pdf)
assert len(reader.pages)==5
labels=['844','1 shared load','17.3%','88.8%','0.14%']
for i, pg in enumerate(reader.pages):
    txt=pg.extract_text()
    assert labels[i] in txt and 'APPLE M4' in txt, txt
    assert pg.mediabox.width==W and pg.mediabox.height==H
tmp=here/'tmp'/'pdfs'
tmp.mkdir(parents=True,exist_ok=True)
subprocess.run(['pdftoppm','-r','72','-png',str(pdf),str(tmp/'page')],check=True)
with zipfile.ZipFile(out/'LinkedIn-images.zip','w',zipfile.ZIP_DEFLATED) as z:
    for i,title in enumerate(['First-token','How-tiling-works','Paired-prompts','GPU-profile','Decode-replay'],1):
        img=tmp/f'page-{i}.png'
        with Image.open(img) as im:
            assert im.size==(1080,1350)
            im.thumbnail((480,600),Image.Resampling.LANCZOS)
            im.save(tmp/f'preview-{i}.png')
        z.write(img,f'{i:02}-{title}.png')
    z.write(out/'Alt-text.txt','Alt-text.txt')
