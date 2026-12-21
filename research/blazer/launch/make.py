"""Build the six-page Blazer introduction on macOS with ReportLab and pdftoppm."""
from pathlib import Path
from statistics import median
import json, subprocess, zipfile
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

here = Path(__file__).resolve().parent
research = here.parents[1]
def rows(file):
    return [json.loads(row) for row in (research/file).read_text().splitlines()]

u = json.loads((research/'v0.01/stats.json').read_text())
bars = sorted(r['saved'] for r in u['paired'])
assert len(bars) == u['trim'] == 30 and sum(x>0 for x in bars) == 26
flash, = rows('affine-flash/combined.jsonl')
mlx = next(x for x in rows('affine-flash/controls.jsonl') if x['arm']=='mlx')
assert flash['ids'] == mlx['ids'] and flash['tokens'] == mlx['tokens']
assert round(100*(1-flash['peak']/mlx['peak']),1) == 57.3
assert round((flash['first']-mlx['first'])/1000) == 118
for label, family, i in [('r','HelveticaNeue',0),('b','HelveticaNeue',1),('m','HelveticaNeue',10),
                         ('code','Menlo',0),('label','Menlo',1)]:
    fonts.registerFont(TTFont(label, '/System/Library/Fonts/'+family+'.ttc', subfontIndex=i))
W, H, L, R = 1080, 1350, 72, 1008
pdf = here/'Blazer.pdf'
c = Canvas(str(pdf), pagesize=(W,H), pageCompression=1, invariant=1)
c.setTitle('Blazer | Building a local inference engine on an M4 MacBook Air')
c.setAuthor('Blazer')
night, paper, ash, grey, fire, rust, ice = '#101820','#F8F5EB','#B6C3C9','#475967','#FF6933','#C83D11','#85D6F4'

def rect(x,y,w,h,t):
    c.setFillColor(HexColor(t))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)

def text(x,y,s,n=36,font='r',color=None,track=0,right=False):
    w=fonts.stringWidth(s,font,n)+track*(len(s)-1)
    x-=w if right else 0
    if x<49 or x+w>1031: raise ValueError((s,round(x),round(x+w)))
    t=c.beginText(x,H-y)
    t.setFont(font,n)
    t.setCharSpace(track)
    t.setFillColor(HexColor(color or ink))
    t.textOut(s)
    c.drawText(t)

def lines(y,seq,n=39,leading=50,font='r',color=None,track=-.55,x=L):
    for i,s in enumerate(seq):text(x,y+i*leading,s,n,font,color,track)

def flame(x,y,s,t):
    c.saveState()
    c.translate(x,H-y)
    c.scale(s,-s)
    c.setFillColor(HexColor(t))
    p=c.beginPath()
    p.moveTo(29,0)
    p.curveTo(37,24,4,32,18,52)
    p.curveTo(16,42,32,35,32,26)
    p.curveTo(45,37,49,54,36,65)
    p.curveTo(58,61,66,43,59,26)
    p.curveTo(61,35,54,40,53,41)
    p.curveTo(56,26,46,10,29,0)
    p.close()
    p.moveTo(19,14)
    p.curveTo(15,27,-20,45,19,65)
    p.curveTo(-3,42,24,30,19,14)
    p.close()
    c.drawPath(p,fill=1,stroke=0)
    c.restoreState()

def page(i,topic,bg=night):
    global ink, muted, accent, rule
    ink,muted,accent,rule=(paper,ash,fire,'#35434E') if bg==night else (night,grey,rust,'#C1C9C6')
    if bg==fire: muted,accent,rule=night,night,'#A7401E'
    rect(0,0,W,H,bg)
    flame(L,53,.75,night if bg==fire else fire)
    text(138,91,topic,23,'label',ink,.5)
    text(R,91,'%02d / 06'%i,23,'code',muted,right=True)
    rect(L,1238,R-L,2,rule)
    text(L,1292,'github.com/antonvice/blazer',26,'label')
    text(R,1292,'M4  /  32 GB',24,'code',muted,right=True)

def strip(x,y,n,wins,width):
    unit=width/n
    for i in range(n):
        rect(x+i*unit,y,unit-5,43,accent if i<wins else rule)

page(1,'APPLE SILICON    /    LOCAL INFERENCE')
text(61,349,'Blazer',247,'b',paper,-13)
lines(460,['We built an LLM engine','on a MacBook Air.'],76,87,'b',paper,-2.8)
# A fan of paths converges, crosses, and separates again.
for i in range(61):
    a=i/60
    c.setLineWidth(2.5)
    c.setStrokeColor(HexColor('#%02x%02x%02x'%(255,int(73+a*115),int(28+a*45))))
    p=c.beginPath()
    p.moveTo(-25,H-(815+4.5*i))
    p.curveTo(245,H-(698+355*a),320,H-(1175-395*a),555,H-(842+91*a))
    p.curveTo(790,H-(509+662*a),867,H-(701+200*a),1110,H-(620+324*a))
    c.drawPath(p)
text(L,1132,'Mojo, Metal and handwritten Arm assembly.',40,'m',paper,-1)
text(L,1187,'From a single kernel to a local chat API.',40,'r',ash,-.8)
c.showPage()

page(2,'BLAZER    /    INSIDE THE ENGINE',paper)
lines(236,['Three ways to run','a model locally'],84,89,'b',ink,-3.4)
lines(407,['The Mojo CLI selects a backend for your model.','Each path keeps the weights on your Mac.'],38,50,'r',grey,-.7)
rect(L,519,R-L,102,night)
text(105,584,'$ ./blazer run "What causes tides?"',37,'code',paper,-.45)
for i,(heading,body) in enumerate([
  ('GGUF files',['A pinned llama.cpp build runs compatible','models on CPU or Metal.']),
  ('MLX directories',['MLX-LM reads the checkpoint, tokenizer','and quantization settings.']),
  ('Specialized M4 workers',['Our Mojo GPU kernels run selected Qwen','and Mirai weights directly through Metal.'])]):
    y=704+189*i
    if i<2:rect(96,y-9,3,190,rule)
    rect(84,y-25,27,27,rust)
    text(142,y,heading,44,'b',ink,-1)
    lines(y+53,body,36,43,'r',grey,-.5,142)
c.showPage()

page(3,'BLAZER    /    MATCHED WEIGHTS')
lines(231,['26 wins in 30 chats'],83,88,'b',ink,-3)
lines(307,['Blazer vs Uzu 0.7.5 on the same Mirai 4B-S','weights. Each reply ran for 128 tokens.'],40,49,'r',ash,-.7)
text(L,537,'%.1f%%'%median(bars),150,'b',fire,-6)
lines(469,['median time saved','per complete reply'],43,51,'m',ink,-.9,482)
text(L,636,'TIME SAVED VS UZU',24,'label',muted)
text(R,636,'ONE BAR PER CHAT',24,'code',muted,right=True)
for v in [20,10,0,-10]:
    y=873-9.0*v
    rect(176,y,832,2,ash if not v else rule)
    text(152,y+9,('%+d%%'%v if v else '0%'),25,'code',ash,right=True)
for i,v in enumerate(bars):
    rect(179+i*27.7,873-9*max(v,0),21.6,9*abs(v),fire if v>0 else ice)
text(L,1043,'Blazer faster',30,'b',fire)
text(328,1043,'Uzu faster',30,'b',ice)
lines(1115,['Uzu delivered the first token sooner on 21 chats.','All replies matched after trimming whitespace.'],36,46,'r',ink,-.4)
c.showPage()

page(4,'BLAZER    /    DRAFT AND VERIFY',paper)
lines(232,['When guessing','ahead helps'],86,90,'b',ink,-3)
lines(406,['A draft proposes the next few tokens. The target','model checks them together in one pass.'],38,50,'r',grey,-.7)
for y,n,k,tag,detail in [
 (570,24,23,'EDITING AND EXTRACTION',['18.3% less time per request vs llama.cpp lookup.','Four prompts, six rounds, identical output tokens.']),
 (903,30,23,'CHATS WITH ADAPTIVE MTP',['7.9% faster decode vs MLX-LM on a 4-bit target.','The gain fell to 0.8% at the 512-token cap.'])]:
    text(L,y,tag,26,'label',grey,.6)
    text(L,y+110,str(k)+'/'+str(n),99,'b',ink,-3)
    strip(370,y+55,n,k,640)
    lines(y+180,detail,37,49,'m',ink,-.8)
    if n==24:rect(L,849,R-L,2,rule)
text(L,1184,'Only 2 of 30 chats matched the MLX output exactly.',30,'r',grey,-.25)
text(L,1221,'Orange marks wins. Each percentage is a paired median.',30,'r',grey,-.25)
c.showPage()

page(5,'BLAZER    /    LONG CONTEXT')
lines(228,['A smaller footprint.','A longer wait.'],83,90,'b',ink,-3)
lines(400,['One 65,536-token document, the same 4-bit','Qwen3.5-4B weights and 32 matching tokens.'],39,49,'r',ash,-.6)
for y,key,factor,unit,fmt,title in [(569,'peak',1e9,'GB','%.2f','PEAK PROCESS MEMORY'),(850,'first',1000,'s','%.0f','TIME TO FIRST TOKEN')]:
    text(L,y,title,27,'label',muted,.7)
    text(R,y,'LOWER IS BETTER',23,'code',muted,right=True)
    for i,(r,name,t) in enumerate([(flash,'Blazer',fire),(mlx,'MLX-LM',ice)]):
        top=y+50+i*77
        text(L,top+37,name,38,'b',ink,-.9)
        rect(263,top,537,44,rule)
        rect(263,top,537*r[key]/max(flash[key],mlx[key]),44,t)
        text(R,top+36,(fmt%(r[key]/factor))+' '+unit,36,'m',ink,-.75,right=True)
lines(1136,['Blazer used 57.3% less peak process memory.','MLX delivered the first token 118 seconds sooner.'],36,46,'m',paper,-.55)
c.showPage()

page(6,'BLAZER    /    ROADMAP',fire)
lines(243,['What’s next','for v0.2'],100,106,'b',night,-4)
for i,(title,body) in enumerate([
  ('Shorter waits on long prompts','Reduce repeat reads in attention at 16K to 64K.'),
  ('A clearer model choice','Show memory, usable context and backend selection.'),
  ('More realistic sessions','Test Muse Glimmer, multi-turn chat and cancellation.'),
  ('M4 and M5 results','Report each chip separately, including the losses.')]):
    y=462+i*143
    rect(L,y-53,R-L,2,rule)
    text(L,y+5,'0'+str(i+1),28,'label')
    text(147,y+5,title,43,'b',night,-1.3)
    text(147,y+56,body,34,'m',night,-.7)
rect(L,1016,R-L,175,night)
text(104,1086,'Try Blazer on your Mac.',49,'b',paper,-1.7)
text(104,1144,'Which model should we benchmark next?',35,'r',ash,-.5)
c.showPage()
c.save()
subprocess.run(['pdftoppm','-r','72','-png',str(pdf),str(here/'slide')],check=True)
with zipfile.ZipFile(here/'Blazer-images.zip','w',zipfile.ZIP_DEFLATED) as z:
    for i in range(1,7):
        z.write(here/f'slide-{i}.png',f'Blazer-0{i}.png')
    z.write(here/'Alt-text.txt','Alt-text.txt')
