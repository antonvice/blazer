import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {median} from '../../experiments/step_stats.mjs'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const read=f=>readFileSync(file(f),'utf8')
const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
const s=JSON.parse(read('screen-stats.json'))
const ink='#143047',muted='#4f6b7b',grid='#d8e3e7',sea='#047867',blue='#4265ad',rust='#b65024',paper='#fbfcfd'
let out
function text(x,y,str,size=17,c=ink,anchor='start',bold=false){
  out+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+c+'" text-anchor="'+anchor+'" font-weight="'+(bold?700:400)+'">'+str+'</text>'
}
function line(x,y,z,w,c=grid,width=1){
  out+='<path d="M'+x+','+y+' L'+z+','+w+'" stroke="'+c+'" stroke-width="'+width+'" stroke-linecap="round"/>'
}
function dot(x,y,c,r=5){
  out+='<circle cx="'+x+'" cy="'+y+'" fill="'+c+'" r="'+r+'"/>'
}
function start(tag,title,detail,h){
  out='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'" viewBox="0 0 1200 '+h+'"><rect width="100%" height="100%" fill="'+paper+'"/><g font-family="Helvetica Neue,Arial,sans-serif">'
  text(44,40,'M4    /    MIRAI QWEN3.5-4B-S    /    '+tag,15,sea,'start',true)
  text(44,84,title,34,ink,'start',true)
  text(44,120,detail,19,muted)
}
function end(name){
  writeFileSync(file(name+'.svg'),out+'</g></svg>')
  execFileSync('rsvg-convert',['-o',file(name+'.png'),file(name+'.svg')])
}
const sign=n=>(n>=0?'+':'')+n.toFixed(1)+'%'
start('GPU PROFILE','Faster recurrent prefill, with the same state',
  'Two runs at each input length. Timings include coefficient preparation, the state update and output normalization.',704)
const base=s.vector.base.byLength,fast=s.vector.four.byLength
text(48,173,'Prompt',17,muted)
dot(811,168,blue);text(825,173,'Previous',17,blue)
dot(954,168,sea);text(968,173,'Mojo',17,sea)
text(1143,173,'Saved',17,muted,'end')
for(let i=0;i<8;i++){
  const y=214+46*i
  text(48,y+6,base[i].n+' tokens',17,ink,'start',true)
  for(const [j,v] of [base[i].ms,fast[i].ms].entries()){
    const c=j?sea:blue,yy=y+(j?6:-6)
    line(189,yy,189+v*3.42,yy,c,7)
    text(j?1014:884,y+6,v.toFixed(1)+' ms',17,c,'end',true)
  }
  const pct=100*(1-fast[i].ms/base[i].ms)
  text(1143,y+6,sign(pct),17,pct>0?sea:rust,'end',true)
}
for(let i=0;i<=160;i+=40)text(189+i*3.42,578,i+' ms',14,muted,'middle')
line(46,597,1155,597)
text(46,633,'The four-row Mojo version won 15 of 16 profiles. Median paired savings were '+s.vector.four.scan.saved.toFixed(1)+'%.',21,ink,'start',true)
text(46,669,'At 256 tokens the selected recurrent stage took 65 ms. The four packed projections still took 1,448 ms together.',18,muted)
end('recurrent')
if(s.history){
  const t=rows('threads')
  start('CONVERSATION STATE','How much of the transcript can we reuse?',
    'Each bar is one turn. The colored portion is the number of cached tokens. The full length is the complete prompt.',732)
  dot(56,159,blue);text(71,165,'One checkpoint',16,blue)
  dot(253,159,sea);text(269,165,'Two compatible checkpoints',16,sea)
  dot(542,159,'#d2dee6');text(558,165,'Recomputed',16,muted)
  text(1150,165,'Labels show additional tokens reused',16,muted,'end')
  const labels={travel:'Travel  ·  ES',chaos:'Chaos theory  ·  RU',python:'Python  ·  EN',garden:'Garden  ·  EN'}
  const scale=127/Math.max(...t.map(r=>r.n))
  for(const [i,k] of Object.keys(labels).entries()){
    const x=52+(i%2)*578,y=383+231*(i>>1)
    text(x,y-164,labels[k],20,ink,'start',true)
    for(let j=0;j<6;j++){
      const xx=x+39+j*88
      const get=arm=>t.find(r=>r.key===k&&r.i===j&&r.pass===0&&r.arm===arm)
      const a=get('prior'),b=get('lab')
      for(const [l,r] of [a,b].entries()){
        const xpos=xx+(l?13:-13)
        out+='<rect x="'+(xpos-10)+'" y="'+(y-r.n*scale)+'" width="20" height="'+(r.n*scale)+'" fill="#d2dee6"/>'
        out+='<rect x="'+(xpos-10)+'" y="'+(y-r.cached*scale)+'" width="20" height="'+(r.cached*scale)+'" fill="'+(l?sea:blue)+'"/>'
      }
      if(b.cached>a.cached)text(xx,y-b.n*scale-9,'+'+(b.cached-a.cached),16,sea,'middle',true)
      text(xx,y+22,'Turn '+(j+1),14,muted,'middle')
    }
    line(x,y+1,x+516,y+1,muted)
  }
  const h=s.history.turns
  text(50,682,'Across two passes the cache served '+h.after+' of 40 follow-ups, up from '+h.before+'. Every state fingerprint and answer matched.',19,ink,'start',true)
  text(50,710,'One pass is shown. Each turn appends the prior reply and the next question. These four scripts are a targeted test.',16,muted)
  end('history')
}

if(s.stages){
  const {prompt,decode}=s.stages
  start('GPU PROFILE','Where does the GPU spend its time?',
    'Share of summed Metal encoder time across eight calibration prompts and '+decode.steps+' later token steps. Each reply was capped at 32 tokens.',648)
  const labels=['FFN gate and up','FFN down','Input projection','Output projection','Vocabulary','Recurrent update','Other work']
  const step=400/Math.ceil(Math.max(...prompt.pct,...decode.pct)/10)/10
  for(const [i,a] of [prompt,decode].entries()){
    const x=246+i*476,c=i?blue:sea
    text(x,178,i?'Later tokens':'Prompt processing',21,c,'start',true)
    for(const [j,v] of a.pct.entries()){
      const y=212+j*49
      if(!i)text(45,y+17,labels[j],18,ink,'start',true)
      out+='<rect x="'+x+'" y="'+y+'" width="'+(v*step)+'" height="21" rx="3" fill="'+c+'"/>'
      text(x+v*step+8,y+17,v.toFixed(1)+'%',16,c,'start',true)
    }
  }
  line(44,562,1155,562)
  text(45,599,'The FFN accounts for '+(prompt.pct[0]+prompt.pct[1]).toFixed(1)+'% of prompt time and '+(decode.pct[0]+decode.pct[1]).toFixed(1)+'% of later GPU time in this profile.',19,ink,'start',true)
  text(45,627,'Separate encoders add overhead. These shares help select the next experiment. They do not predict the size of a speedup.',16,muted)
  end('stages')
}

if(existsSync(file('stats.json'))){
  const r=JSON.parse(read('stats.json'))
  const data=rows('chats'), caps=[128,256,512]
  const pairs=Object.values(Object.groupBy(data,g=>g.index)).map(g=>Object.fromEntries(g.map(t=>[t.arm,t]))).sort((a,b)=>a.lab.cap-b.lab.cap||a.lab.input-b.lab.input)
  const savings=(pair,arm,k)=>100*(1-pair[arm][k]/pair.uzu[k])
  start('LONG CHAT TRIAL','Did either worker save 10% against Uzu?',
    'Each pair of dots is one chat. Higher means less time than stock Uzu. The dashed line marks the 10% goal.',824)
  const x=i=>138+i*34.2
  for(const [i,key] of ['ms','ttft'].entries()){
    const top=210+308*i
    const extent=Math.ceil(Math.max(10,...pairs.flatMap(p=>['prior','lab'].map(a=>Math.abs(savings(p,a,key)))))/10)*10
    const y=v=>top+102-v*99/extent
    text(47,top-43,i?'Backend time to first token':'Complete HTTP request',22,ink,'start',true)
    for(const [j,arm] of ['prior','lab'].entries()){
      const a=j?r.primary.vs_uzu[key]:i?r.control.ttft:r.priorVsUzu,c=j?sea:blue
      dot(523+j*321,top-50,c)
      text(537+j*321,top-44,(j?'Mojo scan  ':'Previous  ')+sign(a.paired)+'   ·   '+a.wins+'/30 wins',17,c)
    }
    for(const v of [-extent,-extent/2,0,extent/2,extent]){
      line(106,y(v),1160,y(v),v?grid:'#8194a0',v?1:1.7)
      text(92,y(v)+5,v+'%',14,muted,'end')
    }
    if(!i){
      out+='<path d="M106,'+y(10)+' H1160" stroke="'+rust+'" stroke-width="1.3" stroke-dasharray="4,4"/>'
    }
    for(const k of [9.5,19.5])line(x(k),top,x(k),top+205)
    pairs.forEach((p,k)=>{
      let a=y(savings(p,'prior',key)),b=y(savings(p,'lab',key))
      line(x(k)-4,a,x(k)+4,b,'#b6c3ca',2)
      dot(x(k)-4,a,blue,5);dot(x(k)+4,b,sea,5)
    })
    caps.forEach((cap,j)=>text(x(4.5+10*j),top+230,cap+'-token cap',17,muted,'middle',true))
  }
  text(49,785,'At least 10% saved on '+r.priorVsUzu.ten+'/30 with the previous worker and '+r.primary.vs_uzu.ms.ten+'/30 with the scan. All replies reached at least 128 tokens.',17,ink,'start',true)
  end('requests')
  start('INTERVALS','How reliable are the Mojo scan results?',
    'Median paired changes with 95% intervals from resampling six launch blocks. Left is slower. Right is faster.',658)
  const intervals=[['First token vs previous',r.primary.vs_prior.ttft],['First token vs Uzu',r.primary.vs_uzu.ttft],
    ['Full request vs previous',r.primary.vs_prior.ms],['Full request vs Uzu',r.primary.vs_uzu.ms],
    ['Equal token counts vs Uzu',r.primary.vs_uzu.equal],['Estimated backend time vs Uzu',r.native.ms],['Backend decode rate vs Uzu',r.native.tps]]
  const extent=Math.ceil(Math.max(...intervals.flatMap(([,t])=>t.block95.map(Math.abs)))/10)*10
  const xx=p=>673+285*p/extent
  for(const v of [-extent,-extent/2,0,extent/2,extent]){
    line(xx(v),183,xx(v),564,v?grid:'#8194a0',v?1:1.6)
    text(xx(v),168,v+'%',15,muted,'middle')
  }
  intervals.forEach(([name,t],i)=>{
    let y=206+i*55,c=name.includes('previous')?blue:sea
    text(45,y+6,name,18,ink,'start',true)
    line(xx(t.block95[0]),y,xx(t.block95[1]),y,c,2.5)
    dot(xx(t.paired),y,c,7)
    text(1067,y+6,sign(t.paired),18,c,'end',true)
    text(1154,y+6,t.wins+'/'+t.n,16,muted,'end')
  })
  text(45,605,'Right column shows paired wins. Backend time uses rounded Uzu logs. Only the last row measures throughput.',17,muted)
  text(45,632,'The decode kernel was held fixed across the two lab builds. First-token timings come from different backend clocks.',16,muted)
  end('intervals')
}
