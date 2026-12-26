"""Check complete requests and export portable tables, omitting the local paths."""
import csv,hashlib,json,runpy,statistics,struct,sys
from pathlib import Path

work=Path('.cache/q4ctx')
out=Path(__file__).parent
sim=runpy.run_path('.cache/native/llama-src/scripts/moe-cache-tune.py')
def measure(name):
    lines=(work/(name+'.log')).read_text().splitlines()
    assert lines[-1].endswith('unloaded 0'), name
    folder=Path(lines[0])
    warm,r=map(json.loads,(folder/'runs.jsonl').read_text().splitlines())
    assert warm['label']=='Warmup' and r['input']==r['timings']['prompt_n']
    assert r['cap']==r['output']==r['streamIds']==48 and r['pressure']<4
    _,k,groups,records=sim['read_trace'](folder/(r['engine']+'.trace'))
    h=hashlib.sha256()
    for il,width,ids in records:
        h.update(struct.pack('<3i',il,width,len(ids)))
        h.update(struct.pack(f'<{len(ids)}i',*ids))
    r['routeHash']=h.hexdigest()
    r['slots']=[sim['n_slots_of'](g,r['cacheMiB'],0,k) for g in groups]
    p=r['pred']
    if 'reads' in p and not p.get('batch_guesses'):
        r['singleReads']=p['reads']-p['batch_reads']-p.get('combined',0)+p.get('batch_combined',0)
    print(name,r['input'],r['cacheMiB'],r['slots'],round(r['ttft']/1000,2),round(r['tps'],2),
          round(r['ms']/1000,2),round(r['peakFoot']/2**30,2),round(r['stats']['batch_bytes']/2**30,2),
          r.get('singleReads'),r['outputHash'][:8],r['routeHash'][:8])
    return r

def kernels():
    with (out/'kernels.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['trial','layout','ns32','ns64','ns128','ns256'])
        for trial in range(1,4):
            lines=(work/f'pair{trial}.log').read_text().splitlines()
            assert len(lines)==104 and all(line.startswith('relative L2 ') and float(line.split()[-1])<1e-4 for line in lines[:8])
            for index,layout in enumerate(['direct','repacked']):
                values=[json.loads(line)[4*index:4*index+4] for line in lines[8:]]
                writer.writerows([trial,layout,*v] for v in values)
                print(trial,layout,*[int(statistics.median(x)) for x in zip(*values)])

names='base wide512 wide2048 counts neural ahead small planned eight sixteen banks join split16'.split()
data={name:measure(name) for name in (sys.argv[1:] or names)}
if len(sys.argv)==1:
    assert len({r['inputHash'] for r in data.values() if r['input']==4107})==1
    assert data['split16']['inputHash']==data['sixteen']['inputHash']
    assert data['split16']['cacheMiB']==data['sixteen']['cacheMiB']
    assert max(data['banks']['slots'])<1024<max(data['counts']['slots'])
    assert data['join']['pred']['combined']>0 and data['ahead']['pred']['batch_used']>0
    for a,b in [('banks','small'),('counts','wide512'),('counts','neural'),('counts','ahead'),('banks','join')]:
        assert all(data[a][k]==data[b][k] for k in ('routeHash','outputHash','inputHash')), (a,b)
    (out/'requests.json').write_text(json.dumps(data,indent=2)+'\n')
kernels()
