// Reuse the native Release build's exact flags and all unrelated object files.
// Only the experimental dylibs and temporary sources in OUT are written.
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs'
import {resolve, dirname} from 'node:path'
import {execFileSync} from 'node:child_process'

export function metalTarget(brand=execFileSync('sysctl',['-n','machdep.cpu.brand_string'],{encoding:'utf8'})) {
  const chip=brand.match(/^Apple (M[45])\b/)?.[1]
  if(!chip) throw Error('The Mojo overlays currently target Apple M4 and M5')
  return '--target-accelerator=apple-'+chip.toLowerCase()
}

const root = resolve('.cache/native'), out = resolve(process.argv[2])
mkdirSync(out)
const read = file=>readFileSync(file,'utf8')
function replace(text, from, to) {
  if (text.split(from).length !== 2) throw Error('Pinned source changed near '+from.slice(0,80))
  return text.replace(from,()=>to)
}
const words = s=>s.match(/(?:[^\s"]+|"[^"]*")+/g).map(w=>w.replaceAll('"',''))
function build(subdir, target, changes, dest, extra=[],replacements={}) {
  const cwd = root+'/build/'+subdir
  const run = (cmd,...args)=>execFileSync(cmd,args,{cwd,stdio:'inherit'})
  const meta = name=>cwd+'/CMakeFiles/'+name+'.dir/'
  const link = words(read(meta(target)+'link.txt'))
  for(const [old,obj] of Object.entries(replacements)) {
    const idx=link.indexOf('CMakeFiles/'+target+'.dir/'+old)
    if(idx<0) throw Error('Missing object '+old)
    link[idx]=obj
  }
  const output = link.indexOf('-o')
  if (output<0 || !link[output+1].endsWith('.dylib')) throw Error('Missing dylib')
  link[output+1] = out+'/'+dest
  for(const [file,owner,change] of changes) {
    const src = file.startsWith('Unity/') ? meta(owner)+file : root+'/llama-src/'+subdir+'/'+file
    const flags = read(meta(owner)+'flags.make')
    const lang = file.endsWith('.m') ? 'C' : 'CXX'
    const args = ['DEFINES','INCLUDES','FLAGS'].flatMap(k=>words(flags.match(new RegExp('^'+lang+'_'+k+' = (.*)$','m'))[1]))
    const obj = out+'/'+file+'.o'
    writeFileSync(out+'/'+file,change(read(src)))
    run(lang==='C'?'/usr/bin/cc':'/usr/bin/c++',...args,'-I'+dirname(src),'-c',out+'/'+file,'-o',obj)
    if (owner===target) {
      const i=link.indexOf('CMakeFiles/'+owner+'.dir/'+file+'.o')
      if(i<0) throw Error('No matching object')
      link[i]=obj
    } else {
      const lib='lib'+owner+'.a'
      const i=link.indexOf(lib)
      if(i<0) throw Error('No archive')
      const members=words(read(meta(owner)+'link.txt').split('\n')[0]).slice(3)
      if(!members.includes('CMakeFiles/'+owner+'.dir/'+file+'.o')) throw Error('No member')
      run('/usr/bin/ar','rcs',out+'/'+lib,...members.map(m=>m.endsWith('/'+file+'.o')?obj:m))
      link[i]=out+'/'+lib
    }
  }
  run(...link,...extra)
}

export {root,out,read,replace,build}

export function smallBatch(s) {
  s=replace(s,'           false) && (ne11 >= 4 && ne11 <= 8)',`           false) && ((ne11 >= 4 && ne11 <= 8) ||
               ((ne11 == 2 || ne11 == 3) &&
                (op->src[0]->type == GGML_TYPE_Q4_K || op->src[0]->type == GGML_TYPE_Q6_K) &&
                ne00 % 256 == 0 && ne01 % 8 == 0))`)
  return replace(s,'        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg);',`        if (ne11 < 4 && (op->src[0]->type == GGML_TYPE_Q4_K || op->src[0]->type == GGML_TYPE_Q6_K)) {
            static const auto hit = fprintf(stderr, "LAB_MV_EXT active n=%d\\n", int(ne11));
            (void)hit;
        }
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg);`)
}
