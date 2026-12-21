import {profile} from './m4_stages.mjs'
// Reuse the native Release build's exact flags and all unrelated object files.
// Only the experimental dylibs and temporary sources in OUT are written.
import {writeFileSync, mkdirSync, symlinkSync, readdirSync} from 'node:fs'
import {resolve, dirname} from 'node:path'
import {execFileSync} from 'node:child_process'

import {root,out,read,replace,build,smallBatch} from './m4_build.mjs'
import {firstText} from './q6_first.mjs'

if(process.argv[3]==='early'){
  build('tools/server','llama-server-impl',[
    ['server-context.cpp','server-context',s=>profile(firstText(s))]
  ],'libllama-server-impl.dylib')
  process.exit(0)
}

if (process.argv[3]==='join') {
  const unity=root+'/build/src/CMakeFiles/llama.dir/Unity'
  const src=root+'/llama-src/src/models/qwen35.cpp'
  const unit=readdirSync(unity).find(f=>f.endsWith('.cxx')&&read(unity+'/'+f).includes(src))
  if(!unit) throw Error('Missing Qwen35 compilation unit')
  mkdirSync(out+'/Unity')
  const header='#include "models.h"'
  const anchor='    cur = build_ffn(cur,\n        model.layers[il].ffn_up, NULL,'
  let qwen=replace(read(src),header,`#include "${dirname(src)}/models.h"
#include "ggml-backend.h"
struct lab_node_builder;
extern "C" ggml_tensor *lab_joined_ffn(lab_node_builder *, ggml_context *, ggml_tensor *);`)
  writeFileSync(out+'/qwen35.cpp',replace(qwen,anchor,'#include "'+resolve('experiments/m4_join.inc')+'"\n'+anchor))
  execFileSync('.cache/mojo/bin/mojo',['build','-O3','--emit','object','experiments/m4_join.mojo','-o',out+'/join.o'],{stdio:'inherit'})
  build('src','llama',[['Unity/'+unit,'llama',s=>replace(s,src,out+'/qwen35.cpp')]],'libllama.1.1.1.dylib',[out+'/join.o'])
  for (const f of ['libllama.1.dylib','libllama.dylib']) symlinkSync('libllama.1.1.1.dylib',out+'/'+f)
  process.exit(0)
}

function groups(s) {
  const needle='                nsg = N_SG_Q4_K;\n                nr0 = N_R0_Q4_K;'
  const start=s.indexOf(needle)
  if (start<0) throw Error('No Q4_K dispatch')
  return s.slice(0,start)+s.slice(start).replace(needle,needle+`
                if (ne11 == 1 && ne01 % 16 == 0 && (ne00 == 2560 || ne00 == 9216)) {
                    static const int groups = [] {
                        const char *v = getenv("LAB_Q4_GROUPS");
                        const int n = v ? atoi(v) : 2;
                        fprintf(stderr, "LAB_Q4_GROUPS active n=%d\\n", n);
                        return n == 1 || n == 4 || n == 8 ? n : 2;
                    }();
                    nsg = groups;
                }`)
}
build('tools/server','llama-server-impl',[['server-context.cpp','server-context',profile]],'libllama-server-impl.dylib')
build('ggml/src/ggml-metal','ggml-metal',[
  ['ggml-metal-ops.cpp','ggml-metal',smallBatch],['ggml-metal-device.cpp','ggml-metal',groups]
],'libggml-metal.1.2.0.dylib')
for (const f of ['libggml-metal.1.dylib','libggml-metal.dylib']) symlinkSync('libggml-metal.1.2.0.dylib',out+'/'+f)
for (const f of ['stages','metal']) mkdirSync(out+'/'+f)
symlinkSync('../libllama-server-impl.dylib',out+'/stages/libllama-server-impl.dylib')
for(const f of ['libggml-metal.1.dylib','libggml-metal.dylib','libggml-metal.1.2.0.dylib']) symlinkSync('../'+f,out+'/metal/'+f)
