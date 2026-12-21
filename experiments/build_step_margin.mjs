// Re-run the real MTP path. Record full logits only when the target has
// synchronized and the draft head has already stopped.
import {out,read,replace,build} from './m4_build.mjs'
import {resolve} from 'node:path'
import {writeFileSync} from 'node:fs'
const base=resolve(process.argv[3]||'.cache/solo/replay-probe')
const obj=resolve(process.argv[4]||'.cache/polyglot/smart')
const insert='                solo.finish();'
// The live policy prices three early steps. A noisy sample can otherwise leave
// MTP on, changing the graph under test. Fix only this diagnostic's schedule.
const fixed=replace(read(base+'/server-context.cpp'),'halted=lab_shutdown(solo[1],elapsed,passes,hits);','halted=true;')
build('tools/server','llama-server-impl',[['server-context.cpp','server-context',()=>replace(fixed,insert,insert+`
                if (smart.halted && !item.is_prompt && (pos==95 || pos==128 || pos==192 || pos==257 || pos==258)) {
                    GGML_ASSERT(batch.view.size()==1 && llama_vocab_n_tokens(vocab)==248320);
                    const auto path=std::string(getenv("LAB_SCORE_DIR"))+"/"+std::to_string(pos)+".f32";
                    const auto *row=llama_get_logits_ith(ctx_tgt,0);
                    auto f=fopen(path.c_str(),"wbx");
                    if (!row || !f || fwrite(row,sizeof(float),248320,f)!=248320 || fclose(f))
                        throw std::runtime_error("logits snapshot failed");
                }`)]],'libllama-server-impl.dylib',[obj+'/smart.o'])
// Shorten the existing 512-token check for this diagnostic only.
const sh=replace(read('experiments/solo_profile.sh'),'cd "$(dirname "$0")/.."','cd '+JSON.stringify(process.cwd()))
writeFileSync(out+'/margin.sh',replace(sh,'cap=512','cap=180'))
