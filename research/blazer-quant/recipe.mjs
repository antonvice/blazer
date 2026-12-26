// Select one ggml type per matrix. Output is a llama-quantize --tensor-type-file.
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'

export function allocate(raw, budget, profile = null) {
  assert(Number.isSafeInteger(budget) && budget > 0, 'Expected a positive matrix budget in bytes')
  const rows = raw.trim().split('\n')
  const end = /^# complete (\d+)$/.exec(rows.pop())
  assert(end, 'Incomplete scoring run')
  const groups = new Map()
  for (const line of rows) {
    const [name, type, size, mean, worst, extra] = line.split(' ')
    assert(/^blk\.\d+\.[a-z0-9_.]+\.weight$/.test(name) && /^(?:q[3456]_k|iq2_(xxs|xs|s)|iq3_(xxs|s))$/i.test(type) && !extra)
    const bytes = Number(size)
    assert(Number.isSafeInteger(bytes) && bytes > 0 && Number.isFinite(+mean) && +mean >= 0 &&
           Number.isFinite(+worst) && +worst >= +mean, 'Bad candidate')
    const options = groups.get(name) ?? []
    assert(!options.some(c => c.type === type), 'Duplicate candidate')
    // Use measured, non-overlapping time per workload. Never infer latency from file size.
    const penalty = profile ? profile.us?.[name]?.[type] * profile.lossPerUs : 0
    assert(Number.isFinite(penalty) && penalty >= 0, 'Missing or invalid profile entry')
    options.push({name, type, bytes, loss: .75 * mean + .25 * worst + penalty})
    groups.set(name, options)
  }
  assert(groups.size && groups.size === Number(end[1]), 'Matrix count mismatch')
  let frontier = [{bytes:0, loss:0}]
  for (const options of groups.values()) {
    const best = new Map()
    for (const prev of frontier) for (const choice of options) {
      const bytes = prev.bytes + choice.bytes, loss = prev.loss + choice.loss
      if (bytes <= budget && loss < (best.get(bytes)?.loss ?? Infinity)) best.set(bytes, {bytes, loss, prev, choice})
    }
    frontier = []
    for (const candidate of [...best.values()].sort((a,b) => a.bytes - b.bytes)) {
      if (candidate.loss < (frontier.at(-1)?.loss ?? Infinity)) frontier.push(candidate)
    }
    assert(frontier.length, 'Matrix budget too small')
  }
  const winner = frontier.at(-1), types = [], choices = {}
  for (let p = winner; p.choice; p = p.prev) {
    const {name, type} = p.choice
    choices[name]=type
    types.push('^' + name.replaceAll('.', '\\.') + '$=' + type)
  }
  return {bytes:winner.bytes, loss:winner.loss, types:types.reverse(), choices}
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [file, budget, timing] = process.argv.slice(2)
  if (!file || !budget) throw Error('Usage: node recipe.mjs scores.txt MATRIX_BYTES [profile.json]')
  const result = allocate(readFileSync(file,'utf8'), Number(budget), timing ? JSON.parse(readFileSync(timing,'utf8')) : null)
  console.error(result.bytes, 'matrix bytes, proxy loss', result.loss)
  console.log(result.types.join('\n'))
}
