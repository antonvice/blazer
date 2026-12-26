import {allocate} from './recipe.mjs'
import assert from 'node:assert/strict'

const rows = 'blk.0.a.weight q3_K 3 0.1 0.1\nblk.0.a.weight q4_K 5 0.02 0.02\n' +
             'blk.1.b.weight q3_K 3 0.1 0.5\nblk.1.b.weight q4_K 5 0.05 0.05\n# complete 2\n'
const base = allocate(rows, 8)
assert.deepEqual(base.types, ['^blk\\.0\\.a\\.weight$=q3_K','^blk\\.1\\.b\\.weight$=q4_K'])
assert.equal(base.bytes, 8)
const us = {'blk.0.a.weight':{q3_K:1, q4_K:1},'blk.1.b.weight':{q3_K:1,q4_K:101}}
assert.match(allocate(rows, 8, {us, lossPerUs:.002}).types[0], /q4_K$/)
assert.throws(() => allocate(rows, 5))
assert.throws(() => allocate(rows, 10, {us:{}, lossPerUs:1}))
assert.throws(() => allocate(rows.slice(0,-15), 8))
assert.throws(() => allocate(rows.replace('0.1','NaN'), 8))
for (const cap of [6,7,8,9,10]) {
  const pairs = [[3,.1],[5,.02]].flatMap(([a,x]) => [[3,.2],[5,.05]].map(([b,y]) => [a+b,x+y]))
  assert(Math.abs(allocate(rows,cap).loss - Math.min(...pairs.filter(([s]) => s <= cap).map(([,v])=>v))) < 1e-8)
}
console.log('Recipe checks passed')
