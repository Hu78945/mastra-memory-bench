// Trace summary CLI: accuracy, tokens and latency per config, and *why* questions failed.
// Usage: tsx src/summarize.ts [runs/*.jsonl ...] [--failures] [--types]
import { readFileSync, readdirSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { type TraceRecord, classify, summarize } from './trace.js'

export function loadTraces(path: string): TraceRecord[] {
  return readFileSync(path, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l))
}

const pct = (x: number) => (Number.isFinite(x) ? `${(100 * x).toFixed(1)}%` : 'n/a')
const num = (x: number) => (Number.isFinite(x) ? Math.round(x).toLocaleString('en-US') : 'n/a')

export function table(runs: [string, TraceRecord[]][]): string {
  const head = '| Config | Model | n | Judge acc. | Contains acc. (n) | Evidence in context | Not retrieved | Retrieved, wrong | Prompt tok/q | Output tok/q | Median latency |'
  const sep = '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
  const rows = runs.map(([name, recs]) => {
    const s = summarize(recs)
    return `| ${name} | ${recs[0]?.model ?? ''} | ${s.n} | ${pct(s.judgeAccuracy)} | ${pct(s.containsAccuracy)} (${s.containsN}) | ${pct(s.evidenceInContextRate)} | ${s.failures['not-retrieved']} | ${s.failures['retrieved-but-wrong']} | ${num(s.meanPromptTokens)} | ${num(s.meanOutputTokens)} | ${(s.medianLatencyMs / 1000).toFixed(1)} s |`
  })
  return [head, sep, ...rows].join('\n')
}

export function typeTable(runs: [string, TraceRecord[]][]): string {
  const types = [...new Set(runs.flatMap(([, r]) => r.map((x) => x.type)))].sort()
  const head = `| Question type | ${runs.map(([n]) => n).join(' | ')} |`
  const sep = `|---|${runs.map(() => '---:').join('|')}|`
  const rows = types.map((t) => {
    const cells = runs.map(([, recs]) => {
      const b = summarize(recs).byType[t]
      return b ? `${b.correct}/${b.n} (ctx ${b.evidenceInContext})` : '-'
    })
    return `| ${t} | ${cells.join(' | ')} |`
  })
  return [head, sep, ...rows].join('\n')
}

export function failures(name: string, recs: TraceRecord[]): string {
  return recs
    .filter((r) => !r.judge)
    .map((r) => {
      const ev = r.context.filter((c) => c.evidence).length
      return `- [${name}] ${r.id} (${r.type}) ${classify(r)}: evidence ${r.evidenceFound}/${r.evidenceTotal} turns in prompt, ${ev}/${r.context.length} context messages are evidence\n    Q: ${r.question}\n    gold: ${r.gold.slice(0, 120)}\n    got:  ${r.response.replace(/\s+/g, ' ').slice(0, 160)}`
    })
    .join('\n')
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: { failures: { type: 'boolean' }, types: { type: 'boolean' } } })
  const files = positionals.length
    ? positionals
    : readdirSync('runs').filter((f) => f.endsWith('.jsonl') && !f.endsWith('.answers.jsonl')).sort().map((f) => `runs/${f}`)
  const runs = files.map((f) => [f.replace(/^.*\//, '').replace(/\.jsonl$/, ''), loadTraces(f)] as [string, TraceRecord[]])
  console.log(table(runs))
  if (values.types) console.log(`\n${typeTable(runs)}`)
  if (values.failures) for (const [n, r] of runs) console.log(`\n${failures(n, r)}`)
}
