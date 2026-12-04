import type { Turn } from './dataset.js'

export type ContextMessage = { role: string; preview: string; evidence: boolean }

export type TraceRecord = {
  config: string
  model: string
  id: string
  type: string
  abstention: boolean
  question: string
  gold: string
  response: string
  contains: boolean | null
  promptTokens: number | null
  outputTokens: number | null
  latencyMs: number
  context: ContextMessage[]
  evidenceTotal: number
  evidenceFound: number
  evidenceInContext: boolean
  workingMemory: boolean
  workingMemoryText?: string | null
  wmAttempts?: number
  judge?: boolean
  judgeParsed?: boolean
  judgeModel?: string
}

// Prompt messages are AI SDK prompt entries: { role, content: string | parts[] }.
function textOf(m: any): string {
  if (typeof m?.content === 'string') return m.content
  if (Array.isArray(m?.content)) return m.content.map((p: any) => (typeof p?.text === 'string' ? p.text : '')).join('\n')
  return ''
}

// Ingested messages are stored as "[date] content"; match evidence on a slice of the content.
const key = (s: string) => s.replace(/\s+/g, ' ').trim().slice(0, 200)

/** Which evidence turns made it into the prompt the model actually saw. */
export function contextHits(prompt: unknown[], evidence: Turn[]) {
  const keys = evidence.map((t) => key(t.content)).filter(Boolean)
  const msgs = (prompt as any[]).filter((m) => m?.role !== 'system')
  const context = msgs.map((m) => {
    const flat = key(textOf(m).replace(/^\[[^\]]+\]\s*/, ''))
    return { role: m.role, preview: flat.slice(0, 160), evidence: keys.some((k) => flat.startsWith(k.slice(0, 120))) }
  })
  const all = (prompt as any[]).map((m) => textOf(m).replace(/\s+/g, ' ')).join('\n')
  const evidenceFound = keys.filter((k) => all.includes(k.slice(0, 120))).length
  const system = (prompt as any[]).filter((m) => m?.role === 'system').map(textOf).join('\n')
  return {
    context,
    evidenceTotal: keys.length,
    evidenceFound,
    evidenceInContext: evidenceFound > 0,
    workingMemory: /working[_ ]memory/i.test(system),
  }
}

export type Failure = 'correct' | 'not-retrieved' | 'retrieved-but-wrong'

/** Why a question failed: the evidence never reached the prompt, or it did and the model still missed. */
export function classify(r: TraceRecord): Failure {
  if (r.judge) return 'correct'
  return r.evidenceInContext ? 'retrieved-but-wrong' : 'not-retrieved'
}

const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN)
const median = (xs: number[]) => {
  if (!xs.length) return NaN
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

export function summarize(recs: TraceRecord[]) {
  const n = recs.length
  const em = recs.filter((r) => r.contains !== null)
  const failures = { correct: 0, 'not-retrieved': 0, 'retrieved-but-wrong': 0 } as Record<Failure, number>
  for (const r of recs) failures[classify(r)]++
  const byType: Record<string, { n: number; correct: number; evidenceInContext: number }> = {}
  for (const r of recs) {
    const t = (byType[r.type] ??= { n: 0, correct: 0, evidenceInContext: 0 })
    t.n++
    if (r.judge) t.correct++
    if (r.evidenceInContext) t.evidenceInContext++
  }
  return {
    n,
    judgeAccuracy: recs.filter((r) => r.judge).length / n,
    containsAccuracy: em.length ? em.filter((r) => r.contains).length / em.length : NaN,
    containsN: em.length,
    evidenceInContextRate: recs.filter((r) => r.evidenceInContext).length / n,
    meanPromptTokens: mean(recs.map((r) => r.promptTokens ?? NaN).filter(Number.isFinite)),
    meanOutputTokens: mean(recs.map((r) => r.outputTokens ?? NaN).filter(Number.isFinite)),
    medianLatencyMs: median(recs.map((r) => r.latencyMs)),
    judgeUnparsed: recs.filter((r) => r.judgeParsed === false).length,
    failures,
    byType,
  }
}
