import { describe, expect, it } from 'vitest'
import { classify, contextHits, summarize, type TraceRecord } from '../src/trace.js'
import { loadTraces, table, typeTable, failures } from '../src/summarize.js'

const evidence = [{ role: 'user' as const, content: 'I graduated with a degree in Business Administration.', has_answer: true }]

describe('contextHits', () => {
  it('finds evidence in the prompt, ignoring the date prefix', () => {
    const prompt = [
      { role: 'system', content: 'You are a personal assistant.' },
      { role: 'user', content: [{ type: 'text', text: '[2023/05/20 (Sat) 02:21] I graduated with a degree in Business Administration.' }] },
      { role: 'assistant', content: [{ type: 'text', text: '[2023/05/20 (Sat) 02:21] Congratulations!' }] },
      { role: 'user', content: [{ type: 'text', text: 'What degree did I graduate with?' }] },
    ]
    const h = contextHits(prompt, evidence)
    expect(h.evidenceInContext).toBe(true)
    expect(h.evidenceFound).toBe(1)
    expect(h.context).toHaveLength(3)
    expect(h.context.map((c) => c.evidence)).toEqual([true, false, false])
    expect(h.workingMemory).toBe(false)
  })

  it('reports missing evidence and detects working memory in the system prompt', () => {
    const prompt = [
      { role: 'system', content: 'WORKING_MEMORY_SYSTEM_INSTRUCTION: ...' },
      { role: 'user', content: 'What degree did I graduate with?' },
    ]
    const h = contextHits(prompt, evidence)
    expect(h.evidenceInContext).toBe(false)
    expect(h.workingMemory).toBe(true)
  })
})

describe('trace summary', () => {
  const recs = loadTraces('test/fixtures/traces.jsonl')

  it('classifies failures by whether evidence reached the prompt', () => {
    expect(recs.map(classify)).toEqual(['correct', 'not-retrieved', 'retrieved-but-wrong', 'correct'])
  })

  it('summarizes accuracy, tokens, latency and failure causes', () => {
    const s = summarize(recs)
    expect(s.n).toBe(4)
    expect(s.judgeAccuracy).toBe(0.5)
    expect(s.containsN).toBe(3)
    expect(s.containsAccuracy).toBeCloseTo(2 / 3)
    expect(s.evidenceInContextRate).toBe(0.75)
    expect(s.meanPromptTokens).toBe(2500)
    expect(s.medianLatencyMs).toBe(15000)
    expect(s.failures).toEqual({ correct: 2, 'not-retrieved': 1, 'retrieved-but-wrong': 1 })
    expect(s.byType['multi-session']).toEqual({ n: 2, correct: 1, evidenceInContext: 1 })
  })

  it('renders markdown tables and a failure list', () => {
    const t = table([['fixture', recs]])
    expect(t).toContain('| fixture | qwen2.5:7b | 4 | 50.0% | 66.7% (3) | 75.0% | 1 | 1 | 2,500 | 20 | 15.0 s |')
    expect(typeTable([['fixture', recs]])).toContain('| multi-session | 1/2 (ctx 1) |')
    const f = failures('fixture', recs)
    expect(f).toContain('b2 (multi-session) not-retrieved')
    expect(f).toContain('c3 (temporal-reasoning) retrieved-but-wrong')
  })
})
