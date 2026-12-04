import { describe, expect, it } from 'vitest'
import { evidenceTurns, loadBench, parseLmeDate, rng, sampleItems, truncate, type LmeItem } from '../src/dataset.js'
import { readFileSync } from 'node:fs'

const path = 'test/fixtures/longmemeval_tiny.json'
const raw = JSON.parse(readFileSync(path, 'utf8')) as LmeItem[]

describe('dataset', () => {
  it('rng is deterministic per seed', () => {
    const a = rng(42), b = rng(42), c = rng(7)
    const xs = [a(), a(), a()]
    expect([b(), b(), b()]).toEqual(xs)
    expect(c()).not.toEqual(xs[0])
    expect(xs.every((x) => x >= 0 && x < 1)).toBe(true)
  })

  it('samples perType questions from each type, reproducibly', () => {
    const s1 = sampleItems(raw, 2, 42).map((x) => x.question_id)
    const s2 = sampleItems(raw, 2, 42).map((x) => x.question_id)
    expect(s1).toEqual(s2)
    const types = sampleItems(raw, 2, 42).map((x) => x.question_type)
    expect(types.filter((t) => t === 'single-session-user')).toHaveLength(2)
    expect(types.filter((t) => t === 'multi-session')).toHaveLength(2)
    expect(types.filter((t) => t === 'temporal-reasoning')).toHaveLength(1)
  })

  it('truncation keeps every evidence session, fills with distractors, keeps chronology', () => {
    const b = truncate(raw[0], 4, 42)
    expect(b.sessions).toHaveLength(4)
    expect(b.sessions.filter((s) => s.isEvidence).map((s) => s.id)).toEqual(['answer_u1_3'])
    const times = b.sessions.map((s) => parseLmeDate(s.date).getTime())
    expect([...times].sort((x, y) => x - y)).toEqual(times)
  })

  it('keeps all evidence even when it exceeds maxSessions', () => {
    const m2 = raw.find((x) => x.question_id === 'm2')!
    const b = truncate(m2, 4, 42)
    expect(b.sessions).toHaveLength(7)
    expect(b.sessions.every((s) => s.isEvidence)).toBe(true)
  })

  it('flags abstention questions and finds evidence turns', () => {
    const items = loadBench(path, { perType: 10, maxSessions: 4, seed: 42 })
    expect(items).toHaveLength(6)
    expect(items.find((x) => x.id === 'u3_abs')!.abstention).toBe(true)
    const u1 = items.find((x) => x.id === 'u1')!
    expect(evidenceTurns(u1).map((t) => t.content)).toEqual(['I graduated with a degree in Business Administration.'])
  })

  it('parses LongMemEval dates', () => {
    expect(parseLmeDate('2023/05/20 (Sat) 02:21').toISOString()).toBe('2023-05-20T02:21:00.000Z')
    expect(() => parseLmeDate('yesterday')).toThrow()
  })
})
