import { readFileSync } from 'node:fs'

export type Turn = { role: 'user' | 'assistant'; content: string; has_answer?: boolean }

export type LmeItem = {
  question_id: string
  question_type: string
  question: string
  answer: string
  question_date: string
  haystack_dates: string[]
  haystack_session_ids: string[]
  haystack_sessions: Turn[][]
  answer_session_ids: string[]
}

export type Session = { id: string; date: string; turns: Turn[]; isEvidence: boolean }

export type BenchItem = {
  id: string
  type: string
  abstention: boolean
  question: string
  answer: string
  questionDate: string
  sessions: Session[]
}

// mulberry32: tiny seeded PRNG so the subset is reproducible from the seed alone.
export function rng(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function shuffle<T>(xs: T[], rand: () => number): T[] {
  const out = [...xs]
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1))
    ;[out[i], out[j]] = [out[j], out[i]]
  }
  return out
}

/** Stratified sample: `perType` questions from each question_type, in a seeded order. */
export function sampleItems(items: LmeItem[], perType: number, seed: number): LmeItem[] {
  const rand = rng(seed)
  const byType = new Map<string, LmeItem[]>()
  for (const it of items) byType.set(it.question_type, [...(byType.get(it.question_type) ?? []), it])
  return [...byType.keys()].sort().flatMap((t) => shuffle(byType.get(t)!, rand).slice(0, perType))
}

/**
 * Truncate the ~48-session haystack to every evidence session plus seeded distractors,
 * up to `maxSessions` in total, keeping the original chronological order.
 * Questions with more evidence sessions than `maxSessions` keep all of their evidence.
 */
export function truncate(item: LmeItem, maxSessions: number, seed: number): BenchItem {
  const evidence = new Set(item.answer_session_ids)
  const idx = item.haystack_session_ids.map((_, i) => i)
  const ev = idx.filter((i) => evidence.has(item.haystack_session_ids[i]))
  const rand = rng(seed ^ hash(item.question_id))
  const distractors = shuffle(idx.filter((i) => !evidence.has(item.haystack_session_ids[i])), rand)
    .slice(0, Math.max(0, maxSessions - ev.length))
  const keep = [...ev, ...distractors].sort((a, b) => a - b)
  return {
    id: item.question_id,
    type: item.question_type,
    abstention: item.question_id.endsWith('_abs'),
    question: item.question,
    answer: String(item.answer),
    questionDate: item.question_date,
    sessions: keep.map((i) => ({
      id: item.haystack_session_ids[i],
      date: item.haystack_dates[i],
      turns: item.haystack_sessions[i],
      isEvidence: evidence.has(item.haystack_session_ids[i]),
    })),
  }
}

function hash(s: string): number {
  let h = 2166136261
  for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619)
  return h >>> 0
}

export function loadBench(path: string, opts: { perType: number; maxSessions: number; seed: number }): BenchItem[] {
  const raw = JSON.parse(readFileSync(path, 'utf8')) as LmeItem[]
  return sampleItems(raw, opts.perType, opts.seed).map((it) => truncate(it, opts.maxSessions, opts.seed))
}

/** "2023/05/20 (Sat) 02:21" -> Date (UTC; only ordering matters). */
export function parseLmeDate(s: string): Date {
  const m = s.match(/(\d{4})\/(\d{2})\/(\d{2}).*?(\d{2}):(\d{2})/)
  if (!m) throw new Error(`bad LongMemEval date: ${s}`)
  return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5]))
}

/**
 * Text that marks a message as evidence. LongMemEval flags evidence turns with has_answer;
 * some question types (e.g. preference) flag none, so fall back to every turn of an evidence session.
 */
export function evidenceTurns(item: BenchItem): Turn[] {
  const flagged = item.sessions.flatMap((s) => s.turns.filter((t) => t.has_answer))
  return flagged.length ? flagged : item.sessions.filter((s) => s.isEvidence).flatMap((s) => s.turns)
}
