// Runs Mastra memory configs over a LongMemEval subset with local Ollama models.
// Usage: tsx src/bench.ts --configs last20,sr-k5 [--model qwen2.5:7b] [--limit N] [--tag name]
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { Agent } from '@mastra/core/agent'
import type { MemoryConfig } from '@mastra/core/memory'
import { Memory } from '@mastra/memory'
import { LibSQLStore, LibSQLVector } from '@mastra/libsql'
import { fastembed } from '@mastra/fastembed'
import { createOllama } from 'ollama-ai-provider-v2'
import { generateText } from 'ai'
import { z } from 'zod'
import { type BenchItem, evidenceTurns, loadBench, parseLmeDate } from './dataset.js'
import { containsMatch, judgePrompt, parseJudge } from './scorers.js'
import { type TraceRecord, contextHits } from './trace.js'

const { values: args } = parseArgs({
  options: {
    configs: { type: 'string', default: 'last20' },
    model: { type: 'string', default: 'qwen2.5:7b' },
    judge: { type: 'string', default: 'qwen2.5:7b' },
    limit: { type: 'string' },
    tag: { type: 'string', default: '' },
    perType: { type: 'string', default: '9' },
    maxSessions: { type: 'string', default: '6' },
    seed: { type: 'string', default: '42' },
    numCtx: { type: 'string', default: '16384' },
  },
})

const NUM_CTX = Number(args.numCtx)
const ollama = createOllama({
  baseURL: process.env.OLLAMA_URL ?? 'http://localhost:11434/api',
  // DEBUG_OLLAMA=1 prints Ollama's raw reply (e.g. to see a tool call it failed to parse).
  fetch: process.env.DEBUG_OLLAMA
    ? async (u, init) => {
        const res = await fetch(u, init)
        console.error('OLLAMA', (await res.clone().text()).slice(0, 1500))
        return res
      }
    : undefined,
})
// Greedy decoding everywhere, except working-memory digest retries (see digestWorkingMemory).
let sampling = { temperature: 0, seed: 0 }

// The prompt actually sent to the model on the most recent call (what memory put in context).
let lastPrompt: unknown[] = []
function recorded(modelId: string) {
  const model = ollama(modelId)
  return new Proxy(model, {
    get(target, prop, recv) {
      if (prop === 'doGenerate' || prop === 'doStream') {
        return (opts: { prompt: unknown[]; providerOptions?: object }) => {
          lastPrompt = opts.prompt
          return (target as any)[prop]({ ...opts, providerOptions: { ...opts.providerOptions, ollama: { options: { num_ctx: NUM_CTX, ...sampling } } } })
        }
      }
      return Reflect.get(target, prop, recv)
    },
  })
}

// Each config is per-request Memory options on one shared store. readOnly keeps the
// question and answer out of the thread so later configs see the same haystack.
type Config = { lastMessages: number; topK?: number; messageRange?: number; wm?: boolean }
const CONFIGS: Record<string, Config> = {
  last20: { lastMessages: 20 },
  'sr-k2': { lastMessages: 10, topK: 2, messageRange: 1 },
  'sr-k5': { lastMessages: 10, topK: 5, messageRange: 1 },
  'sr-k10': { lastMessages: 10, topK: 10, messageRange: 1 },
  'sr-k5-wm': { lastMessages: 10, topK: 5, messageRange: 1, wm: true },
}
// Tuned config, added after trace analysis: see README "Tuning".
// CONFIGS['tuned'] = ...

// Schema working memory. With Mastra's default Markdown template, qwen2.5:7b's updateWorkingMemory
// calls came back from Ollama as empty messages (95 tokens generated, no content and no tool call),
// so nothing was stored. With a schema the calls parse; the model emits {date, fact} objects
// on its own, so the schema takes that shape rather than fighting it.
const WM_SCHEMA = z.object({
  facts: z.array(z.object({ date: z.string(), fact: z.string() })).describe('Lasting facts about the user, with the date each was said'),
})

function memoryOptions(c: Config, readOnly = true): MemoryConfig {
  return {
    readOnly,
    lastMessages: c.lastMessages,
    semanticRecall: c.topK ? { topK: c.topK, messageRange: c.messageRange ?? 1, scope: 'thread' } : false,
    workingMemory: { enabled: !!c.wm, scope: 'resource', schema: WM_SCHEMA },
  }
}

mkdirSync('runs', { recursive: true })
const dbUrl = 'file:runs/memory.db'
const memory = new Memory({
  storage: new LibSQLStore({ id: 'bench-store', url: dbUrl }),
  vector: new LibSQLVector({ id: 'bench-vector', url: dbUrl }),
  embedder: fastembed,
  options: { semanticRecall: { topK: 5, messageRange: 1, scope: 'thread' }, workingMemory: { enabled: true, scope: 'resource', schema: WM_SCHEMA } },
})

const INSTRUCTIONS =
  'You are a personal assistant with memory of your past conversations with this user. ' +
  'Each remembered message starts with the date it was sent. Answer the question using what you remember. ' +
  'Be concise. If what you remember does not contain the answer, say you do not know.'

const agent = new Agent({ id: 'bench', name: 'bench', instructions: INSTRUCTIONS, model: recorded(args.model!), memory })

const threadId = (it: BenchItem) => `q-${it.id}`
const resourceId = (it: BenchItem) => `r-${it.id}`

/** Ingest the truncated haystack once into one thread (with embeddings). Idempotent. */
async function ingest(it: BenchItem) {
  if (await memory.getThreadById({ threadId: threadId(it) })) return
  await memory.saveThread({
    thread: { id: threadId(it), resourceId: resourceId(it), title: it.id, createdAt: new Date(), updatedAt: new Date(), metadata: {} },
  })
  const messages = it.sessions.flatMap((s, si) => {
    const t0 = parseLmeDate(s.date).getTime()
    return s.turns.map((t, ti) => ({
      id: `${it.id}-s${si}-t${ti}`,
      role: t.role,
      type: 'text' as const,
      threadId: threadId(it),
      resourceId: resourceId(it),
      createdAt: new Date(t0 + ti * 1000),
      content: { format: 2 as const, parts: [{ type: 'text' as const, text: `[${s.date}] ${t.content}` }] },
    }))
  })
  await memory.saveMessages({ messages, memoryConfig: memoryOptions(CONFIGS['sr-k5'], false) })
}

/**
 * Working-memory digest, once per question: one agent call that shows the user's own turns
 * from every session (each turn capped at 300 chars) and lets the agent call Mastra's
 * updateWorkingMemory tool. Assistant turns are left out to keep the call small.
 */
async function digestWorkingMemory(it: BenchItem) {
  const wmCfg = memoryOptions({ lastMessages: 0, wm: true })
  const ids = { threadId: threadId(it), resourceId: resourceId(it), memoryConfig: wmCfg }
  if (digested.has(it.id)) return { wm: (await memory.getWorkingMemory(ids)) ?? null, attempts: 0 }
  const said = it.sessions
    .map((s) => `On ${s.date} I said:\n` + s.turns.filter((t) => t.role === 'user').map((t) => `- ${t.content.slice(0, 300)}`).join('\n'))
    .join('\n\n')
  // qwen2.5:7b sometimes ends the call with no text and no tool call: Ollama drops a tool call it
  // cannot parse. Greedy decoding repeats the same output, so retries sample at temperature 0.7
  // (seeded). Up to 3 attempts; the count is recorded in the trace.
  let attempts = 0
  let wm: string | null = null
  while (!wm && attempts < 3) {
    attempts++
    sampling = attempts === 1 ? { temperature: 0, seed: 0 } : { temperature: 0.7, seed: attempts }
    await agent.generate(`${said}\n\nUpdate your working memory with the lasting facts about me in these messages, with dates. Reply "ok".`, {
      memory: { thread: `d-${it.id}`, resource: resourceId(it), options: { lastMessages: false, semanticRecall: false, workingMemory: { enabled: true, scope: 'resource', schema: WM_SCHEMA } } },
    })
    wm = (await memory.getWorkingMemory(ids)) ?? null
  }
  sampling = { temperature: 0, seed: 0 }
  digested.add(it.id)
  return { wm, attempts }
}
const digested = new Set<string>()

async function answer(it: BenchItem, name: string, c: Config, out: string) {
  await ingest(it)
  const wm = c.wm ? await digestWorkingMemory(it) : undefined
  const t0 = performance.now()
  const res = await agent.generate(`(Current date: ${it.questionDate}) ${it.question}`, {
    memory: { thread: threadId(it), resource: resourceId(it), options: memoryOptions(c) },
  })
  const latencyMs = Math.round(performance.now() - t0)
  const hits = contextHits(lastPrompt, evidenceTurns(it))
  const rec: TraceRecord = {
    config: name,
    model: args.model!,
    id: it.id,
    type: it.type,
    abstention: it.abstention,
    question: it.question,
    gold: it.answer,
    response: res.text,
    contains: containsMatch(res.text, it.answer, it.type, it.abstention),
    promptTokens: res.usage?.inputTokens ?? null,
    outputTokens: res.usage?.outputTokens ?? null,
    latencyMs,
    ...hits,
    ...(wm ? { workingMemoryText: wm.wm, wmAttempts: wm.attempts } : {}),
  }
  appendFileSync(out, JSON.stringify(rec) + '\n')
  return rec
}

async function judge(rec: TraceRecord): Promise<TraceRecord> {
  const { text } = await generateText({
    model: ollama(args.judge!),
    prompt: judgePrompt(rec.type, rec.abstention, rec.question, rec.gold, rec.response),
    providerOptions: { ollama: { options: { num_ctx: NUM_CTX, temperature: 0 } } },
  })
  const j = parseJudge(text)
  return { ...rec, judge: j.correct, judgeParsed: j.parsed, judgeModel: args.judge! }
}

const items = loadBench('data/longmemeval_s_cleaned.json', {
  perType: Number(args.perType),
  maxSessions: Number(args.maxSessions),
  seed: Number(args.seed),
}).slice(0, args.limit ? Number(args.limit) : undefined)

for (const name of args.configs!.split(',')) {
  const c = CONFIGS[name]
  if (!c) throw new Error(`unknown config ${name}`)
  const label = `${name}${args.tag ? `-${args.tag}` : ''}`
  const raw = `runs/${label}.answers.jsonl`
  const done = new Set(existsSync(raw) ? readFileSync(raw, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l).id) : [])
  // Pass 1: answers (agent model only). Pass 2: judge (judge model only), so a
  // different agent model never forces Ollama to swap models per question.
  for (const [i, it] of items.entries()) {
    if (done.has(it.id)) continue
    const r = await answer(it, label, c, raw)
    console.log(`[${label}] ${i + 1}/${items.length} ${it.id} ${r.evidenceInContext ? 'ctx+' : 'ctx-'} ${r.latencyMs}ms`)
  }
  const traces = `runs/${label}.jsonl`
  const recs = readFileSync(raw, 'utf8').trim().split('\n').map((l) => JSON.parse(l) as TraceRecord)
  const judged = new Set(existsSync(traces) ? readFileSync(traces, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l).id) : [])
  for (const r of recs) if (!judged.has(r.id)) appendFileSync(traces, JSON.stringify(await judge(r)) + '\n')
  console.log(`[${label}] judged -> ${traces}`)
}
