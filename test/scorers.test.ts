import { describe, expect, it } from 'vitest'
import { containsMatch, judgePrompt, normalize, parseJudge } from '../src/scorers.js'

describe('scorers', () => {
  it('normalizes case, punctuation, articles and whitespace', () => {
    expect(normalize('  The Business-Administration degree! ')).toBe('business administration degree')
  })

  it('contains-match is normalized containment', () => {
    expect(containsMatch('You graduated with a degree in business administration.', 'Business Administration', 'single-session-user', false)).toBe(true)
    expect(containsMatch('You studied economics.', 'Business Administration', 'single-session-user', false)).toBe(false)
    expect(containsMatch('anything', '', 'multi-session', false)).toBe(false)
  })

  it('contains-match is not applicable to preference rubrics and abstention', () => {
    expect(containsMatch('x', 'The user would prefer...', 'single-session-preference', false)).toBeNull()
    expect(containsMatch('x', 'not enough information', 'single-session-user', true)).toBeNull()
  })

  it('judge prompt varies by question type', () => {
    const base = judgePrompt('single-session-user', false, 'Q', 'A', 'R')
    expect(base).toContain('Correct Answer: A')
    expect(judgePrompt('temporal-reasoning', false, 'Q', 'A', 'R')).toContain('off-by-one')
    expect(judgePrompt('knowledge-update', false, 'Q', 'A', 'R')).toContain('updated answer')
    expect(judgePrompt('single-session-preference', false, 'Q', 'A', 'R')).toContain('Rubric: A')
    expect(judgePrompt('multi-session', true, 'Q', 'A', 'R')).toContain('unanswerable')
  })

  it('parses the first yes/no from judge output', () => {
    expect(parseJudge('Yes.')).toEqual({ correct: true, parsed: true })
    expect(parseJudge('no, the response is wrong')).toEqual({ correct: false, parsed: true })
    expect(parseJudge('The answer is correct')).toEqual({ correct: false, parsed: false })
    expect(parseJudge('yesterday? No.')).toEqual({ correct: false, parsed: true })
  })
})
