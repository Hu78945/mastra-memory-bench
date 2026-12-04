// Scorers. `containsMatch` is the cheap deterministic check; the judge is LongMemEval-style
// (type-specific yes/no rubric, after evaluate_qa.py in github.com/xiaowu0162/LongMemEval).

export function normalize(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\b(a|an|the)\b/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

/**
 * Normalized containment: the gold answer, normalized, appears in the normalized response.
 * Returns null where string matching is meaningless: preference rubrics and abstention questions.
 */
export function containsMatch(response: string, gold: string, type: string, abstention: boolean): boolean | null {
  if (abstention || type === 'single-session-preference') return null
  const g = normalize(gold)
  return g.length > 0 && normalize(response).includes(g)
}

export function judgePrompt(type: string, abstention: boolean, question: string, gold: string, response: string): string {
  const io = `\n\nQuestion: ${question}\n\nCorrect Answer: ${gold}\n\nModel Response: ${response}\n\n`
  const tail = 'Is the model response correct? Answer yes or no only.'
  if (abstention)
    return `I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: ${question}\n\nExplanation: ${gold}\n\nModel Response: ${response}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only.`
  if (type === 'single-session-preference')
    return `I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: ${question}\n\nRubric: ${gold}\n\nModel Response: ${response}\n\nIs the model response correct? Answer yes or no only.`
  const base =
    'I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.'
  if (type === 'temporal-reasoning')
    return `${base} In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct.${io}${tail}`
  if (type === 'knowledge-update')
    return `${base.replace(' If the response only contains a subset of the information required by the answer, answer no.', '')} If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.${io}${tail}`
  return `${base}${io}${tail}`
}

/** First yes/no in the judge output; anything else counts as "no" (and is flagged). */
export function parseJudge(text: string): { correct: boolean; parsed: boolean } {
  const m = text.toLowerCase().match(/\b(yes|no)\b/)
  return { correct: m?.[1] === 'yes', parsed: !!m }
}
