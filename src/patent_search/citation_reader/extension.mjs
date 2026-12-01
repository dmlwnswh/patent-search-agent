import { appendFileSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomUUID } from 'node:crypto';
import { configuration, instructions, TOOL_NAMES, ToolBudget } from './instructions.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');

export default function (pi) {
  const config = configuration();
  const corpus = resolve(root, process.env.PATENT_CORPUS ?? 'data/corpus/patents.jsonl');
  const python = process.env.PATENT_PYTHON || join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  let budget;
  let logPath;
  const log = (event, data) => {
    if (!logPath) throw new Error('No active patent question');
    appendFileSync(logPath, JSON.stringify({ time: new Date().toISOString(), event, data }) + '\n');
  };
  pi.on('session_start', async () => pi.setActiveTools([...TOOL_NAMES]));
  pi.on('before_agent_start', async (event) => {
    budget = new ToolBudget(config.toolBudget);
    const folder = process.env.PI_PATENT_LOG_DIR || join(root, 'runs/interactive/citation_reader');
    mkdirSync(folder, { recursive: true });
    logPath = join(folder, `${Date.now()}-${randomUUID()}.jsonl`);
    log('question', {
      prompt: event.prompt, query_id: process.env.PI_PATENT_QUERY_ID ?? null,
      harness_version: 'v04', tool_budget: config.toolBudget, corpus_path: corpus,
      bm25: { k1: config.k1, b: config.b, tokenizer: config.tokenizer },
    });
    return { systemPrompt: instructions(config) };
  });
  pi.on('tool_call', async (event) => {
    if (!TOOL_NAMES.has(event.toolName) || !budget || budget.used >= budget.limit) {
      log('tool_blocked', { toolName: event.toolName, toolCallId: event.toolCallId });
      return { block: true, reason: 'Only patent tools within the question budget are allowed. Finish with existing evidence.' };
    }
  });
  pi.on('agent_end', async (event) => log('agent_end', event));

  const execute = (action, toolName) => async (id, params, signal) => {
    // Enforce again at execution time: concurrently scheduled calls cannot exceed the budget.
    if (!budget) throw new Error('No active patent question');
    const ordinal = budget.admit(toolName);
    log('tool_admitted', { toolName, toolCallId: id, ordinal, params });
    try {
      const result = await pi.exec(python, [
        join(root, 'src/patent_search/citation_reader/tools.py'), action, JSON.stringify(params),
        '--corpus', corpus, '--k1', String(config.k1), '--b', String(config.b), '--tokenizer', config.tokenizer,
      ], { signal, timeout: config.toolTimeoutMs });
      if (result.code !== 0) throw new Error(result.stderr || 'Patent tool failed');
      const details = JSON.parse(result.stdout);
      log('tool_result', { toolName, toolCallId: id, result: { details }, isError: false });
      return { content: [{ type: 'text', text: JSON.stringify(details) }], details };
    } catch (error) {
      log('tool_result', { toolName, toolCallId: id, isError: true, error: String(error) });
      throw error;
    }
  };
  pi.registerTool({
    name: 'search_patents', label: 'Search patents',
    description: 'Search the fixed corpus with BM25; scores are not relevance probabilities.',
    parameters: { type: 'object', properties: {
      query: { type: 'string', minLength: 1, maxLength: 2000 },
      top_k: { type: 'integer', minimum: 1, maximum: 10 },
    }, required: ['query'], additionalProperties: false },
    execute: execute('search', 'search_patents'),
  });
  pi.registerTool({
    name: 'read_patent', label: 'Read patent source',
    description: 'Read original text and evidence_spans. Cite by copying returned span_id; paginate with next_start.',
    parameters: { type: 'object', properties: {
      document_id: { type: 'string', minLength: 1 },
      field: { type: 'string', enum: ['invention_title', 'abstract', 'claims'] },
      start: { type: 'integer', minimum: 0 },
    }, required: ['document_id'], additionalProperties: false },
    execute: execute('read', 'read_patent'),
  });
}
