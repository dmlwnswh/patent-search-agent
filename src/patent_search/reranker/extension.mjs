import { appendFileSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { configuration, instructions, TOOL_NAMES, ToolBudget } from './instructions.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');

export default function (pi) {
  const config = configuration();
  if (!process.env.PATENT_CANDIDATES) throw new Error('Runner must supply a fixed candidate snapshot');
  const candidatePath = resolve(root, process.env.PATENT_CANDIDATES);
  const candidateHash = createHash('sha256').update(readFileSync(candidatePath)).digest('hex');
  const corpus = resolve(root, process.env.PATENT_CORPUS ?? 'data/corpus/patents.jsonl');
  const python = process.env.PATENT_PYTHON || join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  let budget, logPath;
  let queue = Promise.resolve();
  const log = (event, data) => appendFileSync(logPath, JSON.stringify({ time: new Date().toISOString(), event, data }) + '\n');
  pi.on('session_start', async () => pi.setActiveTools([...TOOL_NAMES]));
  pi.on('before_agent_start', async (event) => {
    budget = new ToolBudget(config.toolBudget);
    queue = Promise.resolve();
    const folder = process.env.PI_PATENT_LOG_DIR || join(root, 'runs/interactive/reranker');
    mkdirSync(folder, { recursive: true });
    logPath = join(folder, `${Date.now()}-${randomUUID()}.jsonl`);
    log('question', { prompt: event.prompt, query_id: process.env.PI_PATENT_QUERY_ID ?? null,
      harness_version: 'v05a', tool_budget: config.toolBudget, corpus_path: corpus,
      candidate_sha256: candidateHash, bm25: { k1: config.k1, b: config.b, tokenizer: config.tokenizer } });
    return { systemPrompt: instructions(config) };
  });
  pi.on('tool_call', async event => {
    if (!TOOL_NAMES.has(event.toolName) || !budget || budget.used >= budget.limit) {
      log('tool_blocked', { toolName: event.toolName, toolCallId: event.toolCallId });
      return { block: true, reason: 'Only fixed candidates and bounded source reads are enabled; finish within budget.' };
    }
  });
  pi.on('agent_end', async event => log('agent_end', event));
  const execute = (action, toolName) => async (id, params, signal) => {
    if (!budget) throw new Error('No active patent question');
    const ordinal = budget.admit(toolName);
    log('tool_admitted', { toolName, toolCallId: id, ordinal, params });
    const task = queue.then(async () => {
      log('tool_execution_started', { toolName, toolCallId: id });
      try {
        const result = await pi.exec(python, [join(root, 'src/patent_search/reranker/tools.py'),
          action, JSON.stringify(params), '--candidates', candidatePath, '--corpus', corpus,
          '--k1', String(config.k1), '--b', String(config.b), '--tokenizer', config.tokenizer],
          { signal, timeout: config.toolTimeoutMs });
        if (result.code !== 0) throw new Error(result.stderr || 'Patent tool failed');
        const details = JSON.parse(result.stdout);
        log('tool_result', { toolName, toolCallId: id, result: { details }, isError: false });
        // Avoid sending the same literal text twice: spans already contain it.
        const visible = action === 'read_batch' ? { ...details, documents: details.documents.map(({ document_id, ...doc }) => ({
          ...doc, reads: doc.reads.map(({ text, document_id, ...read }) => ({ ...read,
            evidence_spans: read.evidence_spans.map(({ document_id, ...span }) => span),
          })),
        })) } : { ...details, hits: details.hits.map(({ document_id, ...hit }) => hit) };
        return { content: [{ type: 'text', text: JSON.stringify(visible) }], details };
      } catch (error) {
        log('tool_result', { toolName, toolCallId: id, isError: true, error: String(error) });
        throw error;
      }
    });
    queue = task.catch(() => {});
    return task;
  };
  pi.registerTool({ name: 'get_candidates', label: 'Get fixed candidates',
    description: 'Get the fixed BM25 top 10 for this original question; no query changes.',
    parameters: { type: 'object', properties: {}, additionalProperties: false },
    execute: execute('candidates', 'get_candidates') });
  pi.registerTool({ name: 'read_patents', label: 'Read candidate batch',
    description: 'Read up to five fixed candidates. Each field returns up to 600 characters and citation span IDs.',
    parameters: { type: 'object', properties: {
      candidate_ids: { type: 'array', items: { type: 'string', pattern: '^C[0-9]{2}$' }, minItems: 1, maxItems: 5, uniqueItems: true },
      fields: { type: 'array', items: { type: 'string', enum: ['abstract', 'claims'] }, minItems: 1, maxItems: 2, uniqueItems: true },
      start: { type: 'integer', minimum: 0 },
    }, required: ['candidate_ids'], additionalProperties: false },
    execute: execute('read_batch', 'read_patents') });
}
