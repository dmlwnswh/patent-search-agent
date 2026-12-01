import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import extension from './extension.mjs';
import { configuration, instructions, ToolBudget } from './instructions.mjs';

test('both budgets stop actual executions, including failures and concurrent calls', async () => {
  for (const limit of [4, 8]) {
    const folder = mkdtempSync(join(tmpdir(), 'patent-citation-reader-'));
    const saved = { ...process.env };
    try {
      process.env.PATENT_TOOL_BUDGET = String(limit);
      process.env.PI_PATENT_LOG_DIR = folder;
      process.env.PI_PATENT_QUERY_ID = 'synthetic';
      const handlers = {}, tools = {};
      let launches = 0;
      const pi = {
        on: (name, handler) => { handlers[name] = handler; },
        registerTool: (tool) => { tools[tool.name] = tool; },
        setActiveTools: (names) => assert.deepEqual(names, ['search_patents', 'read_patent']),
        exec: async (_python, args, options) => {
          launches++;
          assert.ok(args[0].replaceAll('\\', '/').endsWith('citation_reader/tools.py'));
          assert.equal(args[args.indexOf('--k1') + 1], '1.2');
          assert.equal(options.timeout, 300000);
          return launches === 1 ? { code: 1, stderr: 'synthetic failure' }
            : { code: 0, stdout: '{"document_id":"a"}' };
        },
      };
      extension(pi);
      await handlers.session_start();
      const prompt = await handlers.before_agent_start({ prompt: 'synthetic development query' });
      assert.ok(prompt.systemPrompt.includes(`at most ${limit} tool executions`));
      const results = await Promise.allSettled(Array.from({ length: limit + 3 }, (_, i) =>
        tools.read_patent.execute(`call-${i}`, { document_id: 'a' })));
      assert.equal(launches, limit);
      assert.equal(results.filter(r => r.status === 'fulfilled').length, limit - 1);
      assert.equal((await handlers.tool_call({ toolName: 'search_patents', toolCallId: 'extra' })).block, true);
      await handlers.before_agent_start({ prompt: 'second question' });
      await tools.read_patent.execute('new-question', { document_id: 'a' });
      assert.equal(launches, limit + 1);
      assert.equal(readdirSync(folder).length, 2);
      const logs = readdirSync(folder).map(name => readFileSync(join(folder, name), 'utf8').trim().split('\n').map(JSON.parse));
      assert.deepEqual(logs.map(events => events.filter(e => e.event === 'tool_admitted').length).sort((a,b) => a-b), [1, limit]);
    } finally {
      for (const key of Object.keys(process.env)) if (!(key in saved)) delete process.env[key];
      Object.assign(process.env, saved);
      rmSync(folder, { recursive: true, force: true });
    }
  }
});

test('configuration fails closed and only budget changes the experimental instruction', () => {
  for (const env of [{ PATENT_TOOL_BUDGET: '5' }, { PATENT_BM25_K1: 'NaN' },
    { PATENT_BM25_B: '2' }, { PATENT_TOKENIZER: 'unknown' }]) {
    assert.throws(() => configuration(env));
  }
  const four = configuration({ PATENT_TOOL_BUDGET: '4' });
  const eight = configuration({ PATENT_TOOL_BUDGET: '8' });
  assert.equal(instructions(four).replace('at most 4', 'at most 8'), instructions(eight));
  const budget = new ToolBudget(4);
  assert.throws(() => budget.admit('bash'));
  assert.equal(budget.used, 0);
});
