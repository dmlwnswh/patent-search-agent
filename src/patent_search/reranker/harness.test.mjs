import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import extension from './extension.mjs';

test('concurrent scheduled batch calls execute sequentially and failures consume budget', async () => {
  const saved = { ...process.env };
  const folder = mkdtempSync(join(tmpdir(), 'patent-reranker-'));
  try {
    process.env.PATENT_CANDIDATES = join(folder, 'candidates.json');
    writeFileSync(process.env.PATENT_CANDIDATES, '{}');
    process.env.PI_PATENT_LOG_DIR = folder;
    for (const limit of [4, 8]) {
      process.env.PATENT_TOOL_BUDGET = String(limit);
      const events = {}, tools = {};
      let active = 0, peak = 0, launches = 0;
      const pi = { on: (name, fn) => { events[name] = fn; }, registerTool: tool => { tools[tool.name] = tool; },
        setActiveTools: names => assert.deepEqual(names, ['get_candidates', 'read_patents']),
        exec: async () => {
          launches++;active++;peak = Math.max(peak, active);
          const fail = launches === 1;
          await new Promise(resolve => setTimeout(resolve, 5));
          active--;
          return fail ? { code: 1, stderr: 'synthetic error' }
            : { code: 0, stdout: JSON.stringify({ documents: [{ reads: [{ text: 'literal', evidence_spans: [] }] }] }) };
        } };
      extension(pi);await events.session_start();await events.before_agent_start({ prompt: 'synthetic' });
      const results = await Promise.allSettled(Array.from({ length: limit + 2 }, (_, i) => tools.read_patents.execute(String(i), { candidate_ids: ['C01'] })));
      assert.equal(launches, limit);assert.equal(peak, 1);
      assert.equal(results.filter(r => r.status === 'fulfilled').length, limit - 1);
      const visible = JSON.parse(results.find(r => r.status === 'fulfilled').value.content[0].text);
      assert.equal(visible.documents[0].reads[0].text, undefined);
      assert.equal((await events.tool_call({ toolName: 'search_patents' })).block, true);
    }
  } finally {
    for (const key of Object.keys(process.env)) if (!(key in saved)) delete process.env[key];
    Object.assign(process.env, saved);rmSync(folder, { recursive: true, force: true });
  }
});
