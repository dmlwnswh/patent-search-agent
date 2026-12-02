import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import extension from './extension.mjs';

test('early agent search and read commands reach the Python tool bridge', async () => {
  const saved = { ...process.env };
  const folder = mkdtempSync(join(tmpdir(), 'patent-early-bridge-'));
  const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
  const python = process.env.PATENT_PYTHON || join(root, '.venv', 'Scripts', 'python.exe');
  try {
    process.env.PATENT_PYTHON = python;
    process.env.PI_PATENT_LOG_DIR = folder;
    process.env.PATENT_CORPUS = join(folder, 'corpus.jsonl');
    writeFileSync(process.env.PATENT_CORPUS, JSON.stringify({
      document_id: 'synthetic_patent', raw: { invention_title: 'synthetic retrieval', abstract: 'literal evidence' }
    }) + '\n');
    const handlers = {}, tools = {};
    extension({
      on: (name, fn) => { handlers[name] = fn; },
      registerTool: tool => { tools[tool.name] = tool; },
      setActiveTools: names => assert.deepEqual(names, ['search_patents', 'read_patent']),
      exec: (command, args) => {
        const result = spawnSync(command, args, { encoding: 'utf8', env: process.env });
        if (result.error) throw result.error;
        return { code: result.status, stdout: result.stdout, stderr: result.stderr };
      }
    });
    await handlers.session_start();
    await handlers.before_agent_start({ prompt: 'synthetic retrieval' });
    const search = await tools.search_patents.execute('search', { query: 'synthetic', top_k: 1 });
    assert.equal(search.details.hits[0].document_id, 'synthetic_patent');
    const read = await tools.read_patent.execute('read', { document_id: 'synthetic_patent', field: 'abstract' });
    assert.equal(read.details.text, 'literal evidence');
  } finally {
    for (const key of Object.keys(process.env)) if (!(key in saved)) delete process.env[key];
    Object.assign(process.env, saved);
    rmSync(folder, { recursive: true, force: true });
  }
});
