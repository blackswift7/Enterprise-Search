import { DatabaseSync } from 'node:sqlite';
import { readFileSync, createReadStream } from 'node:fs';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

export function chunks(text, size, overlap) {
  if (!Number.isInteger(size) || size < 1 || !Number.isInteger(overlap) || overlap < 0 || overlap >= size) {
    throw new Error('Require integer settings with 0 <= overlap < size');
  }
  const words = text.match(/\S+/gu) ?? [];
  const passages = [];
  for (let start = 0; start < words.length; start += size - overlap) {
    passages.push(words.slice(start, start + size).join(' '));
    if (start + size >= words.length) break;
  }
  return passages;
}

export function search(db, question, limit = 10) {
  const words = [...new Set(question.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [])];
  if (!words.length) return [];
  return db.prepare(`
    SELECT doc_id, source_type, title, passage, ordinal
    FROM passages WHERE passages MATCH ?
    ORDER BY bm25(passages, 0, 0, 2, 1, 0), rowid LIMIT ?
  `).all(words.map(word => '"' + word + '"').join(' OR '), limit);
}

export function measure(hits, expected) {
  const gold = new Set(expected);
  if (!gold.size) return null;
  let found = 0;
  let precisionSum = 0;
  const rankedDocuments = [...new Set(hits.map(hit => hit.doc_id))];
  for (const [rank, id] of rankedDocuments.entries()) {
    if (!gold.has(id)) continue;
    found++;
    precisionSum += found / (rank + 1);
  }
  return { recall: found / gold.size, precision: found / Math.max(1, rankedDocuments.length),
    averagePrecision: precisionSum / gold.size };
}

async function ingest(db, path, size, overlap) {
  db.exec('BEGIN');
  try {
    db.exec(`DROP TABLE IF EXISTS passages;
      DROP TABLE IF EXISTS indexed_documents;
      CREATE TABLE indexed_documents (id TEXT PRIMARY KEY) WITHOUT ROWID;
      CREATE VIRTUAL TABLE passages USING fts5(doc_id UNINDEXED, source_type UNINDEXED,
        title, passage, ordinal UNINDEXED);`);
    const insert = db.prepare('INSERT INTO passages VALUES (?, ?, ?, ?, ?)');
    const insertId = db.prepare('INSERT INTO indexed_documents VALUES (?)');
    const lines = createInterface({ input: createReadStream(path), crlfDelay: Infinity });
    let documents = 0;
    let passages = 0;
    for await (const line of lines) {
      if (!line.trim()) continue;
      const row = JSON.parse(line);
      const pieces = chunks(row.content, size, overlap);
      if (pieces.length) insertId.run(row.doc_id);
      for (const [index, piece] of pieces.entries()) {
        insert.run(row.doc_id, row.source_type, row.title ?? '', piece, index + 1);
      }
      documents++;
      passages += pieces.length;
    }
    if (!passages) throw new Error('The input has no searchable passages');
    db.exec('COMMIT');
    return { documents, passages, size, overlap };
  } catch (error) {
    db.exec('ROLLBACK');
    throw error;
  }
}

function evaluate(db, path) {
  const questions = readFileSync(path, 'utf8').split(/\r?\n/u).filter(line => line.trim()).map(line => JSON.parse(line));
  if (!questions.length) throw new Error('No evaluation questions');
  const results = [];
  const times = [];
  const hasDocument = db.prepare('SELECT 1 FROM indexed_documents WHERE id = ?');
  let fullyCovered = 0;
  let indexedReferences = 0;
  let totalReferences = 0;
  for (const row of questions) {
    const start = performance.now();
    const hits = search(db, row.question);
    times.push(performance.now() - start);
    const expected = [...new Set(row.expected_doc_ids ?? [])];
    const scores = measure(hits, expected);
    if (scores) {
      results.push(scores);
      const available = expected.filter(id => hasDocument.get(id)).length;
      indexedReferences += available;
      totalReferences += expected.length;
      if (available === expected.length) fullyCovered++;
    }
  }
  times.sort((a, b) => a - b);
  const mean = metric => results.length
    ? results.reduce((sum, row) => sum + row[metric], 0) / results.length : null;
  return { questions: questions.length, scored: results.length, fullyCovered,
    indexedReferences, totalReferences, recall: mean('recall'),
    precision: mean('precision'), MAP: mean('averagePrecision'),
    retrievalMs: { p95: times[Math.ceil(times.length * 0.95) - 1], p99: times[Math.ceil(times.length * 0.99) - 1] } };
}

async function main() {
  const [command, indexPath, argument, size = '160', overlap = '30'] = process.argv.slice(2);
  if (!['ingest', 'search', 'evaluate'].includes(command) || !indexPath || !argument) {
    throw new Error('Usage: node search.mjs <ingest|search|evaluate> <index.sqlite> <corpus.jsonl|question|questions.jsonl> [size] [overlap]');
  }
  const db = new DatabaseSync(indexPath, { readOnly: command !== 'ingest' });
  try {
    const result = command === 'ingest' ? await ingest(db, argument, Number(size), Number(overlap))
      : command === 'search' ? search(db, argument) : evaluate(db, argument);
    console.log(JSON.stringify(result, null, 2));
  } finally {
    db.close();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
