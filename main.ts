// Nonogram solver for make.fun's nonogram-solver-01-run-20261202 bounty.
//
// Strategy: exact line solving (dynamic programming over block placements,
// intersecting all placements consistent with the known cells) propagated
// across rows and columns to a fixpoint first. The generated puzzles
// have many small blocks, so line solving alone settles almost nothing
// on the hard instances (0-1% of cells); the search therefore branches
// on whole lines: at each node it counts the legal placements of every
// unsolved row and column (a small counting DP, cached) and branches on
// the line with the fewest placements, trying each placement in turn
// with incremental propagation after it. A line with the fewest
// placements is the most constrained choice, so the search prunes far
// harder than branching on single cells or on rows in fixed order.
// Search is capped by a work budget (node count and line-solve count,
// never the clock), so two runs on the same input produce byte-identical
// output. If the budget runs out, remaining unknown cells are left empty.
//
// Input : /input/i001 .. /input/i010/puzzle.txt
//   line 1: "<width> <height>", then <height> row clues, then <width>
//   column clues. A clue line holds space-separated block lengths; a
//   blank line (or a single 0) means that line is empty.
// Output: /output/<id>/solution.txt, one row per line, '#' filled and
//   '.' empty, with a trailing newline after every row.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = '/input';
const OUTPUT_DIR = '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counts, never wall clock) keep the whole 10-puzzle run
// inside its time limit and make the output deterministic. The
// line-solve budget is capped per puzzle as well as globally, so one
// hard puzzle cannot eat the whole run's budget and force every later
// puzzle straight into the fallback. A node is one placement (or one
// single-cell value) tried in the line-branching search.
const NODES_PER_PUZZLE = 20000;
const NODES_GLOBAL = 100000;
const LINE_SOLVES_GLOBAL = 1000000;
const LINE_SOLVES_PER_PUZZLE = 200000;
// Most placements a line may have before the enumerator gives up and
// the search falls back to single-cell branching on that line. The
// search always branches on the line with the fewest placements, so
// this cap is only a safety net, not a normal path.
const PLACEMENT_CAP = 1024;
// Safety net on search depth: each branch fixes a whole line, so a
// real search never goes this deep; it only stops a pathological
// recursion from overflowing the stack.
const MAX_SEARCH_DEPTH = 400;

interface Work {
  nodes: number;
  lineSolves: number;
  lineSolvesPuzzle: number;
  // Memoised line results for this puzzle, keyed by clue + known
  // cells. Sibling search branches re-solve the same lines with the
  // same known state, so the cache pays for its key on the second hit.
  // Cleared at the start of every puzzle.
  cache: Map<string, LineResult>;
  // Same idea for placement counts, which the line choice recomputes
  // at every search node. Separate map: the values are counts, not
  // line results, and the two caches must never share a key.
  countCache: Map<string, number>;
}

const work: Work = { nodes: 0, lineSolves: 0, lineSolvesPuzzle: 0, cache: new Map(), countCache: new Map() };

type Clue = number[];
type Grid = number[][];

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rowClues: Clue[];
  colClues: Clue[];
}

function parseClue(line: string | undefined): Clue {
  if (line === undefined) return [];
  const t = line.trim();
  if (t === '' || t === '0') return [];
  const out: Clue = [];
  for (const part of t.split(/\s+/)) {
    const v = Number(part);
    if (Number.isFinite(v) && v > 0) out.push(v);
  }
  return out;
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  while (lines.length > 0 && lines[lines.length - 1]!.trim() === '') lines.pop();
  const head = lines[0]!.trim().split(/\s+/);
  const width = Number(head[0]);
  const height = Number(head[1]);
  const rowClues: Clue[] = [];
  for (let r = 0; r < height; r++) rowClues.push(parseClue(lines[1 + r]));
  const colClues: Clue[] = [];
  for (let c = 0; c < width; c++) colClues.push(parseClue(lines[1 + height + c]));
  return { id, width, height, rowClues, colClues };
}

interface LineResult {
  out: number[];
  canFill: boolean[];
  canEmpty: boolean[];
  consistent: boolean;
}

interface LineTables {
  n: number;
  m: number;
  W: number;
  pref: Uint8Array;
  prefEnd: Uint8Array;
  suff: Uint8Array;
  emptyPref: Int32Array;
  fillPref: Int32Array;
}

// Forward/backward dynamic-programming tables for one line, shared by
// the exact line solver and the placement enumerator. pref[i][j]:
// blocks 0..j-1 fit in cells [0, i) with cell i-1 left empty, so the
// next block may start at i. prefEnd[i][j]: the same, but the last
// block may end exactly at i-1. suff[i][j]: blocks j..m-1 fit in
// cells [i, n), with cell i-1 left empty by the caller, so the first
// block may start at i. Tables are flat (n+1) x (m+1) arrays, and
// block-fit tests use prefix counts, so the whole build is O(n*m).
function buildLineTables(known: number[], clue: Clue): LineTables {
  const n = known.length;
  const m = clue.length;
  const W = m + 1;
  const emptyPref = new Int32Array(n + 1);
  const fillPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
    fillPref[i + 1] = fillPref[i] + (known[i] === FILLED ? 1 : 0);
  }
  // O(1) test that a block of `len` cells starting at `s` holds no
  // cell already known empty.
  const blockOk = (s: number, len: number): boolean =>
    s >= 0 && s + len <= n && emptyPref[s + len]! - emptyPref[s]! === 0;

  const pref = new Uint8Array((n + 1) * W);
  const prefEnd = new Uint8Array((n + 1) * W);
  const suff = new Uint8Array((n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * W] = (pref[(i - 1) * W] === 1 && known[i - 1] !== FILLED) ? 1 : 0;
    for (let j = 1; j <= m; j++) {
      const len = clue[j - 1]!;
      let v = (pref[(i - 1) * W + j] === 1 && known[i - 1] !== FILLED) ? 1 : 0;
      if (v === 0 && i - len - 1 >= 0 && known[i - 1] !== FILLED && blockOk(i - len - 1, len) && pref[(i - len - 1) * W + j - 1] === 1) v = 1;
      pref[i * W + j] = v;
    }
  }
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let v = pref[i * W + j];
      if (v === 0 && j >= 1) {
        const len = clue[j - 1]!;
        if (i >= len && blockOk(i - len, len) && pref[(i - len) * W + j - 1] === 1) v = 1;
      }
      prefEnd[i * W + j] = v;
    }
  }
  suff[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * W + m] = (known[i] !== FILLED && suff[(i + 1) * W + m] === 1) ? 1 : 0;
    for (let j = m - 1; j >= 0; j--) {
      const len = clue[j]!;
      let v = (known[i] !== FILLED && suff[(i + 1) * W + j] === 1) ? 1 : 0;
      if (v === 0 && blockOk(i, len)) {
        // A block ending exactly at the last cell is only a valid
        // finish when it is the last block; otherwise the remaining
        // blocks would have nowhere to go.
        if (i + len === n) v = j + 1 === m ? 1 : 0;
        else if (known[i + len] !== FILLED && suff[(i + len + 1) * W + j + 1] === 1) v = 1;
      }
      suff[i * W + j] = v;
    }
  }
  return { n, m, W, pref, prefEnd, suff, emptyPref, fillPref };
}

// Solve one line exactly: find every cell that is filled (or empty) in
// all placements of the clue that agree with the known cells, using
// forward/backward dynamic programming. Cells forced either way are
// written into `out`; the rest keep their known value.
function solveLine(known: number[], clue: Clue): LineResult {
  const t = buildLineTables(known, clue);
  const n = t.n;
  const m = t.m;
  const W = t.W;
  const out = known.slice();
  const canFill = new Array<boolean>(n).fill(false);
  const canEmpty = new Array<boolean>(n).fill(false);

  const consistent = t.prefEnd[n * W + m] === 1;
  if (!consistent) return { out, canFill, canEmpty, consistent };

  // A cell can be empty when some split of the blocks fits on either
  // side of it; it can be filled when some block covers it in a
  // placement whose prefix and suffix both fit. Valid placements are
  // marked with a difference array, so the whole line costs O(n*m).
  for (let p = 0; p < n; p++) {
    for (let j = 0; j <= m; j++) {
      if (t.prefEnd[p * W + j] === 1 && t.suff[(p + 1) * W + j] === 1) { canEmpty[p] = true; break; }
    }
  }
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (t.pref[s * W + j] !== 1) continue;
      if (t.emptyPref[s + len]! - t.emptyPref[s]! !== 0) continue;
      let okEnd: boolean;
      // Same end-of-line rule as in the suffix table: a block ending
      // at the last cell only counts when it is the last block.
      if (s + len === n) okEnd = j + 1 === m;
      else okEnd = known[s + len] !== FILLED && t.suff[(s + len + 1) * W + j + 1] === 1;
      if (!okEnd) continue;
      diff[s] = diff[s]! + 1;
      diff[s + len] = diff[s + len]! - 1;
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) {
    acc += diff[p]!;
    if (acc > 0) canFill[p] = true;
  }

  for (let p = 0; p < n; p++) {
    if (canFill[p] && !canEmpty[p]) out[p] = FILLED;
    else if (canEmpty[p] && !canFill[p]) out[p] = EMPTY;
  }
  return { out, canFill, canEmpty, consistent };
}

// Memoised line solving for one puzzle. Sibling search branches
// re-solve the same lines with the same known cells; the cache key is
// the clue plus the known pattern (0/1/2 per cell). Cached results are
// only ever read, never mutated, so sharing them is safe.
function solveLineCached(known: number[], clue: Clue): LineResult {
  const key = clue.join(',') + '|' + known.join('');
  const hit = work.cache.get(key);
  if (hit !== undefined) return hit;
  const res = solveLine(known, clue);
  work.cache.set(key, res);
  return res;
}

// Count the legal placements of `clue` on `known`, stopping as soon
// as the count passes `cap` (returns cap + 1 then). A small counting
// DP over (position, blocks placed): at each cell either leave it
// empty (only when it is not known filled) or start the next block
// there (only when the block holds no known-empty cell and the cell
// after it can be the mandatory separator). Memoised, so one count
// costs O(n * m). Counts are capped, so huge placement numbers stay
// small integers and never overflow.
function countPlacements(known: number[], clue: Clue, cap: number): number {
  const n = known.length;
  const m = clue.length;
  const lim = cap + 1;
  const emptyPref = new Int32Array(n + 1);
  const fillPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
    fillPref[i + 1] = fillPref[i] + (known[i] === FILLED ? 1 : 0);
  }
  const W = m + 1;
  const memo = new Int32Array((n + 1) * W).fill(-1);
  const rec = (i: number, j: number): number => {
    const idx = i * W + j;
    const hit = memo[idx]!;
    if (hit >= 0) return hit;
    let v: number;
    if (j >= m) {
      v = fillPref[n]! - fillPref[i]! === 0 ? 1 : 0;
    } else if (i >= n) {
      v = 0;
    } else {
      v = 0;
      if (known[i] !== FILLED) v += rec(i + 1, j);
      const len = clue[j]!;
      if (i + len <= n && emptyPref[i + len]! - emptyPref[i]! === 0) {
        if (i + len === n) v += rec(n, j + 1);
        else if (known[i + len] !== FILLED) v += rec(i + len + 1, j + 1);
      }
      if (v > lim) v = lim;
    }
    memo[idx] = v;
    return v;
  };
  return rec(0, 0);
}

// Memoised placement counting, same key scheme as solveLineCached
// but on its own map (the values are counts, not line results).
function countPlacementsCached(known: number[], clue: Clue, cap: number): number {
  const key = clue.join(',') + '|' + known.join('');
  const hit = work.countCache.get(key);
  if (hit !== undefined) return hit;
  const c = countPlacements(known, clue, cap);
  work.countCache.set(key, c);
  return c;
}

// Shallow grid copies for search branches, and copying a solved child
// grid back into its parent.
function copyGrid(grid: Grid): Grid {
  return grid.map((row) => row.slice());
}

function copyInto(dst: Grid, src: Grid): void {
  for (let r = 0; r < dst.length; r++) {
    const dr = dst[r]!;
    const sr = src[r]!;
    for (let c = 0; c < dr.length; c++) dr[c] = sr[c]!;
  }
}

type PropResult = 'done' | 'stuck' | 'bad' | 'abort';

// Propagate line solving over the whole grid until nothing changes.
// `seedRows`/`seedCols` restrict the initial queue to those lines
// (used after a branch is applied); pass null for a full pass. Only
// lines whose cells changed are ever re-solved: each newly determined
// cell pushes its cross line, and the queue dedupes repeats.
function propagate(grid: Grid, p: Puzzle, seedRows: number[] | null, seedCols: number[] | null): PropResult {
  const w = p.width;
  const h = p.height;
  const queue: Array<[boolean, number]> = [];
  const inQR = new Array<boolean>(h).fill(false);
  const inQC = new Array<boolean>(w).fill(false);
  const pushRow = (r: number): void => { if (!inQR[r]) { inQR[r] = true; queue.push([true, r]); } };
  const pushCol = (c: number): void => { if (!inQC[c]) { inQC[c] = true; queue.push([false, c]); } };
  if (seedRows === null) {
    for (let r = 0; r < h; r++) pushRow(r);
    for (let c = 0; c < w; c++) pushCol(c);
  } else {
    for (const r of seedRows) pushRow(r);
    for (const c of seedCols!) pushCol(c);
  }
  let head = 0;
  while (head < queue.length) {
    const entry = queue[head++]!;
    const isRow = entry[0];
    const idx = entry[1];
    if (isRow) inQR[idx] = false; else inQC[idx] = false;
    work.lineSolves++;
    work.lineSolvesPuzzle++;
    if (work.lineSolves > LINE_SOLVES_GLOBAL || work.lineSolvesPuzzle > LINE_SOLVES_PER_PUZZLE) return 'abort';
    if (isRow) {
      const res = solveLineCached(grid[idx]!, p.rowClues[idx]!);
      if (!res.consistent) return 'bad';
      for (let c = 0; c < w; c++) {
        if (res.out[c] !== grid[idx]![c]) {
          grid[idx]![c] = res.out[c]!;
          pushCol(c);
        }
      }
    } else {
      const col: number[] = [];
      for (let r = 0; r < h; r++) col.push(grid[r]![idx]!);
      const res = solveLineCached(col, p.colClues[idx]!);
      if (!res.consistent) return 'bad';
      for (let r = 0; r < h; r++) {
        if (res.out[r] !== grid[r]![idx]) {
          grid[r]![idx] = res.out[r]!;
          pushRow(r);
        }
      }
    }
  }
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r]![c] === UNKNOWN) return 'stuck';
    }
  }
  return 'done';
}

type SearchResult = 'solved' | 'nosol' | 'abort';

// Enumerate every placement of `clue` on `known` (cells already known
// filled or empty are respected), in deterministic order, up to `cap`
// placements. Returns null when there are more than `cap` placements
// (or the enumeration exceeds its step limit), so the caller can fall
// back to single-cell branching. Pruning uses the suffix table from
// buildLineTables, which is exact: a branch is only cut when no
// completion of the remaining blocks exists from that state, so no
// valid placement is ever missed.
function enumeratePlacements(known: number[], clue: Clue, cap: number): number[][] | null {
  const t = buildLineTables(known, clue);
  const n = t.n;
  const m = t.m;
  const W = t.W;
  const out: number[][] = [];
  const cur = new Array<number>(n).fill(EMPTY);
  let steps = 0;
  const STEP_LIMIT = 40000;
  const dfs = (i: number, j: number): void => {
    if (out.length > cap || steps > STEP_LIMIT) return;
    steps++;
    if (j >= m) {
      for (let k = i; k < n; k++) if (known[k] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    if (i >= n) return;
    const len = clue[j]!;
    // Leave cell i empty (only when it is not known filled), if the
    // remaining blocks still fit after it.
    if (known[i] !== FILLED && t.suff[(i + 1) * W + j] === 1) {
      cur[i] = EMPTY;
      dfs(i + 1, j);
    }
    // Start block j at i: it must hold no known-empty cell, and the
    // cell after it must be able to be the separator (or the block
    // must be the last one ending at the line end).
    if (i + len <= n && t.emptyPref[i + len]! - t.emptyPref[i]! === 0) {
      if (i + len === n) {
        if (j + 1 === m) {
          for (let k = i; k < i + len; k++) cur[k] = FILLED;
          out.push(cur.slice());
          for (let k = i; k < i + len; k++) cur[k] = EMPTY;
        }
      } else if (known[i + len] !== FILLED && t.suff[(i + len + 1) * W + j + 1] === 1) {
        for (let k = i; k < i + len; k++) cur[k] = FILLED;
        cur[i + len] = EMPTY;
        dfs(i + len + 1, j + 1);
        for (let k = i; k < i + len; k++) cur[k] = EMPTY;
      }
    }
  };
  dfs(0, 0);
  if (out.length > cap || steps > STEP_LIMIT) return null;
  return out;
}

// Apply one branch (a full line placement, or a single cell value) to
// a copy of the grid, propagate from the changed lines, and continue
// the search. 'done' means the grid is complete and consistent;
// 'bad' means this branch is dead; 'abort' means a work budget ran
// out and the whole puzzle falls back.
function branchSearch(grid: Grid, p: Puzzle, nodesStart: number, depth: number, seedRows: number[], seedCols: number[]): SearchResult {
  const pr = propagate(grid, p, seedRows, seedCols);
  if (pr === 'done') return 'solved';
  if (pr === 'bad') return 'nosol';
  if (pr === 'abort') return 'abort';
  return search(grid, p, nodesStart, depth + 1);
}

// Depth-first search over whole lines. At each node, count the legal
// placements of every unsolved row and column and branch on the line
// with the fewest placements: that line is the most constrained, so
// its placements prune the hardest. A line with 0 placements means
// this branch is dead; a line with exactly 1 placement would already
// have been fixed by propagation, so it is skipped. The minimum
// possible count above 1 is 2, so the scan stops at the first line
// with 2 placements (rows first, then columns, for determinism).
// Each placement is tried on a copy of the grid with incremental
// propagation; a solved child is copied back into the grid.
function search(grid: Grid, p: Puzzle, nodesStart: number, depth: number): SearchResult {
  if (depth > MAX_SEARCH_DEPTH) return 'abort';
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  for (let r = 0; r < p.height; r++) {
    const line = grid[r]!;
    if (!line.includes(UNKNOWN)) continue;
    const c = countPlacementsCached(line, p.rowClues[r]!, 1000);
    if (c === 0) return 'nosol';
    if (c === 1) continue;
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = true;
      bestIdx = r;
      if (c === 2) break;
    }
  }
  if (bestIdx < 0) {
    for (let c = 0; c < p.width; c++) {
      const col: number[] = [];
      for (let r = 0; r < p.height; r++) col.push(grid[r]![c]!);
      if (!col.includes(UNKNOWN)) continue;
      const n = countPlacementsCached(col, p.colClues[c]!, 1000);
      if (n === 0) return 'nosol';
      if (n === 1) continue;
      if (n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestIdx = c;
        if (n === 2) break;
      }
    }
  }
  if (bestIdx < 0) {
    // No line has more than one placement: either the grid is solved,
    // or propagation missed something (it should not happen, since a
    // unique placement forces every cell). Re-propagate once; if it
    // still stalls, branch on the first unknown cell.
    for (let r = 0; r < p.height; r++) {
      for (let c = 0; c < p.width; c++) {
        if (grid[r]![c] === UNKNOWN) {
          const pr = propagate(grid, p, null, null);
          if (pr === 'done') return 'solved';
          if (pr === 'bad') return 'nosol';
          if (pr === 'abort') return 'abort';
          return singleCellBranch(grid, p, nodesStart, depth, r, c);
        }
      }
    }
    return 'solved';
  }
  const line: number[] = [];
  if (bestIsRow) {
    for (let c = 0; c < p.width; c++) line.push(grid[bestIdx]![c]!);
  } else {
    for (let r = 0; r < p.height; r++) line.push(grid[r]![bestIdx]!);
  }
  const clue = bestIsRow ? p.rowClues[bestIdx]! : p.colClues[bestIdx]!;
  const placements = enumeratePlacements(line, clue, PLACEMENT_CAP);
  if (placements !== null) {
    if (placements.length === 0) return 'nosol';
    for (const pl of placements) {
      work.nodes++;
      if (work.nodes > NODES_GLOBAL || work.nodes - nodesStart > NODES_PER_PUZZLE) return 'abort';
      const child = copyGrid(grid);
      const seedRows: number[] = [];
      const seedCols: number[] = [];
      if (bestIsRow) {
        seedRows.push(bestIdx);
        for (let c = 0; c < p.width; c++) {
          if (child[bestIdx]![c] === UNKNOWN) { child[bestIdx]![c] = pl[c]!; seedCols.push(c); }
        }
      } else {
        seedCols.push(bestIdx);
        for (let r = 0; r < p.height; r++) {
          if (child[r]![bestIdx] === UNKNOWN) { child[r]![bestIdx] = pl[r]!; seedRows.push(r); }
        }
      }
      const sr = branchSearch(child, p, nodesStart, depth, seedRows, seedCols);
      if (sr === 'solved') { copyInto(grid, child); return 'solved'; }
      if (sr === 'abort') return 'abort';
    }
    return 'nosol';
  }
  // Too many placements to enumerate: branch on the first unknown
  // cell of this line instead.
  let firstUnknown = -1;
  for (let k = 0; k < line.length; k++) {
    if (line[k] === UNKNOWN) { firstUnknown = k; break; }
  }
  if (bestIsRow) return singleCellBranch(grid, p, nodesStart, depth, bestIdx, firstUnknown);
  return singleCellBranch(grid, p, nodesStart, depth, firstUnknown, bestIdx);
}

// Branch on one cell (row r, column c): try FILLED, then EMPTY, each
// on a copy with incremental propagation.
function singleCellBranch(grid: Grid, p: Puzzle, nodesStart: number, depth: number, r: number, c: number): SearchResult {
  for (const v of [FILLED, EMPTY]) {
    work.nodes++;
    if (work.nodes > NODES_GLOBAL || work.nodes - nodesStart > NODES_PER_PUZZLE) return 'abort';
    const child = copyGrid(grid);
    child[r]![c] = v;
    const sr = branchSearch(child, p, nodesStart, depth, [r], [c]);
    if (sr === 'solved') { copyInto(grid, child); return 'solved'; }
    if (sr === 'abort') return 'abort';
  }
  return 'nosol';
}


// Last resort when search runs out of budget (or a puzzle turns out
// inconsistent): leave every remaining unknown cell empty. A wrong
// guess scores 0 for the instance either way; '.' keeps the grid
// well-formed and never pretends to know a fill.
function fallback(grid: Grid, p: Puzzle): Grid {
  for (let r = 0; r < p.height; r++) {
    for (let c = 0; c < p.width; c++) {
      if (grid[r]![c] === UNKNOWN) grid[r]![c] = EMPTY;
    }
  }
  return grid;
}

// Final self-check: every row and column must match its clue exactly.
// Propagation is exact, so a solved grid passes; this only guards
// against a search bug ever returning a wrong grid as solved.
function blocksOf(cells: number[]): number[] {
  const out: number[] = [];
  let n = 0;
  for (const v of cells) {
    if (v === FILLED) n++;
    else if (n > 0) { out.push(n); n = 0; }
  }
  if (n > 0) out.push(n);
  return out;
}

function verifyGrid(grid: Grid, p: Puzzle): boolean {
  for (let r = 0; r < p.height; r++) {
    const b = blocksOf(grid[r]!);
    const clue = p.rowClues[r]!;
    if (b.length !== clue.length) return false;
    for (let i = 0; i < b.length; i++) if (b[i] !== clue[i]) return false;
  }
  for (let c = 0; c < p.width; c++) {
    const col: number[] = [];
    for (let r = 0; r < p.height; r++) col.push(grid[r]![c]!);
    const b = blocksOf(col);
    const clue = p.colClues[c]!;
    if (b.length !== clue.length) return false;
    for (let i = 0; i < b.length; i++) if (b[i] !== clue[i]) return false;
  }
  return true;
}

function solvePuzzle(p: Puzzle): Grid {
  const grid: Grid = [];
  for (let r = 0; r < p.height; r++) grid.push(new Array<number>(p.width).fill(UNKNOWN));
  const nodesStart = work.nodes;
  work.lineSolvesPuzzle = 0;
  work.cache.clear();
  work.countCache.clear();
  const pr = propagate(grid, p, null, null);
  if (pr === 'done') return verifyGrid(grid, p) ? grid : fallback(grid, p);
  if (pr === 'bad' || pr === 'abort') return fallback(grid, p);
  // Line-branching search: branch on the line with the fewest
  // placements, propagate after each placement.
  const sr = search(grid, p, nodesStart, 0);
  if (sr === 'solved' && verifyGrid(grid, p)) return grid;
  return fallback(grid, p);
}

function gridToText(grid: Grid): string {
  const lines: string[] = [];
  for (const row of grid) {
    let s = '';
    for (const v of row) s += v === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const entries = readdirSync(INPUT_DIR, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  for (const id of entries) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(id, text);
    const grid = solvePuzzle(puzzle);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridToText(grid));
  }
}

main();
