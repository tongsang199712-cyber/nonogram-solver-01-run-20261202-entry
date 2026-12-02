// Nonogram solver: exact DP line solving to a fixed point, probing, and
// depth-first search with trail-based undo.
//
// One program answers all 10 instances of a set in a single run:
//   node /bot/main.ts   (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
// Local test:
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
//
// Design notes:
// - Every line is solved exactly by a forward/backward DP over block
//   placements, so propagation finds every cell forced by one line alone.
// - Probing (try each unknown cell both ways at the root) collapses the
//   medium puzzles that line solving alone cannot finish.
// - Search branches on the first unknown cell of the most constrained line.
//   All budgets are counted in work (line solves), never in wall-clock time,
//   so two executions write identical bytes.
// - Each puzzle gets a work cap by size, plus a global cap for the whole set,
//   so a hard puzzle can never eat the 60 s wall budget. Unsolved puzzles
//   still get a valid-format partial grid (unknowns written as '.').

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work caps, counted in line solves. Calibrated on the practice set: the
// four small puzzles solve in under 2k work each, the 40-50 puzzles in under
// 80k (one needed 78k), and the 60-70 puzzles do not finish within any
// affordable budget, so they get a small cap and a valid partial answer.
const CAP_SMALL = 20000; // at most 30 cells a side
const CAP_MEDIUM = 120000; // 40-50 cells a side
const CAP_LARGE = 15000; // 60-70 cells a side
const CAP_GLOBAL = 400000; // whole set, backstop for the 60 s wall budget
const MAX_DEPTH = 200; // recursion guard: a deeper path is abandoned

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Shared budget: per-puzzle cap plus a global cap for the whole set.
class Budget {
  perPuzzle: number;
  globalLeft: { n: number };
  work: number;
  out: boolean;
  constructor(perPuzzle: number, globalLeft: { n: number }) {
    this.perPuzzle = perPuzzle;
    this.globalLeft = globalLeft;
    this.work = 0;
    this.out = false;
  }
  // Charge one line solve. Returns false when a cap is hit.
  charge(): boolean {
    this.work++;
    this.globalLeft.n--;
    if (this.work > this.perPuzzle || this.globalLeft.n <= 0) {
      this.out = true;
      return false;
    }
    return true;
  }
}

class Solver {
  p: Puzzle;
  W: number;
  H: number;
  grid: Int8Array;
  unknown: number;
  trail: Int32Array;
  trailLen: number;
  budget: Budget;
  nodes: number;
  // Line-solve scratch, allocated once per puzzle and reused.
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  rowStack: Int32Array;
  colStack: Int32Array;
  rowLine: Int8Array;
  colLine: Int8Array;
  rowOut: Int8Array;
  colOut: Int8Array;
  // Probing scratch.
  stamp: Int32Array;
  aval: Int8Array;
  gen: number;

  constructor(p: Puzzle, budget: Budget) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.budget = budget;
    this.grid = new Int8Array(this.W * this.H);
    this.unknown = this.W * this.H;
    this.trail = new Int32Array(this.W * this.H + 16);
    this.trailLen = 0;
    this.nodes = 0;
    const maxL = Math.max(this.W, this.H);
    const maxK = Math.max(...p.rows.map((r) => r.length), ...p.cols.map((r) => r.length));
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    this.rowStack = new Int32Array(this.H);
    this.colStack = new Int32Array(this.W);
    this.rowLine = new Int8Array(this.W);
    this.colLine = new Int8Array(this.H);
    this.rowOut = new Int8Array(this.W);
    this.colOut = new Int8Array(this.H);
    this.stamp = new Int32Array(this.W * this.H);
    this.aval = new Int8Array(this.W * this.H);
    this.gen = 0;
  }

  // Exact line solve: `line` (length L, values UNKNOWN/FILLED/EMPTY) against
  // `clue`. Writes the cells every consistent placement agrees on into `out`
  // (UNKNOWN where placements disagree). Returns false on contradiction.
  // Forward/backward DP over block placements, with prefix sums of known
  // FILLED/EMPTY cells to test block fits in O(1).
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const W1 = L + 1;
    fwd.fill(0, 0, (k + 1) * W1);
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const base = j * W1;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[base + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  setCell(i: number, v: number): void {
    this.grid[i] = v;
    this.trail[this.trailLen++] = i;
    this.unknown--;
  }

  undoTo(mark: number): void {
    while (this.trailLen > mark) {
      this.grid[this.trail[--this.trailLen]] = UNKNOWN;
      this.unknown++;
    }
  }

  // Propagate forced cells from the dirty lines. seedRows/seedCols are the
  // lines to start from; null means every line (first call for a puzzle).
  // Appends every newly set cell to the trail. Returns 'solved' when no
  // unknown cell is left, 'stuck' when nothing more is forced, or
  // 'contradiction' when some line has no consistent placement.
  propagate(seedRows: number[] | null, seedCols: number[] | null): 'solved' | 'stuck' | 'contradiction' {
    const { W, H, p, grid } = this;
    const { rowDirty, colDirty, rowStack, colStack } = this;
    let rs = 0;
    let cs = 0;
    rowDirty.fill(0);
    colDirty.fill(0);
    if (seedRows === null || seedCols === null) {
      for (let y = 0; y < H; y++) {
        rowDirty[y] = 1;
        rowStack[rs++] = y;
      }
      for (let x = 0; x < W; x++) {
        colDirty[x] = 1;
        colStack[cs++] = x;
      }
    } else {
      for (const y of seedRows) {
        if (!rowDirty[y]) {
          rowDirty[y] = 1;
          rowStack[rs++] = y;
        }
      }
      for (const x of seedCols) {
        if (!colDirty[x]) {
          colDirty[x] = 1;
          colStack[cs++] = x;
        }
      }
    }
    let unknown = this.unknown;
    while (rs > 0 || cs > 0) {
      while (rs > 0) {
        const y = rowStack[--rs];
        rowDirty[y] = 0;
        const base = y * W;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          this.rowLine[x] = grid[base + x];
          if (grid[base + x] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (!this.budget.charge()) return 'stuck';
        if (!this.solveLine(this.rowLine, p.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== UNKNOWN && this.rowOut[x] !== this.rowLine[x]) {
            this.setCell(base + x, this.rowOut[x]);
            unknown--;
            if (!colDirty[x]) {
              colDirty[x] = 1;
              colStack[cs++] = x;
            }
          }
        }
      }
      while (cs > 0) {
        const x = colStack[--cs];
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          this.colLine[y] = grid[y * W + x];
          if (grid[y * W + x] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (!this.budget.charge()) return 'stuck';
        if (!this.solveLine(this.colLine, p.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== UNKNOWN && this.colOut[y] !== this.colLine[y]) {
            this.setCell(y * W + x, this.colOut[y]);
            unknown--;
            if (!rowDirty[y]) {
              rowDirty[y] = 1;
              rowStack[rs++] = y;
            }
          }
        }
      }
      if (unknown === 0) return 'solved';
    }
    return unknown === 0 ? 'solved' : 'stuck';
  }

  // Whether a fully set grid satisfies every clue.
  verify(): boolean {
    const { W, H, p, grid } = this;
    const clueOf = (cells: Int8Array | number[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(clueOf(col), p.cols[x])) return false;
    }
    return true;
  }

  // Trial: set cell to v and propagate from its row and column. Leaves the
  // trial applied; the caller undoes to the returned mark.
  trial(cell: number, v: number): { st: 'solved' | 'stuck' | 'contradiction'; mark: number } {
    const mark = this.trailLen;
    this.setCell(cell, v);
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    const st = this.propagate([y], [x]);
    return { st, mark };
  }

  // Probing: for each unknown cell, try both values. A value that
  // contradicts is ruled out (the other is kept); cells both trials agree on
  // are set. Repeats until a full pass moves nothing. Sets forced cells
  // permanently on this grid.
  probeAll(): 'solved' | 'stuck' | 'contradiction' {
    const { grid, W } = this;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.budget.out) return 'stuck';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(cell, FILLED);
        if (a.st === 'solved') return 'solved';
        const aContra = a.st === 'contradiction';
        // Record trial A's changed cells before undoing, for agreement checks.
        const gen = ++this.gen;
        if (!aContra) {
          for (let i = a.mark; i < this.trailLen; i++) {
            const ci = this.trail[i];
            this.stamp[ci] = gen;
            this.aval[ci] = grid[ci];
          }
        }
        this.undoTo(a.mark);
        const b = this.trial(cell, EMPTY);
        if (b.st === 'solved' && aContra) return 'solved';
        const bContra = b.st === 'contradiction';
        if (aContra && bContra) {
          this.undoTo(b.mark);
          return 'contradiction';
        }
        if (aContra) {
          // EMPTY forced: trial B is already applied; keep it.
          moved = true;
          continue;
        }
        if (bContra) {
          this.undoTo(b.mark);
          const ra = this.trial(cell, FILLED);
          if (ra.st === 'solved') return 'solved';
          if (ra.st === 'contradiction') return 'contradiction';
          moved = true;
          continue;
        }
        // Both trials consistent: cells set by both to the same value are forced.
        const agreed: number[] = [];
        for (let i = b.mark; i < this.trailLen; i++) {
          const ci = this.trail[i];
          if (this.stamp[ci] === gen && this.aval[ci] === grid[ci]) agreed.push(ci);
        }
        this.undoTo(b.mark);
        if (agreed.length > 0) {
          const mark = this.trailLen;
          const rows: number[] = [];
          const cols: number[] = [];
          const seenR = new Uint8Array(this.H);
          const seenC = new Uint8Array(this.W);
          for (const ci of agreed) {
            this.setCell(ci, this.aval[ci]);
            const y = (ci / W) | 0;
            const x = ci % W;
            if (!seenR[y]) {
              seenR[y] = 1;
              rows.push(y);
            }
            if (!seenC[x]) {
              seenC[x] = 1;
              cols.push(x);
            }
          }
          const st = this.propagate(rows, cols);
          if (st === 'solved') return 'solved';
          if (st === 'contradiction') {
            this.undoTo(mark);
            return 'contradiction';
          }
          moved = true;
        }
      }
    }
    return 'stuck';
  }

  // Branch cell: the first unknown cell of the line (row or column) with the
  // fewest unknown cells — the most constrained line, so each guess
  // propagates the most. Returns -1 when nothing is unknown.
  branchCell(): number {
    const { W, H, grid } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search. Returns 'solved', null (proven unsolvable from here)
  // or 'unknown' (a budget ran out). `seedRows`/`seedCols` are the lines to
  // propagate from at this node (the branched cell's row/column), or null
  // for the root (every line).
  search(depth: number, seedRows: number[] | null, seedCols: number[] | null): 'solved' | null | 'unknown' {
    this.nodes++;
    const st = this.propagate(seedRows, seedCols);
    if (st === 'contradiction') return null;
    if (st === 'solved') return this.verify() ? 'solved' : null;
    if (this.budget.out) return 'unknown';
    if (depth >= MAX_DEPTH) return 'unknown';
    const cell = this.branchCell();
    if (cell < 0) return null;
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    // Try FILLED first (planted density is about one half), then EMPTY.
    for (const v of [FILLED, EMPTY]) {
      const mark = this.trailLen;
      this.setCell(cell, v);
      const r = this.search(depth + 1, [y], [x]);
      if (r === 'solved' || r === 'unknown') return r;
      this.undoTo(mark);
      if (this.budget.out) return 'unknown';
    }
    return null;
  }

  // Solve this puzzle within the budget. Returns the grid (solved, or the
  // propagated partial grid when unsolved) and the outcome.
  solve(): { grid: Int8Array; status: string } {
    const st0 = this.propagate(null, null);
    if (st0 === 'solved') return { grid: this.grid, status: this.verify() ? 'solved' : 'contradiction' };
    if (st0 === 'contradiction') return { grid: this.grid, status: 'contradiction' };
    if (this.budget.out) return { grid: this.grid, status: 'budget-out' };
    const ps = this.probeAll();
    if (ps === 'solved') return { grid: this.grid, status: this.verify() ? 'solved' : 'contradiction' };
    if (ps === 'contradiction') return { grid: this.grid, status: 'contradiction' };
    if (this.budget.out) return { grid: this.grid, status: 'budget-out' };
    const r = this.search(0, null, null);
    if (r === 'solved') return { grid: this.grid, status: 'solved' };
    // Unsolved or budget out: the grid still holds the propagated partial
    // state (every set cell is sound; the search undoes its branches on the
    // way out), so the caller writes unknowns as '.', a valid-format answer.
    return { grid: this.grid, status: r === 'unknown' ? 'budget-out' : 'unsat' };
  }
}

// --------------------------------------------------------------------- main

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
// Solve smaller puzzles first so the shared work budget is spent where it
// finishes; order is by cell count then id, fully deterministic.
const jobs = ids.map((id) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, puzzle };
});
jobs.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height || (a.id < b.id ? -1 : 1));

const globalLeft = { n: CAP_GLOBAL };
const results = new Map<string, Int8Array>();
for (const { id, puzzle } of jobs) {
  const cells = puzzle.width * puzzle.height;
  const cap = cells <= 900 ? CAP_SMALL : cells <= 2500 ? CAP_MEDIUM : CAP_LARGE;
  const budget = new Budget(Math.min(cap, globalLeft.n), globalLeft);
  const solver = new Solver(puzzle, budget);
  const { grid } = solver.solve();
  results.set(id, grid);
}
for (const { id, puzzle } of jobs) {
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, results.get(id)!));
}
