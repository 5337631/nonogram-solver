// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach (written from scratch):
//   1. Exact DP line solver: for one row/column, prefix/suffix dynamic
//      programming over the block clues decides, for every cell, whether it
//      can be filled / can be empty in some placement consistent with the
//      cells already known. Cells forced one way are fixed.
//   2. Propagation: rows and columns are re-solved from a work queue until
//      a fixed point, a contradiction, or a complete grid.
//   3. Probing: for each unknown cell, try both values with propagation; a
//      value that contradicts is ruled out, and every cell the two trials
//      agree on is forced. Passes repeat while each pass still moves the
//      grid (a pass that fixes < 0.5% of the unknown cells ends probing:
//      on puzzles where probing is unproductive, re-scanning every cell
//      costs thousands of trials for a dozen fixes, and the search below
//      cracks those cheaper). This is what cracks the puzzles that line
//      solving alone leaves almost untouched (on puzzles where it fixes
//      nothing, search nodes skip it).
//   4. Search: depth-first search with deterministic node/trial budgets (no
//      clock is read anywhere). Belief propagation (loopy BP over the row /
//      column factors, exact cavity marginals per line by weighted
//      forward-backward DP) ranks the unknown cells; the search branches on
//      the most certain cell, likely value first, and backtracks on
//      contradiction. When a line has very few consistent placements, its
//      placements are enumerated instead; impact branching is the fallback
//      when beliefs are uninformative. Search order is fully deterministic,
//      so two runs write identical bytes.
//
// Usage: node /bot/main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt; MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR may
// stand in for /input and /output outside the container, as in the kit's
// starter.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counts of nodes / probe trials, never time).
const NODES_PER_PUZZLE = 8000;
const TRIALS_PER_PUZZLE = 400000;
const TRIALS_PER_NODE = 30;
const ROOT_TRIALS = 40000;
const MAX_LINE_BRANCH = 1; // placement branching is nearly disabled: BP guides branching

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): Clue => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols: Clue[] = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

interface State {
  cells: Int8Array;
  unknown: number;
}

class Solver {
  p: Puzzle;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  outBuf: Int8Array;
  // Scratch DP tables, reused by every line solve / placement count so the
  // hot path allocates nothing. Sized for the longest line / longest clue.
  pref: Uint8Array;
  suf: Uint8Array;
  cnt: Float64Array;
  stride: number;
  // Line-solve scratch: prefix EMPTY counts, fill difference marks, and
  // per-cell can-be-empty flags.
  lsEmptyPref: Int32Array;
  lsFillMark: Int32Array;
  lsCanEmpty: Uint8Array;
  // Per-clue minimum lengths for DP range trimming: lsS[j] is the shortest
  // span of the first j blocks (blocks + separators), lsR[j] of blocks
  // j..k-1. Sized maxClue + 1.
  lsS: Int32Array;
  lsR: Int32Array;
  // Set when the root probe fixes (almost) nothing: probing is useless on
  // this puzzle, so search nodes skip it and spend the trials on branching.
  probeWeak: boolean = false;
  // Consecutive search-node probes that fixed almost nothing. After three
  // in a row the routine probe is paused for the next 100 nodes, then
  // re-tested: root-probe weakness does not predict search-probe weakness,
  // and probes that fix nothing near the root can still fix cells deeper
  // in the tree, so the pause is a cooldown, never a permanent switch-off.
  // A probe that fixes cells resets the count.
  staleProbes: number = 0;
  probeOffUntil: number = 0;
  // Belief-propagation state: per-cell messages from rows / columns and the
  // combined belief P(cell filled). Guides branching; correctness never
  // depends on it (search backtracks), so staleness after backtracking is
  // harmless. Recomputed when the grid moved a lot since the last run.
  bpR: Float64Array;
  bpC: Float64Array;
  bpBelief: Float64Array;
  bpFwd: Float64Array;
  bpBwd: Float64Array;
  bpW: Float64Array;
  bpW2: Float64Array;
  bpOut: Float64Array;
  bpProd: Float64Array;
  bpDiff: Float64Array;
  bpUnknown: number = -1;
  bpSweepsLeft: number;
  bpDensity: number;

  constructor(p: Puzzle) {
    this.p = p;
    this.rowBuf = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    const maxLine = Math.max(p.width, p.height);
    this.outBuf = new Int8Array(maxLine);
    let maxClue = 0;
    for (const c of [...p.rows, ...p.cols]) maxClue = Math.max(maxClue, c.length);
    this.stride = maxClue + 1;
    const size = (maxLine + 1) * this.stride;
    this.pref = new Uint8Array(size);
    this.suf = new Uint8Array(size);
    this.cnt = new Float64Array(size);
    this.lsEmptyPref = new Int32Array(maxLine + 1);
    this.lsFillMark = new Int32Array(maxLine + 1);
    this.lsCanEmpty = new Uint8Array(maxLine);
    this.lsS = new Int32Array(maxClue + 1);
    this.lsR = new Int32Array(maxClue + 1);
    const nCells = p.width * p.height;
    this.bpR = new Float64Array(nCells);
    this.bpC = new Float64Array(nCells);
    this.bpBelief = new Float64Array(nCells);
    this.bpFwd = new Float64Array(size);
    this.bpBwd = new Float64Array(size);
    this.bpW = new Float64Array(maxLine);
    this.bpW2 = new Float64Array(maxLine + 1);
    this.bpOut = new Float64Array(maxLine);
    // Per-block start products for lineCavity: prod[j * (maxLine + 1) + s]
    // is the product of w[s .. s + clue[j] - 1]. Difference array for the
    // filled-marginal range adds.
    this.bpProd = new Float64Array((maxClue + 1) * (maxLine + 1));
    this.bpDiff = new Float64Array(maxLine + 1);
    this.bpSweepsLeft = 2000;
    let filled = 0;
    for (const c of [...p.rows, ...p.cols]) for (const b of c) filled += b;
    this.bpDensity = filled / 2 / nCells;
    this.bpR.fill(this.bpDensity);
    this.bpC.fill(this.bpDensity);
    this.bpBelief.fill(this.bpDensity);
  }

  initial(): State {
    return { cells: new Int8Array(this.p.width * this.p.height), unknown: this.p.width * this.p.height };
  }

  /** Read one line's cells into `buf`. `id < H` is row id, else column id - H. */
  readLine(s: State, id: number, buf: Int8Array): void {
    const { width, height } = this.p;
    if (id < height) {
      const y = id;
      for (let x = 0; x < width; x++) buf[x] = s.cells[y * width + x];
    } else {
      const x = id - height;
      for (let y = 0; y < height; y++) buf[y] = s.cells[y * width + x];
    }
  }

  clueOf(id: number): number[] {
    return id < this.p.height ? this.p.rows[id] : this.p.cols[id - this.p.height];
  }

  /**
   * Exact line solve. `line` holds UNKNOWN/FILLED/EMPTY per cell; `clue`
   * the block lengths. Writes the forced value of every cell into `out`
   * (UNKNOWN where still free). Returns false when no placement is
   * consistent with the known cells.
   */
  lineSolve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const n = line.length;
    const k = clue.length;
    const stride = k + 1;
    const pref = this.pref;
    const suf = this.suf;
    // Prefix EMPTY counts, computed once up front: a block [a, b) holds no
    // EMPTY cell exactly when emptyPref[b] - emptyPref[a] === 0, so every
    // block-feasibility test below is O(1) instead of scanning the block.
    const emptyPref = this.lsEmptyPref;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    // Minimum spans: S[j] = shortest length of the first j blocks
    // (blocks + the separators between them); R[j] = shortest length of
    // blocks j..k-1. pref[i][j] is 0 for i < S[j] and suf[i][j] is 0 for
    // i > n - R[j], so those triangular corners are never computed (the
    // tables start zero-filled, which is exactly their value there).
    const S = this.lsS;
    const R = this.lsR;
    // (j blocks need j - 1 separators between them, not j: S[1] is just
    // clue[0], R[k-1] just clue[k-1].)
    S[0] = 0;
    for (let j = 1; j <= k; j++) S[j] = S[j - 1] + clue[j - 1] + (j > 1 ? 1 : 0);
    R[k] = 0;
    for (let j = k - 1; j >= 0; j--) R[j] = R[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
    pref.fill(0);
    suf.fill(0);
    pref[0] = 1;
    for (let i = 1; i <= n; i++) {
      pref[i * stride] = line[i - 1] !== FILLED && pref[(i - 1) * stride] ? 1 : 0;
    }
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      for (let i = S[j]; i <= n; i++) {
        const li = line[i - 1];
        const base = i * stride;
        const prevBase = (i - 1) * stride;
        let v = 0;
        if (li !== FILLED && pref[prevBase + j]) {
          v = 1;
        } else if (i >= b && emptyPref[i] - emptyPref[i - b] === 0) {
          const st = i - b;
          if (st === 0) {
            if (j === 1) v = 1;
          } else if (line[st - 1] !== FILLED && pref[(st - 1) * stride + j - 1]) {
            v = 1;
          }
        }
        pref[base + j] = v;
      }
    }
    if (!pref[n * stride + k]) return false;
    suf[n * stride + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      suf[i * stride + k] = line[i] !== FILLED && suf[(i + 1) * stride + k] ? 1 : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      for (let i = n - R[j]; i >= 0; i--) {
        const li = line[i];
        const base = i * stride;
        const nextBase = (i + 1) * stride;
        let v = 0;
        if (li !== FILLED && suf[nextBase + j]) {
          v = 1;
        } else if (i + b <= n && emptyPref[i + b] - emptyPref[i] === 0) {
          if (i + b >= n) {
            if (j + 1 === k) v = 1;
          } else if (line[i + b] !== FILLED && suf[(i + b + 1) * stride + j + 1]) {
            v = 1;
          }
        }
        suf[base + j] = v;
      }
    }
    for (let p = 0; p < n; p++) {
      if (line[p] !== UNKNOWN) {
        out[p] = line[p];
        continue;
      }
      let canEmpty = 0;
      for (let j = 0; j <= k; j++) {
        if (pref[p * stride + j] && suf[(p + 1) * stride + j]) { canEmpty = 1; break; }
      }
      this.lsCanEmpty[p] = canEmpty;
    }
    // canFilled via difference marks: for every block and every start that
    // can host it, mark the covered range; a cell is fillable exactly when
    // some block covers it. (emptyPref already computed above.)
    const fillMark = this.lsFillMark;
    fillMark.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let st = 0; st + b <= n; st++) {
        if (emptyPref[st + b] - emptyPref[st] !== 0) continue;
        if (st > 0 && line[st - 1] === FILLED) continue;
        if (st + b < n && line[st + b] === FILLED) continue;
        if (st === 0) {
          if (j !== 0) continue;
        } else if (!pref[(st - 1) * stride + j]) {
          continue;
        }
        if (!suf[(st + b) * stride + j + 1]) continue;
        fillMark[st]++;
        fillMark[st + b]--;
      }
    }
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += fillMark[p];
      if (line[p] !== UNKNOWN) continue;
      const f = run > 0;
      const e = this.lsCanEmpty[p] === 1;
      if (!f && !e) return false;
      out[p] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of placements of `clue` consistent with `line`, capped at `cap`. */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const n = line.length;
    const k = clue.length;
    const stride = k + 1;
    const cnt = this.cnt;
    const emptyPref = this.lsEmptyPref;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    cnt.fill(0);
    cnt[0] = 1;
    for (let i = 1; i <= n; i++) {
      const li = line[i - 1];
      const base = i * stride;
      const prevBase = (i - 1) * stride;
      cnt[base] = li !== FILLED ? cnt[prevBase] : 0;
      for (let j = 1; j <= k; j++) {
        let v = 0;
        if (li !== FILLED) v += cnt[prevBase + j];
        const b = clue[j - 1];
        if (i >= b && emptyPref[i] - emptyPref[i - b] === 0) {
          const st = i - b;
          if (st === 0) {
            if (j === 1) v += 1;
          } else if (line[st - 1] !== FILLED) {
            v += cnt[(st - 1) * stride + j - 1];
          }
        }
        cnt[base + j] = v > cap ? cap : v;
      }
    }
    return cnt[n * stride + k];
  }

  /**
   * Cavity marginals for one line: for each cell, P(filled) from this line's
   * factor alone, excluding the cell's own incoming weight. `w[i]` in (0,1)
   * is the weight that cell i is filled; `out[i]` receives the marginal.
   * Returns false when the line has no placement of positive weight.
   */
  lineCavity(w: Float64Array, len: number, clue: number[], out: Float64Array): boolean {
    const n = len;
    const k = clue.length;
    const stride = k + 1;
    const fwd = this.bpFwd;
    const bwd = this.bpBwd;
    fwd.fill(0);
    bwd.fill(0);
    // Prefix products of w, so every block's weight is one division.
    const wpref = this.bpW2;
    wpref[0] = 1;
    for (let i = 0; i < n; i++) wpref[i + 1] = wpref[i] * w[i];
    // prod[j * (n + 1) + s]: product of w[s .. s + clue[j] - 1], computed
    // once per (block, start); the forward/backward passes and the marginal
    // loop below all read it instead of dividing prefix products again.
    const prod = this.bpProd;
    const pw = n + 1;
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      const row = j * pw;
      for (let st = 0; st + b <= n; st++) prod[row + st] = wpref[st + b] / wpref[st];
    }
    fwd[0] = 1;
    for (let i = 1; i <= n; i++) {
      fwd[i * stride] = fwd[(i - 1) * stride] * (1 - w[i - 1]);
      for (let j = 1; j <= k; j++) {
        let v = fwd[(i - 1) * stride + j] * (1 - w[i - 1]);
        const b = clue[j - 1];
        if (i >= b) {
          const st = i - b;
          const sep = st === 0 ? 1 : 1 - w[st - 1];
          const prev = st === 0 ? (j === 1 ? 1 : 0) : fwd[(st - 1) * stride + j - 1];
          v += prev * sep * prod[(j - 1) * pw + st];
        }
        fwd[i * stride + j] = v;
      }
    }
    const total = fwd[n * stride + k];
    if (!(total > 0)) return false;
    bwd[n * stride + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      bwd[i * stride + k] = bwd[(i + 1) * stride + k] * (1 - w[i]);
      for (let j = k - 1; j >= 0; j--) {
        let v = bwd[(i + 1) * stride + j] * (1 - w[i]);
        const b = clue[j];
        if (i + b <= n) {
          const sep = i + b >= n ? 1 : 1 - w[i + b];
          const next = i + b >= n ? (j + 1 === k ? 1 : 0) : bwd[(i + b + 1) * stride + j + 1];
          v += next * sep * prod[j * pw + i];
        }
        bwd[i * stride + j] = v;
      }
    }
    // Filled marginals via range adds: a placement of block j at start st
    // contributes the same value C(j, st) to every cell it covers, so add C
    // to a difference array at st and subtract it at st + b, then prefix-sum
    // once. This is O(n * k) instead of O(n * k * block length).
    const diff = this.bpDiff;
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      const row = j * pw;
      for (let st = 0; st + b <= n; st++) {
        const sepL = st === 0 ? 1 : 1 - w[st - 1];
        const prev = st === 0 ? (j === 0 ? 1 : 0) : fwd[(st - 1) * stride + j];
        if (prev === 0) continue;
        const sepR = st + b >= n ? 1 : 1 - w[st + b];
        const next = st + b >= n ? (j + 1 === k ? 1 : 0) : bwd[(st + b + 1) * stride + j + 1];
        const c = prev * sepL * prod[row + st] * sepR * next;
        if (c !== 0) {
          diff[st] += c;
          diff[st + b] -= c;
        }
      }
    }
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      let bp = 0;
      for (let j = 0; j <= k; j++) bp += fwd[p * stride + j] * bwd[(p + 1) * stride + j];
      const ap = run / w[p];
      out[p] = ap / (ap + bp);
    }
    return true;
  }

  /**
   * Loopy belief propagation: row and column messages are iterated (damped)
   * from their previous values, so calls warm-start. Known cells pin their
   * weights near 0/1. Updates `bpBelief` and `bpUnknown`. Costs sweeps from
   * the per-puzzle budget; when it runs out, beliefs stay as they are.
   */
  runBP(s: State, sweeps: number): void {
    const { width, height } = this.p;
    const clamp = (v: number): number => (v < 0.0001 ? 0.0001 : v > 0.9999 ? 0.9999 : v);
    for (let sw = 0; sw < sweeps && this.bpSweepsLeft > 0; sw++) {
      this.bpSweepsLeft--;
      let maxCh = 0;
      for (let y = 0; y < height; y++) {
        let unk = 0;
        for (let x = 0; x < width; x++) {
          const i = y * width + x;
          const g = s.cells[i];
          if (g === UNKNOWN) unk++;
          this.bpW[x] = g === FILLED ? 0.9999 : g === EMPTY ? 0.0001 : clamp(this.bpC[i]);
        }
        if (unk === 0) {
          // Fully known row: cavity marginals are the clamped weights
          // themselves (see note above), so the DP is skipped and the
          // row's message update reads bpW directly.
          for (let x = 0; x < width; x++) this.bpOut[x] = this.bpW[x];
        } else if (!this.lineCavity(this.bpW, width, this.p.rows[y], this.bpOut)) {
          return;
        }
        for (let x = 0; x < width; x++) {
          const i = y * width + x;
          const nv = 0.5 * this.bpR[i] + 0.5 * clamp(this.bpOut[x]);
          const ch = nv - this.bpR[i];
          if (ch < 0 ? -ch > maxCh : ch > maxCh) maxCh = ch < 0 ? -ch : ch;
          this.bpR[i] = nv;
        }
      }
      for (let x = 0; x < width; x++) {
        let unk = 0;
        for (let y = 0; y < height; y++) {
          const i = y * width + x;
          const g = s.cells[i];
          if (g === UNKNOWN) unk++;
          this.bpW[y] = g === FILLED ? 0.9999 : g === EMPTY ? 0.0001 : clamp(this.bpR[i]);
        }
        if (unk === 0) {
          for (let y = 0; y < height; y++) this.bpOut[y] = this.bpW[y];
        } else if (!this.lineCavity(this.bpW, height, this.p.cols[x], this.bpOut)) {
          return;
        }
        for (let y = 0; y < height; y++) {
          const i = y * width + x;
          const nv = 0.5 * this.bpC[i] + 0.5 * clamp(this.bpOut[y]);
          const ch = nv - this.bpC[i];
          if (ch < 0 ? -ch > maxCh : ch > maxCh) maxCh = ch < 0 ? -ch : ch;
          this.bpC[i] = nv;
        }
      }
      if (maxCh < 0.001) break;
    }
    const n = width * height;
    for (let i = 0; i < n; i++) {
      const r = this.bpR[i];
      const c = this.bpC[i];
      this.bpBelief[i] = (r * c) / (r * c + (1 - r) * (1 - c));
    }
    this.bpUnknown = s.unknown;
  }

  /**
   * Enumerate every placement of `clue` consistent with `line` (as full
   * cell arrays). Returns null when the count exceeds `limit`.
   */
  enumPlacements(line: Int8Array, clue: number[], limit: number): Int8Array[] | null {
    const n = line.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    const cur = new Int8Array(n).fill(EMPTY);
    const minLen = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
    const rec = (j: number, pos: number): boolean => {
      if (out.length > limit) return false;
      if (j === k) {
        for (let t = pos; t < n; t++) {
          if (line[t] === FILLED) return true;
          cur[t] = EMPTY;
        }
        out.push(cur.slice());
        return true;
      }
      const b = clue[j];
      for (let s = pos; s + b <= n - minLen[j + 1]; s++) {
        let ok = 1;
        for (let t = pos; t < s; t++) {
          if (line[t] === FILLED) { ok = 0; break; }
        }
        if (!ok) break; // any later start leaves this filled cell uncovered too
        if (s > 0 && line[s - 1] === FILLED) continue;
        for (let t = s; t < s + b; t++) {
          if (line[t] === EMPTY) { ok = 0; break; }
        }
        if (!ok) continue;
        if (s + b < n && line[s + b] === FILLED) continue;
        for (let t = pos; t < s; t++) cur[t] = EMPTY;
        for (let t = s; t < s + b; t++) cur[t] = FILLED;
        if (!rec(j + 1, s + b + 1)) return false;
      }
      return true;
    };
    if (!rec(0, 0)) return null;
    return out.length > limit ? null : out;
  }

  /**
   * Propagate from the work queue `queue` (line ids). `dirty` flags lines
   * already queued. When `changed` is given, every newly set cell index is
   * appended to it. Returns 'solved' | 'stuck' | 'contra'.
   */
  propagate(s: State, queue: number[], dirty: Uint8Array, changed?: number[] | null): string {
    const { width, height } = this.p;
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      dirty[id] = 0;
      const isRow = id < height;
      const len = isRow ? width : height;
      const buf = isRow ? this.rowBuf : this.colBuf;
      this.readLine(s, id, buf);
      // A fully known line needs no DP: verify its blocks against the clue
      // directly (O(n)) and move on.
      let hasUnknown = 0;
      for (let t = 0; t < len; t++) {
        if (buf[t] === UNKNOWN) { hasUnknown = 1; break; }
      }
      if (!hasUnknown) {
        const clue = this.clueOf(id);
        let bi = 0;
        let run = 0;
        let ok = 1;
        for (let t = 0; t <= len; t++) {
          const filled = t < len && buf[t] === FILLED;
          if (filled) {
            run++;
          } else if (run > 0) {
            if (bi >= clue.length || clue[bi] !== run) { ok = 0; break; }
            bi++;
            run = 0;
          }
        }
        if (ok && bi !== clue.length) ok = 0;
        if (!ok) return 'contra';
        continue;
      }
      const out = this.outBuf;
      if (!this.lineSolve(buf, this.clueOf(id), out)) return 'contra';
      for (let t = 0; t < len; t++) {
        const v = out[t];
        if (v === UNKNOWN) continue;
        const x = isRow ? t : id - height;
        const y = isRow ? id : t;
        const idx = y * width + x;
        if (s.cells[idx] === UNKNOWN) {
          s.cells[idx] = v;
          s.unknown--;
          if (changed) changed.push(idx);
          const other = isRow ? height + x : y;
          if (!dirty[other]) {
            dirty[other] = 1;
            queue.push(other);
          }
        }
      }
    }
    return s.unknown === 0 ? 'solved' : 'stuck';
  }

  fullQueue(): { queue: number[]; dirty: Uint8Array } {
    const n = this.p.width + this.p.height;
    const queue: number[] = [];
    const dirty = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      dirty[i] = 1;
      queue.push(i);
    }
    return { queue, dirty };
  }

  /** A fresh queue holding just one cell's row and column. */
  cellQueue(x: number, y: number): { queue: number[]; dirty: Uint8Array } {
    const { width, height } = this.p;
    const dirty = new Uint8Array(width + height);
    dirty[y] = 1;
    dirty[height + x] = 1;
    return { queue: [y, height + x], dirty };
  }

  /**
   * Consensus probing: for each unknown cell, try both values with
   * propagation. A value that contradicts fixes the cell to the other value (adopting that whole trial grid,
   * already at a fixed point); otherwise every cell the two trials agree on
   * is forced in the real grid. A trial that completes the grid is returned
   * at once. Passes repeat until a full pass fixes nothing. `s` is mutated
   * in place. Returns 'solved' (with the solved state), 'stuck' (no more
   * fixes, `s` at a fixed point), or 'contra'. Stops early when the trial
   * budget runs out ('stuck').
   */
  probe(s: State, trialBudget: { left: number }): { status: string; state: State | null } {
    const { width, height } = this.p;
    const n = width * height;
    const stamp = new Uint8Array(n);
    let stampId = 1;
    const changedA: number[] = [];
    const changedB: number[] = [];
    for (;;) {
      let fixed = 0;
      // Unknown cells at this pass's start: the gate below stops probing
      // when a full pass barely moves the grid (a near-zero drop over
      // thousands of trials means probing is useless on this puzzle and the
      // search should take over instead of re-scanning every cell).
      const unk0 = s.unknown;
      const targets: number[] = [];
      for (let i = 0; i < n; i++) {
        if (s.cells[i] === UNKNOWN) targets.push(i);
      }
      for (const idx of targets) {
        if (s.cells[idx] !== UNKNOWN) continue;
        if (trialBudget.left <= 0) return { status: 'stuck', state: null };
        const x = idx % width;
        const y = (idx / width) | 0;
        // Trial A: cell filled.
        trialBudget.left--;
        const trialA: State = { cells: s.cells.slice(), unknown: s.unknown };
        trialA.cells[idx] = FILLED;
        trialA.unknown--;
        changedA.length = 0;
        const qdA = this.cellQueue(x, y);
        const stA = this.propagate(trialA, qdA.queue, qdA.dirty, changedA);
        if (stA === 'solved') return { status: 'solved', state: trialA };
        if (trialBudget.left <= 0) return { status: 'stuck', state: null };
        // Trial B: cell empty.
        trialBudget.left--;
        const trialB: State = { cells: s.cells.slice(), unknown: s.unknown };
        trialB.cells[idx] = EMPTY;
        trialB.unknown--;
        changedB.length = 0;
        const qdB = this.cellQueue(x, y);
        const stB = this.propagate(trialB, qdB.queue, qdB.dirty, changedB);
        if (stB === 'solved') return { status: 'solved', state: trialB };
        if (stA === 'contra' && stB === 'contra') return { status: 'contra', state: null };
        if (stA === 'contra') {
          s.cells.set(trialB.cells);
          s.unknown = trialB.unknown;
          fixed++;
          continue;
        }
        if (stB === 'contra') {
          s.cells.set(trialA.cells);
          s.unknown = trialA.unknown;
          fixed++;
          continue;
        }
        // Consensus: cells both trials settled the same way.
        stampId++;
        if (stampId === 256) {
          stamp.fill(0);
          stampId = 1;
        }
        for (const c of changedB) stamp[c] = stampId;
        const q: number[] = [];
        const d = new Uint8Array(width + height);
        let consensus = 0;
        for (const c of changedA) {
          if (stamp[c] !== stampId) continue;
          if (s.cells[c] !== UNKNOWN) continue;
          if (trialA.cells[c] !== trialB.cells[c]) continue;
          s.cells[c] = trialA.cells[c];
          s.unknown--;
          consensus++;
          const cx = c % width;
          const cy = (c / width) | 0;
          if (!d[cy]) {
            d[cy] = 1;
            q.push(cy);
          }
          if (!d[height + cx]) {
            d[height + cx] = 1;
            q.push(height + cx);
          }
        }
        if (consensus > 0) {
          const st = this.propagate(s, q, d);
          if (st === 'contra') return { status: 'contra', state: null };
          if (st === 'solved') return { status: 'solved', state: s };
          fixed++;
        }
      }
      // Stop when the pass fixed almost nothing: less than 0.5% of the
      // unknown cells. Productive puzzles drop several percent a pass (and
      // their passes get cheaper as the grid fills); unproductive ones drop
      // ~0.4% or less while each pass still costs thousands of trials.
      if ((unk0 - s.unknown) * 200 < unk0) return { status: 'stuck', state: null };
    }
  }

  /** Find the line with the fewest consistent placements (> 1). */
  bestLine(s: State): { id: number; count: number } {
    const n = this.p.width + this.p.height;
    let bestId = -1;
    let bestCount = Infinity;
    for (let id = 0; id < n; id++) {
      const isRow = id < this.p.height;
      const buf = isRow ? this.rowBuf : this.colBuf;
      this.readLine(s, id, buf);
      const c = this.countPlacements(buf, this.clueOf(id), MAX_LINE_BRANCH + 1);
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestId = id;
        if (c === 2) break;
      }
    }
    return { id: bestId, count: bestCount };
  }

  /**
   * Impact branching on the most constrained line: every unknown cell of
   * that line is tried both ways with propagation. A trial that contradicts
   * forces the cell to the other value in `s` (returned as 'forced'); a
   * trial that completes the grid is returned at once ('solved'); otherwise
   * the cell whose two trials together determine the most cells is chosen,
   * and its two already-propagated trial grids are the branch children
   * ('branch', stronger trial first). Returns 'none' when no trial budget
   * is left or the line has no unknown cell.
   */
  impactBranch(s: State, lineId: number, trialBudget: { left: number }): { kind: string; state?: State; first?: State; second?: State; x?: number; y?: number } {
    const { width, height } = this.p;
    const isRow = lineId < height;
    const len = isRow ? width : height;
    let bestMin = -1;
    let bestMax = -1;
    let bestFirst: State | null = null;
    let bestSecond: State | null = null;
    for (let t = 0; t < len; t++) {
      const x = isRow ? t : lineId - height;
      const y = isRow ? lineId : t;
      const idx = y * width + x;
      if (s.cells[idx] !== UNKNOWN) continue;
      if (trialBudget.left < 2 && !bestFirst) return { kind: 'none' };
      if (trialBudget.left < 2) break;
      trialBudget.left--;
      const trialA: State = { cells: s.cells.slice(), unknown: s.unknown };
      trialA.cells[idx] = FILLED;
      trialA.unknown--;
      const qdA = this.cellQueue(x, y);
      const stA = this.propagate(trialA, qdA.queue, qdA.dirty);
      if (stA === 'solved') return { kind: 'solved', state: trialA };
      if (stA === 'contra') {
        s.cells[idx] = EMPTY;
        s.unknown--;
        return { kind: 'forced', x, y };
      }
      if (trialBudget.left < 1 && !bestFirst) return { kind: 'none' };
      if (trialBudget.left < 1) break;
      trialBudget.left--;
      const trialB: State = { cells: s.cells.slice(), unknown: s.unknown };
      trialB.cells[idx] = EMPTY;
      trialB.unknown--;
      const qdB = this.cellQueue(x, y);
      const stB = this.propagate(trialB, qdB.queue, qdB.dirty);
      if (stB === 'solved') return { kind: 'solved', state: trialB };
      if (stB === 'contra') {
        s.cells[idx] = FILLED;
        s.unknown--;
        return { kind: 'forced', x, y };
      }
      const impactA = s.unknown - trialA.unknown;
      const impactB = s.unknown - trialB.unknown;
      const mn = Math.min(impactA, impactB);
      const mx = Math.max(impactA, impactB);
      if (mn > bestMin || (mn === bestMin && mx > bestMax)) {
        bestMin = mn;
        bestMax = mx;
        if (impactA >= impactB) {
          bestFirst = trialA;
          bestSecond = trialB;
        } else {
          bestFirst = trialB;
          bestSecond = trialA;
        }
      }
    }
    if (!bestFirst || !bestSecond) return { kind: 'none' };
    return { kind: 'branch', first: bestFirst, second: bestSecond };
  }

  /**
   * Depth-first search from a state whose queue already holds the dirty
   * lines. Belief propagation ranks the unknown cells; the search branches
   * on the most certain cell, likely value first. Probing runs only when
   * beliefs are uninformative (it is the expensive fallback, not the
   * default). A nearly-determined line's placements are enumerated when
   * few; impact branching is the last fallback.
   */
  search(s: State, queue: number[], dirty: Uint8Array, nodeBudget: { left: number }, trialBudget: { left: number }): State | null {
    const { width, height } = this.p;
    let q = queue;
    let d = dirty;
    let probed = false;
    for (;;) {
      if (nodeBudget.left <= 0) return null;
      nodeBudget.left--;
      const status = this.propagate(s, q, d);
      if (status === 'solved') return s;
      if (status === 'contra') return null;
      // On puzzles where probing is productive, probe at every fourth node:
      // it fixes cells and can finish nodes outright. (On probe-weak
      // puzzles this is skipped and BP branching carries the search.)
      const nodeIdx = NODES_PER_PUZZLE - nodeBudget.left;
      if (!this.probeWeak && nodeIdx % 4 === 1 && nodeIdx >= this.probeOffUntil) {
        const nodeTrials = { left: Math.min(TRIALS_PER_NODE, trialBudget.left) };
        const before = nodeTrials.left;
        const unkBefore = s.unknown;
        const pr = this.probe(s, nodeTrials);
        trialBudget.left -= before - nodeTrials.left;
        if (pr.status === 'solved') return pr.state;
        if (pr.status === 'contra') return null;
        if (s.unknown === 0) return s;
        // Learn from this probe: three consecutive probes that each fixed
        // fewer than 2 cells pause routine probing for 100 nodes, then it
        // is re-tested (probes can turn productive deeper in the tree).
        if (unkBefore - s.unknown < 2) {
          this.staleProbes++;
          if (this.staleProbes >= 3) {
            this.probeOffUntil = nodeIdx + 100;
            this.staleProbes = 0;
          }
        } else {
          this.staleProbes = 0;
        }
      }
      // BP-guided cell branch: the most certain unknown cell, likely value
      // first. Beliefs refresh when the grid moved a lot since the last run.
      if (this.bpUnknown < 0 || s.unknown <= this.bpUnknown - 5) {
        this.runBP(s, 2);
      }
      let bpIdx = -1;
      let bpConf = -1;
      const nCells = width * height;
      for (let i = 0; i < nCells; i++) {
        if (s.cells[i] !== UNKNOWN) continue;
        const conf = Math.abs(this.bpBelief[i] - 0.5);
        if (conf > bpConf) {
          bpConf = conf;
          bpIdx = i;
        }
      }
      if (bpIdx >= 0 && bpConf >= 0.05) {
        const bx = bpIdx % width;
        const by = (bpIdx / width) | 0;
        const firstVal = this.bpBelief[bpIdx] > 0.5 ? FILLED : EMPTY;
        const secondVal = firstVal === FILLED ? EMPTY : FILLED;
        for (const v of [firstVal, secondVal]) {
          const child: State = { cells: s.cells.slice(), unknown: s.unknown };
          child.cells[bpIdx] = v;
          child.unknown--;
          const qd = this.cellQueue(bx, by);
          const r = this.search(child, qd.queue, qd.dirty, nodeBudget, trialBudget);
          if (r) return r;
          if (nodeBudget.left <= 0) return null;
        }
        return null;
      }
      // Beliefs uninformative on a probe-weak puzzle: probe once as the
      // fallback, then re-evaluate. (On probe-productive puzzles the probe
      // above already ran this node.)
      if (this.probeWeak && !probed) {
        probed = true;
        const nodeTrials = { left: Math.min(TRIALS_PER_NODE, trialBudget.left) };
        const before = nodeTrials.left;
        const pr = this.probe(s, nodeTrials);
        trialBudget.left -= before - nodeTrials.left;
        if (pr.status === 'solved') return pr.state;
        if (pr.status === 'contra') return null;
        if (s.unknown === 0) return s;
        continue;
      }
      const { id, count } = this.bestLine(s);
      if (id < 0) return null; // stuck but no branchable line: should not happen
      const isRow = id < height;
      const buf = isRow ? this.rowBuf : this.colBuf;
      this.readLine(s, id, buf);
      if (count <= MAX_LINE_BRANCH) {
        const placements = this.enumPlacements(buf, this.clueOf(id), MAX_LINE_BRANCH);
        if (placements) {
          for (const pl of placements) {
            const child: State = { cells: s.cells.slice(), unknown: s.unknown };
            const cq: number[] = [];
            const cd = new Uint8Array(width + height);
            const len = isRow ? width : height;
            for (let t = 0; t < len; t++) {
              const x = isRow ? t : id - height;
              const y = isRow ? id : t;
              const idx = y * width + x;
              if (child.cells[idx] === UNKNOWN) {
                child.cells[idx] = pl[t];
                child.unknown--;
                const other = isRow ? height + x : y;
                if (!cd[other]) {
                  cd[other] = 1;
                  cq.push(other);
                }
              }
            }
            const r = this.search(child, cq, cd, nodeBudget, trialBudget);
            if (r) return r;
            if (nodeBudget.left <= 0) return null;
          }
          return null;
        }
        // fall through to impact branching
      }
      const br = this.impactBranch(s, id, trialBudget);
      if (br.kind === 'solved') return br.state as State;
      if (br.kind === 'forced') {
        const qd = this.cellQueue(br.x as number, br.y as number);
        q = qd.queue;
        d = qd.dirty;
        probed = false;
        continue;
      }
      if (br.kind === 'branch') {
        const empty: number[] = [];
        const ed = new Uint8Array(width + height);
        const r1 = this.search(br.first as State, empty, ed, nodeBudget, trialBudget);
        if (r1) return r1;
        if (nodeBudget.left <= 0) return null;
        const empty2: number[] = [];
        const ed2 = new Uint8Array(width + height);
        const r2 = this.search(br.second as State, empty2, ed2, nodeBudget, trialBudget);
        if (r2) return r2;
        return null;
      }
      // No trial budget left: plain first-cell branch on the chosen line.
      const len = isRow ? width : height;
      for (let t = 0; t < len; t++) {
        const x = isRow ? t : id - height;
        const y = isRow ? id : t;
        const idx = y * width + x;
        if (s.cells[idx] !== UNKNOWN) continue;
        for (const v of [FILLED, EMPTY]) {
          const child: State = { cells: s.cells.slice(), unknown: s.unknown };
          child.cells[idx] = v;
          child.unknown--;
          const qd = this.cellQueue(x, y);
          const r = this.search(child, qd.queue, qd.dirty, nodeBudget, trialBudget);
          if (r) return r;
          if (nodeBudget.left <= 0) return null;
        }
        return null;
      }
      return null;
    }
  }

  solve(): State {
    const nodeBudget = { left: NODES_PER_PUZZLE };
    const trialBudget = { left: TRIALS_PER_PUZZLE };
    // Root phase: propagate, then consensus-probe to a fixed point with a
    // generous slice of the trial budget. Most puzzles collapse here.
    const s0 = this.initial();
    const q0 = this.fullQueue();
    const st0 = this.propagate(s0, q0.queue, q0.dirty);
    if (st0 === 'solved') return s0;
    if (st0 === 'stuck') {
      const unknownBefore = s0.unknown;
      const rootTrials = { left: Math.min(ROOT_TRIALS, trialBudget.left) };
      const before = rootTrials.left;
      const pr = this.probe(s0, rootTrials);
      trialBudget.left -= before - rootTrials.left;
      if (pr.status === 'solved' && pr.state) return pr.state;
      // Probing is 'weak' only when the root probe fixed almost nothing
      // in absolute terms. A small relative drop at the root does NOT mean
      // probing is useless inside the search: after branching, probe trials
      // run on a grid with extra cells fixed and fix far more there, so
      // search nodes keep their routine probe unless the root probe fixed
      // fewer than 5 cells outright.
      this.probeWeak = unknownBefore - s0.unknown < 5;
      // Seed belief propagation for branching.
      this.runBP(s0, 25);
    }
    const { queue, dirty } = this.fullQueue();
    const found = this.search(s0, queue, dirty, nodeBudget, trialBudget);
    if (found) return found;
    // Budget exhausted (or no solution found): return the propagated partial
    // grid so the answer file is still well-formed; unknown cells read empty.
    const s = this.initial();
    const qd = this.fullQueue();
    this.propagate(s, qd.queue, qd.dirty);
    return s;
  }
}

function solvePuzzle(p: Puzzle): string[] {
  const solver = new Solver(p);
  const s = solver.solve();
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += s.cells[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines;
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const lines = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
}
