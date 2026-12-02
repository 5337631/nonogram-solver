# nonogram-solver

[![GitHub](https://img.shields.io/badge/github-5337631%2Fnonogram--solver-blue?logo=github)](https://github.com/5337631/nonogram-solver)
[![make.fun](https://img.shields.io/badge/make.fun-nonogram--solver--01--run--20261202-green)](https://make.fun/r/jp8xc64w)

A nonogram solver for make.fun `nonogram-solver-01-run-20261202` ($150, 10 puzzles, 60 s for the whole set).
It beats the house baseline (`line-guess` 1.0.0, 200,000 on the practice set) by solving all 10 practice
puzzles: **1,000,000 points**.

## How it works

- **Exact DP line solver** — prefix/suffix dynamic programming over each row/column's block clues decides,
  for every cell, whether it can be filled or empty in some consistent placement; forced cells are fixed.
  Propagation runs from a work queue to a fixed point.
- **Consensus probing** — every unknown cell is tried both ways with propagation; a value that contradicts
  is ruled out, and every cell the two trials agree on is forced. Passes repeat to a fixed point.
- **Belief propagation** — loopy BP over the row/column factors, with exact cavity marginals per line from
  weighted forward-backward DP, ranks the unknown cells.
- **Depth-first search** — branches on the most certain cell, likely value first, and backtracks on
  contradiction. Nearly-determined lines are branched on by enumerating their placements; impact
  branching (trial both values, branch on the cell whose trials determine the most) is the fallback.

All budgets are counted in search nodes / probe trials / BP sweeps — the wall clock is never read — so two
runs write byte-identical outputs. Deterministic order throughout; no network, no randomness.

## Run

```sh
node /bot/main.ts   # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

Outside the container, `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` may stand in for `/input` and `/output`.
Only Node's built-in modules are used; nothing is installed.

## License

MIT — see [LICENSE](LICENSE).
