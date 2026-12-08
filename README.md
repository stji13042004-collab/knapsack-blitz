# 0/1 Knapsack Blitz

Exact 0/1 knapsack solver for the make.fun bounty
"0/1 Knapsack Blitz: Fastest Solver Wins". Python 3.13, standard
library only. It reads the batch from the single `/input/<id>.in`
file and writes one answer per case to `/output/<id>.out`.

## How it works

Every case meets one of the bounty's four bounds (small `n * W`,
small `n * total value`, `n <= 30`, or everything fits), and the
solver picks an exact method per case:

1. **All-fit fast path** — if every usable item fits, the answer is
   the sum of values (checked with C-speed `max`/`sum`).
2. **Reductions** — for a tiny capacity, keep only the highest-value
   `W // w` items of each weight; for tiny values, keep only the
   lightest prefix of each value that can fit.
3. **Core reduction** — sort by value/weight ratio and fix every
   item whose reduced-cost penalty around the fractional-knapsack
   break item exceeds the LP bound's gap over the greedy incumbent.
   Those items have the same status in every solution that could
   beat the incumbent, so only the remaining core needs solving.
4. **Core dispatch** — the core is solved exactly by whichever is
   cheapest for its shape:
   - meet-in-the-middle (subsets packed as single ints, Pareto
     pruning + bisect) for small cores,
   - a packed DP over capacities or over values, where all DP cells
     live as fields of one big integer and each item transition is a
     handful of C-speed big-int operations (SWAR elementwise
     max/min), or
   - branch and bound with the fractional-knapsack bound, run with
     a node limit so hard cores fall back to the DP/MITM above.

Small cases skip the core machinery and go straight to the packed
capacity DP. Parsing uses `map(int, ...)` normally and the C JSON
parser for inputs over 500 KB, where it wins by more than its
import cost.

## Verification

Checked against brute force on hundreds of small random cases
(including correlated, duplicate, zero-value and huge-weight
shapes), against textbook list DPs for the packed methods, and
against the public examples from the bounty kit.
