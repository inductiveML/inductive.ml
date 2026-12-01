# Figure data

`figures.json` holds the numbers behind the three data figures. `../extract.py` writes it from the saved result files of the research repo `avp1598/grasp` at commit `8d394d65c8e4ccb66d08c99ca67c7eff1a8e3dab`, and `../make_figures.ts` draws from it. Nothing is re-run: every value is read from a file the training runs saved.

```bash
python3 posts/loops-buy-steps-not-reading/extract.py <path to a checkout of avp1598/grasp> \
  > posts/loops-buy-steps-not-reading/data/figures.json
bun run posts/loops-buy-steps-not-reading/make_figures.ts
```

| Key in `figures.json` | Read from (in avp1598/grasp) | What it is |
|---|---|---|
| `dial_first_call` | `runsR08/ctf/T-{L,P350,P230}_s{0,1}.jsonl.gz` | Synthetic plans in the real call format: share of first calls written exactly right, per chain depth and number of passes. Mean of 2 seeds, 256 problems per cell, weight-averaged model |
| `nestful_scores` | `resultsR08/results.json` (`scores`, `@P_star`) | NESTFUL's maths half: whole plans right on all 1,415 items and calls right per item on the 626 unsolved items, at each arm's dev-chosen number of passes |
| `nestful_by_loops` | `resultsR08/results.json` (`loop_curves`) | The same scores for the looped arms at every number of passes |
| `by_earlier_results_used` | `runsR06/mtf/M-P{230,350}_s{0,1}.jsonl.gz`, `runsR08/mtf/*.jsonl.gz`, `runsR06/partM/test.jsonl` | Calls written exactly right, grouped by how many earlier results (`#k` arguments) the reference call uses: 0, 1 or 2. `in_range_items` keeps the 1,107 plans of tree depth ≤ 3 |

Arm names in the file, and what the post calls them:

| Arm | In the post |
|---|---|
| `D-P350`, `D-P230` | plain 350M and plain 230M, real problems only (2 seeds each) |
| `D-L-none` | looped 230M, no coaching (1 seed) |
| `D-L` | looped 230M, light coaching: one-tenth weight (2 seeds) |
| `D-L-full` | looped 230M, full coaching (2 seeds) |
| `T-P350`, `T-P230`, `T-L` | plain 350M, plain 230M and looped 230M with synthetic plans mixed in (2 seeds each) |
