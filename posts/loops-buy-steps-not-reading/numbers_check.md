# Numbers check: "Loops Buy Steps, Not Reading"

Every number in [`../loops-buy-steps-not-reading.md`](../loops-buy-steps-not-reading.md), with the file it comes from and the exact text in that file. `scripts/check-numbers.ts` verifies both sides of every row: the post contains the "In post" text, and the source file contains the "Source text".

```bash
bun run scripts/check-numbers.ts \
  --post posts/loops-buy-steps-not-reading.md --check posts/loops-buy-steps-not-reading/numbers_check.md \
  --root grasp=<path to a checkout of avp1598/grasp at 8d394d6>
```

Source prefixes:
- `grasp:` is the private research repo `avp1598/grasp` at `8d394d65c8e4ccb66d08c99ca67c7eff1a8e3dab`.
- `site:` is this repo. `data/figures.json` is written by `extract.py` from the same commit's saved result files (see [`data/README.md`](data/README.md)).
- `web:` is an outside page. The checker confirms only the post side, and the source side was read on 2026-12-01.

Kinds:
- `exact`: the post's number appears verbatim in the source text.
- `rounded`: the post rounds the source value, as shown.
- `derived`: computed from sourced values, as shown.

The three data figures are generated from `data/figures.json` by `make_figures.ts`, which prints the values it draws. They match the rows below.

One place where the post does not follow the report: `resultsR08/report.md` prints seed 0 alone in its per-depth column for the plain 350M (0.359 at depth 16). The post uses the mean of both seeds from the per-cell files (0.3555), which is what `data/figures.json` holds.

| # | In post | Source | Source text | Kind |
|---|---|---|---|---|
| 1 | A 230M-parameter model trained on chains up to 8 steps long | grasp:SPEC_R08.md | depths 1–8 by R0.7's sampler | exact (the deepest training chain is 8) |
| 2 | finds its way down chains of 16 | grasp:resultsR08/report.md | deep 16 0.029 → 0.979 | exact (depth 16 is the deepest test cell) |
| 3 | follows chains twice as long as it trained on | grasp:SPEC_R08.md | **deep** (2 × 18), depths 12, 14 and 16 | derived (16 = 2 × 8) |
| 4 | LFM2.5-230M has 14 layers. We run the first 4 once, the middle 5 as many times as we like, and the last 5 once. | grasp:SPEC_R08.md | prelude [0, 4) once; block [4, 9) × P; coda [9, 14) once | exact (layers 0–3, 4–8, 9–13) |
| 5 | the looped model's outputs equal the original model's, however many passes it takes | grasp:resultsR08/report.md | D-L, T-L at P 1 / 3 / 16, T-P230 and T-P350 equal their frozen bases exactly (0.0) | exact |
| 6 | its accuracy moved by 0.018 between 5 and 16 passes, on one seed | grasp:resultsR06/report.md | L-none (the uncoached loop) 0.70 and 0.38, with no extended dial (+0.018) | exact (the extended dial is P 5 → 16; L-none ran one seed) |
| 7 | the fact two steps further along than after the previous pass | grasp:SPEC_R08.md | the node min(2p, d) sentences from X | exact |
| 8 | Karen has 8 plus what Seth has. Helen has 66. How many does Karen have? | grasp:resultsR08/stage0_Z2.json | Karen has 8 plus what Seth has. Helen has 66. How many does Karen have? | exact (the whole problem and its plan are the printed example train:5:d3:m0) |
| 9 | Doug has what Lucy has divided by 95. | grasp:resultsR08/stage0_Z2.json | Doug has what Lucy has divided by 95. Louis has 70 times as many as Ivan. Lucy has 47. | exact |
| 10 | That's three hops through a shuffled list | grasp:resultsR08/stage0_Z2.json | train:5:d3:m0 | exact (d3 = depth 3: Karen → Seth → Doug → Lucy) |
| 11 | Mark has what Josh has times what Seth has | grasp:resultsR08/stage0_Z2.json | Mark has what Josh has times what Seth has. | exact |
| 12 | like `divide(#2, #4)` | grasp:resultsR08/stage0_Z2.json | divide(#2, #4) | exact |
| 13 | Training used depths 1 to 8 and 3 to 6 passes | grasp:SPEC_R08.md | u ∈ {0, 1} (3–6 loops) | exact |
| 14 | 2 seeds, 256 problems per point | grasp:SPEC_R08.md | **Cells** (256 per cell; | exact |
| 15 | gets the first call right 3% of the time with 6 passes | site:posts/loops-buy-steps-not-reading/data/figures.json | "6": 0.0293 | rounded (deep16, 0.0293 → 3%) |
| 16 | and 98% with 12 | site:posts/loops-buy-steps-not-reading/data/figures.json | "12": 0.9785 | rounded (deep16, 0.9785 → 98%) |
| 17 | gets 36% at depth 16 | site:posts/loops-buy-steps-not-reading/data/figures.json | "deep16": 0.3555 | rounded (T-P350, mean of seeds 0.359 and 0.352 → 36%) |
| 18 | a plain 230M gets 23% | site:posts/loops-buy-steps-not-reading/data/figures.json | "deep16": 0.2305 | rounded (T-P230, 0.2305 → 23%) |
| 19 | at depth 16 only 13% of whole plans come out right | grasp:resultsR08/report.md | \| deep 16 \| 0.979 / 0.131 (P 16) \| | rounded (0.131 → 13%) |
| 20 | Each depth switches on at about one pass per two hops | grasp:resultsR08/report.md | deep 14 goes 0.152 → 0.986 from P 6 to 16 | derived (figures.json: depth 4 at 2–3 passes, 8 at 4–5, 12 at 6–7, 16 at 8–10) |
| 21 | at depths 14 to 19, the looped model wrote the whole plan correctly 92% of the time, against 16% for the 350M | grasp:resultsR07/report.md | **+0.763 at deep 14–19** (0.923 vs 0.159) | rounded (0.923 → 92%; 0.159 → 16%) |
| 22 | its first call follows the change in 84% to 98% of cases | grasp:resultsR08/report.md | T-L: follow 0.84–0.98, stick 0.00–0.02 at depths 2–4 and 9–11, both seeds | exact |
| 23 | It has 1,861 items | grasp:resultsR06/data_build.json | "n_items": 1861, | exact |
| 23a | and 1,415 of them are maths problems | grasp:resultsR06/data_build.json | "n_math_rule": 1415, | exact |
| 24 | We trained on 9,468 MathQA training problems whose plans are at most 3 levels deep | grasp:resultsR06/report.md | **Training pool: 9,468 MathQA-train problems with D = 1–3** | exact |
| 25 | after removing NESTFUL's own items and near-copies of them | grasp:SPEC_R08.md | 9,468 MathQA-train problems with tree depth 1–3, NESTFUL's items and near-copies removed | exact |
| 26 | That took 1,000 training steps | grasp:resultsR08/report.md | \| D-L \| 0, 1 \| 1,000 real \| | exact |
| 27 | and with coaching at one-tenth of that weight | grasp:SPEC_R08.md | looped 230M, R0.6's Part M run with **λ = 0.1** | exact |
| 28 | 1,600 steps of synthetic problems mixed in with the same 1,000 real steps | grasp:resultsR08/report.md | \| T-L \| 0, 1 \| 1,600 synthetic + 1,000 real \| | exact |
| 29 | a plain 230M and a plain 350M, with 2 seeds each | grasp:resultsR08/report.md | \| T-P350 \| 0, 1 \| same \| | exact |
| 30 | \| Plain 350M \| 14.5% \| 21.4% \| | grasp:resultsR08/report.md | \| D-P350 — R0.6 \| 0.145 \| 0.214 \| | rounded (0.1452 → 14.5%; 0.2140 → 21.4%) |
| 31 | \| Plain 230M \| 10.6% \| 19.5% \| | grasp:resultsR08/report.md | \| D-P230 — R0.6 \| 0.106 \| 0.195 \| | rounded (0.1057 → 10.6%; 0.1949 → 19.5%) |
| 32 | \| Looped 230M, no coaching ¹ \| 10.7% \| 19.3% \| | grasp:resultsR08/report.md | \| D-L-none (7) — R0.7, one seed \| 0.107 \| 0.193 \| | rounded |
| 33 | \| Looped 230M, light coaching \| 9.3% \| 19.7% \| | grasp:resultsR08/report.md | \| D-L, λ = 0.1 (8) — new \| 0.093 \| 0.197 \| | rounded |
| 34 | \| Looped 230M, full coaching \| 3.9% \| 17.0% \| | grasp:resultsR08/report.md | \| D-L-full, λ = 1 (7) — R0.6 \| 0.039 \| 0.170 \| | rounded |
| 35 | \| Plain 350M \| 13.6% \| 22.0% \| | grasp:resultsR08/report.md | \| T-P350 — new \| 0.136 \| 0.220 \| | rounded |
| 36 | \| Plain 230M \| 9.2% \| 18.2% \| | grasp:resultsR08/report.md | \| T-P230 — new \| 0.092 \| 0.182 \| | rounded |
| 37 | \| Looped 230M \| 6.9% \| 19.6% \| | grasp:resultsR08/report.md | \| **T-L** (8) — new \| **0.069** \| **0.196** \| | rounded |
| 38 | ¹ One seed. Every other row is the mean of 2 seeds. | grasp:resultsR08/report.md | R0.7's M-L-none ×1 (D-L-none) | exact |
| 39 | The 626 unsolved items are the ones no model had solved in an earlier round: 318 plans with a shape that never appears in training, and 308 that are deeper than anything in training. | grasp:SPEC_R08.md | **unsolved in R0.6**: in range with an unseen plan shape (318), or deeper (308) \| 626 \| | exact |
| 40 | it has the same sign in both seeds | grasp:resultsR08/report.md | D-P230 −0.012 (−0.018 / −0.006), **called below** | exact |
| 41 | It got 10.7% against 10.6%, on one seed | grasp:resultsR08/report.md | \| D-L-none (7) — R0.7, one seed \| 0.107 \| | rounded |
| 42 | it took whole plans from 10.6% down to 3.9% | grasp:resultsR08/report.md | \| D-L-full, λ = 1 (7) — R0.6 \| 0.039 \| | rounded |
| 43 | it wrote 96% of the plans without a combining call and 91% of those with one completely right | grasp:resultsR08/report.md | \| schedule P (max(2, ⌈d/2⌉) + 2) \| 1.000 / 0.961 \| 0.999 / 0.907 \| | rounded (item exact 0.961 for m = 0 and 0.907 for m ≥ 1, depths 2–6) |
| 44 | On NESTFUL it got 6.9% of plans right, below both plain 230Ms | grasp:resultsR08/report.md | T-L is further below both plain 230Ms (A −0.022 / −0.036) | exact |
| 45 | it was 1.4 points above the plain 230M from the same mix (19.6% against 18.2%) | grasp:resultsR08/report.md | T-L − T-P230 on B +0.014, called | exact |
| 46 | the mix had cost that plain model 1.3 points (19.5% down to 18.2%) | grasp:resultsR08/report.md | T-P230 − D-P230 −0.013, called | exact |
| 47 | On the 308 deepest plans | grasp:SPEC_R08.md | \| deeper only \| 308 \| | exact |
| 48 | got 17.3% of calls right with 4 passes | site:posts/loops-buy-steps-not-reading/data/figures.json | "per_call_deeper": 0.1727 | rounded (T-L at 4 passes) |
| 49 | and 17.4% with 14 | site:posts/loops-buy-steps-not-reading/data/figures.json | "per_call_deeper": 0.1736 | rounded (T-L at 14 passes) |
| 50 | On a fixed 608-item subset | grasp:resultsR08/report.md | R0.6's fixed 608-item subset | exact |
| 51 | 11.5% and 14.3% for the two seeds of the mixed 350M, 8.9% and 9.9% for the mixed plain 230M | grasp:resultsR08/report.md | T-P230 0.099 / 0.089 and T-P350 0.143 / 0.115; | exact |
| 52 | 5.4% and 7.7% for the mixed looped 230M | grasp:resultsR08/report.md | T-L 0.077 / 0.054 (P 4 / 8) | exact |
| 53 | on the 1,107 plans within the trained depth | grasp:SPEC_R08.md | \| in range (tree depth ≤ 3) \| 1,107 \| | exact |
| 54 | the plain 350M gets 36% of calls right when they use no earlier result | site:posts/loops-buy-steps-not-reading/data/figures.json | "0": 0.3628 | rounded (D-P350, in range) |
| 55 | 40% when they use one | site:posts/loops-buy-steps-not-reading/data/figures.json | "1": 0.4049 | rounded (D-P350, in range) |
| 56 | and 64% when they combine two | site:posts/loops-buy-steps-not-reading/data/figures.json | "2": 0.6447 | rounded (D-P350, in range) |
| 57 | 32%, 38% and 60% | site:posts/loops-buy-steps-not-reading/data/figures.json | "0": 0.3238 | rounded (D-P230, in range; with 0.3799 and 0.6025) |
| 58 | names the right function for 55% of the calls that use no earlier result | site:posts/loops-buy-steps-not-reading/data/figures.json | "0": 0.552 | rounded (T-P350, in range, function right) |
| 59 | and for 69% of the calls that combine two | site:posts/loops-buy-steps-not-reading/data/figures.json | "2": 0.6896 | rounded (T-P350, in range, function right) |
| 60 | the first mistake is a function name in 65–69% of cases, for every model we trained | grasp:resultsR08/report.md | the function is the first wrong token in 65–69% of wrong items for every arm | exact |
| 61 | Only 508 of NESTFUL's 1,415 plans (36%) | grasp:resultsR08/report.md | **Coverage: 508 / 1,415 = 35.9% of NESTFUL's plans fit the grammar** | rounded (35.9% → 36%) |
| 62 | In 698 real plans it comes second somewhere | grasp:resultsR08/report.md | a reference in second position 698 | exact |
| 63 | Its accuracy falls from 96% at depth 4 | grasp:resultsR08/report.md | \| 4 \| 1.000 / 0.949 \| 0.998 / 0.962 \| | rounded (after combine 0.962 → 96%) |
| 64 | to 51% at depth 16 | grasp:resultsR08/report.md | \| deep 16 \| 0.979 / 0.131 (P 16) \| – / 0.506 \| | rounded (after combine 0.506 → 51%) |
| 65 | caps whole plans on long trees at 13% right at depth 16 | grasp:resultsR08/report.md | which caps whole-plan exact on long trees | exact (0.131 → 13%, row above) |
| 66 | NESTFUL's other 446 items are untested | grasp:resultsR06/data_build.json | "n_items": 1861, | derived (1,861 − 1,415 = 446, rows 23 and 23a) |
| 67 | The best gets 14.5% of plans right | grasp:resultsR08/report.md | \| D-P350 — R0.6 \| 0.145 \| | rounded |
| 68 | 1,000 training steps with rank-32 LoRA on 9,468 problems | grasp:SPEC_R08.md | LoRA rank 32 on all layers | exact |
| 69 | It used 1.67× the 350M's training compute on real problems and 1.87× in the mix | grasp:resultsR08/report.md | T-L uses 1.87× the 350M's training compute in Part T, and D-L 1.67× in Part D | exact |
| 70 | first call at depth 16: 98% against 36% | site:posts/loops-buy-steps-not-reading/data/figures.json | "16": 0.9785 | rounded (deep16 at 16 passes; the 350M is the row above) |
| 71 | looped 9.3% · plain 10.6% · 350M 14.5% | grasp:resultsR08/report.md | \| D-L, λ = 0.1 (8) — new \| 0.093 \| | rounded (with the D-P230 and D-P350 rows) |
| 72 | learned at 96% and 91% · no gain on real plans | grasp:resultsR08/report.md | \| schedule P (max(2, ⌈d/2⌉) + 2) \| 1.000 / 0.961 \| 0.999 / 0.907 \| | rounded |
| 73 | three task versions, 2 seeds each | grasp:resultsR07/report.md | NL-L ×2 (STEP 2), NL-P350 ×2 | exact (R0.6: `resultsR06/report.md`, S L-back ×2; R0.8: T-L seeds 0, 1) |
| 74 | NESTFUL](https://arxiv.org/abs/2409.03797) is IBM's benchmark of nested tool calls | web:https://arxiv.org/abs/2409.03797 | v3 abstract: sequences where the output of one API call is passed as input to a subsequent call; dataset released at github.com/IBM/NESTFUL | exact |
| 75 | maths problems built from [MathQA](https://arxiv.org/abs/1905.13319) word problems | web:https://arxiv.org/abs/2409.03797 | v3: the datasets are based on MathQA (Amini et al.); Figure 3 shows a sample tool specification from MathQA | exact |
| 76 | Models pretrained with a loop, at 1.4B and 2.6B parameters, come out ahead of non-looped models from other families on NESTFUL | web:https://arxiv.org/abs/2608.18171 | Table 2, NESTful win rate after fine-tuning: Ouro-1.4B 0.191, Ouro-2.6B 0.371; Qwen3-1.7B 0.000, Qwen3-4B 0.063, Llama-3.2-3B 0.095 | exact |
| 77 | accuracy rises with more passes. A retrofitted 1B model stays far weaker there | web:https://arxiv.org/abs/2608.18171 | Figure 3: win rate rises with recurrent depth on a 500-example subset; the retrofitted Llama-3.2-1B stays under about 6% | exact |
| 78 | The paper doesn't split NESTFUL into its maths and coding halves | web:https://arxiv.org/abs/2608.18171 | no breakdown by domain is reported; the paper notes the 1,861 instances span both | exact |
| 79 | Retrofits a 0.5B model with supervision on every loop | web:https://arxiv.org/abs/2608.11233 | abstract: Qwen2.5-0.5B-Instruct; per-loop intermediate supervision; the operation extends to about 1.5 times its supervised depth; zero-shot transfer to verbal renderings was minimal | exact |
| 80 | A 3.5B model pretrained with a repeating block | web:https://arxiv.org/abs/2502.05171 | abstract: a proof-of-concept model at 3.5 billion parameters that iterates a recurrent block and improves with more test-time compute | exact |
| 81 | the same three-part split we use | web:https://arxiv.org/abs/2511.07384 | Figure 1: early layers form the prelude, a core block recurs, later layers form the coda | exact |
| 82 | Looped models with step-dependent supervision generalize to longer inputs than they trained on | web:https://arxiv.org/abs/2409.15647 | abstract and §4: looped Transformers with an adaptive number of steps improve length generalization; the output is supervised in a step-dependent way | exact |
