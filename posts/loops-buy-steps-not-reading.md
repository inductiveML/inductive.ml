---
pageTitle: "Loops Buy Steps, Not Reading: A Null Result · Inductive ML"
shareTitle: "Loops Buy Steps, Not Reading: A Null on Real Tool Calls"
description: "A loop added to a 230M model follows chains twice as long as it trained on. On a real tool-calling benchmark it bought nothing, and a short check shows why."
date: 2026-12-01
---

We added a loop to a small language model, so it can run its middle layers several times before it answers. On planning problems we wrote ourselves, the loop works like a dial. A 230M-parameter model trained on chains up to 8 steps long finds its way down chains of 16 when we give it more passes, and a 350M model trained on the same problems does not. On NESTFUL, a real benchmark of nested tool calls, the same loop bought nothing. The looped 230M was no better than the plain 230M, and the 350M stayed ahead. A short check on saved outputs shows why: on that benchmark the hard part is reading the problem, not chaining steps. We ran that check last, and we should have run it first.

## The question

In our runs a 350M model writes better tool-call plans than a 230M model, as you'd expect from its size. We wanted to know whether the smaller one can close the gap by computing for longer instead of being bigger. The concrete test: can [LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M-Base) with a loop beat [LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M-Base) on a real benchmark where the output of one tool call feeds the next?

## The loop

LFM2.5-230M has 14 layers. We run the first 4 once, the middle 5 as many times as we like, and the last 5 once. Each run of the middle layers is a pass. A small learned gate feeds the result of one pass into the next. The gate starts at zero, so before any training the looped model's outputs equal the original model's, however many passes it takes. All training uses LoRA adapters: small extra weights added on top of the model, so the original weights never change.

<figure>
<svg viewBox="0 0 400 240" width="100%" style="max-width:480px;height:auto;color:inherit" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="The first 4 layers run once, the middle 5 layers repeat for as many passes as we like, and the last 5 layers run once. During training only, a readout after each pass names the next fact on the chain.">
<g fill="none" stroke="currentColor" stroke-opacity="0.6" stroke-width="1.5">
<rect x="6" y="92" width="112" height="52" rx="4"/>
<rect x="282" y="92" width="112" height="52" rx="4"/>
<path d="M118 118 H136"/>
<path d="M130 112 L137 118 L130 124"/>
<path d="M260 118 H278"/>
<path d="M272 112 L279 118 L272 124"/>
</g>
<rect x="140" y="92" width="120" height="52" rx="4" fill="#b8381f" fill-opacity="0.08" stroke="#b8381f" stroke-width="2"/>
<g fill="none" stroke="#b8381f" stroke-width="2">
<path d="M236 92 C 236 52, 164 52, 164 86"/>
<path d="M158 80 L164 88 L170 80"/>
<path d="M200 144 V176"/>
<path d="M194 170 L200 177 L206 170"/>
</g>
<rect x="70" y="180" width="260" height="50" rx="4" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1.5" stroke-dasharray="6 5"/>
<g fill="currentColor" font-family="Archivo, system-ui, sans-serif" text-anchor="middle">
<text x="200" y="36" font-size="14">repeat for as many passes as we like</text>
<g font-size="14">
<text x="62" y="114">first 4 layers</text>
<text x="200" y="114">middle 5 layers</text>
<text x="338" y="114">last 5 layers</text>
</g>
<g font-size="13" opacity="0.75">
<text x="62" y="133">run once</text>
<text x="200" y="133">one pass per run</text>
<text x="338" y="133">run once</text>
</g>
<text x="200" y="201" font-size="14">coaching, in training only</text>
<text x="200" y="220" font-size="13" opacity="0.75">after each pass, name the next fact</text>
</g>
</svg>
<figcaption>The retrofit. Only the middle layers repeat. The coaching readout is used in training and never to produce the answer.</figcaption>
</figure>

A loop by itself wasn't enough. In an earlier round, a loop trained only on the final answer did not improve with extra passes: its accuracy moved by 0.018 between 5 and 16 passes, on one seed. (A seed sets a run's starting randomness, so one seed means one run.) What made the difference we call coaching. During training, after each pass, a small readout must name the point the model should have reached by then. On a chain of facts, that is the fact two steps further along than after the previous pass. The readout is never used to produce the answer. It gives every pass a job.

## Where the loop works

The task is planning from sentences. A problem is a shuffled list of sentences that define quantities from one another, and a question about one of them. Here is a real training example:

> Daniel has what Helen has divided by 24. Raj has 83. Ivan has half as many as Molly. Seth has 64 more than Doug. Dorothy has 19 plus what Daniel has. Molly has what Sara has divided by 35. Jacob has 96 times what Chris has. Doug has what Lucy has divided by 95. Louis has 70 times as many as Ivan. Lucy has 47. Hans has what Karen has divided by 13. Chris has a quarter as many as Dorothy. Sara has 22 times what Raj has. Karen has 8 plus what Seth has. Helen has 66. How many does Karen have?

The model also gets a list of tools, and has to write the plan as tool calls:

```text
divide(47, 95)
add(#1, 64)
add(#2, 8)
END
```

`#1` means the result of the first call. To write that first call, the model has to find where Karen's chain ends. Karen is defined from Seth, Seth from Doug, Doug from Lucy, and Lucy has 47. That's three hops through a shuffled list, and nothing the model has written so far helps, because the plan contains no names. We call the number of hops the depth. Some sentences combine two quantities ("Mark has what Josh has times what Seth has"), which gives a call on two earlier results, like `divide(#2, #4)`. The call format is the one NESTFUL uses, on purpose.

Training used depths 1 to 8 and 3 to 6 passes. Then we tested deeper chains, with more passes than the model had ever trained with.

<figure>
<!-- fig-dial:start (generated by posts/loops-buy-steps-not-reading/make_figures.ts) -->
<svg viewBox="0 0 400 322" width="100%" style="max-width:480px;height:auto;color:inherit" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="First call right against the number of passes, for the looped 230M. Depth 4 is right from 2 to 3 passes, depth 8 from 4 to 5, depth 12 from 6 to 7. Depth 16: 3% at 6 passes, 79% at 8, 98% at 12. The plain 350M gets 36% at depth 16.">
<g fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">
<text x="40" y="16">Looped 230M, chain depth</text>
<text x="240" y="16">4</text>
<text x="284" y="16">8</text>
<text x="328" y="16">12</text>
<text x="372" y="16">16</text>
<text x="66" y="38">Plain 350M at depth 16</text>
</g>
<path d="M220 12 H236" stroke="#d99483" stroke-width="2" stroke-linecap="round"/>
<path d="M264 12 H280" stroke="#c96a53" stroke-width="2" stroke-linecap="round"/>
<path d="M308 12 H324" stroke="#b8381f" stroke-width="2" stroke-linecap="round"/>
<path d="M352 12 H368" stroke="#7f2412" stroke-width="2" stroke-linecap="round"/>
<path d="M40 34 H60" stroke="currentColor" stroke-opacity="0.55" stroke-width="2" stroke-linecap="round"/>
<rect x="86.1" y="62" width="69.2" height="202" fill="currentColor" fill-opacity="0.06"/>
<g stroke="currentColor" stroke-opacity="0.15" stroke-width="1">
<path d="M40 264.0 H386"/>
<path d="M40 163.0 H386"/>
<path d="M40 62.0 H386"/>
</g>
<path d="M40 264 H386" stroke="currentColor" stroke-opacity="0.6" stroke-width="1"/>
<g fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="12" opacity="0.75">
<text x="34" y="268.0" text-anchor="end">0%</text>
<text x="34" y="167.0" text-anchor="end">50%</text>
<text x="34" y="66.0" text-anchor="end">100%</text>
<text x="40.0" y="280" text-anchor="middle">1</text>
<text x="109.2" y="280" text-anchor="middle">4</text>
<text x="201.5" y="280" text-anchor="middle">8</text>
<text x="293.7" y="280" text-anchor="middle">12</text>
<text x="386.0" y="280" text-anchor="middle">16</text>
<text x="386" y="314" text-anchor="end">passes through the loop →</text>
<text x="120.7" y="314" text-anchor="middle">trained with 3–6</text>
</g>
<path d="M86.1 290 V296 H155.3 V290" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1"/>
<path d="M40 192.2 H386" stroke="currentColor" stroke-opacity="0.55" stroke-width="2"><title>Plain 350M, depth 16: 36%</title></path>
<path d="M40.0 257.3 L63.1 80.9 L86.1 63.2 L109.2 62.0 L132.3 62.0 L155.3 62.0 L178.4 62.0 L201.5 62.0 L247.6 62.0 L293.7 62.0 L339.9 62.0 L386.0 62.0" fill="none" stroke="#d99483" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><title>Depth 4, first call right by passes. 1: 3%, 2: 91%, 3: 99%, 4: 100%, 5: 100%, 6: 100%, 7: 100%, 8: 100%, 10: 100%, 12: 100%, 14: 100%, 16: 100%</title></path>
<path d="M40.0 262.0 L63.1 260.4 L86.1 226.9 L109.2 72.6 L132.3 62.8 L155.3 62.8 L178.4 63.2 L201.5 63.2 L247.6 63.2 L293.7 63.2 L339.9 63.2 L386.0 63.2" fill="none" stroke="#c96a53" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><title>Depth 8, first call right by passes. 1: 1%, 2: 2%, 3: 18%, 4: 95%, 5: 100%, 6: 100%, 7: 99%, 8: 99%, 10: 99%, 12: 99%, 14: 99%, 16: 99%</title></path>
<path d="M40.0 262.8 L63.1 260.4 L86.1 260.4 L109.2 259.3 L132.3 224.1 L155.3 86.5 L178.4 63.6 L201.5 63.6 L247.6 62.8 L293.7 63.2 L339.9 63.2 L386.0 64.4" fill="none" stroke="#b8381f" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><title>Depth 12, first call right by passes. 1: 1%, 2: 2%, 3: 2%, 4: 2%, 5: 20%, 6: 88%, 7: 99%, 8: 99%, 10: 100%, 12: 99%, 14: 99%, 16: 99%</title></path>
<path d="M40.0 262.8 L63.1 261.6 L86.1 262.0 L109.2 259.3 L132.3 258.9 L155.3 258.1 L178.4 226.5 L201.5 103.4 L247.6 65.9 L293.7 66.3 L339.9 66.3 L386.0 66.3" fill="none" stroke="#7f2412" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><title>Depth 16, first call right by passes. 1: 1%, 2: 1%, 3: 1%, 4: 2%, 5: 3%, 6: 3%, 7: 19%, 8: 79%, 10: 98%, 12: 98%, 14: 98%, 16: 98%</title></path>
<g fill="#7f2412" stroke="#f3eee4" stroke-width="2">
<circle cx="40.0" cy="262.8" r="4"><title>Depth 16, 1 passes: 0.6%</title></circle>
<circle cx="63.1" cy="261.6" r="4"><title>Depth 16, 2 passes: 1.2%</title></circle>
<circle cx="86.1" cy="262.0" r="4"><title>Depth 16, 3 passes: 1.0%</title></circle>
<circle cx="109.2" cy="259.3" r="4"><title>Depth 16, 4 passes: 2.3%</title></circle>
<circle cx="132.3" cy="258.9" r="4"><title>Depth 16, 5 passes: 2.5%</title></circle>
<circle cx="155.3" cy="258.1" r="4"><title>Depth 16, 6 passes: 2.9%</title></circle>
<circle cx="178.4" cy="226.5" r="4"><title>Depth 16, 7 passes: 18.6%</title></circle>
<circle cx="201.5" cy="103.4" r="4"><title>Depth 16, 8 passes: 79.5%</title></circle>
<circle cx="247.6" cy="65.9" r="4"><title>Depth 16, 10 passes: 98.0%</title></circle>
<circle cx="293.7" cy="66.3" r="4"><title>Depth 16, 12 passes: 97.9%</title></circle>
<circle cx="339.9" cy="66.3" r="4"><title>Depth 16, 14 passes: 97.9%</title></circle>
<circle cx="386.0" cy="66.3" r="4"><title>Depth 16, 16 passes: 97.9%</title></circle>
</g>
<g fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">
<text x="152.3" y="249.1" text-anchor="end">3%</text>
<text x="293.7" y="88.3" text-anchor="middle">98%</text>
<text x="386" y="210.2" text-anchor="end">36%</text>
</g>
</svg>
<!-- fig-dial:end -->
<figcaption>How often the first call is right, against the number of passes. 2 seeds, 256 problems per point. The model trained on depths 1–8 with 3–6 passes.</figcaption>
</figure>

At depth 16 the looped model gets the first call right 3% of the time with 6 passes and 98% with 12. Each depth switches on at about one pass per two hops, which is the pace the coaching set. The plain 350M, trained on the same problems for the same number of steps, gets 36% at depth 16, and a plain 230M gets 23%. The first call is the deep decision. The rest of a long plan is weaker in this version of the task: at depth 16 only 13% of whole plans come out right, for a reason listed under what we got wrong.

This held in three versions of the task: chains of symbols, chains of English sentences with names in the plan, and this one. In the sentence version, at depths 14 to 19, the looped model wrote the whole plan correctly 92% of the time, against 16% for the 350M. The loop isn't recalling an answer either. When we rewire one sentence so that the chain ends somewhere else, its first call follows the change in 84% to 98% of cases.

So the dial is real. The loop also had every advantage we could give it, including more training compute than the plain models. That matters for the next part.

## The real benchmark

[NESTFUL](https://arxiv.org/abs/2409.03797) is IBM's benchmark of nested tool calls: plans where the output of one call is an argument of a later one. It has 1,861 items, and 1,415 of them are maths problems built from [MathQA](https://arxiv.org/abs/1905.13319) word problems. Each item gives a problem and a list of tools, and the answer is a plan in the format above. Here's a made-up example to show the shape:

> A jacket costs 800 after a 20% discount. What was its price before the discount?

```text
divide(20, 100)
subtract(1, #1)
divide(800, #2)
END
```

Unlike our chains, nothing in the problem says which function to use or in what order. The model has to work that out from the wording.

We trained on 9,468 MathQA training problems whose plans are at most 3 levels deep, after removing NESTFUL's own items and near-copies of them. That took 1,000 training steps. A plan counts as right only if the model writes every call exactly as the reference has it.

We tried two routes.

**Directly.** Train the looped 230M on the real problems. On our chains, coaching names the next fact along the chain. A word problem has no chain written out, so here the coaching target after each pass was the function of a call one step further into the plan's tree. We ran it with no coaching, with coaching weighted as heavily as the answer, and with coaching at one-tenth of that weight.

**By transfer.** Train on the synthetic plans and the real problems together: 1,600 steps of synthetic problems mixed in with the same 1,000 real steps. We did this for the looped 230M, a plain 230M and a plain 350M, with 2 seeds each.

## What happened

<figure>
<!-- fig-nestful:start (generated by posts/loops-buy-steps-not-reading/make_figures.ts) -->
<svg viewBox="0 0 400 340" width="100%" style="max-width:480px;height:auto;color:inherit" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Whole plans right on NESTFUL's maths items. Real problems only: Plain 350M 14.5%, Plain 230M 10.6%, Looped, no coaching 10.7%, Looped, light coaching 9.3%, Looped, full coaching 3.9%. Synthetic plans mixed in: Plain 350M 13.6%, Plain 230M 9.2%, Looped 230M 6.9%.">
<rect x="8" y="6" width="13" height="13" rx="2" fill="currentColor" fill-opacity="0.55"/>
<rect x="92" y="6" width="13" height="13" rx="2" fill="#b8381f"/>
<g fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13"><text x="27" y="17">plain</text><text x="111" y="17">looped 230M</text></g>
<g stroke="currentColor" stroke-opacity="0.15" stroke-width="1">
<path d="M224.3 34 V286"/>
<path d="M280.5 34 V286"/>
<path d="M336.8 34 V286"/>
</g>
<text x="8" y="49" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13" font-weight="600">Real problems only</text>
<path d="M168 63 H327.4 Q331.4 63 331.4 67 V73 Q331.4 77 327.4 77 H168 Z" fill="currentColor" fill-opacity="0.55"><title>Real problems only. Plain 350M: 14.5%</title></path>
<text x="20" y="74" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Plain 350M</text>
<text x="337.4" y="74" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">14.5%</text>
<path d="M168 87 H282.9 Q286.9 87 286.9 91 V97 Q286.9 101 282.9 101 H168 Z" fill="currentColor" fill-opacity="0.55"><title>Real problems only. Plain 230M: 10.6%</title></path>
<text x="20" y="98" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Plain 230M</text>
<text x="292.9" y="98" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">10.6%</text>
<path d="M168 111 H284.8 Q288.8 111 288.8 115 V121 Q288.8 125 284.8 125 H168 Z" fill="#b8381f"><title>Real problems only. Looped, no coaching ¹: 10.7%</title></path>
<text x="20" y="122" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Looped, no coaching ¹</text>
<text x="294.8" y="122" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">10.7%</text>
<path d="M168 135 H269.0 Q273.0 135 273.0 139 V145 Q273.0 149 269.0 149 H168 Z" fill="#b8381f"><title>Real problems only. Looped, light coaching: 9.3%</title></path>
<text x="20" y="146" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Looped, light coaching</text>
<text x="279.0" y="146" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">9.3%</text>
<path d="M168 159 H207.3 Q211.3 159 211.3 163 V169 Q211.3 173 207.3 173 H168 Z" fill="#b8381f"><title>Real problems only. Looped, full coaching: 3.9%</title></path>
<text x="20" y="170" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Looped, full coaching</text>
<text x="217.3" y="170" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">3.9%</text>
<text x="8" y="201" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13" font-weight="600">Synthetic plans mixed in</text>
<path d="M168 215 H317.0 Q321.0 215 321.0 219 V225 Q321.0 229 317.0 229 H168 Z" fill="currentColor" fill-opacity="0.55"><title>Synthetic plans mixed in. Plain 350M: 13.6%</title></path>
<text x="20" y="226" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Plain 350M</text>
<text x="327.0" y="226" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">13.6%</text>
<path d="M168 239 H266.9 Q270.9 239 270.9 243 V249 Q270.9 253 266.9 253 H168 Z" fill="currentColor" fill-opacity="0.55"><title>Synthetic plans mixed in. Plain 230M: 9.2%</title></path>
<text x="20" y="250" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Plain 230M</text>
<text x="276.9" y="250" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">9.2%</text>
<path d="M168 263 H242.0 Q246.0 263 246.0 267 V273 Q246.0 277 242.0 277 H168 Z" fill="#b8381f"><title>Synthetic plans mixed in. Looped 230M: 6.9%</title></path>
<text x="20" y="274" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Looped 230M</text>
<text x="252.0" y="274" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">6.9%</text>
<path d="M168 34 V286" stroke="currentColor" stroke-opacity="0.6" stroke-width="1"/>
<g fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="12" opacity="0.75">
<text x="168.0" y="302" text-anchor="middle">0%</text>
<text x="224.3" y="302" text-anchor="middle">5%</text>
<text x="280.5" y="302" text-anchor="middle">10%</text>
<text x="336.8" y="302" text-anchor="middle">15%</text>
<text x="168" y="320">whole plans right →</text>
<text x="8" y="336">¹ one seed; the other bars are the mean of 2</text>
</g>
</svg>
<!-- fig-nestful:end -->
<figcaption>Whole plans right on NESTFUL's 1,415 maths items. Looped models use the number of passes that did best on separate held-out problems.</figcaption>
</figure>

| Model | Whole plans right, all 1,415 items | Calls right, the 626 unsolved items |
|---|---|---|
| **Real problems only** | | |
| Plain 350M | 14.5% | 21.4% |
| Plain 230M | 10.6% | 19.5% |
| Looped 230M, no coaching ¹ | 10.7% | 19.3% |
| Looped 230M, light coaching | 9.3% | 19.7% |
| Looped 230M, full coaching | 3.9% | 17.0% |
| **Synthetic plans mixed in** | | |
| Plain 350M | 13.6% | 22.0% |
| Plain 230M | 9.2% | 18.2% |
| Looped 230M | 6.9% | 19.6% |

¹ One seed. Every other row is the mean of 2 seeds.

The 626 unsolved items are the ones no model had solved in an earlier round: 318 plans with a shape that never appears in training, and 308 that are deeper than anything in training. Whole-plan accuracy is about zero on them for every model, so there we count single calls instead.

- **The loop did not help.** With light coaching the looped 230M got 9.3% of plans right, against 10.6% for the plain 230M trained on the same batches. The gap is small, but it has the same sign in both seeds.
- **Without coaching, the loop behaves like a plain model.** It got 10.7% against 10.6%, on one seed.
- **Coaching cost accuracy here.** At full weight it took whole plans from 10.6% down to 3.9%. At one-tenth of the weight it was still below no coaching at all.
- **The synthetic skill did not carry over.** In the mixed runs the looped model learned the synthetic plans well. At the depths real plans have, it wrote 96% of the plans without a combining call and 91% of those with one completely right. On NESTFUL it got 6.9% of plans right, below both plain 230Ms. On the unsolved items it was 1.4 points above the plain 230M from the same mix (19.6% against 18.2%). But the mix had cost that plain model 1.3 points (19.5% down to 18.2%). So the loop gave back what the synthetic steps took, and no more.
- **More passes changed nothing.** On the 308 deepest plans, the mixed looped model got 17.3% of calls right with 4 passes and 17.4% with 14.
- **No 230M came near the 350M** on either measure.

NESTFUL's own scorer runs the calls and checks the result. On a fixed 608-item subset it gave the same order: 11.5% and 14.3% for the two seeds of the mixed 350M, 8.9% and 9.9% for the mixed plain 230M, and 5.4% and 7.7% for the mixed looped 230M.

## Why: the benchmark asks for reading, not steps

After all of that, we split every call in NESTFUL's reference plans by what it depends on. Some calls use only numbers from the problem. Some use one earlier result. Some combine two earlier results. If chaining were the hard part, the calls that sit on top of earlier results should be the ones the models get wrong.

<figure>
<!-- fig-dependency:start (generated by posts/loops-buy-steps-not-reading/make_figures.ts) -->
<svg viewBox="0 0 400 300" width="100%" style="max-width:480px;height:auto;color:inherit" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Calls written exactly right, by what the call depends on. Plain 350M: 36% when a call uses no earlier result, 40% when a call uses one earlier result, 64% when a call combines two earlier results. Plain 230M: 32% when a call uses no earlier result, 38% when a call uses one earlier result, 60% when a call combines two earlier results.">
<rect x="44" y="8" width="13" height="13" rx="2" fill="currentColor" fill-opacity="0.85"/>
<text x="63" y="19" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Plain 350M</text>
<rect x="162" y="8" width="13" height="13" rx="2" fill="currentColor" fill-opacity="0.45"/>
<text x="181" y="19" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">Plain 230M</text>
<g stroke="currentColor" stroke-opacity="0.15" stroke-width="1">
<path d="M44 176.0 H388"/>
<path d="M44 110.0 H388"/>
<path d="M44 44.0 H388"/>
</g>
<path d="M44 242 H388" stroke="currentColor" stroke-opacity="0.6" stroke-width="1"/>
<g fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="12" opacity="0.75">
<text x="38" y="246.0" text-anchor="end">0%</text>
<text x="38" y="180.0" text-anchor="end">25%</text>
<text x="38" y="114.0" text-anchor="end">50%</text>
<text x="38" y="48.0" text-anchor="end">75%</text>
</g>
<path d="M76.3 242 V150.2 Q76.3 146.2 80.3 146.2 H96.3 Q100.3 146.2 100.3 150.2 V242 Z" fill="currentColor" fill-opacity="0.85"><title>Plain 350M, a call that uses no earlier result: 36.3% of 1,819 calls</title></path>
<text x="96.3" y="140.2" text-anchor="end" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">36%</text>
<path d="M102.3 242 V160.5 Q102.3 156.5 106.3 156.5 H122.3 Q126.3 156.5 126.3 160.5 V242 Z" fill="currentColor" fill-opacity="0.45"><title>Plain 230M, a call that uses no earlier result: 32.4% of 1,819 calls</title></path>
<text x="106.3" y="150.5" text-anchor="start" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">32%</text>
<text x="101.3" y="260" text-anchor="middle" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">uses no</text>
<text x="101.3" y="276" text-anchor="middle" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">earlier result</text>
<path d="M191.0 242 V139.1 Q191.0 135.1 195.0 135.1 H211.0 Q215.0 135.1 215.0 139.1 V242 Z" fill="currentColor" fill-opacity="0.85"><title>Plain 350M, a call that uses one earlier result: 40.5% of 1,624 calls</title></path>
<text x="211.0" y="129.1" text-anchor="end" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">40%</text>
<path d="M217.0 242 V145.7 Q217.0 141.7 221.0 141.7 H237.0 Q241.0 141.7 241.0 145.7 V242 Z" fill="currentColor" fill-opacity="0.45"><title>Plain 230M, a call that uses one earlier result: 38.0% of 1,624 calls</title></path>
<text x="221.0" y="135.7" text-anchor="start" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">38%</text>
<text x="216.0" y="260" text-anchor="middle" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">uses one</text>
<text x="216.0" y="276" text-anchor="middle" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">earlier result</text>
<path d="M305.7 242 V75.8 Q305.7 71.8 309.7 71.8 H325.7 Q329.7 71.8 329.7 75.8 V242 Z" fill="currentColor" fill-opacity="0.85"><title>Plain 350M, a call that combines two earlier results: 64.5% of 712 calls</title></path>
<text x="325.7" y="65.8" text-anchor="end" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">64%</text>
<path d="M331.7 242 V86.9 Q331.7 82.9 335.7 82.9 H351.7 Q355.7 82.9 355.7 86.9 V242 Z" fill="currentColor" fill-opacity="0.45"><title>Plain 230M, a call that combines two earlier results: 60.3% of 712 calls</title></path>
<text x="335.7" y="76.9" text-anchor="start" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">60%</text>
<text x="330.7" y="260" text-anchor="middle" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">combines two</text>
<text x="330.7" y="276" text-anchor="middle" fill="currentColor" font-family="Archivo, system-ui, sans-serif" font-size="13">earlier results</text>
</svg>
<!-- fig-dependency:end -->
<figcaption>Calls written exactly right, by how many earlier results the call uses. Plain models trained on real problems only, 2 seeds, on the 1,107 plans within the trained depth.</figcaption>
</figure>

It is the other way round. On plans within the trained depth, the plain 350M gets 36% of calls right when they use no earlier result, 40% when they use one, and 64% when they combine two. The plain 230M follows the same pattern a few points lower: 32%, 38% and 60%.

The hardest calls are the ones with nothing to chain from. They need the model to pick the right function and the right numbers out of a word problem. Picking the function is a large part of it. The mixed 350M names the right function for 55% of the calls that use no earlier result and for 69% of the calls that combine two. And when a plan fails, the first mistake is a function name in 65–69% of cases, for every model we trained.

So the 350M is ahead because it reads word problems better, starting with the very first call. A loop gives a model more steps over what it already understands. It doesn't make it understand more. That fits the rest of the results. The loop without coaching matches the plain model, more passes change nothing, and a skill for following chains that are written out has nothing to hold on to when the problem doesn't write the chain out.

The check is a few lines over saved outputs, and it needs only a plain model. If we'd run it on the plain 230M before training any loop, it would have told us that this half of NESTFUL was the wrong place to look for a gain from extra steps.

<figure>
<svg viewBox="0 0 400 364" width="100%" style="max-width:480px;height:auto;color:inherit" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Held: the dial on written-out chains, in three task versions; a lead over the 350M on those chains, first call at depth 16 right 98% against 36%. Didn't hold: a gain on NESTFUL's maths half, looped 9.3%, plain 10.6%, 350M 14.5%; transfer from synthetic plans, learned at 96% and 91% with no gain on real plans.">
<rect x="4" y="4" width="392" height="170" rx="6" fill="#b8381f" fill-opacity="0.08" stroke="#b8381f" stroke-width="2"/>
<rect x="4" y="190" width="392" height="170" rx="6" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1.5" stroke-dasharray="6 5"/>
<g font-family="Archivo, system-ui, sans-serif" fill="currentColor">
<text x="22" y="36" font-size="18" font-weight="600">Held</text>
<text x="22" y="222" font-size="18" font-weight="600">Didn't hold</text>
<g font-size="15">
<text x="22" y="70">The dial on written-out chains</text>
<text x="22" y="92" opacity="0.75">three task versions, 2 seeds each</text>
<text x="22" y="128">A lead over the 350M on those chains</text>
<text x="22" y="150" opacity="0.75">first call at depth 16: 98% against 36%</text>
<text x="22" y="256">A gain on NESTFUL's maths half</text>
<text x="22" y="278" opacity="0.75">looped 9.3% · plain 10.6% · 350M 14.5%</text>
<text x="22" y="314">Transfer from synthetic plans</text>
<text x="22" y="336" opacity="0.75">learned at 96% and 91% · no gain on real plans</text>
</g>
</g>
</svg>
<figcaption>What held up, and what did not.</figcaption>
</figure>

## What we got wrong

- **We checked the benchmark last.** The check above costs minutes. We ran it after the training runs, not before.
- **Coaching was far too heavy at first.** Our first real-data run weighted coaching as much as the answer, which is the 3.9% row in the table.
- **The bridge task covered too little.** Only 508 of NESTFUL's 1,415 plans (36%) have a shape our synthetic problems can produce. The biggest miss is that our calls always put the earlier result first, as in `add(#1, 64)`. In 698 real plans it comes second somewhere, as in `subtract(1, #1)` above. We don't think this decides the result, since the errors are in choosing functions, but a closer bridge is possible.
- **Our first chain task couldn't be learned.** It taught nothing to any model, looped or not, because it had too few one-step examples to start from. Raising their share fixed it.
- **One loose end on the chains.** The call that comes after a combining call isn't coached. Its accuracy falls from 96% at depth 4 to 51% at depth 16, and that caps whole plans on long trees at 13% right at depth 16.

## Limits

- **One half of one benchmark.** NESTFUL's other 446 items are untested.
- **Every model is weak here.** The best gets 14.5% of plans right. This is 1,000 training steps with rank-32 LoRA on 9,468 problems, and in that setting models mostly recall plan shapes they have seen.
- **Small models only.** This is 230M against 350M. We don't know how it looks at larger sizes.
- **Exact match is strict.** Our main score needs the whole plan to match exactly. NESTFUL's own scorer is more forgiving, and we ran it only on a subset.
- **The loop without coaching is one seed.**
- **This tests one bridge.** The transfer result is about our synthetic task, not about synthetic data in general.
- **The loop had more compute and still lost.** It used 1.67× the 350M's training compute on real problems and 1.87× in the mix.

## What we'd test next

We don't know the answers to these yet:

- Does the same check find a real tool benchmark where accuracy falls as calls depend on more earlier steps? That is where a loop should pay.
- Is NESTFUL's other half limited by reading too?
- Is there a coaching target for real problems that helps instead of costing?

## Related work

- [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](https://arxiv.org/abs/2511.07384) (McLeish et al.). Converts pretrained models into looped ones with the same three-part split we use: layers that run once, a block that repeats, and layers that run once.
- [Looped Language Models Improve Compositional Tool Calling](https://arxiv.org/abs/2608.18171) (Popescu et al.). The closest work to our question. Models pretrained with a loop, at 1.4B and 2.6B parameters, come out ahead of non-looped models from other families on NESTFUL, and accuracy rises with more passes. A retrofitted 1B model stays far weaker there. The paper doesn't split NESTFUL into its maths and coding halves. Our models are much smaller, and we looked only at the maths half.
- [Retrofitting Recurrent Depth into a Pretrained Language Model](https://arxiv.org/abs/2608.11233) (Shapiro). Retrofits a 0.5B model with supervision on every loop, finds that it keeps stepping past the trained depth, and reports almost no transfer to worded versions of its task without more training. Close to ours in method and in the shape of the result.
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171) (Geiping et al.). A 3.5B model pretrained with a repeating block, which improves with more passes at test time.
- [Looped Transformers for Length Generalization](https://arxiv.org/abs/2409.15647) (Fan et al.). Looped models with step-dependent supervision generalize to longer inputs than they trained on.
- [NESTFUL](https://arxiv.org/abs/2409.03797) (Basu et al.) and [MathQA](https://arxiv.org/abs/1905.13319) (Amini et al.) are the benchmark and the source of its maths problems.
