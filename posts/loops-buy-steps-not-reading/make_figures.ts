// Draws the three data figures of "Loops Buy Steps, Not Reading" from ./data/figures.json
// and inlines each SVG into the post between its markers.
//
//   bun run posts/loops-buy-steps-not-reading/make_figures.ts
//
// data/figures.json is written by ./extract.py from the saved result files of the research
// repo (see data/README.md). Nothing here re-computes a result; it only draws.
//
// Colour: crimson (#b8381f) is the looped model everywhere; plain models are neutral ink.
// The four chain depths are one crimson ramp, light to dark, checked as an ordinal ramp on
// the site's paper surface (#f3eee4) with the dataviz palette validator. Neutral ink is below
// the validator's chroma floor by design, so every series is also named in a legend and the
// compared values carry direct labels.

import {readFile, writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {z} from 'zod';

const here = import.meta.dir;
const postPath = resolve(here, '../loops-buy-steps-not-reading.md');
const dataPath = resolve(here, 'data/figures.json');

const Rate = z.number().min(0).max(1);
const ByLoops = z.record(z.string().regex(/^\d+$/), Rate);
const DepthKeys = z.object({std4: Rate, std8: Rate, std11: Rate, deep12: Rate, deep14: Rate, deep16: Rate});
const Score = z.object({
	P: z.number().int().positive(),
	whole_plans_all: Rate,
	per_call_unsolved: Rate,
	whole_plans_in_range: Rate,
	per_call_deeper: Rate,
	seeds: z.number().int().min(1).max(2),
});
const Dependency = z.object({
	calls: z.object({'0': z.number().int(), '1': z.number().int(), '2': z.number().int()}),
	call_exact: z.object({'0': Rate, '1': Rate, '2': Rate}),
});
const FiguresSchema = z.object({
	source: z.string(),
	dial_first_call: z.object({
		'T-L': z.object({std4: ByLoops, std8: ByLoops, std11: ByLoops, deep12: ByLoops, deep14: ByLoops, deep16: ByLoops}),
		'T-P350': DepthKeys,
		'T-P230': DepthKeys,
	}),
	nestful_scores: z.object({
		'D-P350': Score,
		'D-P230': Score,
		'D-L-none': Score,
		'D-L': Score,
		'D-L-full': Score,
		'T-P350': Score,
		'T-P230': Score,
		'T-L': Score,
	}),
	by_earlier_results_used: z.object({
		in_range_items: z.object({'D-P350': Dependency, 'D-P230': Dependency}),
	}),
});
type Figures = z.infer<typeof FiguresSchema>;

const FONT = 'Archivo, system-ui, sans-serif';
const CRIMSON = '#b8381f';
const PAPER = '#f3eee4';
const W = 400;
const fmt = (n: number): string => n.toFixed(1);
const pct = (rate: number, digits = 0): string => `${(rate * 100).toFixed(digits)}%`;
const svgOpen = (height: number, label: string): string =>
	`<svg viewBox="0 0 ${W} ${height}" width="100%" style="max-width:480px;height:auto;color:inherit" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${label}">`;

// ---------------------------------------------------------------------------------------------
// Figure 1: first call right against passes, one line per chain depth.

function renderDial(data: Figures): string {
	const looped = data.dial_first_call['T-L'];
	const series = [
		{depth: 4, color: '#d99483', points: looped.std4},
		{depth: 8, color: '#c96a53', points: looped.std8},
		{depth: 12, color: CRIMSON, points: looped.deep12},
		{depth: 16, color: '#7f2412', points: looped.deep16},
	];
	const plain350 = data.dial_first_call['T-P350'].deep16;

	const H = 322;
	const LEFT = 40;
	const RIGHT = W - 14;
	const TOP = 62;
	const BOTTOM = H - 58;
	const MAX_PASSES = 16;
	const x = (passes: number): number => LEFT + ((passes - 1) / (MAX_PASSES - 1)) * (RIGHT - LEFT);
	const y = (rate: number): number => BOTTOM - rate * (BOTTOM - TOP);

	const deep = looped.deep16;
	const parts: string[] = [];
	parts.push(
		svgOpen(
			H,
			`First call right against the number of passes, for the looped 230M. Depth 4 is right from 2 to 3 passes, depth 8 from 4 to 5, depth 12 from 6 to 7. Depth 16: ${pct(deep['6'])} at 6 passes, ${pct(deep['8'])} at 8, ${pct(deep['12'])} at 12. The plain 350M gets ${pct(plain350)} at depth 16.`,
		),
	);

	// Legend: the looped model's four depths, then the plain 350M.
	parts.push(`<g fill="currentColor" font-family="${FONT}" font-size="13">`);
	parts.push(`<text x="${LEFT}" y="16">Looped 230M, chain depth</text>`);
	series.forEach((s, i) => {
		const sx = LEFT + 180 + i * 44;
		parts.push(`<text x="${sx + 20}" y="16">${s.depth}</text>`);
	});
	parts.push(`<text x="${LEFT + 26}" y="38">Plain 350M at depth 16</text>`);
	parts.push(`</g>`);
	series.forEach((s, i) => {
		const sx = LEFT + 180 + i * 44;
		parts.push(`<path d="M${sx} 12 H${sx + 16}" stroke="${s.color}" stroke-width="2" stroke-linecap="round"/>`);
	});
	parts.push(`<path d="M${LEFT} 34 H${LEFT + 20}" stroke="currentColor" stroke-opacity="0.55" stroke-width="2" stroke-linecap="round"/>`);

	// The passes used in training, as a recessive band behind the plot.
	parts.push(`<rect x="${fmt(x(3))}" y="${TOP}" width="${fmt(x(6) - x(3))}" height="${BOTTOM - TOP}" fill="currentColor" fill-opacity="0.06"/>`);

	// Grid and axes.
	parts.push(`<g stroke="currentColor" stroke-opacity="0.15" stroke-width="1">`);
	for (const tick of [0, 0.5, 1]) parts.push(`<path d="M${LEFT} ${fmt(y(tick))} H${RIGHT}"/>`);
	parts.push(`</g>`);
	parts.push(`<path d="M${LEFT} ${BOTTOM} H${RIGHT}" stroke="currentColor" stroke-opacity="0.6" stroke-width="1"/>`);
	parts.push(`<g fill="currentColor" font-family="${FONT}" font-size="12" opacity="0.75">`);
	for (const tick of [0, 0.5, 1]) {
		parts.push(`<text x="${LEFT - 6}" y="${fmt(y(tick) + 4)}" text-anchor="end">${tick * 100}%</text>`);
	}
	for (const passes of [1, 4, 8, 12, 16]) {
		parts.push(`<text x="${fmt(x(passes))}" y="${BOTTOM + 16}" text-anchor="middle">${passes}</text>`);
	}
	parts.push(`<text x="${RIGHT}" y="${BOTTOM + 50}" text-anchor="end">passes through the loop →</text>`);
	parts.push(`<text x="${fmt(x(4.5))}" y="${BOTTOM + 50}" text-anchor="middle">trained with 3–6</text>`);
	parts.push(`</g>`);
	parts.push(
		`<path d="M${fmt(x(3))} ${BOTTOM + 26} V${BOTTOM + 32} H${fmt(x(6))} V${BOTTOM + 26}" fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1"/>`,
	);

	// The plain 350M at depth 16: one level, since a plain model has no passes to add.
	parts.push(
		`<path d="M${LEFT} ${fmt(y(plain350))} H${RIGHT}" stroke="currentColor" stroke-opacity="0.55" stroke-width="2"><title>Plain 350M, depth 16: ${pct(plain350)}</title></path>`,
	);

	// Lines, shallow to deep, so the deepest sits on top.
	for (const s of series) {
		const loops = Object.keys(s.points)
			.map(Number)
			.sort((a, b) => a - b);
		const d = loops.map((p, i) => `${i === 0 ? 'M' : 'L'}${fmt(x(p))} ${fmt(y(s.points[String(p)]))}`).join(' ');
		const values = loops.map((p) => `${p}: ${pct(s.points[String(p)])}`).join(', ');
		parts.push(
			`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><title>Depth ${s.depth}, first call right by passes. ${values}</title></path>`,
		);
	}

	// Markers on the deepest line only, each with a ring in the paper colour.
	const deepest = series[series.length - 1];
	parts.push(`<g fill="${deepest.color}" stroke="${PAPER}" stroke-width="2">`);
	for (const p of Object.keys(deepest.points).map(Number)) {
		parts.push(
			`<circle cx="${fmt(x(p))}" cy="${fmt(y(deepest.points[String(p)]))}" r="4"><title>Depth 16, ${p} passes: ${pct(deepest.points[String(p)], 1)}</title></circle>`,
		);
	}
	parts.push(`</g>`);

	// Direct labels: the two depth-16 values the text quotes, and the plain 350M's level.
	parts.push(`<g fill="currentColor" font-family="${FONT}" font-size="13">`);
	parts.push(`<text x="${fmt(x(6) - 3)}" y="${fmt(y(deep['6']) - 9)}" text-anchor="end">${pct(deep['6'])}</text>`);
	parts.push(`<text x="${fmt(x(12))}" y="${fmt(y(deep['12']) + 22)}" text-anchor="middle">${pct(deep['12'])}</text>`);
	parts.push(`<text x="${RIGHT}" y="${fmt(y(plain350) + 18)}" text-anchor="end">${pct(plain350)}</text>`);
	parts.push(`</g>`);

	parts.push(`</svg>`);
	return parts.join('\n');
}

// ---------------------------------------------------------------------------------------------
// Figure 2: whole plans right on NESTFUL, one bar per model.

function renderNestful(data: Figures): string {
	const s = data.nestful_scores;
	interface Row {
		label: string;
		rate: number;
		looped: boolean;
	}
	const groups: {title: string; rows: Row[]}[] = [
		{
			title: 'Real problems only',
			rows: [
				{label: 'Plain 350M', rate: s['D-P350'].whole_plans_all, looped: false},
				{label: 'Plain 230M', rate: s['D-P230'].whole_plans_all, looped: false},
				{label: 'Looped, no coaching ¹', rate: s['D-L-none'].whole_plans_all, looped: true},
				{label: 'Looped, light coaching', rate: s['D-L'].whole_plans_all, looped: true},
				{label: 'Looped, full coaching', rate: s['D-L-full'].whole_plans_all, looped: true},
			],
		},
		{
			title: 'Synthetic plans mixed in',
			rows: [
				{label: 'Plain 350M', rate: s['T-P350'].whole_plans_all, looped: false},
				{label: 'Plain 230M', rate: s['T-P230'].whole_plans_all, looped: false},
				{label: 'Looped 230M', rate: s['T-L'].whole_plans_all, looped: true},
			],
		},
	];
	if (s['D-L-none'].seeds !== 1) throw new Error('the uncoached loop is expected to be one seed');

	const BAR_LEFT = 168;
	const BAR_RIGHT = W - 52;
	const MAX_RATE = 0.16;
	const ROW = 24;
	const BAR = 14;
	const x = (rate: number): number => BAR_LEFT + (rate / MAX_RATE) * (BAR_RIGHT - BAR_LEFT);

	const body: string[] = [];
	let cursor = 34;
	const plotTop = cursor;
	for (const group of groups) {
		body.push(
			`<text x="8" y="${cursor + 15}" fill="currentColor" font-family="${FONT}" font-size="13" font-weight="600">${group.title}</text>`,
		);
		cursor += 24;
		for (const row of group.rows) {
			const top = cursor + (ROW - BAR) / 2;
			const end = x(row.rate);
			// Square at the baseline, 4px rounded at the data end.
			const bar = `M${BAR_LEFT} ${top} H${fmt(end - 4)} Q${fmt(end)} ${top} ${fmt(end)} ${top + 4} V${top + BAR - 4} Q${fmt(end)} ${top + BAR} ${fmt(end - 4)} ${top + BAR} H${BAR_LEFT} Z`;
			const fill = row.looped ? `fill="${CRIMSON}"` : `fill="currentColor" fill-opacity="0.55"`;
			body.push(`<path d="${bar}" ${fill}><title>${group.title}. ${row.label}: ${pct(row.rate, 1)}</title></path>`);
			body.push(
				`<text x="20" y="${cursor + 16}" fill="currentColor" font-family="${FONT}" font-size="13">${row.label}</text>`,
				`<text x="${fmt(end + 6)}" y="${cursor + 16}" fill="currentColor" font-family="${FONT}" font-size="13">${pct(row.rate, 1)}</text>`,
			);
			cursor += ROW;
		}
		cursor += 8;
	}
	const plotBottom = cursor - 4;
	const H = plotBottom + 54;

	const parts: string[] = [];
	const label = groups
		.map((group) => `${group.title}: ${group.rows.map((row) => `${row.label.replace(' ¹', '')} ${pct(row.rate, 1)}`).join(', ')}`)
		.join('. ');
	parts.push(svgOpen(H, `Whole plans right on NESTFUL's maths items. ${label}.`));

	// Legend.
	parts.push(
		`<rect x="8" y="6" width="13" height="13" rx="2" fill="currentColor" fill-opacity="0.55"/>`,
		`<rect x="92" y="6" width="13" height="13" rx="2" fill="${CRIMSON}"/>`,
		`<g fill="currentColor" font-family="${FONT}" font-size="13"><text x="27" y="17">plain</text><text x="111" y="17">looped 230M</text></g>`,
	);

	// Recessive grid behind the bars, then the bars and labels.
	parts.push(`<g stroke="currentColor" stroke-opacity="0.15" stroke-width="1">`);
	for (const tick of [0.05, 0.1, 0.15]) parts.push(`<path d="M${fmt(x(tick))} ${plotTop} V${plotBottom}"/>`);
	parts.push(`</g>`);
	parts.push(...body);
	parts.push(`<path d="M${BAR_LEFT} ${plotTop} V${plotBottom}" stroke="currentColor" stroke-opacity="0.6" stroke-width="1"/>`);
	parts.push(`<g fill="currentColor" font-family="${FONT}" font-size="12" opacity="0.75">`);
	for (const tick of [0, 0.05, 0.1, 0.15]) {
		parts.push(`<text x="${fmt(x(tick))}" y="${plotBottom + 16}" text-anchor="middle">${tick * 100}%</text>`);
	}
	parts.push(`<text x="${BAR_LEFT}" y="${plotBottom + 34}">whole plans right →</text>`);
	parts.push(`<text x="8" y="${plotBottom + 50}">¹ one seed; the other bars are the mean of 2</text>`);
	parts.push(`</g>`);
	parts.push(`</svg>`);
	return parts.join('\n');
}

// ---------------------------------------------------------------------------------------------
// Figure 3: calls right by how many earlier results the call uses.

function renderDependency(data: Figures): string {
	const rows = data.by_earlier_results_used.in_range_items;
	const groups = [
		{key: '0' as const, lines: ['uses no', 'earlier result']},
		{key: '1' as const, lines: ['uses one', 'earlier result']},
		{key: '2' as const, lines: ['combines two', 'earlier results']},
	];
	const models = [
		{name: 'Plain 350M', row: rows['D-P350'], opacity: 0.85},
		{name: 'Plain 230M', row: rows['D-P230'], opacity: 0.45},
	];

	const H = 300;
	const LEFT = 44;
	const RIGHT = W - 12;
	const TOP = 44;
	const BOTTOM = H - 58;
	const MAX_RATE = 0.75;
	const BAR = 24;
	const GAP = 2;
	const y = (rate: number): number => BOTTOM - (rate / MAX_RATE) * (BOTTOM - TOP);
	const centre = (i: number): number => LEFT + ((i + 0.5) * (RIGHT - LEFT)) / groups.length;

	const parts: string[] = [];
	const label = models
		.map((m) => `${m.name}: ${groups.map((g) => `${pct(m.row.call_exact[g.key])} when a call ${g.lines.join(' ')}`).join(', ')}`)
		.join('. ');
	parts.push(svgOpen(H, `Calls written exactly right, by what the call depends on. ${label}.`));

	// Legend.
	models.forEach((m, i) => {
		const lx = LEFT + i * 118;
		parts.push(`<rect x="${lx}" y="8" width="13" height="13" rx="2" fill="currentColor" fill-opacity="${m.opacity}"/>`);
		parts.push(`<text x="${lx + 19}" y="19" fill="currentColor" font-family="${FONT}" font-size="13">${m.name}</text>`);
	});

	// Grid and axis.
	parts.push(`<g stroke="currentColor" stroke-opacity="0.15" stroke-width="1">`);
	for (const tick of [0.25, 0.5, 0.75]) parts.push(`<path d="M${LEFT} ${fmt(y(tick))} H${RIGHT}"/>`);
	parts.push(`</g>`);
	parts.push(`<path d="M${LEFT} ${BOTTOM} H${RIGHT}" stroke="currentColor" stroke-opacity="0.6" stroke-width="1"/>`);
	parts.push(`<g fill="currentColor" font-family="${FONT}" font-size="12" opacity="0.75">`);
	for (const tick of [0, 0.25, 0.5, 0.75]) {
		parts.push(`<text x="${LEFT - 6}" y="${fmt(y(tick) + 4)}" text-anchor="end">${tick * 100}%</text>`);
	}
	parts.push(`</g>`);

	// Bars: square at the baseline, 4px rounded caps, a 2px gap between the pair.
	groups.forEach((g, i) => {
		const cx = centre(i);
		models.forEach((m, j) => {
			const rate = m.row.call_exact[g.key];
			const left = cx - BAR - GAP / 2 + j * (BAR + GAP);
			const top = y(rate);
			const bar = `M${fmt(left)} ${BOTTOM} V${fmt(top + 4)} Q${fmt(left)} ${fmt(top)} ${fmt(left + 4)} ${fmt(top)} H${fmt(left + BAR - 4)} Q${fmt(left + BAR)} ${fmt(top)} ${fmt(left + BAR)} ${fmt(top + 4)} V${BOTTOM} Z`;
			parts.push(
				`<path d="${bar}" fill="currentColor" fill-opacity="${m.opacity}"><title>${m.name}, a call that ${g.lines.join(' ')}: ${pct(rate, 1)} of ${m.row.calls[g.key].toLocaleString('en-US')} calls</title></path>`,
			);
			// The pair's labels lean outward so two-digit values never touch.
			const labelX = j === 0 ? left + BAR / 2 + 8 : left + BAR / 2 - 8;
			parts.push(
				`<text x="${fmt(labelX)}" y="${fmt(top - 6)}" text-anchor="${j === 0 ? 'end' : 'start'}" fill="currentColor" font-family="${FONT}" font-size="13">${pct(rate)}</text>`,
			);
		});
		g.lines.forEach((line, k) => {
			parts.push(
				`<text x="${fmt(cx)}" y="${BOTTOM + 18 + k * 16}" text-anchor="middle" fill="currentColor" font-family="${FONT}" font-size="13">${line}</text>`,
			);
		});
	});
	parts.push(`</svg>`);
	return parts.join('\n');
}

// ---------------------------------------------------------------------------------------------

function inline(post: string, name: string, svg: string): string {
	const startMarker = `<!-- fig-${name}:start (generated by posts/loops-buy-steps-not-reading/make_figures.ts) -->`;
	const endMarker = `<!-- fig-${name}:end -->`;
	const start = post.indexOf(startMarker);
	const end = post.indexOf(endMarker);
	if (start === -1 || end === -1 || end < start) throw new Error(`markers for figure "${name}" not found in the post`);
	return post.slice(0, start + startMarker.length) + '\n' + svg + '\n' + post.slice(end);
}

const data = FiguresSchema.parse(JSON.parse(await readFile(dataPath, 'utf8')));
let post = await readFile(postPath, 'utf8');
post = inline(post, 'dial', renderDial(data));
post = inline(post, 'nestful', renderNestful(data));
post = inline(post, 'dependency', renderDependency(data));
await writeFile(postPath, post);

const deep16 = data.dial_first_call['T-L'].deep16;
console.log(`dial, depth 16: ${Object.entries(deep16).map(([p, v]) => `${p} passes ${pct(v, 1)}`).join(', ')}`);
console.log(`plain 350M at depth 16: ${pct(data.dial_first_call['T-P350'].deep16, 1)}; plain 230M: ${pct(data.dial_first_call['T-P230'].deep16, 1)}`);
for (const [arm, score] of Object.entries(data.nestful_scores)) {
	console.log(`${arm}: whole plans ${pct(score.whole_plans_all, 1)}, calls on unsolved items ${pct(score.per_call_unsolved, 1)} (${score.seeds} seed${score.seeds === 1 ? '' : 's'}, ${score.P} passes)`);
}
for (const [arm, row] of Object.entries(data.by_earlier_results_used.in_range_items)) {
	console.log(`${arm}, in range, calls right by earlier results used: 0 ${pct(row.call_exact['0'], 1)}, 1 ${pct(row.call_exact['1'], 1)}, 2 ${pct(row.call_exact['2'], 1)}`);
}
console.log(`inlined 3 figures into ${postPath}`);
