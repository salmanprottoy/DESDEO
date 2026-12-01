/**
 * Short definitions of method terms in chat answers, shown on hover (research note I9: explain exact terms
 * instead of removing them). They follow the server's definitions in desdeo/api/method_concepts.py; the chat
 * answers "What does … mean?" with the full text.
 */
export interface GlossaryEntry {
	pattern: RegExp;
	definition: string;
}

export const GLOSSARY: GlossaryEntry[] = [
	{
		pattern: /Lagrange multipliers?/i,
		definition:
			'A solver sensitivity for one objective. XNIMBUS computes trade-off estimates from the ratios of the multipliers that are large enough.'
	},
	{
		pattern: /trade-?off (?:estimates?|rates?)/i,
		definition:
			'A local exchange rate between two objectives at one solution: improving one by a unit makes the other worse by about that many units. It holds only for small changes.'
	},
	{
		pattern: /active objectives?/i,
		definition:
			'An objective whose multiplier is large enough for its trade-off estimates to be reliable.'
	},
	{
		pattern: /sub-?problems?/i,
		definition:
			'The optimization problem XNIMBUS builds from your classification. The NIMBUS subproblem keeps your limits; STOM, ASF and GUESS only aim at your values.'
	},
	{
		pattern: /scalari[sz]ations?/i,
		definition:
			'The way a subproblem turns several objectives into one problem the solver can solve.'
	},
	{
		pattern: /Pareto optimal|Pareto front/i,
		definition: 'No objective can be improved without making another one worse.'
	},
	{
		pattern: /nadir(?: values?)?/i,
		definition:
			'The worst value an objective takes among the Pareto optimal solutions (often an estimate).'
	},
	{
		pattern: /ideal(?: values?)?/i,
		definition: 'The best value an objective can reach among the Pareto optimal solutions.'
	},
	{
		pattern: /aspiration levels?/i,
		definition: 'The value you asked an objective to improve towards.'
	},
	{
		pattern: /reservation levels?/i,
		definition: 'The value you allowed an objective to get worse to, but not past.'
	},
	{
		pattern: /\b(?:STOM|ASF|GUESS)\b/,
		definition:
			'Subproblems that use your classification values as a target, so their solutions can cross your limits.'
	}
];

export interface Segment {
	text: string;
	definition?: string;
}

/** Split a sentence into plain text and glossary terms, each term marked once per sentence. */
export function glossed(text: string): Segment[] {
	const matches: { start: number; end: number; definition: string }[] = [];
	for (const entry of GLOSSARY) {
		const match = new RegExp(entry.pattern.source, entry.pattern.flags.replace('g', '')).exec(text);
		if (!match) continue;
		const start = match.index;
		const end = start + match[0].length;
		if (matches.some((m) => start < m.end && end > m.start)) continue;
		matches.push({ start, end, definition: entry.definition });
	}
	matches.sort((a, b) => a.start - b.start);
	const segments: Segment[] = [];
	let position = 0;
	for (const match of matches) {
		if (match.start > position) segments.push({ text: text.slice(position, match.start) });
		segments.push({ text: text.slice(match.start, match.end), definition: match.definition });
		position = match.end;
	}
	if (position < text.length) segments.push({ text: text.slice(position) });
	return segments;
}
