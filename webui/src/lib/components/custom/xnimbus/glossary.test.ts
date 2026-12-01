import { describe, expect, it } from 'vitest';
import { glossed } from './glossary';

describe('glossed', () => {
	it('marks each method term once and keeps the text unchanged', () => {
		const text =
			'In solution 1, the Lagrange multipliers are WQCity -0.629 and RFish -0.0304. The NIMBUS subproblem keeps your limits.';
		const segments = glossed(text);

		expect(segments.map((segment) => segment.text).join('')).toBe(text);
		expect(segments.filter((segment) => segment.definition).map((segment) => segment.text)).toEqual(
			['Lagrange multipliers', 'subproblem']
		);
	});

	it('leaves a sentence without method terms as one plain segment', () => {
		expect(glossed('WQBorder is 3.00.')).toEqual([{ text: 'WQBorder is 3.00.' }]);
	});
});
