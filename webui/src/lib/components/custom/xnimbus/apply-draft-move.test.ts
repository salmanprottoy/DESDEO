import { describe, expect, it } from 'vitest';
import type { ProblemInfo } from '$lib/types';
import { calculateClassification } from '$lib/helpers';
import { validateIterationAllowed } from '$lib/../routes/interactive_methods/XNIMBUS/helper-functions';
import { applyDraftMoveToPreferences, applyDraftMoveWithDetails, type StepMoveClass } from './apply-draft-move';

function makeProblem(): ProblemInfo {
	return {
		id: 4,
		name: 'River pollution',
		objectives: [
			{ symbol: 'f_1', name: 'WQCity', maximize: true, ideal: 6.34, nadir: 4.75 } as ProblemInfo['objectives'][0],
			{ symbol: 'f_2', name: 'WQBorder', maximize: true, ideal: 3.44, nadir: 2.85 } as ProblemInfo['objectives'][0],
			{ symbol: 'f_3', name: 'RFish', maximize: true, ideal: 7.5, nadir: 0.32 } as ProblemInfo['objectives'][0],
			{ symbol: 'f_4', name: 'CityTax', maximize: true, ideal: 0.0, nadir: -9.7 } as ProblemInfo['objectives'][0]
		]
	} as ProblemInfo;
}

describe('applyDraftMoveToPreferences', () => {
	it('maps all classification labels, respects negated scales, and enables Iterate', () => {
		const problem = makeProblem();
		const currentObjectives = { f_1: 6.18, f_2: 3.24, f_3: 5.01, f_4: -3.35 };
		const classification: StepMoveClass[] = [
			{ symbol: 'f_1', name: 'WQCity', nimbus_class: 'Improve until', level: 6.21 },
			{ symbol: 'f_2', name: 'WQBorder', nimbus_class: 'Change freely', level: null },
			{ symbol: 'f_3', name: 'RFish', nimbus_class: 'Impair until', level: 4.35 },
			{ symbol: 'f_4', name: 'CityTax', nimbus_class: 'Keep constant at', level: -3.35 }
		];

		const prefs = applyDraftMoveToPreferences(problem, classification, currentObjectives, [6.34, 3.44, 7.5, 0.0]);
		expect(prefs).toEqual([6.21, 2.85, 4.35, -3.35]);
		expect(validateIterationAllowed(problem, prefs, currentObjectives)).toBe(true);

		expect(calculateClassification(problem.objectives[0], prefs[0], currentObjectives.f_1)).toBe('Improve until');
		expect(calculateClassification(problem.objectives[1], prefs[1], currentObjectives.f_2)).toBe('Change freely');
		expect(calculateClassification(problem.objectives[2], prefs[2], currentObjectives.f_3)).toBe('Impair until');
		expect(calculateClassification(problem.objectives[3], prefs[3], currentObjectives.f_4)).toBe('Keep constant at');
	});

	it('nudges tiny steps past UI 0.001 precision and clamps out-of-range values', () => {
		const problem = makeProblem();
		const currentObjectives = { f_1: 6.18, f_2: 3.24, f_3: 5.01, f_4: -3.35 };
		const classification: StepMoveClass[] = [
			{ symbol: 'f_1', name: 'WQCity', nimbus_class: 'Improve until', level: 6.1804 },
			{ symbol: 'f_3', name: 'RFish', nimbus_class: 'Impair until', level: -5.0 },
			{ symbol: 'f_4', name: 'CityTax', nimbus_class: 'Improve freely', level: null }
		];

		const prefs = applyDraftMoveToPreferences(problem, classification, currentObjectives);
		expect(prefs[0]).toBeCloseTo(6.182, 4);
		expect(prefs[1]).toBe(3.24);
		expect(prefs[2]).toBe(0.32); // clamped to nadir
		expect(prefs[3]).toBe(0.0); // Improve freely -> ideal
		expect(calculateClassification(problem.objectives[0], prefs[0], currentObjectives.f_1)).toBe('Improve until');
	});

	it('supports minimization objectives properly', () => {
		const minProblem = {
			id: 9,
			name: 'MinTest',
			objectives: [
				{ symbol: 'f_1', name: 'Cost', maximize: false, ideal: 10, nadir: 100 } as ProblemInfo['objectives'][0],
				{ symbol: 'f_2', name: 'Risk', maximize: false, ideal: 5, nadir: 45 } as ProblemInfo['objectives'][0]
			]
		} as ProblemInfo;
		const cur = { f_1: 50, f_2: 20 };
		const prefs = applyDraftMoveToPreferences(
			minProblem,
			[
				{ symbol: 'f_1', name: 'Cost', nimbus_class: 'Improve until', level: 50.0005 },
				{ symbol: 'f_2', name: 'Risk', nimbus_class: 'Impair until', level: 28 }
			],
			cur
		);
		expect(prefs[0]).toBeCloseTo(49.998, 4);
		expect(prefs[1]).toBe(28);
		expect(validateIterationAllowed(minProblem, prefs, cur)).toBe(true);
	});

	it('reports nudged and boundLimited metadata explicitly', () => {
		const problem = makeProblem();
		const nearIdeal = { f_1: 6.3395, f_2: 3.24, f_3: 5.01, f_4: -3.35 };
		const result = applyDraftMoveWithDetails(
			problem,
			[
				{ symbol: 'f_1', name: 'WQCity', nimbus_class: 'Improve until', level: 6.34 },
				{ symbol: 'f_2', name: 'WQBorder', nimbus_class: 'Improve until', level: 3.2404 },
				{ symbol: 'f_3', name: 'RFish', nimbus_class: 'Change freely', level: null }
			],
			nearIdeal
		);
		expect(result.boundLimited).toEqual([
			{ symbol: 'f_1', name: 'WQCity', bound: 'ideal', applied: 6.34 }
		]);
		expect(result.nudged).toEqual([
			{ symbol: 'f_2', name: 'WQBorder', requested: 3.2404, applied: 3.242 }
		]);
		expect(result.values[1]).toBeCloseTo(3.242, 4);
	});
});
