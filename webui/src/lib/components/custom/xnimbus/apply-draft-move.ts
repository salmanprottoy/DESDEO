import type { ProblemInfo } from '$lib/types';

export interface StepMoveClass {
	symbol: string;
	name: string;
	nimbus_class: string;
	level?: number | null;
}

const PRECISION_MARGIN = 0.002;
const MIN_CLASSIFICATION_DELTA = 0.0015;

function clamp(value: number, low: number, high: number): number {
	return Math.max(low, Math.min(high, value));
}

function nudgePastPrecision(
	level: number,
	current: number | undefined,
	signTowardGoal: 1 | -1,
	low: number,
	high: number
): number {
	const clamped = clamp(level, low, high);
	if (current === undefined || Math.abs(clamped - current) >= MIN_CLASSIFICATION_DELTA) {
		return clamped;
	}
	return clamp(current + signTowardGoal * PRECISION_MARGIN, low, high);
}

/**
 * Convert a Chat-XNIMBUS Draft Move classification into preference slider values
 * compatible with AppSidebar and validateIterationAllowed (without invoking Iterate).
 */
export function applyDraftMoveToPreferences(
	problem: ProblemInfo,
	classification: StepMoveClass[],
	currentObjectives: Record<string, number>,
	fallbackPreferences: number[] = []
): number[] {
	const bySymbol = new Map(classification.map((entry) => [entry.symbol, entry]));

	return problem.objectives.map((objective, idx) => {
		const ideal = objective.ideal ?? objective.nadir ?? 0;
		const nadir = objective.nadir ?? objective.ideal ?? 0;
		const low = Math.min(ideal, nadir);
		const high = Math.max(ideal, nadir);
		const current = currentObjectives[objective.symbol];
		const fallback = fallbackPreferences[idx] ?? current ?? ideal;
		const entry = bySymbol.get(objective.symbol);

		if (!entry) {
			return clamp(current ?? fallback, low, high);
		}

		const improveSign: 1 | -1 = objective.maximize ? 1 : -1;
		const impairSign: 1 | -1 = objective.maximize ? -1 : 1;

		switch (entry.nimbus_class) {
			case 'Improve freely':
				return ideal;
			case 'Change freely':
				return nadir;
			case 'Keep constant at':
				return clamp(current ?? entry.level ?? fallback, low, high);
			case 'Improve until': {
				const raw = entry.level ?? ideal;
				return nudgePastPrecision(raw, current, improveSign, low, high);
			}
			case 'Impair until': {
				const raw = entry.level ?? nadir;
				return nudgePastPrecision(raw, current, impairSign, low, high);
			}
			default:
				return clamp(entry.level ?? current ?? fallback, low, high);
		}
	});
}
