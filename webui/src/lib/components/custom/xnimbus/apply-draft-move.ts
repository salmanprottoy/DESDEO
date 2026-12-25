import type { ProblemInfo } from '$lib/types';

export interface StepMoveClass {
	symbol: string;
	name: string;
	nimbus_class: string;
	level?: number | null;
}

export interface AppliedNudge {
	symbol: string;
	name: string;
	requested: number;
	applied: number;
}

export interface BoundLimitedObjective {
	symbol: string;
	name: string;
	bound: 'ideal' | 'nadir';
	applied: number;
}

export interface ApplyDraftMoveResult {
	values: number[];
	nudged: AppliedNudge[];
	boundLimited: BoundLimitedObjective[];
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
 * compatible with AppSidebar and validateIterationAllowed (without invoking Iterate),
 * returning metadata for any precision nudge or near-bound clamp.
 */
export function applyDraftMoveWithDetails(
	problem: ProblemInfo,
	classification: StepMoveClass[],
	currentObjectives: Record<string, number>,
	fallbackPreferences: number[] = []
): ApplyDraftMoveResult {
	const bySymbol = new Map(classification.map((entry) => [entry.symbol, entry]));
	const nudged: AppliedNudge[] = [];
	const boundLimited: BoundLimitedObjective[] = [];

	const values = problem.objectives.map((objective, idx) => {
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
			case 'Improve until':
			case 'Impair until': {
				const isImprove = entry.nimbus_class === 'Improve until';
				const raw = entry.level ?? (isImprove ? ideal : nadir);
				const clamped = clamp(raw, low, high);
				const applied = nudgePastPrecision(raw, current, isImprove ? improveSign : impairSign, low, high);
				if (current !== undefined && Math.abs(applied - current) < MIN_CLASSIFICATION_DELTA) {
					boundLimited.push({
						symbol: objective.symbol,
						name: objective.name,
						bound: isImprove ? 'ideal' : 'nadir',
						applied
					});
				} else if (Math.abs(applied - clamped) > 1e-9) {
					nudged.push({
						symbol: objective.symbol,
						name: objective.name,
						requested: clamped,
						applied
					});
				}
				return applied;
			}
			default:
				return clamp(entry.level ?? current ?? fallback, low, high);
		}
	});

	return { values, nudged, boundLimited };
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
	return applyDraftMoveWithDetails(problem, classification, currentObjectives, fallbackPreferences).values;
}
