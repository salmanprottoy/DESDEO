export type StudyCondition = 'A' | 'B';
export type GoalCard = '1' | '2';

export interface StudyModeConfig {
	condition: StudyCondition | null;
	participantId: string | null;
	goalCard: GoalCard | null;
	showChat: boolean;
	showStaticExplanations: boolean;
	lockLocalModel: boolean;
}

const PARTICIPANT_ID_RE = /^[A-Za-z0-9_-]{1,32}$/;

/**
 * Parse `?study_condition=A|B&participant_id=...&goal_card=1|2` for Study E5 sessions.
 * Condition A shows static explanations only (hides chat); Condition B and default replace static
 * explanations with full-height Chat-XNIMBUS (Condition B locked to local models).
 */
export function parseStudyMode(search: string): StudyModeConfig {
	const params = new URLSearchParams(search);
	const rawCondition = params.get('study_condition')?.trim().toUpperCase() ?? '';
	const condition: StudyCondition | null = rawCondition === 'A' || rawCondition === 'B' ? rawCondition : null;

	const rawParticipant = params.get('participant_id')?.trim() ?? '';
	const participantId = PARTICIPANT_ID_RE.test(rawParticipant) ? rawParticipant : null;

	const rawCard = params.get('goal_card')?.trim() ?? '';
	const goalCard: GoalCard | null = rawCard === '1' || rawCard === '2' ? rawCard : null;

	return {
		condition,
		participantId,
		goalCard,
		showChat: condition !== 'A',
		showStaticExplanations: condition === 'A',
		lockLocalModel: condition === 'B'
	};
}
