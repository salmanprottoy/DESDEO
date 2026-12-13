export type StudyCondition = 'A' | 'B';
export type GoalCard = '1' | '2';

export interface StudyModeConfig {
	condition: StudyCondition | null;
	participantId: string | null;
	goalCard: GoalCard | null;
	showChat: boolean;
	lockLocalModel: boolean;
}

const PARTICIPANT_ID_RE = /^[A-Za-z0-9_-]{1,32}$/;

/**
 * Parse `?study_condition=A|B&participant_id=...&goal_card=1|2` for Study E5 sessions.
 * Condition A hides the chat panel completely; Condition B keeps chat open on local models only.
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
		lockLocalModel: condition === 'B'
	};
}
