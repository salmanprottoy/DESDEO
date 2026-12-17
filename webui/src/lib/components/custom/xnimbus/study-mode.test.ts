import { describe, expect, it } from 'vitest';
import { parseStudyMode } from './study-mode';

describe('parseStudyMode', () => {
	it('replaces static explanations with chat and leaves models unlocked by default', () => {
		expect(parseStudyMode('')).toEqual({
			condition: null,
			participantId: null,
			goalCard: null,
			showChat: true,
			showStaticExplanations: false,
			lockLocalModel: false
		});
	});

	it('shows static explanations only and hides chat for Condition A sessions', () => {
		expect(parseStudyMode('?study_condition=a&participant_id=P07&goal_card=1')).toEqual({
			condition: 'A',
			participantId: 'P07',
			goalCard: '1',
			showChat: false,
			showStaticExplanations: true,
			lockLocalModel: false
		});
	});

	it('shows chat without static explanations and locks local models for Condition B sessions', () => {
		expect(parseStudyMode('?study_condition=B&participant_id=P12_fin&goal_card=2')).toEqual({
			condition: 'B',
			participantId: 'P12_fin',
			goalCard: '2',
			showChat: true,
			showStaticExplanations: false,
			lockLocalModel: true
		});
	});

	it('ignores invalid condition, participant, and card values', () => {
		expect(parseStudyMode('?study_condition=C&participant_id=bad%20id&goal_card=9')).toEqual({
			condition: null,
			participantId: null,
			goalCard: null,
			showChat: true,
			showStaticExplanations: false,
			lockLocalModel: false
		});
	});
});
