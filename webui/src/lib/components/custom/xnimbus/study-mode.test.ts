import { describe, expect, it } from 'vitest';
import { parseStudyMode } from './study-mode';

describe('parseStudyMode', () => {
	it('keeps chat visible and unlocked when no study params are present', () => {
		expect(parseStudyMode('')).toEqual({
			condition: null,
			participantId: null,
			goalCard: null,
			showChat: true,
			lockLocalModel: false
		});
	});

	it('hides chat cleanly for Condition A sessions', () => {
		expect(parseStudyMode('?study_condition=a&participant_id=P07&goal_card=1')).toEqual({
			condition: 'A',
			participantId: 'P07',
			goalCard: '1',
			showChat: false,
			lockLocalModel: false
		});
	});

	it('shows chat and restricts to local models for Condition B sessions', () => {
		expect(parseStudyMode('?study_condition=B&participant_id=P12_fin&goal_card=2')).toEqual({
			condition: 'B',
			participantId: 'P12_fin',
			goalCard: '2',
			showChat: true,
			lockLocalModel: true
		});
	});

	it('ignores invalid condition, participant, and card values', () => {
		expect(parseStudyMode('?study_condition=C&participant_id=bad%20id&goal_card=9')).toEqual({
			condition: null,
			participantId: null,
			goalCard: null,
			showChat: true,
			lockLocalModel: false
		});
	});
});
