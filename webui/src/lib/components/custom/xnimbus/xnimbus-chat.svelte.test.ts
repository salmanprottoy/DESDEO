import { fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
	chatModels: vi.fn(),
	chat: vi.fn(),
	activate: vi.fn()
}));

// GUI_XNIMBUS talks to the API through the openapi-fetch client in $lib/api/client.
vi.mock('$lib/api/client', () => ({
	api: {
		GET: (path: string) => {
			if (path !== '/method/xnimbus/chat/models') throw new Error(`unexpected GET ${path}`);
			return api.chatModels();
		},
		POST: (path: string, init: { body: unknown }) => {
			if (path === '/method/xnimbus/chat/models/activate') return api.activate(init.body);
			if (path !== '/method/xnimbus/chat') throw new Error(`unexpected POST ${path}`);
			return api.chat(init.body);
		}
	}
}));

const ok = (data: unknown) => ({ data, error: undefined, response: { status: 200 } });

import XNimbusChat from './xnimbus-chat.svelte';

describe('XNimbusChat', () => {
	beforeEach(() => {
		api.chatModels.mockResolvedValue(
			ok({
				models: [
					{
						profile_id: 'local:qwen-test',
						label: 'Local · qwen-test',
						provider: 'local',
						model_id: 'qwen-test',
						deployment: 'local',
						capabilities: []
					},
					{
						profile_id: 'openai:gpt-test',
						label: 'OpenAI · gpt-test',
						provider: 'openai',
						model_id: 'gpt-test',
						deployment: 'cloud',
						capabilities: []
					}
				],
				default_profile_id: 'local:qwen-test'
			})
		);
		api.chat.mockResolvedValue(
			ok({
				answer: 'Objective f_1 is 1.0 for solution 3.',
				claims: [],
				evidence: [],
				uncertainty: 'none',
				follow_up_questions: [],
				status: 'verified',
				intent: 'explanation',
				verified: true,
				conversation_id: 5,
				state_id: 42,
				solution_index: 2,
				model_profile: {
					profile_id: 'openai:gpt-test',
					label: 'OpenAI · gpt-test',
					provider: 'openai',
					model_id: 'gpt-test',
					deployment: 'cloud',
					capabilities: []
				}
			})
		);
	});

	it('requires consent and sends the selected solution identity for cloud models', async () => {
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 2 });

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: 'openai:gpt-test' } });
		const consent = screen.getByRole('checkbox');
		const question = screen.getByLabelText('Question about the current solution');
		await fireEvent.input(question, { target: { value: 'What is f_1?' } });

		const askButton = screen.getByRole<HTMLButtonElement>('button', { name: 'Ask' });
		expect(askButton.disabled).toBe(true);
		await fireEvent.click(consent);
		expect(askButton.disabled).toBe(false);
		await fireEvent.click(askButton);

		await waitFor(() => {
			expect(api.chat).toHaveBeenCalledWith({
				problem_id: 7,
				state_id: 42,
				solution_index: 2,
				message: 'What is f_1?',
				conversation_id: null,
				model_profile_id: 'openai:gpt-test',
				use_model: true,
				cloud_consent: true
			});
		});
		expect(await screen.findByText('Objective f_1 is 1.0 for solution 3.')).toBeTruthy();
	});

	it('lists CSC Roihu models by host and shows where evidence goes', async () => {
		api.chatModels.mockResolvedValue(
			ok({
				models: ['qwen3.5-9b', 'gemma4-12b', 'llama3.1-8b'].map((model) => ({
					profile_id: `local:${model}`,
					label: `CSC Roihu · ${model}`,
					provider: 'local',
					model_id: model,
					deployment: 'local',
					capabilities: [],
					host: 'CSC Roihu'
				})),
				default_profile_id: 'local:qwen3.5-9b'
			})
		);
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 2 });

		const modelSelect = await screen.findByLabelText<HTMLSelectElement>('Language model');
		await waitFor(() => expect(modelSelect.options.length).toBe(4));
		expect([...modelSelect.options].map((option) => option.text)).toEqual([
			'Computed fallback only',
			'CSC Roihu · qwen3.5-9b',
			'CSC Roihu · gemma4-12b',
			'CSC Roihu · llama3.1-8b'
		]);
		expect(
			await screen.findByText('Runs on CSC Roihu; evidence is not sent to any third party.')
		).toBeTruthy();
		expect(screen.queryByRole('checkbox')).toBeNull();
	});

	it('loads a selected Roihu model before questions can be asked', async () => {
		api.chatModels.mockResolvedValue(
			ok({
				models: ['qwen3.5-9b', 'gemma4-12b'].map((model) => ({
					profile_id: `local:${model}`,
					label: `CSC Roihu · ${model}`,
					provider: 'local',
					model_id: model,
					deployment: 'local',
					capabilities: [],
					host: 'CSC Roihu'
				})),
				default_profile_id: 'local:qwen3.5-9b'
			})
		);
		let finishLoading: (value: unknown) => void = () => {};
		api.activate.mockReturnValue(new Promise((resolve) => (finishLoading = resolve)));
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 2 });

		const modelSelect = await screen.findByLabelText<HTMLSelectElement>('Language model');
		await waitFor(() => expect(modelSelect.options.length).toBe(3));
		await fireEvent.change(modelSelect, { target: { value: 'local:gemma4-12b' } });
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'What is f_1?' }
		});

		expect(api.activate).toHaveBeenCalledWith({ model_profile_id: 'local:gemma4-12b' });
		expect(await screen.findByText(/Loading CSC Roihu · gemma4-12b into GPU memory/)).toBeTruthy();
		const askButton = screen.getByRole<HTMLButtonElement>('button', { name: 'Ask' });
		expect(askButton.disabled).toBe(true);
		expect(modelSelect.disabled).toBe(true);

		finishLoading(ok({ profile_id: 'local:gemma4-12b', loaded: true, on_demand: true }));
		await waitFor(() => expect(askButton.disabled).toBe(false));
		expect(screen.queryByText(/into GPU memory/)).toBeNull();
	});

	it('shows the API error detail when the chat request fails', async () => {
		api.chat.mockResolvedValue({
			data: undefined,
			error: { detail: 'XNIMBUS state not found.' },
			response: { status: 404 }
		});
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 2 });

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		const question = screen.getByLabelText('Question about the current solution');
		await fireEvent.input(question, { target: { value: 'What is f_1?' } });
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		expect(await screen.findByText('XNIMBUS state not found.')).toBeTruthy();
	});

	it('requests deterministic fallback without resolving the default model', async () => {
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 2 });

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		const question = screen.getByLabelText('Question about the current solution');
		await fireEvent.input(question, { target: { value: 'What is f_1?' } });
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		await waitFor(() => {
			expect(api.chat).toHaveBeenCalledWith({
				problem_id: 7,
				state_id: 42,
				solution_index: 2,
				message: 'What is f_1?',
				conversation_id: null,
				model_profile_id: null,
				use_model: false,
				cloud_consent: false
			});
		});
	});
	it('sends the question with Enter but not with Shift+Enter', async () => {
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 2 });

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		const question = screen.getByLabelText('Question about the current solution');
		await fireEvent.input(question, { target: { value: 'What is f_1?' } });

		await fireEvent.keyDown(question, { key: 'Enter', shiftKey: true });
		expect(api.chat).not.toHaveBeenCalled();

		await fireEvent.keyDown(question, { key: 'Enter' });
		await waitFor(() => {
			expect(api.chat).toHaveBeenCalledWith(expect.objectContaining({ message: 'What is f_1?' }));
		});
	});

	it('shows one sentence first, keeps the partial note, and puts the rest under More detail', async () => {
		const fact = (id: string, symbol: string, name: string, value: number) => ({
			evidence_id: id,
			kind: 'objective_value',
			value: { symbol, name, value },
			source: { solution_index: 0 }
		});
		api.chat.mockResolvedValue(
			ok({
				answer:
					'WQCity is 6.25. RFish is 4.04. I can answer only part of this question from the evidence I could check.',
				claims: [
					{
						text: 'WQCity is 6.25.',
						claim_type: 'objective_value',
						role: 'fact',
						evidence_ids: ['f1']
					},
					{
						text: 'RFish is 4.04.',
						claim_type: 'objective_value',
						role: 'fact',
						evidence_ids: ['f3']
					}
				],
				evidence: [fact('f1', 'f_1', 'WQCity', 6.2504), fact('f3', 'f_3', 'RFish', 4.0412)],
				uncertainty: 'partial',
				follow_up_questions: [],
				status: 'partial',
				intent: 'explanation',
				verified: true,
				conversation_id: 5,
				state_id: 42,
				solution_index: 0,
				model_profile: null
			})
		);
		const onSourceSelect = vi.fn();
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 0, onSourceSelect });

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'What are WQCity and RFish?' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		expect(await screen.findByText('WQCity is 6.25.')).toBeTruthy();
		expect(
			screen.getByText('I can answer only part of this question from the evidence I could check.')
		).toBeTruthy();
		expect(screen.getByText('More detail (1 sentence)')).toBeTruthy();
		expect(screen.getByText('RFish is 4.04.').closest('details')).toBeTruthy();
		expect(screen.getByText('WQCity is 6.25.').closest('details')).toBeNull();

		await fireEvent.click(screen.getByRole('button', { name: 'WQCity 6.25 · solution 1' }));
		expect(onSourceSelect).toHaveBeenCalledWith({
			solutionIndex: 0,
			symbol: 'f_1',
			evidenceId: 'f1'
		});
	});
});
