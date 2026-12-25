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

	it('shows two prose claims first, keeps the partial note, and puts the rest under More detail', async () => {
		const fact = (id: string, symbol: string, name: string, value: number) => ({
			evidence_id: id,
			kind: 'objective_value',
			value: { symbol, name, value },
			source: { solution_index: 0 }
		});
		api.chat
			.mockResolvedValueOnce(
				ok({
					answer:
						'WQCity is 6.25. RFish is 4.04. CityTax is 3.00. I can answer only part of this question from the evidence I could check.',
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
						},
						{
							text: 'CityTax is 3.00.',
							claim_type: 'objective_value',
							role: 'fact',
							evidence_ids: ['f4']
						}
					],
					evidence: [
						fact('f1', 'f_1', 'WQCity', 6.2504),
						fact('f3', 'f_3', 'RFish', 4.0412),
						fact('f4', 'f_4', 'CityTax', 3.0)
					],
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
			)
			.mockResolvedValueOnce(
				ok({
					answer: 'Inputs are ready. Extra detail.',
					claims: [
						{
							text: 'Inputs are ready.',
							claim_type: 'variable_value',
							role: 'fact',
							evidence_ids: ['v1']
						},
						{
							text: 'Extra detail.',
							claim_type: 'variable_value',
							role: 'fact',
							evidence_ids: ['v1']
						}
					],
					evidence: [],
					uncertainty: 'none',
					follow_up_questions: [],
					status: 'verified',
					intent: 'explanation',
					verified: true,
					conversation_id: 5,
					state_id: 42,
					solution_index: 0,
					model_profile: null,
					presentation: {
						data_table: {
							title: 'Decision inputs',
							columns: [
								{ key: 'input', label: 'Input' },
								{ key: 'value', label: 'Value', align: 'right' }
							],
							rows: [{ input: 'x_1', value: '0.50' }]
						}
					}
				})
			);
		const onSourceSelect = vi.fn();
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 0, onSourceSelect });

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'What are WQCity, RFish, and CityTax?' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		expect(await screen.findByText('WQCity is 6.25.')).toBeTruthy();
		expect(screen.getByText('RFish is 4.04.')).toBeTruthy();
		expect(
			screen.getByText('I can answer only part of this question from the evidence I could check.')
		).toBeTruthy();
		expect(screen.getByText('More detail (1 sentence)')).toBeTruthy();
		expect(screen.getByText('CityTax is 3.00.').closest('details')).toBeTruthy();
		expect(screen.getByText('WQCity is 6.25.').closest('details')).toBeNull();
		expect(screen.getByText('RFish is 4.04.').closest('details')).toBeNull();

		await fireEvent.click(screen.getByRole('button', { name: 'WQCity 6.25 · solution 1' }));
		expect(onSourceSelect).toHaveBeenCalledWith({
			solutionIndex: 0,
			symbol: 'f_1',
			evidenceId: 'f1'
		});

		// With a data_table attached, only 1 lead claim stays visible and the 2nd moves to More detail.
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'What inputs produced solution 1?' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		expect(await screen.findByText('Inputs are ready.')).toBeTruthy();
		expect(screen.getByText('Decision inputs')).toBeTruthy();
		expect(screen.getByText('Extra detail.').closest('details')).toBeTruthy();
	});

	it('renders the Draft Move card, local-estimate badge, calculation drawer, and NL alias note', async () => {
		api.chat.mockResolvedValue(
			ok({
				answer: 'In solution 1, moving WQCity from 6.25 to 6.26 (+0.01) locally corresponds to RFish worsening.',
				claims: [
					{
						text: 'In solution 1, moving WQCity from 6.25 to 6.26 (+0.01) locally corresponds to RFish worsening.',
						claim_type: 'tradeoff',
						role: 'interpretation',
						evidence_ids: ['t1']
					}
				],
				evidence: [],
				uncertainty: 'none',
				follow_up_questions: ['What if I improve WQCity by 0.005?', 'What inputs produced solution 1?'],
				status: 'verified',
				intent: 'what_if',
				verified: true,
				conversation_id: 5,
				state_id: 42,
				solution_index: 0,
				model_profile: null,
				presentation: {
					is_local_estimate: true,
					objective_resolutions: [{ raw: 'water quality city', symbol: 'f_1', name: 'WQCity', confidence: 'high' }],
					calculation_steps: ['Local step rule: delta(RFish) ~ (-20.69) * (+0.01) = -0.21'],
					draft_move: {
						target_symbol: 'f_1',
						target_name: 'WQCity',
						target_maximize: true,
						current_value: 6.25,
						target_value: 6.26,
						delta: 0.01,
						locality_tier: 'local',
						rho_max: 0.03,
						projections: [
							{
								symbol: 'f_3',
								name: 'RFish',
								maximize: true,
								current: 4.04,
								delta: -0.21,
								estimated: 3.83,
								tradeoff_rate: -20.69,
								rho: 0.03
							}
						],
						mutually_exclusive_options: false,
						ceteris_paribus_objectives: [],
						classification: [
							{ symbol: 'f_1', name: 'WQCity', nimbus_class: 'Improve until', level: 6.26 },
							{ symbol: 'f_3', name: 'RFish', nimbus_class: 'Impair until', level: 3.83 }
						],
						warnings: [],
						calculation_steps: ['Local step rule: delta(RFish) ~ (-20.69) * (+0.01) = -0.21'],
						is_local_estimate: true
					}
				}
			})
		);
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 0 });
		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'if increase water quality city 0.01 how much fish drop?' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		expect(await screen.findByText('Draft move to test')).toBeTruthy();
		expect(screen.getByText('Local KKT estimate')).toBeTruthy();
		expect(screen.getByText('Solver-grounded · local estimate')).toBeTruthy();
		expect(screen.getByText('How this was calculated')).toBeTruthy();
		expect(screen.getByText(/Matched: "water quality city" → WQCity/)).toBeTruthy();
		expect(screen.getByRole('button', { name: 'What if I improve WQCity by 0.005?' })).toBeTruthy();
	});

	it('renders an inline mini-table for decision inputs and shows starter chips before first turn', async () => {
		api.chat.mockResolvedValue(
			ok({
				answer: 'In solution 1, the decision inputs are Mill treatment (x_1) is 0.65.',
				claims: [],
				evidence: [],
				uncertainty: 'none',
				follow_up_questions: [],
				status: 'fallback',
				intent: 'explanation',
				verified: false,
				conversation_id: 5,
				state_id: 42,
				solution_index: 0,
				model_profile: null,
				presentation: {
					data_table: {
						title: 'Decision inputs',
						columns: [
							{ key: 'input', label: 'Input' },
							{ key: 'value', label: 'Value', align: 'right' }
						],
						rows: [{ input: 'Mill treatment (x_1)', value: '0.65' }]
					}
				}
			})
		);
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 0 });
		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });

		const starterChip = await screen.findByRole('button', { name: 'What inputs produced solution 1?' });
		await fireEvent.click(starterChip);

		expect(await screen.findByText('Decision inputs')).toBeTruthy();
		expect(screen.getByText('Mill treatment (x_1)')).toBeTruthy();
		expect(screen.getByText('Direct from DESDEO')).toBeTruthy();
	});

	it('calibrates local-estimate fallback & clarification badges, renders ceteris paribus and mutually exclusive options, and gates calculation drawer', async () => {
		api.chat
			.mockResolvedValueOnce(
				ok({
					answer: 'Moving Quality by +0.2 locally corresponds to Option 1 (TotalCost) or Option 2 (Latency).',
					claims: [],
					evidence: [],
					uncertainty: 'none',
					follow_up_questions: ['Explore Latency?'],
					status: 'fallback',
					intent: 'what_if',
					verified: false,
					conversation_id: 5,
					state_id: 42,
					solution_index: 0,
					model_profile: null,
					presentation: {
						is_local_estimate: true,
						calculation_steps: ['Local step rule: delta(TotalCost) ~ (-1) * (-4) * (+0.2) = +0.8'],
						draft_move: {
							target_symbol: 'f_1',
							target_name: 'Quality',
							target_maximize: true,
							current_value: 5.0,
							target_value: 5.2,
							delta: 0.2,
							locality_tier: 'local',
							rho_max: 0.02,
							projections: [
								{
									symbol: 'f_2',
									name: 'TotalCost',
									maximize: false,
									current: 50.0,
									delta: 0.8,
									estimated: 50.8,
									tradeoff_rate: -4.0,
									rho: 0.01
								},
								{
									symbol: 'f_3',
									name: 'Latency',
									maximize: false,
									current: 20.0,
									delta: 0.4,
									estimated: 20.4,
									tradeoff_rate: -2.0,
									rho: 0.01
								}
							],
							mutually_exclusive_options: true,
							ceteris_paribus_objectives: ['Latency'],
							classification: [
								{ symbol: 'f_1', name: 'Quality', nimbus_class: 'Improve until', level: 5.2 },
								{ symbol: 'f_2', name: 'TotalCost', nimbus_class: 'Impair until', level: 50.8 }
							],
							warnings: [],
							calculation_steps: ['Local step rule: delta(TotalCost) ~ (-1) * (-4) * (+0.2) = +0.8'],
							is_local_estimate: true
						}
					}
				})
			)
			.mockResolvedValueOnce(
				ok({
					answer: 'Did you mean WQCity or WQBorder?',
					claims: [],
					evidence: [],
					uncertainty: 'insufficient',
					follow_up_questions: ['Ask about WQCity', 'Ask about WQBorder'],
					status: 'abstained',
					intent: 'explanation',
					verified: false,
					conversation_id: 5,
					state_id: 42,
					solution_index: 0,
					model_profile: null,
					presentation: {
						needs_clarification: true,
						objective_resolutions: []
					}
				})
			)
			.mockResolvedValueOnce(
				ok({
					answer: 'WQCity is 6.25.',
					claims: [],
					evidence: [],
					uncertainty: 'none',
					follow_up_questions: [],
					status: 'verified',
					intent: 'explanation',
					verified: true,
					conversation_id: 5,
					state_id: 42,
					solution_index: 0,
					model_profile: null,
					presentation: {
						objective_resolutions: [{ raw: 'water quality city', symbol: 'f_1', name: 'WQCity', confidence: 'high' }],
						calculation_steps: []
					}
				})
			);

		const { rerender } = render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 0 });
		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });

		// Turn 1: fallback + local estimate + mutually exclusive options + ceteris paribus
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'Improve Quality by 0.2' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		expect(await screen.findByText('Direct from DESDEO · local estimate')).toBeTruthy();
		expect(screen.getByText('Option 1:')).toBeTruthy();
		expect(screen.getByText('Option 2:')).toBeTruthy();
		expect(screen.getByText(/Assumes Latency stay fixed/)).toBeTruthy();
		expect(screen.getByText(/Example draft NIMBUS classification \(Option 1: via TotalCost only\)/)).toBeTruthy();
		expect(screen.getByRole('button', { name: 'Explore Latency?' })).toBeTruthy();

		// Switching solution marks Turn 1's Draft Move as stale and hides its follow-up chips.
		await rerender({ problemId: 7, stateId: 42, solutionIndex: 1 });
		expect(await screen.findByText(/earlier selection/i)).toBeTruthy();
		expect(screen.queryByRole('button', { name: 'Explore Latency?' })).toBeNull();

		// Turn 2: clarification badge
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'What is water quality?' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));
		expect(await screen.findByText('Needs clarification')).toBeTruthy();

		// Turn 3: plain lookup with alias resolution & no calculation_steps must NOT say "How this was calculated"
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'What is water quality city?' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));
		expect(await screen.findByText('Matched terms & details')).toBeTruthy();
		expect(screen.queryAllByText('How this was calculated')).toHaveLength(1); // Only Turn 1 has calc steps
	});

	it('ignores stale in-flight responses after starting a new chat', async () => {
		let resolvePending!: (val: ReturnType<typeof ok>) => void;
		api.chat.mockImplementationOnce(
			() =>
				new Promise((resolve) => {
					resolvePending = resolve;
				})
		);
		render(XNimbusChat, { problemId: 7, stateId: 42, solutionIndex: 0 });
		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });

		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'Slow question' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		// Click "New chat" while Turn 1 is still in flight.
		await fireEvent.click(screen.getByRole('button', { name: 'New chat' }));

		resolvePending(
			ok({
				answer: 'Stale answer that must be discarded.',
				claims: [],
				evidence: [],
				uncertainty: 'none',
				follow_up_questions: [],
				status: 'verified',
				intent: 'explanation',
				verified: true,
				conversation_id: 99,
				state_id: 42,
				solution_index: 0,
				model_profile: null
			})
		);
		await new Promise((r) => setTimeout(r, 20));
		expect(screen.queryByText('Stale answer that must be discarded.')).toBeNull();
	});

	it('applies a Draft Move classification to the preference panel, disables when stale, and renders bound warnings as alerts', async () => {
		const onApplyDraftMove = vi.fn();
		const classification = [
			{ symbol: 'f_1', name: 'WQCity', nimbus_class: 'Improve freely', level: null },
			{ symbol: 'f_3', name: 'RFish', nimbus_class: 'Impair until', level: 4.1 }
		];
		api.chat.mockResolvedValueOnce(
			ok({
				answer: 'In solution 1, pushing WQCity higher reaches its ideal limit.',
				claims: [
					{
						text: 'In solution 1, pushing WQCity higher reaches its ideal limit.',
						claim_type: 'objective_value',
						role: 'guidance',
						evidence_ids: ['f1']
					}
				],
				evidence: [],
				uncertainty: 'none',
				follow_up_questions: ['Improve WQCity more'],
				status: 'verified',
				intent: 'what_if',
				verified: true,
				conversation_id: 5,
				state_id: 42,
				solution_index: 0,
				model_profile: null,
				presentation: {
					is_local_estimate: false,
					draft_move: {
						target_symbol: 'f_1',
						target_name: 'WQCity',
						target_maximize: true,
						current_value: 6.18,
						target_value: 6.34,
						delta: 0.16,
						locality_tier: 'local',
						rho_max: 0.1,
						projections: [],
						mutually_exclusive_options: false,
						ceteris_paribus_objectives: [],
						classification,
						warnings: ['Warning: pushing WQCity further would go higher than its ideal value of 6.34.'],
						calculation_steps: [],
						is_local_estimate: false
					}
				}
			})
		);

		const { rerender } = render(XNimbusChat, {
			problemId: 7,
			stateId: 42,
			solutionIndex: 0,
			fullHeight: true,
			onApplyDraftMove
		});

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'Improve WQCity more' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		expect(await screen.findByText('Preference suggestion')).toBeTruthy();
		expect(screen.queryByText(/· local estimate/)).toBeNull();
		const alertBox = screen.getByRole('alert');
		expect(alertBox.textContent).toContain('higher than its ideal value of 6.34');

		const applyBtn = screen.getByRole<HTMLButtonElement>('button', { name: 'Apply to preference panel' });
		expect(applyBtn.disabled).toBe(false);
		await fireEvent.click(applyBtn);

		expect(onApplyDraftMove).toHaveBeenCalledTimes(1);
		expect(onApplyDraftMove).toHaveBeenCalledWith(classification);
		expect(await screen.findByRole('button', { name: 'Applied to preference panel' })).toBeTruthy();
		expect(screen.getByText(/Sliders updated/)).toBeTruthy();

		// Switching solution marks the card stale and disables the Apply button.
		await rerender({
			problemId: 7,
			stateId: 42,
			solutionIndex: 1,
			fullHeight: true,
			onApplyDraftMove
		});
		const staleApplyBtn = await screen.findByRole<HTMLButtonElement>('button', { name: 'Apply to preference panel' });
		expect(staleApplyBtn.disabled).toBe(true);
	});

	it('disables Apply outside Current solutions and discloses precision nudges and bound limits', async () => {
		const classification = [{ symbol: 'f_1', name: 'WQCity', nimbus_class: 'Improve until', level: 6.1804 }];
		const onApplyDraftMove = vi.fn(() => ({
			values: [6.182],
			nudged: [{ symbol: 'f_1', name: 'WQCity', requested: 6.1804, applied: 6.182 }],
			boundLimited: [{ symbol: 'f_2', name: 'WQBorder', bound: 'ideal' as const, applied: 3.44 }]
		}));
		api.chat.mockResolvedValueOnce(
			ok({
				answer: 'Tiny step suggestion.',
				claims: [],
				evidence: [],
				uncertainty: 'none',
				follow_up_questions: [],
				status: 'verified',
				intent: 'what_if',
				verified: true,
				conversation_id: 6,
				state_id: 42,
				solution_index: 0,
				model_profile: null,
				presentation: {
					is_local_estimate: true,
					draft_move: {
						target_symbol: 'f_1',
						target_name: 'WQCity',
						target_maximize: true,
						current_value: 6.18,
						target_value: 6.1804,
						delta: 0.0004,
						locality_tier: 'local',
						rho_max: 0.001,
						projections: [],
						mutually_exclusive_options: false,
						ceteris_paribus_objectives: [],
						classification,
						warnings: [],
						calculation_steps: [],
						is_local_estimate: true
					}
				}
			})
		);

		const { rerender } = render(XNimbusChat, {
			problemId: 7,
			stateId: 42,
			solutionIndex: 0,
			fullHeight: true,
			canApplyDraftMove: false,
			onApplyDraftMove
		});

		const modelSelect = await screen.findByLabelText('Language model');
		await fireEvent.change(modelSelect, { target: { value: '' } });
		await fireEvent.input(screen.getByLabelText('Question about the current solution'), {
			target: { value: 'Nudge WQCity' }
		});
		await fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

		const disabledBtn = await screen.findByRole<HTMLButtonElement>('button', { name: 'Apply to preference panel' });
		expect(disabledBtn.disabled).toBe(true);
		expect(screen.getByText(/Switch to the Current solutions tab/)).toBeTruthy();

		await rerender({
			problemId: 7,
			stateId: 42,
			solutionIndex: 0,
			fullHeight: true,
			canApplyDraftMove: true,
			onApplyDraftMove
		});
		const enabledBtn = await screen.findByRole<HTMLButtonElement>('button', { name: 'Apply to preference panel' });
		expect(enabledBtn.disabled).toBe(false);
		await fireEvent.click(enabledBtn);

		expect(await screen.findByText(/Precision adjustment applied/)).toBeTruthy();
		expect(screen.getByText(/WQCity \(6\.180.* -> 6\.182.*\)/)).toBeTruthy();
		expect(screen.getByText(/Already within 0\.0015 of bound/)).toBeTruthy();
		expect(screen.getByText(/WQBorder at ideal \(3\.44\)/)).toBeTruthy();
	});
});
