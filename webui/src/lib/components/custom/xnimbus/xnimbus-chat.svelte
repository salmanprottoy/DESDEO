<script module lang="ts">
	export type { StepMoveClass } from './apply-draft-move';

	/** A cited objective value the page can point at (research note I8: sources next to each sentence). */
	export interface SourceSelection {
		solutionIndex: number;
		symbol: string;
		evidenceId: string;
	}
</script>

<script lang="ts">
	import { onMount } from 'svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import Textarea from '$lib/components/ui/textarea/textarea.svelte';
	import { api } from '$lib/api/client';
	import type { components } from '$lib/api/client-types';
	import type { ApplyDraftMoveResult, StepMoveClass } from './apply-draft-move';
	import { glossed } from './glossary';

	type AnswerClaim = components['schemas']['AnswerClaim'];
	type BaseChatResponse = components['schemas']['ChatResponse'];
	type EvidenceFact = components['schemas']['EvidenceFact'];
	type ModelProfile = components['schemas']['ModelProfile'];

	interface ObjectiveResolution {
		raw: string;
		symbol: string;
		name: string;
		confidence: 'high' | 'medium';
	}

	interface PartnerProjection {
		symbol: string;
		name: string;
		maximize: boolean;
		current: number;
		delta: number;
		estimated: number;
		tradeoff_rate: number;
		rho: number;
		bound_warning?: string | null;
		clamped_level?: number | null;
	}

	interface DraftMove {
		target_symbol: string;
		target_name: string;
		target_maximize: boolean;
		current_value: number;
		target_value: number;
		delta: number;
		requested_target?: number | null;
		locality_tier: 'local' | 'rough_local' | 'capped_exploratory';
		rho_max: number;
		projections: PartnerProjection[];
		mutually_exclusive_options: boolean;
		ceteris_paribus_objectives: string[];
		classification: StepMoveClass[];
		warnings: string[];
		calculation_steps: string[];
		is_local_estimate: boolean;
	}

	interface DataTableBlock {
		title: string;
		columns: { key: string; label: string; align?: 'left' | 'right' }[];
		rows: Record<string, string>[];
		footnote?: string | null;
	}

	interface ChatPresentation {
		draft_move?: DraftMove | null;
		data_table?: DataTableBlock | null;
		calculation_steps?: string[];
		objective_resolutions?: ObjectiveResolution[];
		is_local_estimate?: boolean;
		needs_clarification?: boolean;
	}

	type ChatResponse = BaseChatResponse & { presentation?: ChatPresentation | null };
	type ChatStatus = ChatResponse['status'];

	interface Message {
		role: 'user' | 'assistant';
		content: string;
		response?: ChatResponse;
	}

	interface Props {
		problemId: number;
		stateId: number | null;
		solutionIndex: number;
		participantId?: string | null;
		studyCondition?: 'A' | 'B' | null;
		lockLocalModel?: boolean;
		fullHeight?: boolean;
		canApplyDraftMove?: boolean;
		onSourceSelect?: (source: SourceSelection) => void;
		onApplyDraftMove?: (classification: StepMoveClass[]) => ApplyDraftMoveResult | void;
	}

	interface AnswerParts {
		visible: AnswerClaim[];
		details: AnswerClaim[];
		note: string;
	}

	const STATUS_BADGES: Record<ChatStatus, { text: string; tone: string; hint: string }> = {
		verified: {
			text: 'Checked against solver data',
			tone: 'border-teal-200 bg-teal-50 text-teal-800',
			hint: 'Every sentence was checked against computed DESDEO session data.'
		},
		partial: {
			text: 'Partially answered from current data',
			tone: 'border-amber-200 bg-amber-50 text-amber-800',
			hint: 'Answers the part supported by available DESDEO evidence.'
		},
		abstained: {
			text: 'Outside current solution data',
			tone: 'border-slate-200 bg-slate-100 text-slate-700',
			hint: 'Current session evidence does not answer this question.'
		},
		rejected: {
			text: 'Withheld — failed data check',
			tone: 'border-rose-200 bg-rose-50 text-rose-800',
			hint: 'The draft answer did not pass verification and was withheld.'
		},
		blocked: {
			text: 'Read-only suggestion — apply in XNIMBUS',
			tone: 'border-slate-200 bg-slate-100 text-slate-700',
			hint: 'This chat cannot run the solver or edit preferences; apply any suggested move in the XNIMBUS controls.'
		},
		fallback: {
			text: 'Direct from DESDEO',
			tone: 'border-sky-200 bg-sky-50 text-sky-800',
			hint: 'Written directly from computed DESDEO facts without LLM wording.'
		},
		unavailable: {
			text: 'Answer unavailable',
			tone: 'border-slate-200 bg-slate-100 text-slate-700',
			hint: 'Neither a model nor a direct DESDEO summary is available.'
		}
	};

	const MAX_TABLE_ROWS = 6;

	let {
		problemId,
		stateId,
		solutionIndex,
		participantId = null,
		studyCondition = null,
		lockLocalModel = false,
		fullHeight = false,
		canApplyDraftMove = true,
		onSourceSelect,
		onApplyDraftMove
	}: Props = $props();
	let question = $state('');
	let isSending = $state(false);
	let messages = $state<Message[]>([]);
	let error = $state<string | null>(null);
	let conversationId = $state<number | null>(null);
	let models = $state<ModelProfile[]>([]);
	let selectedProfileId = $state<string | null>(null);
	let cloudConsent = $state(false);
	let isLoadingModels = $state(true);
	let loadingModelLabel = $state<string | null>(null);
	let expandedTables = $state<Record<number, boolean>>({});
	let appliedMoves = $state<Record<number, boolean>>({});
	let applyFeedback = $state<Record<number, ApplyDraftMoveResult>>({});
	let activation = 0;
	let chatGeneration = 0;
	let lastProblemId: number | null = null;

	let selectableModels = $derived(
		lockLocalModel ? models.filter((model) => model.deployment === 'local') : models
	);
	let selectedProfile = $derived(selectableModels.find((model) => model.profile_id === selectedProfileId) ?? null);
	let cloudSelected = $derived(!lockLocalModel && selectedProfile?.deployment === 'cloud');
	let canSend = $derived(
		stateId !== null &&
			!isSending &&
			loadingModelLabel === null &&
			question.trim().length > 0 &&
			(!cloudSelected || cloudConsent)
	);
	let starterQuestions = $derived([
		`Show impact analysis for solution ${solutionIndex + 1}`,
		`Explain solution ${solutionIndex + 1} in plain language`,
		`Which objectives have active trade-offs in solution ${solutionIndex + 1}?`,
		`What inputs produced solution ${solutionIndex + 1}?`
	]);

	$effect(() => {
		const nextProblemId = problemId;
		if (lastProblemId !== null && nextProblemId === lastProblemId) return;
		lastProblemId = nextProblemId;
		chatGeneration += 1;
		conversationId = null;
		messages = [];
		expandedTables = {};
		appliedMoves = {};
		applyFeedback = {};
		isSending = false;
	});

	$effect(() => {
		stateId;
		solutionIndex;
		appliedMoves = {};
		applyFeedback = {};
	});

	onMount(async () => {
		try {
			const { data, error: apiError } = await api.GET('/method/xnimbus/chat/models');
			if (apiError || !data) throw new Error('Unable to load configured chat models.');
			const loadedModels = data.models;
			models = loadedModels;
			const visible = lockLocalModel ? loadedModels.filter((m) => m.deployment === 'local') : loadedModels;
			const defaultOk = visible.some((m) => m.profile_id === data.default_profile_id);
			selectedProfileId = defaultOk ? (data.default_profile_id ?? null) : (visible[0]?.profile_id ?? null);
		} catch (caught) {
			error = caught instanceof Error ? caught.message : 'Unable to load configured chat models.';
		} finally {
			isLoadingModels = false;
		}
	});

	function fmtNum(value: number): string {
		const abs = Math.abs(value);
		if (abs === 0) return '0';
		if (abs >= 0.9995) return value.toFixed(2);
		if (abs >= 0.001) return Number(value.toPrecision(3)).toString();
		return value.toFixed(6);
	}

	function fmtSigned(value: number): string {
		const text = fmtNum(value);
		return value > 0 ? `+${text}` : text;
	}

	/** Format two numbers with enough decimals (up to 6) so small steps never collide (e.g. 6.247 -> 6.252). */
	function fmtPair(first: number, second: number): [string, string] {
		let a = fmtNum(first);
		let b = fmtNum(second);
		if (first === second) return [a, b];
		for (let digits = 2; digits <= 6; digits += 1) {
			if (a !== b) break;
			a = first.toFixed(digits);
			b = second.toFixed(digits);
		}
		return [a, b];
	}

	function formatValue(value: unknown): string {
		if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toPrecision(6);
		return JSON.stringify(value);
	}

	function describeFact(fact: EvidenceFact): string {
		const { symbol, value, ...rest } = fact.value as { symbol?: string; value?: unknown };
		const index = fact.source.solution_index;
		const where = typeof index === 'number' ? ` (solution ${index + 1})` : '';
		if (symbol !== undefined && value !== undefined) {
			return `${fact.kind.replaceAll('_', ' ')}: ${symbol} = ${formatValue(value)}${where}`;
		}
		const shown = symbol !== undefined ? { symbol, ...rest } : fact.value;
		return `${fact.kind.replaceAll('_', ' ')}: ${JSON.stringify(shown)}${where}`;
	}

	function sourceLabel(fact: EvidenceFact): string {
		const value = fact.value as { name?: unknown; symbol?: unknown; value?: unknown };
		const name = typeof value.name === 'string' ? value.name : typeof value.symbol === 'string' ? value.symbol : null;
		const index = fact.source.solution_index;
		const where = typeof index === 'number' ? ` · solution ${index + 1}` : '';
		if (fact.kind === 'objective_value' && name !== null && typeof value.value === 'number') {
			return `${name} ${value.value.toFixed(2)}${where}`;
		}
		const kind = fact.kind.replaceAll('_', ' ');
		return `${name !== null ? `${name} ${kind}` : kind}${where}`;
	}

	function sourceTarget(fact: EvidenceFact): SourceSelection | null {
		const value = fact.value as { symbol?: unknown };
		const index = fact.source.solution_index;
		if (fact.kind !== 'objective_value' || typeof value.symbol !== 'string' || typeof index !== 'number') return null;
		return { solutionIndex: index, symbol: value.symbol, evidenceId: fact.evidence_id };
	}

	/** Show 2 prose claims when no card/table is attached, or 1 lead claim above a card/table. */
	function answerParts(response: ChatResponse): AnswerParts | null {
		if (response.claims.length === 0) return null;
		const shown = response.claims.map((claim) => claim.text.trim()).join(' ');
		if (!response.answer.startsWith(shown)) return null;
		const hasPrimaryBlock = Boolean(response.presentation?.draft_move || response.presentation?.data_table);
		const visibleCount = hasPrimaryBlock ? 1 : 2;
		return {
			visible: response.claims.slice(0, visibleCount),
			details: response.claims.slice(visibleCount),
			note: response.answer.slice(shown.length).trim()
		};
	}

	function factsFor(claim: AnswerClaim, response: ChatResponse): EvidenceFact[] {
		return response.evidence.filter((fact) => claim.evidence_ids.includes(fact.evidence_id));
	}

	function visibleFacts(claims: AnswerClaim[], response: ChatResponse): EvidenceFact[] {
		const seen = new Set<string>();
		const out: EvidenceFact[] = [];
		for (const claim of claims) {
			for (const fact of factsFor(claim, response)) {
				if (!seen.has(fact.evidence_id)) {
					seen.add(fact.evidence_id);
					out.push(fact);
				}
			}
		}
		return out;
	}

	function badgeFor(response: ChatResponse): { text: string; tone: string; hint: string } {
		if (response.presentation?.needs_clarification) {
			return {
				text: 'Needs clarification',
				tone: 'border-slate-300 bg-slate-100 text-slate-800',
				hint: 'Multiple objectives matched your wording; choose one to continue.'
			};
		}
		if (
			response.presentation?.is_local_estimate &&
			(response.status === 'verified' || response.status === 'fallback' || response.status === 'partial')
		) {
			const prefix =
				response.status === 'fallback'
					? 'Direct from DESDEO'
					: response.status === 'partial'
						? 'Partial answer'
						: 'Solver-grounded';
			return {
				text: `${prefix} · local estimate`,
				tone:
					response.status === 'partial'
						? 'border-amber-200 bg-amber-50 text-amber-800'
						: 'border-slate-300 bg-slate-100 text-slate-800',
				hint: 'Computed from verified KKT multipliers; holds locally near this solution.'
			};
		}
		return STATUS_BADGES[response.status];
	}

	function localityPill(tier: DraftMove['locality_tier']): { text: string; tone: string } {
		if (tier === 'capped_exploratory') {
			return { text: 'Capped exploratory step', tone: 'border-amber-300 bg-amber-50 text-amber-900' };
		}
		if (tier === 'rough_local') {
			return { text: 'Rough local estimate', tone: 'border-amber-300 bg-amber-50 text-amber-900' };
		}
		return { text: 'Local KKT estimate', tone: 'border-slate-300 bg-slate-100 text-slate-700' };
	}

	function errorDetail(data: unknown, fallback: string): string {
		if (typeof data === 'object' && data !== null && 'detail' in data && typeof data.detail === 'string') {
			return data.detail;
		}
		return fallback;
	}

	async function askQuestion(text: string = question) {
		const message = text.trim();
		if (!message || stateId === null || isSending || (cloudSelected && !cloudConsent)) return;

		const requestGen = chatGeneration;
		question = '';
		error = null;
		messages = [...messages, { role: 'user', content: message }];
		isSending = true;

		try {
			const requestBody: components['schemas']['ChatRequest'] & {
				participant_id?: string;
				study_condition?: 'A' | 'B';
			} = {
				problem_id: problemId,
				state_id: stateId,
				solution_index: solutionIndex,
				message,
				conversation_id: conversationId,
				model_profile_id: selectedProfileId,
				use_model: selectedProfileId !== null,
				cloud_consent: cloudSelected && cloudConsent,
				...(participantId ? { participant_id: participantId } : {}),
				...(studyCondition ? { study_condition: studyCondition } : {})
			};
			const { data, error: apiError, response } = await api.POST('/method/xnimbus/chat', {
				body: requestBody
			});
			if (requestGen !== chatGeneration) return;
			if (apiError || !data) {
				throw new Error(errorDetail(apiError, `Request failed (${response.status})`));
			}
			const chat = data as ChatResponse;
			conversationId = chat.conversation_id;
			messages = [...messages, { role: 'assistant', content: chat.answer, response: chat }];
		} catch (caught) {
			if (requestGen !== chatGeneration) return;
			error = caught instanceof Error ? caught.message : 'Unable to send the question.';
		} finally {
			if (requestGen === chatGeneration) isSending = false;
		}
	}

	function resetConversation() {
		chatGeneration += 1;
		conversationId = null;
		messages = [];
		expandedTables = {};
		appliedMoves = {};
		error = null;
		isSending = false;
	}

	async function changeModel(event: Event) {
		const value = (event.currentTarget as HTMLSelectElement).value;
		selectedProfileId = value || null;
		cloudConsent = false;
		resetConversation();
		const profile = models.find((model) => model.profile_id === value);
		if (profile?.provider !== 'local') return;
		// On CSC Roihu only the selected model is kept in GPU memory; selecting one loads it.
		const current = ++activation;
		loadingModelLabel = profile.label;
		try {
			const { data, error: apiError } = await api.POST('/method/xnimbus/chat/models/activate', {
				body: { model_profile_id: profile.profile_id }
			});
			if (current !== activation) return;
			if (apiError || !data) error = errorDetail(apiError, `Could not load ${profile.label}.`);
		} catch (caught) {
			if (current === activation) {
				error = caught instanceof Error ? caught.message : `Could not load ${profile.label}.`;
			}
		} finally {
			if (current === activation) loadingModelLabel = null;
		}
	}
</script>

{#snippet sentence(text: string)}
	{#each glossed(text) as segment, segmentIndex (segmentIndex)}
		{#if segment.definition}
			<abbr class="cursor-help underline decoration-gray-400 decoration-dotted" title={segment.definition}
				>{segment.text}</abbr
			>
		{:else}{segment.text}{/if}
	{/each}
{/snippet}

{#snippet sourceChips(facts: EvidenceFact[])}
	{#if facts.length > 0}
		<ul class="mt-0.5 flex flex-wrap gap-1" aria-label="Sources">
			{#each facts as fact (fact.evidence_id)}
				{@const target = sourceTarget(fact)}
				<li>
					{#if target && onSourceSelect}
						<button
							type="button"
							class="rounded-full border border-blue-200 bg-blue-50 px-1.5 text-[11px] text-blue-800 hover:bg-blue-100"
							title={`${describeFact(fact)} — show in the solution table`}
							onclick={() => onSourceSelect(target)}
						>
							{sourceLabel(fact)}
						</button>
					{:else}
						<span
							class="rounded-full border border-gray-200 bg-white px-1.5 text-[11px] text-gray-600"
							title={describeFact(fact)}
						>
							{sourceLabel(fact)}
						</span>
					{/if}
				</li>
			{/each}
		</ul>
	{/if}
{/snippet}

{#snippet sources(claim: AnswerClaim, response: ChatResponse)}
	{@render sourceChips(factsFor(claim, response))}
{/snippet}

{#snippet draftMoveCard(move: DraftMove, isStale: boolean, msgStateId: number, msgSolIdx: number, msgIndex: number)}
	{@const pill = move.is_local_estimate
		? localityPill(move.locality_tier)
		: { text: 'Preference suggestion', tone: 'border-sky-200 bg-sky-50 text-sky-800' }}
	{@const [goalCur, goalTgt] = fmtPair(move.current_value, move.target_value)}
	{@const isApplied = Boolean(appliedMoves[msgIndex])}
	<div class="mt-2 rounded-md border border-slate-300 bg-white p-2.5 text-xs" aria-label="Draft move to test">
		{#if isStale}
			<p class="mb-1.5 rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600">
				From state {msgStateId}, solution {msgSolIdx + 1} (earlier selection)
			</p>
		{/if}
		<div class="flex items-center justify-between gap-2 border-b border-slate-100 pb-1.5">
			<span class="font-semibold text-slate-800">Draft move to test</span>
			<span class="rounded-full border px-2 py-0.5 text-[10px] font-medium {pill.tone}">{pill.text}</span>
		</div>
		<dl class="mt-2 space-y-1.5">
			<div>
				<dt class="text-[11px] font-medium text-slate-500">Your goal</dt>
				<dd class="tabular-nums text-slate-900">
					{move.target_name}: {goalCur} → {goalTgt} ({fmtSigned(move.delta)})
				</dd>
			</div>
			<div>
				{#if move.projections.length > 0}
					<dt class="text-[11px] font-medium text-slate-500">
						{move.mutually_exclusive_options
							? 'Estimated local trade-off (mutually exclusive single-partner options)'
							: 'Estimated local trade-off'}
					</dt>
					<dd class="space-y-0.5 tabular-nums text-slate-800">
						{#each move.projections as proj, projIdx (proj.symbol)}
							{@const [pCur, pEst] = fmtPair(proj.current, proj.estimated)}
							<p>
								{#if move.mutually_exclusive_options}
									<strong>Option {projIdx + 1}:</strong>{' '}
								{/if}
								{proj.name}: {pCur} → ≈{pEst} ({fmtSigned(proj.delta)})
							</p>
						{/each}
					</dd>
				{:else}
					<p class="text-[11px] text-slate-600">
						Local KKT trade-off rates are unavailable for this move; clicking Iterate computes exact solver values.
					</p>
				{/if}
			</div>
			{#if move.ceteris_paribus_objectives.length > 0}
				<p class="text-[11px] text-slate-600">
					Assumes {move.ceteris_paribus_objectives.join(' and ')} stay fixed at their current values.
				</p>
			{/if}
			{#if move.warnings.length > 0}
				<div
					role="alert"
					class="rounded border border-amber-300 bg-amber-50 px-2 py-1.5 text-[11px] text-amber-950"
				>
					{#each move.warnings as warn, warnIdx (warnIdx)}
						<p>{warn}</p>
					{/each}
				</div>
			{/if}
			{#if move.classification.length > 0}
				<div>
					<dt class="text-[11px] font-medium text-slate-500">
						{move.mutually_exclusive_options && move.projections.length > 0
							? `Example draft NIMBUS classification (Option 1: via ${move.projections[0].name} only)`
							: 'Draft NIMBUS classification'}
					</dt>
					<dd class="mt-1 flex flex-wrap gap-1">
						{#each move.classification as entry (entry.symbol)}
							{@const levelText =
								entry.level !== null && entry.level !== undefined
									? entry.symbol === move.target_symbol
										? goalTgt
										: fmtNum(entry.level)
									: null}
							<span class="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[11px] text-slate-800">
								<strong>{entry.name}:</strong>
								{entry.nimbus_class}{#if levelText !== null}
									{' '}{levelText}
								{/if}
							</span>
						{/each}
					</dd>
				</div>
			{/if}
		</dl>
		{#if onApplyDraftMove && move.classification.length > 0}
			{@const feedback = applyFeedback[msgIndex]}
			<div class="mt-2 space-y-1.5 border-t border-slate-100 pt-2">
				<div class="flex flex-wrap items-center justify-between gap-2">
					<Button
						type="button"
						size="sm"
						variant={isApplied ? 'secondary' : 'default'}
						disabled={isStale || !canApplyDraftMove}
						title={isStale
							? `Switch back to state ${msgStateId}, solution ${msgSolIdx + 1} to apply this move`
							: !canApplyDraftMove
								? 'Switch to the Current solutions tab to apply this move to the preference sliders'
								: 'Copy these suggested classification values into the left XNIMBUS preference sliders'}
						onclick={() => {
							const result = onApplyDraftMove?.(move.classification);
							appliedMoves = { ...appliedMoves, [msgIndex]: true };
							if (result) {
								applyFeedback = { ...applyFeedback, [msgIndex]: result };
							}
						}}
					>
						{isApplied ? 'Applied to preference panel' : 'Apply to preference panel'}
					</Button>
					<span class="text-[11px] text-slate-600">
						{#if !canApplyDraftMove}
							Switch to the Current solutions tab to apply this move to the preference sliders.
						{:else if isApplied}
							Sliders updated — review them on the left, then click Iterate.
						{:else}
							Prefills sliders only; click Iterate to compute new solutions.
						{/if}
					</span>
				</div>
				{#if isApplied && feedback && feedback.nudged.length > 0}
					<p class="rounded border border-sky-200 bg-sky-50 px-2 py-1 text-[11px] text-sky-900">
						Precision adjustment applied to clear the 0.001 slider tolerance:
						{feedback.nudged
							.map((n) => {
								const [reqStr, appStr] = fmtPair(n.requested, n.applied);
								return `${n.name} (${reqStr} -> ${appStr})`;
							})
							.join(', ')}.
					</p>
				{/if}
				{#if isApplied && feedback && feedback.boundLimited.length > 0}
					<p class="rounded border border-amber-300 bg-amber-50 px-2 py-1 text-[11px] text-amber-950">
						Already within 0.0015 of bound (cannot move further on sliders):
						{feedback.boundLimited
							.map((b) => `${b.name} at ${b.bound} (${fmtNum(b.applied)})`)
							.join(', ')}.
					</p>
				{/if}
			</div>
		{:else}
			<p class="mt-2 border-t border-slate-100 pt-1.5 text-[11px] text-slate-600">
				This chat is read-only. Adjust these levels in the XNIMBUS panel if they fit your priorities, then click
				<strong>Iterate</strong> to compute the real solver solution.
			</p>
		{/if}
	</div>
{/snippet}

{#snippet miniTable(table: DataTableBlock, msgIndex: number)}
	{@const showAll = Boolean(expandedTables[msgIndex])}
	{@const visibleRows = showAll ? table.rows : table.rows.slice(0, MAX_TABLE_ROWS)}
	<div class="mt-2 rounded-md border border-slate-200 bg-white p-2 text-xs">
		<p class="mb-1 text-[11px] font-semibold text-slate-700">{table.title}</p>
		<div class="overflow-x-auto">
			<table class="w-full border-collapse text-left">
				<thead>
					<tr class="border-b border-slate-200 text-[11px] text-slate-500">
						{#each table.columns as col (col.key)}
							<th class="py-1 pr-2 font-medium {col.align === 'right' ? 'text-right' : 'text-left'}">{col.label}</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each visibleRows as row, rowIdx (rowIdx)}
						<tr class="border-b border-slate-100 last:border-0">
							{#each table.columns as col (col.key)}
								<td
									class="py-1 pr-2 text-slate-800 {col.align === 'right'
										? 'text-right tabular-nums'
										: 'text-left'}"
								>
									{row[col.key] ?? '—'}
								</td>
							{/each}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		{#if table.rows.length > MAX_TABLE_ROWS}
			<button
				type="button"
				class="mt-1 text-[11px] text-blue-700 hover:underline"
				onclick={() => (expandedTables = { ...expandedTables, [msgIndex]: !showAll })}
			>
				{showAll ? 'Show fewer rows' : `Show all ${table.rows.length} rows`}
			</button>
		{/if}
		{#if table.footnote}
			<p class="mt-1 text-[11px] text-slate-500">{table.footnote}</p>
		{/if}
	</div>
{/snippet}

<section
	class={fullHeight
		? 'flex h-[calc(100vh-3.5rem)] flex-col rounded-lg border bg-white p-3 shadow-sm'
		: 'rounded-lg border bg-white p-3 shadow-sm'}
	aria-labelledby="xnimbus-chat-title"
>
	<div class="mb-2 flex items-center justify-between gap-2">
		<h2 id="xnimbus-chat-title" class="text-sm font-semibold">Ask about solution {solutionIndex + 1}</h2>
		<div class="flex items-center gap-2">
			<span class="text-xs text-gray-500">State {stateId ?? '—'}</span>
			{#if messages.length > 0}
				<Button variant="ghost" size="sm" onclick={resetConversation} disabled={isSending}>New chat</Button>
			{/if}
		</div>
	</div>

	<div class="mb-3 space-y-1">
		<label for="xnimbus-chat-model" class="text-xs font-medium text-gray-700">Language model</label>
		<select
			id="xnimbus-chat-model"
			class="w-full rounded border px-2 py-1 text-xs"
			value={selectedProfileId ?? ''}
			disabled={isLoadingModels || isSending || loadingModelLabel !== null}
			onchange={changeModel}
		>
			<option value="">Computed fallback only</option>
			{#each selectableModels as model (model.profile_id)}
				<option value={model.profile_id}>{model.label}{model.deployment === 'cloud' ? ' · cloud' : ''}</option>
			{/each}
		</select>
		{#if loadingModelLabel !== null}
			<p class="text-xs text-blue-700" role="status">
				Loading {loadingModelLabel} into GPU memory… other models are unloaded first.
			</p>
		{:else if cloudSelected && selectedProfile}
			<label class="flex items-start gap-2 rounded border border-amber-200 bg-amber-50 p-2 text-xs text-amber-900">
				<input type="checkbox" bind:checked={cloudConsent} class="mt-0.5" />
				<span>
					Allow this chat session to send XNIMBUS evidence to {selectedProfile.provider}. No cloud
					request is made without this consent.
				</span>
			</label>
		{:else if selectedProfile}
			<p class="text-xs text-green-700">
				{selectedProfile.host
					? `Runs on ${selectedProfile.host}; evidence is not sent to any third party.`
					: 'Local model; evidence stays on this server.'}
			</p>
		{:else if !isLoadingModels}
			<p class="text-xs text-gray-500">No model selected. Answers use the deterministic fallback.</p>
		{/if}
	</div>

	<div
		class={fullHeight ? 'mb-3 min-h-0 flex-1 space-y-2 overflow-y-auto pr-1' : 'mb-3 max-h-96 space-y-2 overflow-y-auto'}
		aria-live="polite"
	>
		{#if messages.length === 0}
			<p class="text-xs text-gray-500">
				Ask in plain language about impact analysis, trade-off rankings, objective values, decision inputs, or
				preference steps. Every answer is checked against computed DESDEO data.
			</p>
			{#if stateId !== null}
				<div class="flex flex-wrap gap-1 pt-1" aria-label="Starter questions">
					{#each starterQuestions as starter (starter)}
						<button
							type="button"
							class="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs text-slate-700 hover:bg-slate-100"
							disabled={isSending || (cloudSelected && !cloudConsent)}
							onclick={() => void askQuestion(starter)}
						>
							{starter}
						</button>
					{/each}
				</div>
			{/if}
		{:else}
			{#each messages as message, index (index)}
				{@const isLatest = index === messages.length - 1}
				<div
					class={message.role === 'user'
						? 'ml-6 rounded bg-blue-50 p-2 text-sm'
						: 'mr-6 rounded bg-gray-50 p-2 text-sm'}
				>
					{#if !message.response}
						<p>{message.content}</p>
					{:else}
						{@const response = message.response}
						{@const parts = answerParts(response)}
						{@const pres = response.presentation}
						{@const calcSteps = pres?.calculation_steps ?? []}
						{@const resolutions = pres?.objective_resolutions ?? []}
						{@const badge = badgeFor(response)}
						{@const hasCalcSteps = calcSteps.length > 0}
						{@const hasDrawer =
							hasCalcSteps ||
							resolutions.length > 0 ||
							(parts !== null && parts.details.length > 0) ||
							(parts === null && response.claims.length > 0)}
						{@const isStale = response.state_id !== stateId || response.solution_index !== solutionIndex}

						<!-- Chunk 1: Direct takeaway + clickable source chips -->
						{#if parts}
							<p>
								{#each parts.visible as claim, cIdx (cIdx)}
									{#if cIdx > 0}{' '}{/if}<span>{@render sentence(claim.text.trim())}</span>
								{/each}
							</p>
							{@render sourceChips(visibleFacts(parts.visible, response))}
							{#if parts.note}
								<p class="mt-1 text-xs text-amber-800 italic">{parts.note}</p>
							{/if}
						{:else}
							<p>{@render sentence(message.content)}</p>
						{/if}

						<!-- Chunk 2: At most ONE primary structured block (Draft Move card OR Mini-Table) -->
						{#if pres?.draft_move}
							{@render draftMoveCard(pres.draft_move, isStale, response.state_id, response.solution_index, index)}
						{:else if pres?.data_table}
							{@render miniTable(pres.data_table, index)}
						{/if}

						<!-- Chunk 3: Calibrated trust badge + unified disclosure drawer -->
						<div class="mt-2 flex flex-wrap items-center gap-2">
							<span
								class="inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium {badge.tone}"
								title={badge.hint}
							>
								{badge.text}
							</span>
						</div>

						{#if hasDrawer}
							<details class="mt-1.5 text-xs">
								<summary class="cursor-pointer text-xs text-gray-600">
									{#if hasCalcSteps}
										How this was calculated
									{:else if parts && parts.details.length > 0}
										More detail ({parts.details.length}
										{parts.details.length === 1 ? 'sentence' : 'sentences'})
									{:else if resolutions.length > 0}
										Matched terms &amp; details
									{:else}
										Evidence ({response.evidence.length}
										{response.evidence.length === 1 ? 'item' : 'items'})
									{/if}
								</summary>
								<div class="mt-1.5 space-y-1.5 border-l-2 border-slate-200 pl-2">
									{#if calcSteps.length > 0}
										<ul class="space-y-0.5 text-slate-700">
											{#each calcSteps as step, stepIdx (stepIdx)}
												<li class="tabular-nums">{step}</li>
											{/each}
										</ul>
									{/if}
									{#if parts && parts.details.length > 0}
										<ul class="space-y-1 text-sm">
											{#each parts.details as claim, claimIndex (claimIndex)}
												<li>
													<p>{@render sentence(claim.text)}</p>
													{@render sources(claim, response)}
												</li>
											{/each}
										</ul>
									{:else if !parts && response.claims.length > 0}
										<ul class="space-y-1">
											{#each response.claims as claim, claimIndex (claimIndex)}
												<li>
													<p class="font-medium">{claim.text}</p>
													{@render sources(claim, response)}
												</li>
											{/each}
										</ul>
									{/if}
									{#if resolutions.length > 0}
										<p class="text-[11px] text-slate-500">
											Matched: {resolutions.map((r) => `"${r.raw}" → ${r.name}`).join(', ')}
										</p>
									{/if}
									<p class="text-[11px] text-gray-500">
										State {response.state_id}, solution {response.solution_index + 1} · status: {response.status}
										{#if response.model_profile}
											· {response.model_profile.label}{response.model_profile.deployment === 'cloud'
												? ' · cloud'
												: ''}
										{/if}
									</p>
								</div>
							</details>
						{:else}
							<p class="mt-1 text-[11px] text-gray-500">
								State {response.state_id}, solution {response.solution_index + 1}
								{#if response.model_profile}
									· {response.model_profile.label}{response.model_profile.deployment === 'cloud'
										? ' · cloud'
										: ''}
								{/if}
							</p>
						{/if}

						<!-- Chunk 4: Context-aware follow-up chips (latest active turn only) -->
						{#if isLatest && !isStale && response.follow_up_questions.length > 0}
							<div class="mt-2 flex flex-wrap gap-1" aria-label="Suggested follow-ups">
								{#each response.follow_up_questions.slice(0, 3) as followUp, followUpIndex (followUpIndex)}
									<button
										type="button"
										class="rounded border px-2 py-0.5 text-xs text-gray-700 hover:bg-gray-100"
										disabled={isSending || stateId === null || (cloudSelected && !cloudConsent)}
										onclick={() => void askQuestion(followUp)}
									>
										{followUp}
									</button>
								{/each}
							</div>
						{/if}
					{/if}
				</div>
			{/each}
		{/if}
	</div>

	{#if error}
		<p class="mb-2 text-xs text-red-600" role="alert">{error}</p>
	{/if}

	<form
		class="space-y-2"
		onsubmit={(event) => {
			event.preventDefault();
			void askQuestion();
		}}
	>
		<Textarea
			bind:value={question}
			disabled={stateId === null || isSending}
			placeholder={stateId === null ? 'Select an XNIMBUS solution first.' : 'Ask a question in plain language...'}
			rows={2}
			aria-label="Question about the current solution"
			onkeydown={(event) => {
				// Enter sends; Shift+Enter adds a new line; ignore Enter while an IME is composing text.
				if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
				event.preventDefault();
				if (canSend) void askQuestion();
			}}
		/>
		<Button type="submit" size="sm" disabled={!canSend}>
			{isSending ? 'Checking...' : 'Ask'}
		</Button>
	</form>
</section>
