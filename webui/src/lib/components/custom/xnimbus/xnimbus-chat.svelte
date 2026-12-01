<script module lang="ts">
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
	import { glossed } from './glossary';

	type AnswerClaim = components['schemas']['AnswerClaim'];
	type ChatResponse = components['schemas']['ChatResponse'];
	type EvidenceFact = components['schemas']['EvidenceFact'];
	type ModelProfile = components['schemas']['ModelProfile'];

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
		onSourceSelect?: (source: SourceSelection) => void;
	}

	interface AnswerParts {
		lead: AnswerClaim;
		details: AnswerClaim[];
		note: string;
	}

	const STATUS_LABELS: Record<ChatStatus, { text: string; tone: string }> = {
		verified: { text: 'Every sentence verified against DESDEO evidence', tone: 'text-green-700' },
		partial: { text: 'Partly answered using verified DESDEO evidence', tone: 'text-amber-700' },
		abstained: { text: 'The available evidence does not answer this', tone: 'text-gray-600' },
		rejected: { text: 'The model answer failed verification and was withheld', tone: 'text-red-700' },
		blocked: { text: 'Use the XNIMBUS controls to change the session', tone: 'text-gray-600' },
		fallback: { text: 'Computed fallback; model output was unavailable or withheld', tone: 'text-amber-700' },
		unavailable: { text: 'No model or computed answer is available', tone: 'text-gray-600' }
	};

	let { problemId, stateId, solutionIndex, onSourceSelect }: Props = $props();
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
	let activation = 0;

	let selectedProfile = $derived(models.find((model) => model.profile_id === selectedProfileId) ?? null);
	let cloudSelected = $derived(selectedProfile?.deployment === 'cloud');
	let canSend = $derived(
		stateId !== null &&
			!isSending &&
			loadingModelLabel === null &&
			question.trim().length > 0 &&
			(!cloudSelected || cloudConsent)
	);

	$effect(() => {
		void problemId;
		conversationId = null;
		messages = [];
	});

	onMount(async () => {
		try {
			const { data, error: apiError } = await api.GET('/method/xnimbus/chat/models');
			if (apiError || !data) throw new Error('Unable to load configured chat models.');
			models = data.models;
			selectedProfileId = data.default_profile_id ?? null;
		} catch (caught) {
			error = caught instanceof Error ? caught.message : 'Unable to load configured chat models.';
		} finally {
			isLoadingModels = false;
		}
	});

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

	/** One sentence first, the rest under "More detail"; any server note (partial answers) stays visible. */
	function answerParts(response: ChatResponse): AnswerParts | null {
		if (response.claims.length === 0) return null;
		const shown = response.claims.map((claim) => claim.text.trim()).join(' ');
		if (!response.answer.startsWith(shown)) return null;
		const [lead, ...details] = response.claims;
		return { lead, details, note: response.answer.slice(shown.length).trim() };
	}

	function factsFor(claim: AnswerClaim, response: ChatResponse): EvidenceFact[] {
		return response.evidence.filter((fact) => claim.evidence_ids.includes(fact.evidence_id));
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

		question = '';
		error = null;
		messages = [...messages, { role: 'user', content: message }];
		isSending = true;

		try {
			const { data, error: apiError, response } = await api.POST('/method/xnimbus/chat', {
				body: {
					problem_id: problemId,
					state_id: stateId,
					solution_index: solutionIndex,
					message,
					conversation_id: conversationId,
					model_profile_id: selectedProfileId,
					use_model: selectedProfileId !== null,
					cloud_consent: cloudSelected && cloudConsent
				}
			});
			if (apiError || !data) {
				throw new Error(errorDetail(apiError, `Request failed (${response.status})`));
			}
			const chat = data;
			conversationId = chat.conversation_id;
			messages = [...messages, { role: 'assistant', content: chat.answer, response: chat }];
		} catch (caught) {
			error = caught instanceof Error ? caught.message : 'Unable to send the question.';
		} finally {
			isSending = false;
		}
	}

	function resetConversation() {
		conversationId = null;
		messages = [];
		error = null;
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

{#snippet sources(claim: AnswerClaim, response: ChatResponse)}
	{@const facts = factsFor(claim, response)}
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

<section class="rounded-lg border bg-white p-3 shadow-sm" aria-labelledby="xnimbus-chat-title">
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
			{#each models as model (model.profile_id)}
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

	<div class="mb-3 max-h-80 space-y-2 overflow-y-auto" aria-live="polite">
		{#if messages.length === 0}
			<p class="text-xs text-gray-500">
				Ask about objective values, comparisons, active objectives, or reliable trade-off evidence.
				Every displayed sentence is checked against the computed evidence.
			</p>
		{:else}
			{#each messages as message, index (index)}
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
						{#if parts}
							<p>{@render sentence(parts.lead.text)}</p>
							{@render sources(parts.lead, response)}
							{#if parts.note}
								<p class="mt-1 text-xs text-amber-800 italic">{parts.note}</p>
							{/if}
							{#if parts.details.length > 0}
								<details class="mt-1 text-sm">
									<summary class="cursor-pointer text-xs text-gray-600">
										More detail ({parts.details.length}
										{parts.details.length === 1 ? 'sentence' : 'sentences'})
									</summary>
									<ul class="mt-1 space-y-1">
										{#each parts.details as claim, claimIndex (claimIndex)}
											<li>
												<p>{@render sentence(claim.text)}</p>
												{@render sources(claim, response)}
											</li>
										{/each}
									</ul>
								</details>
							{/if}
						{:else}
							<p>{@render sentence(message.content)}</p>
							{#if response.claims.length > 0}
								<details class="mt-1 text-xs">
									<summary class="cursor-pointer text-gray-600">
										Evidence ({response.evidence.length}
										{response.evidence.length === 1 ? 'item' : 'items'})
									</summary>
									<ul class="mt-1 space-y-1">
										{#each response.claims as claim, claimIndex (claimIndex)}
											<li>
												<p class="font-medium">{claim.text}</p>
												{@render sources(claim, response)}
											</li>
										{/each}
									</ul>
								</details>
							{/if}
						{/if}
						<p class="mt-1 text-xs {STATUS_LABELS[response.status].tone}">
							{STATUS_LABELS[response.status].text}
						</p>
						<p class="text-xs text-gray-500">
							State {response.state_id}, solution {response.solution_index + 1}
							{#if response.model_profile}
								· {response.model_profile.label}{response.model_profile.deployment === 'cloud'
									? ' · cloud'
									: ''}
							{/if}
						</p>
						{#if response.follow_up_questions.length > 0}
							<div class="mt-2 flex flex-wrap gap-1">
								{#each response.follow_up_questions as followUp, followUpIndex (followUpIndex)}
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
			placeholder={stateId === null ? 'Select an XNIMBUS solution first.' : 'Ask a question...'}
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
