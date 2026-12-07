import { expect, test } from '@playwright/test';

const BASE_URL = process.env.E2E_BASE_URL ?? 'http://localhost:5173';
const USERNAME = process.env.E2E_USERNAME ?? 'analyst';
const PASSWORD = process.env.E2E_PASSWORD ?? 'analyst';

test.describe('XNIMBUS authenticated experiment & grounded chat E2E', () => {
	test('user logs in, generates solutions, chats with LLM, applies suggestion, and reiterates', async ({
		page
	}) => {
		test.setTimeout(180_000);

		// 1. Login on /home -> redirects to /dashboard
		await page.goto(`${BASE_URL}/home`);
		await page.locator('#username').fill(USERNAME);
		await page.locator('#password').fill(PASSWORD);
		await page.getByRole('button', { name: 'Login' }).click();
		await page.waitForURL('**/dashboard');

		// 2. Open Explainable NIMBUS from the dashboard
		const xnimbusCard = page.locator('div', { hasText: 'Explainable NIMBUS' }).filter({
			has: page.getByRole('button', { name: 'Start' })
		});
		await xnimbusCard.getByRole('button', { name: 'Start' }).last().click();
		await page.waitForURL('**/interactive_methods/XNIMBUS');

		// 3. Wait for initial XNIMBUS solution to load, then adjust preferences (Iteration 1)
		const chatHeading = page.getByRole('heading', { name: /Ask about solution/i });
		const iterateButton = page.locator('.left-sidebar button[data-slot="button"]').filter({ hasText: /^Iterate$/ });
		const prefInputs = page.locator('.left-sidebar input[type="text"]');
		await expect(prefInputs).toHaveCount(4, { timeout: 30_000 });
		await expect(prefInputs.nth(1)).not.toHaveValue('0.00', { timeout: 30_000 });
		await expect(page.locator('table tbody tr').first()).toBeVisible({ timeout: 30_000 });

		const firstRowCells = page.locator('table tbody tr').first().locator('td');
		await expect(firstRowCells.nth(5)).toBeVisible({ timeout: 30_000 });
		const curRfish1 = Number((await firstRowCells.nth(5).textContent())?.trim() ?? '5');

		// Choose balanced in-bounds targets with >=1 strictly improving & >=1 strictly impairing objective and active trade-offs
		if (curRfish1 > 2.5) {
			await prefInputs.nth(0).fill('6.30');
			await prefInputs.nth(1).fill('3.44');
			await prefInputs.nth(2).fill('2.00');
			await prefInputs.nth(3).fill('0.00');
		} else {
			await prefInputs.nth(0).fill('5.90');
			await prefInputs.nth(1).fill('3.44');
			await prefInputs.nth(2).fill('5.50');
			await prefInputs.nth(3).fill('0.00');
		}
		await expect(iterateButton).toBeEnabled();
		await iterateButton.click();

		await expect(chatHeading).toBeVisible({ timeout: 30_000 });
		const activeSummary = page.getByText(/The objectives that influence this solution are/i);
		await expect(activeSummary).toBeVisible({ timeout: 30_000 });
		const activeText = await activeSummary.textContent();
		const activeMatch = activeText?.match(/are\s+([A-Za-z0-9_]+)/);
		const activeObjective = activeMatch?.[1] ?? 'WQBorder';

		const chatSection = page.locator('section[aria-labelledby="xnimbus-chat-title"]');
		const stateBadge = chatSection.getByText(/^State \d+$/);
		const composer = page.getByLabel('Question about the current solution');
		const askButton = page.getByRole('button', { name: 'Ask', exact: true });

		async function sendChat(text: string) {
			await composer.fill(text);
			await expect(askButton).toBeEnabled();
			await Promise.all([
				page.waitForResponse(
					(res) =>
						res.url().includes('/method/xnimbus/chat') &&
						!res.url().includes('/models') &&
						res.request().method() === 'POST' &&
						res.status() === 200,
					{ timeout: 45_000 }
				),
				askButton.click()
			]);
		}

		// 4. Multi-turn chat interaction on Iteration 1
		await sendChat('Hello!');
		await expect(page.getByText(/read-only XNIMBUS assistant/i)).toBeVisible({ timeout: 20_000 });

		await sendChat('Explain solution 1 in plain language');
		await expect(page.getByText(/Checked against solver data|Direct from DESDEO/i).last()).toBeVisible({
			timeout: 45_000
		});

		await sendChat('What is the water quality?');
		await expect(page.getByText('Needs clarification')).toBeVisible({ timeout: 20_000 });
		await Promise.all([
			page.waitForResponse(
				(res) =>
					res.url().includes('/method/xnimbus/chat') &&
					!res.url().includes('/models') &&
					res.request().method() === 'POST' &&
					res.status() === 200,
				{ timeout: 45_000 }
			),
			page.getByLabel('Suggested follow-ups').getByRole('button', { name: /WQCity/i }).click()
		]);
		await expect(page.getByText(/Checked against solver data|Direct from DESDEO/i).last()).toBeVisible({
			timeout: 45_000
		});

		// Request a concrete trade-off step suggestion (Draft move card) using an active objective
		await sendChat(`If I improve ${activeObjective} by 0.01, what happens?`);
		await expect(page.getByText('Draft move to test')).toBeVisible({ timeout: 20_000 });
		await expect(page.getByText('How this was calculated').last()).toBeVisible();

		// Verify read-only action guard
		await sendChat('Hi, solve this for me');
		await expect(page.getByText(/Read-only/i).last()).toBeVisible({ timeout: 20_000 });

		// 5. Iteration 2: change preference inputs again within bounds and click Iterate
		const prevStateText = (await stateBadge.textContent())?.trim() ?? '';
		const curRfish2 = Number((await firstRowCells.nth(5).textContent())?.trim() ?? '5');
		if (curRfish2 > 2.5) {
			await prefInputs.nth(0).fill('6.30');
			await prefInputs.nth(1).fill('3.44');
			await prefInputs.nth(2).fill('2.00');
			await prefInputs.nth(3).fill('0.00');
		} else {
			await prefInputs.nth(0).fill('5.90');
			await prefInputs.nth(1).fill('3.44');
			await prefInputs.nth(2).fill('5.50');
			await prefInputs.nth(3).fill('0.00');
		}
		await expect(iterateButton).toBeEnabled();
		await iterateButton.click();

		await expect(stateBadge).not.toHaveText(prevStateText, { timeout: 30_000 });

		// Prior Draft Move card flags stale selection after generating the new iteration
		await expect(page.getByText(/earlier selection/i)).toBeVisible({ timeout: 30_000 });

		// Ask about cross-iteration change and decision inputs on the new state
		await sendChat('How did solution 1 change compared to the previous iteration?');
		await expect(page.getByText(/Checked against solver data|Direct from DESDEO/i).last()).toBeVisible({
			timeout: 45_000
		});

		await sendChat('What inputs produced solution 1?');
		await expect(page.getByText('Decision inputs', { exact: true })).toBeVisible({ timeout: 30_000 });
	});
});
