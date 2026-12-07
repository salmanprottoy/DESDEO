import { defineConfig } from '@playwright/test';

const externalBaseUrl = process.env.E2E_BASE_URL;

export default defineConfig({
	...(externalBaseUrl
		? {}
		: {
				webServer: {
					command: 'npm run build && npm run preview',
					port: 4173
				}
			}),
	use: {
		channel: process.env.PLAYWRIGHT_CHANNEL || 'chrome'
	},
	testDir: 'e2e'
});
