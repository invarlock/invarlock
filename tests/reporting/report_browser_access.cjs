const { chromium } = require(process.argv[2]);
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    const remote = [];
    page.on('request', request => {
      if (/^https?:/.test(request.url())) remote.push(request.url());
    });
    await page.goto(process.argv[3]);
    const tabs = page.getByRole('tab');
    assert.equal(await tabs.count(), 3);
    assert.equal(await tabs.nth(1).getAttribute('aria-selected'), 'true');
    await tabs.nth(1).focus();
    for (const [key, selected] of [['End', 2], ['ArrowRight', 0], ['ArrowLeft', 2], ['Home', 0]]) {
      await page.keyboard.press(key);
      assert.equal(await tabs.nth(selected).getAttribute('aria-selected'), 'true');
      assert(await tabs.nth(selected).evaluate(node => node === document.activeElement));
      assert.equal(await page.locator('.metric-group:visible').count(), 1);
    }
    await page.emulateMedia({ forcedColors: 'active' });
    assert(await tabs.nth(0).evaluate(node => getComputedStyle(node).outlineStyle !== 'none'));
    await page.emulateMedia({ forcedColors: 'none' });
    // A finding must reveal and focus its result even when its tab was hidden.
    await page.locator('.findings a[href="#metric-result-3"]').focus();
    await page.keyboard.press('Enter');
    assert(await page.locator('#metric-result-3').isVisible());
    assert.equal(await page.evaluate(() => document.activeElement.id), 'metric-result-3');
    await page.emulateMedia({ media: 'print' });
    assert.equal(await page.locator('#metric-result-3').evaluate(node => getComputedStyle(node).outlineStyle), 'none', 'Keyboard focus must not become a printed callout');
    await page.emulateMedia({ media: 'screen' });
    await page.getByRole('button', { name: 'Show all metrics' }).focus();
    // A queued notification for the previous link must not reclaim keyboard focus.
    await page.evaluate(() => window.dispatchEvent(new HashChangeEvent('hashchange')));
    await page.keyboard.press('Enter');
    assert.equal(await page.locator('.metric-group:visible').count(), 3);
    assert.equal(await page.getByRole('tab').count(), 0);

    const overview = page.locator('#all-results');
    await page.locator('a[href="#all-results"]').first().click();
    await overview.locator('.overview-table').waitFor();
    await overview.locator('summary:focus').waitFor();
    assert(await overview.evaluate(node => node.open));
    const panel = page.locator('.case-browser').first();
    await panel.locator('summary').focus();
    await page.evaluate(() => window.dispatchEvent(new HashChangeEvent('hashchange')));
    await page.keyboard.press('Enter');
    await page.keyboard.press('Tab');
    const search = panel.getByRole('searchbox');
    assert(await search.evaluate(node => node === document.activeElement));
    await panel.getByLabel('Outcome').selectOption('Regressed');
    await panel.getByLabel('Group').selectOption({label: 'category=rare'});
    const status = panel.getByRole('status');
    assert.equal(await status.innerText(), '1–10 of 15 cases');
    await panel.getByRole('button', {name: 'Next'}).click();
    assert.equal(await status.innerText(), '11–15 of 15 cases');
    assert(await panel.getByRole('button', {name: 'Next'}).isDisabled());
    await search.fill('stress-00');
    assert.equal(await panel.locator('tbody tr').count(), 1);
    await search.fill('stress-39');
    assert.equal(await status.innerText(), 'No matching cases');
    await search.fill('');
    assert.equal(await status.innerText(), '1–10 of 15 cases');
    assert(await panel.getByRole('button', {name: 'Previous'}).isDisabled());

    // Test computed colors, including status backgrounds, rather than screenshots.
    const failures = await page.evaluate(() => {
      const rgb = color => color.match(/[\d.]+/g).slice(0, 3).map(Number);
      const luminance = color => rgb(color).map(c => {
        c /= 255; return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4;
      }).reduce((total, c, i) => total + c * [.2126, .7152, .0722][i], 0);
      const ratio = (a, b) => (Math.max(luminance(a), luminance(b)) + .05) / (Math.min(luminance(a), luminance(b)) + .05);
      const background = node => {
        while (node) {
          const value = getComputedStyle(node).backgroundColor;
          if (value !== 'rgba(0, 0, 0, 0)' && value !== 'transparent') return value;
          node = node.parentElement;
        }
        return 'rgb(255, 255, 255)';
      };
      const issues = [];
      for (const node of document.querySelectorAll('.decision-summary,.scope,.badge,.finding-status,.interpretation-note,.review-action,.context-status li,.check-detail,.metric-navigation a,.metric-display-toggle')) {
        if (!node.checkVisibility()) continue;
        const contrast = ratio(getComputedStyle(node).color, background(node));
        if (contrast < 4.5) issues.push(`${node.className}: ${contrast}`);
      }
      for (const node of document.querySelectorAll('.range,.threshold,.neutral,.estimate')) {
        if (!node.checkVisibility()) continue;
        const contrast = ratio(getComputedStyle(node).stroke, 'rgb(237, 244, 237)');
        if (contrast < 3) issues.push(`${node.getAttribute('class')}: ${contrast}`);
      }
      return issues;
    });
    assert.deepEqual(failures, []);

    await page.setViewportSize({ width: 320, height: 844 });
    await page.addStyleTag({ content: '*{line-height:1.5!important;letter-spacing:.12em!important;word-spacing:.16em!important}p{margin-bottom:2em!important}' });
    assert(!(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)), '320px text-spacing overflow');
    assert(await overview.locator('.overview-scroll').evaluate(el => el.clientWidth >= el.scrollWidth - 1), 'narrow results must fit without horizontal scrolling');
    const clipped = await page.locator('.review-action,.context-status li,.decision-summary,.metric-navigation a,.value,.interval-reading dd').evaluateAll(nodes =>
      nodes.filter(node => node.checkVisibility() && node.scrollWidth > node.clientWidth + 1).map(node => node.className));
    assert.deepEqual(clipped, [], 'Text must fit its reading containers');
    await page.screenshot({ path: process.argv[4], fullPage: true });
    assert.deepEqual(remote, [], 'A standalone report must not fetch remote assets');

    const offline = await browser.newContext({ javaScriptEnabled: false, offline: true });
    const plain = await offline.newPage();
    await plain.goto(process.argv[3]);
    assert.equal(await plain.locator('.metric-group:visible').count(), 3);
    assert.equal(await plain.locator('.metric-display-toggle:visible').count(), 0);
    assert.equal(await plain.locator('.interval svg[role="img"][aria-label]').count(), 3);
    const fallback = plain.locator('.case-browser').first();
    await fallback.locator('summary').click();
    assert(await fallback.locator('.case-preview').isVisible());
    assert.equal(await fallback.getByRole('searchbox').count(), 0);
    await plain.emulateMedia({ forcedColors: 'active' });
    const passed = plain.locator('details.passed-checks').first();
    assert(!(await passed.locator('table').isVisible()));
    await passed.locator('summary').focus();
    await plain.keyboard.press('Enter');
    assert(await passed.locator('table').isVisible());
    await plain.keyboard.press('Space');
    assert(!(await passed.locator('table').isVisible()));
    for (const label of ['Policy satisfied', 'Policy not met', 'More evidence needed']) {
      assert(await plain.locator('.metric .badge').filter({ hasText: label }).first().isVisible());
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(process.argv[5]);
    const change = page.locator('.scores-at-a-glance > div:last-child dd').first();
    const lines = await change.evaluate(cell => {
      // A judge score needs more digits than the example's two-place delta.
      const value = cell.firstChild;
      const original = value.data;
      value.data = '+0.009317';
      const range = document.createRange();
      range.selectNodeContents(value);
      const count = range.getClientRects().length;
      value.data = original;
      return count;
    });
    assert.equal(lines, 1, 'keep the digits of a score on the same line');
    await page.setViewportSize({ width: 320, height: 844 });
    const picks = page.locator('.case-picks').first();
    await page.locator('a[href^="#case-shortlist-"]').first().click();
    await picks.locator('table').waitFor();
    const id = await picks.locator('.case-key').first().innerText();
    await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', {
      configurable: true, value: {writeText: async text => {window.copied = text;}}
    }));
    assert.equal(await page.evaluate(() => window.copied), undefined);
    const copyID = picks.getByRole('button', {name:'Copy ID'}).first();
    await copyID.focus();
    await page.keyboard.press('Enter');
    await picks.getByText('ID copied').waitFor();
    assert.equal(await page.evaluate(() => window.copied), id);
    await page.evaluate(() => {navigator.clipboard.writeText = async () => {throw new Error('Permission denied');};});
    assert.equal(await picks.locator('tbody').count(), 5);
    assert(!(await page.content()).includes('private fallback'));
    const review = page.locator('.case-browser').first();
    await picks.locator('a.case-link').first().click();
    await review.locator('[aria-current=true]').waitFor();
    assert.equal(await review.locator('[aria-current=true]').innerText(), id);
    await page.locator('.insights a.case-link').filter({hasText:'Inspect losses'}).first().click();
    await page.waitForFunction(() => location.hash.includes('?g='));
    // Navigation updates the fragment before the hashchange handler repaints the table.
    await review.getByRole('status').filter({hasText: /^1–6 of 6 cases$/}).waitFor();
    await review.getByLabel('Sort by').selectOption({label:'Case ID'});
    await review.locator('.case-key-link').first().press('ArrowDown');
    const selectedKey = await review.locator('[aria-current=true]').innerText();
    assert.equal(selectedKey, await review.locator('.case-key-link').nth(1).innerText());
    assert(!page.url().includes(selectedKey));
    await page.reload();
    await review.locator('[aria-current=true]').waitFor();
    assert.equal(await review.locator('[aria-current=true]').innerText(), selectedKey);
    assert.equal(await review.getByLabel('Sort by').inputValue(), 'Case ID');
    await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', {
      configurable: true, value: {writeText: async () => {throw new Error('Permission denied');}}
    }));
    await review.getByLabel('Group').selectOption({label: 'Regression test shortlist'});
    assert.equal(await review.getByRole('status').innerText(), '1–5 of 5 cases');
    await review.getByRole('button',{name:'Copy ID'}).first().click();
    await review.getByText('ID selected · copy manually').waitFor();
    assert.equal(await page.evaluate(() => getSelection().toString()), await review.locator('.case-key').first().innerText());
    const toggle = review.getByRole('button', {name:'Compare outputs'}).first();
    await toggle.focus();
    await page.keyboard.press('Enter');
    assert.equal(await toggle.getAttribute('aria-expanded'),'true');
    assert.match(await review.locator('.edits').innerText(), /Changed span/);
    await toggle.click();
    assert.equal(await review.locator('.edits').count(), 0);
    const picker = review.locator('input[type=file]');
    const original = process.argv[6] + '/baseline.json';
    await picker.setInputFiles([original, original]);
    await review.getByText(/Could not match both files/).waitFor();
    await picker.setInputFiles([process.argv[6] + '/subject.json', original]);
    await review.getByText(/Both files match/).waitFor();
    await toggle.click();
    assert.equal(await review.locator('.edits mark').count(), 2);
    await review.locator('.edit-mode select').selectOption('Words');
    assert.equal(await review.locator('.edits mark').count(), 2);
    for (const [button,key] of [['.export.retest','retest'],['.case-browser .export','cases']]) {
      const [file] = await Promise.all([page.waitForEvent('download'),page.locator(button).first().click()]);
      const payload = require('node:fs').readFileSync(await file.path(),'utf8');
      assert(!payload.includes('private'));
      const data = JSON.parse(payload);
      assert.equal(data[key].length,key==='retest'?10:5);
      if(key==='retest') assert.equal(new Set(data.retest.map(r=>r.metric)).size,2);
      assert(data.runs.length === 2 && data[key].every(row => row.id.startsWith('case-')));
    }
    const values = await review.locator('.edits span').allTextContents();
    assert.deepEqual(values.slice(-2), ['"private original"', '"private fallback"']);
    assert(!(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)));
    await page.emulateMedia({media:'print'});
    assert.equal(await review.locator('.edits').isVisible(), false);
    await page.emulateMedia({media:'screen'});
    await review.getByLabel('Group').selectOption('');
    await review.getByRole('searchbox').fill('case-39');
    await toggle.click();
    const numbers = await review.locator('.edits span').allTextContents();
    assert.deepEqual(numbers.slice(-2).map(s => s.replace(/\s/g, '')), ['[9007199254740993,1.0]', '[9007199254740992,1]']);
    await review.locator('.edit-mode select').selectOption({index:2});
    assert.match(await review.locator('.edits').innerText(), /\/0\s+9007199254740993/);
    assert.match(await review.locator('.edits').innerText(), /\/1\s+1\.0/);
    await review.getByRole('button',{name:'Clear originals'}).click();
    await toggle.click();
    assert(!(await page.content()).includes('private fallback'));
    assert(!(await page.content()).includes('900719925474099'));
    await page.evaluate(() => { JSON.rawJSON = undefined; });
    await picker.setInputFiles([original, process.argv[6] + '/subject.json']);
    await review.getByText(/Both files match/).waitFor();
    await toggle.click();
    assert.match(await review.locator('.edits').innerText(), /cannot preserve numbers/);
    assert(!(await page.content()).includes('900719925474099'));
    await page.goto(process.argv[7]);
    const late = page.locator('#cases-5');
    assert.equal(await page.locator('.case-browser.ready').count(), 0);
    await page.getByRole('link',{name:/Inspect affected cases/}).click();
    await page.locator('#cases-1').getByRole('status').filter({hasText:'1–1 of 1 case'}).waitFor();
    assert.match(await page.locator('#cases-1 tbody').innerText(),/item-05001.*Candidate context.latency_ms · missing/s);
    await late.locator('summary').click();
    await late.getByRole('status').filter({hasText:'1–10 of 5002 cases'}).waitFor();
    assert.equal(await page.locator('.case-browser.ready').count(), 2);
    await late.getByLabel('Page').fill('501');
    await late.getByLabel('Page').press('Tab');
    await late.getByRole('status').filter({hasText:'5001–5002 of 5002 cases'}).waitFor();
    await late.getByRole('searchbox').fill('item-05001');
    await late.getByRole('link',{name:'item-05001'}).click();
    await late.locator('[aria-current=true]').waitFor();
    assert(!page.url().includes('item-05001'));
    await page.reload();
    await late.locator('[aria-current=true]').waitFor();
    assert.equal(await late.getByRole('searchbox').inputValue(),'item-05001');
    await late.locator('.reset').click();
    const [download] = await Promise.all([page.waitForEvent('download'), late.locator('.export').click()]);
    const exported = JSON.parse(require('node:fs').readFileSync(await download.path(),'utf8'));
    assert.equal(exported.cases.length,5002);
    assert.equal(exported.cases.at(-1).id,'item-05001');
    await page.setViewportSize({width:390,height:844});
    await page.goto(process.argv[3]);
    const details = page.locator('#metric-result-3 .result-details');
    assert(!(await details.evaluate(node=>node.open)));
    await page.locator('.findings a[href="#metric-result-3"]').click();
    await page.locator('#metric-result-3 .result-details[open]').waitFor();
    await details.locator('> summary').click();
    await page.emulateMedia({media:'print'});
    await page.locator('#metric-result-3 .interval').waitFor();
    await page.emulateMedia({media:'screen'});
    await page.setViewportSize({width:1280,height:900});
    await page.locator('.result-details').first().waitFor({state:'detached'});
    assert.equal(await page.locator('.metric .interval').count(),3);
    assert.deepEqual(remote, []);
    console.log('Keyboard navigation, hidden-result links, computed contrast, 320px spacing, offline/no-JS and explicit statuses passed.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exit(1); });
