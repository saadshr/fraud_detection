// Real rendered Streamlit QA with installed Playwright and a supplied browser.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const [modules, executable, base, reportFile, evidenceDir] = process.argv.slice(2);
const {chromium} = require(require.resolve('playwright', {paths: [modules]}));
const routes = [
  ['', 'A clearer view of transaction risk.', 1],
  ['analytics', 'Fraud analytics', 3],
  ['performance', 'Model performance', 2],
  ['prediction', 'Inspect a transaction.', 0],
  ['explainability', 'Understand the signals.', 1],
];
const report = {viewports: [], interactions: [], pageErrors: [], consoleErrors: []};
async function settled(page) {
  await page.getByText('SENTINEL / FRAUD INTELLIGENCE', {exact: false}).last().waitFor();
  await page.getByRole('button', {name:'Stop', exact:true}).waitFor({state:'hidden'});
  await page.evaluate(() => document.fonts.ready);
  assert.equal(await page.locator('[data-testid="stException"]').count(), 0);
}
async function open(page, route) {
  await page.goto(new URL(route[0], base + '/').href, {waitUntil:'load'});
  await page.getByRole('heading', {name:route[1], exact:true}).waitFor({timeout:60000});
  if (route[2]) await page.locator('.vega-embed svg.marks').nth(route[2]-1).waitFor();
  await settled(page);
}
async function csv(page, label) {
  const pending = page.waitForEvent('download');
  await page.getByRole('button', {name:label, exact:false}).click();
  const download = await pending;
  const response = await page.request.get(download.url());
  assert.equal(response.status(), 200);
  return (await response.text()).trim().split(/\r?\n/);
}
(async () => {
  const browser = await chromium.launch({headless:true, executablePath:executable});
  fs.mkdirSync(evidenceDir, {recursive:true});
  try {
    const context = await browser.newContext({viewport:{width:1440,height:1080}, reducedMotion:'reduce'});
    const page = await context.newPage();
    page.on('pageerror', e => report.pageErrors.push(e.message));
    page.on('console', e => {if(e.type()==='error' && report.consoleErrors.length<30) report.consoleErrors.push(e.text());});
    for (const [width,height] of [[1440,1080],[1920,1080],[768,1024],[390,844],[320,900]]) {
      await page.setViewportSize({width,height});
      for (const route of routes) {
        await open(page,route);
        const measurement = await page.evaluate(() => ({
          overflow:document.documentElement.scrollWidth>innerWidth,
          mainOverflow:document.querySelector('[data-testid="stMain"]').scrollWidth>document.querySelector('[data-testid="stMain"]').clientWidth+1,
          font:[...document.fonts].some(f=>f.family==='Sentinel Grotesk' && f.status==='loaded'),
          sidebarBackground:getComputedStyle(document.querySelector('[data-testid="stSidebar"]')).backgroundColor,
          barBelowHeader:document.querySelector('.workspace-bar').getBoundingClientRect().top>=document.querySelector('[data-testid="stHeader"]').getBoundingClientRect().bottom-1,
        }));
        assert.equal(measurement.overflow,false,`${width}/${route[0]} page overflow`);
        assert.equal(measurement.mainOverflow,false,`${width}/${route[0]} main overflow`);
        assert.equal(measurement.font,true,'Local font is not loaded');
        assert.equal(measurement.barBelowHeader,true,'Workspace metadata obscured by the native header');
        report.viewports.push({width,height,route:route[0]||'overview',...measurement});
        if ((width===1440 && ['', 'performance','prediction'].includes(route[0])) || (width===390 && route[0]==='')) {
          await page.locator('[data-testid="stMain"]').evaluate(el=>el.scrollTop=0);
          await page.screenshot({path:path.join(evidenceDir,`${width}-${route[0]||'overview'}.png`),animations:'disabled'});
        }
        console.log(`PASS ${width} / ${route[0]||'overview'}`);
      }
    }
    await page.setViewportSize({width:1440,height:1080});
    await open(page,routes[1]);
    await page.getByRole('button',{name:'Fraud',exact:true}).first().click();
    await page.getByText('95 matching rows',{exact:false}).waitFor();
    await page.getByRole('combobox').first().click();
    await page.getByRole('option',{name:'Legitimate',exact:true}).click();
    await page.getByText('19 matching rows',{exact:false}).waitFor();
    assert.equal((await csv(page,'Export filtered transactions')).length,20);
    report.interactions.push('Fraud filter: 95 rows; missed-fraud filter and CSV: 19 rows');
    await open(page,routes[2]);
    assert.deepEqual(await page.locator('[data-testid="stMetricValue"]').allTextContents(),['54.68%','80.00%','0.6496','0.9806']);
    report.interactions.push('Full-test metrics and classification report render unchanged');
    await open(page,routes[3]);
    await page.getByRole('button',{name:'Analyze transaction',exact:false}).click();
    await page.getByText('Classified as legitimate',{exact:true}).waitFor();
    assert.match(await page.locator('.status-result').innerText(),/1\.24%/);
    await page.getByRole('button',{name:'Fraud example',exact:true}).click();
    await page.getByRole('heading',{name:'Ready for analysis',exact:true}).waitFor();
    await page.getByRole('button',{name:'Analyze transaction',exact:false}).click();
    await page.getByText('Flagged for review',{exact:true}).waitFor();
    assert.match(await page.locator('.status-result').innerText(),/99\.95%/);
    await page.getByRole('button',{name:'Manual input',exact:true}).click();
    await page.getByRole('textbox').fill('1,2');
    await page.getByRole('button',{name:'Analyze transaction',exact:false}).click();
    await page.getByText('30 values required; received 2.',{exact:true}).waitFor();
    await page.getByText('Feature order & example values',{exact:true}).click();
    const values=await page.locator('[data-testid="stCode"] code').nth(1).textContent();
    await page.getByRole('textbox').fill(values);
    await page.getByRole('button',{name:'Analyze transaction',exact:false}).click();
    await page.getByText('Classified as legitimate',{exact:true}).waitFor();
    assert.match(await page.locator('.status-result').innerText(),/1\.24%/);
    report.interactions.push('Legitimate/fraud/manual predictions: 1.24%, 99.95%, 1.24%; invalid count rejected');
    await open(page,routes[4]);
    await page.getByText('SHAP is not installed in this environment.',{exact:false}).waitFor();
    await page.getByRole('slider').focus(); await page.keyboard.press('ArrowRight');
    await page.waitForFunction(()=>document.querySelector('[role="slider"]').getAttribute('aria-valuenow')==='13');
    await page.getByText('All feature importance values',{exact:true}).click();
    assert.equal((await csv(page,'Export feature importance')).length,31);
    report.interactions.push('Keyboard slider updates; importance CSV: 30 features; SHAP unavailable honestly');
    await page.setViewportSize({width:390,height:844});
    await open(page,routes[0]);
    const sidebar=await page.locator('[data-testid="stSidebar"]').boundingBox();
    if(sidebar.x>=0) await page.getByRole('button',{name:'keyboard_double_arrow_left',exact:true}).click();
    await page.getByRole('button',{name:'keyboard_double_arrow_right',exact:true}).click();
    await page.getByRole('link',{name:'Transaction prediction',exact:false}).click();
    await page.getByRole('heading',{name:'Inspect a transaction.',exact:true}).waitFor();
    await settled(page);
    report.interactions.push('Mobile sidebar opens and navigates to prediction');
    assert.deepEqual(report.pageErrors,[]);
    report.browser=browser.version(); report.passed=true;
    console.log('PASS interactions, exports, mobile navigation');
  } catch(error) {report.passed=false;report.failure=error.stack;throw error;}
  finally {
    fs.mkdirSync(path.dirname(reportFile),{recursive:true});
    fs.writeFileSync(reportFile,JSON.stringify(report,null,2)+'\n');
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
