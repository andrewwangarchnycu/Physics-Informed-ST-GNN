/* Capture the static plates from the running page.
   node capture.mjs URL OUT_DIR [figures]     plates 1920 x 1080; with "figures" also the cropped set for the portfolio */
import {spawn} from 'child_process'; import {writeFileSync, mkdirSync, mkdtempSync} from 'fs'; import {tmpdir} from 'os'; import {join} from 'path';
const [,, url, out, figures] = process.argv, port = 9477; mkdirSync(out, {recursive: true});
const ch = spawn(process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe', ['--headless=new', '--remote-debugging-port=' + port, '--user-data-dir=' + mkdtempSync(join(tmpdir(), 'cap-')), '--hide-scrollbars', '--no-first-run', '--window-size=1920,1080', 'about:blank'], {stdio: 'ignore'});
const zz = ms => new Promise(r => setTimeout(r, ms)); let t; for (let i = 0; i < 75 && !t; i++) { await zz(200); try { t = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === 'page'); } catch {} }
const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r); let id = 0; const wait = {};
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) wait[d.id](d.result || d); else if (d.method === 'Runtime.exceptionThrown') console.log('EXCEPTION', d.params.exceptionDetails.exception?.description?.slice(0, 400)); };
const c = (method, params = {}) => new Promise(r => { wait[++id] = r; ws.send(JSON.stringify({id, method, params})); }), ev = async e => (await c('Runtime.evaluate', {expression: e, awaitPromise: true, returnByValue: true})).result?.value;
await c('Runtime.enable'); await c('Page.enable'); await c('Emulation.setDeviceMetricsOverride', {width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false});
await c('Page.navigate', {url}); for (let i = 0; i < 120; i++) { await zz(250); if (await ev('!!window.showcase')) break; }
console.log('height', await ev('document.body.scrollHeight'), 'overflow', await ev('document.documentElement.scrollWidth - innerWidth')); await zz(4000);
const set = (i, v) => `(()=>{const e=document.getElementById('${i}');e.value=${v};e.dispatchEvent(new Event('input'))})();`;
const shot = async (name, sel, off = 10, pre = '', clip) => { await ev(`document.documentElement.style.scrollBehavior='auto';${pre};scrollTo(0, document.querySelector('${sel}').getBoundingClientRect().top + scrollY - ${off})`); await zz(1600);
  const y = await ev('scrollY'), r = await c('Page.captureScreenshot', {format: 'jpeg', quality: 86, ...(clip ? {clip: {x: 216, y: y + (clip.y || 0), width: 1488, height: 826, scale: 1}} : {})}); writeFileSync(join(out, name + '.jpg'), Buffer.from(r.data, 'base64')); console.log(name); };
const P = [['cover', '#top', 0], ['01_urban_graph', '#v1', 0], ['02_feature_stack', '#v2', 0], ['03_message_passing', '#v3', 0], ['03_wind_paths_latent_space', '#v4', 60], ['04_ground_field', '#v6', 0, set('h6', 6)], ['04_space_time_volume', '#v6', 0, `document.querySelector('[data-m=volume]').click()`], ['04_urban_section', '#section', 60], ['05_validation', '#validation', -40], ['06_design_variant', '#v7', 0], ['06_design_space', '#space', 60]];
for (const p of P) await shot(...p);
if (figures) for (const [n, s, o, pre] of [['urban-graph', '#v1', 0], ['feature-stack', '#v2', 0], ['message-passing', '#v3', 0], ['ground-field', '#v6', 0, `document.querySelector('[data-m=field]').click();` + set('h6', 6)], ['space-time', '#v6', 0, `document.querySelector('[data-m=volume]').click()`], ['validation', '#validation', -60], ['design-variant', '#v7', 0]]) await shot('pi-st-gnn-' + n, s, o, pre, {});
ws.close(); ch.kill(); process.exit();
