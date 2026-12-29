// Offline smoke checks. Use 'npm install --no-save playwright-core' if unavailable.
const fs = require('node:fs'), path = require('node:path'), url = require('node:url');
const assert = require('node:assert/strict');
const {chromium} = require(require.resolve('playwright-core', {paths:[__dirname, path.resolve(__dirname,'../../outputs/webcheck')]}));
const file=path.resolve(process.argv[2] || path.join(require('node:os').homedir(),'Desktop','html项目','cs182pj','quick-draw-345.html'));
const out=path.join(__dirname,'.check');
fs.mkdirSync(out,{recursive:true});
async function run(){
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:.85,offline:true});
  const errors=[];
  page.on('pageerror',e=>{errors.push(e);console.log(e)});
  page.on('requestfailed',r=>{errors.push(r.url());console.log(r.url())});
  page.setDefaultTimeout(5500);
  await page.goto(url.pathToFileURL(file).href);
  const el=s=>page.locator(s),snap=async(name,select)=>select ? el(select).screenshot({path:path.join(out,name+'.png'),style:'header{visibility:hidden}'}) : page.screenshot({path:path.join(out,name+'.png')});
  const validate=async()=>{
   const result=await page.evaluate(()=>({
    width:innerWidth,scrollWidth:document.documentElement.scrollWidth,
    errors:document.body.innerText.match(/NaN|undefined|null|Infinity/g),
    svgErrors:[...document.querySelectorAll('svg')].filter(e=>/NaN|undefined|null|Infinity/.test(e.outerHTML)).length,
    overflow:[...document.querySelectorAll('main *')].filter(e=>e instanceof HTMLElement&&e.clientWidth&&e.scrollWidth>e.clientWidth+4&&!['auto','scroll'].includes(getComputedStyle(e).overflowX)).map(e=>[e.id||e.className||e.tagName,e.clientWidth,e.scrollWidth]).slice(0,10),
    labels:[...document.querySelectorAll('svg text')].filter(e=>{let r=e.getBoundingClientRect();return r.left<0||r.right>innerWidth}).map(e=>e.textContent),
   }));
   console.log(result);
   assert.equal(result.width,result.scrollWidth);
   assert.equal(result.errors,null);assert.equal(result.svgErrors,0);
   assert.equal(result.overflow.length,0);assert.equal(result.labels.length,0);
  };
  await validate();
  assert.equal(await el('#className option').count(),345);
  const d=await page.evaluate(()=>JSON.parse(document.getElementById('dataset').textContent).d);
  const nav=await page.evaluate(()=>[...document.links].map(l=>l.hash));
  for(const id of nav)assert.equal(await el(id).count(),1);
  await snap('home');
  for(const id of ['chartBox','inputBox','pairedBox','classes','policyBox','robustBox','robCase'])await snap(id,'#'+id);
  for(const control of ['mode','arch','metric','chanK','classK','policyModel','policyK','robTag','robMethod','eps','locations','examples',...((await el('#matched').isVisible())?['size']:[])]){
    const all=el('#'+control+' button');
    const n=await all.count();assert(n>1);
    for(let i=0;i<n;i++){
      await all.nth(i).click();assert.equal(await all.nth(i).getAttribute('aria-pressed'),'true');
    }
  }
  await el('#mode button').first().click();
  await el('#q').fill('0');
  assert.match(await el('#verdict').innerText(),/第 1 笔停下/);
  await el('#qReset').click();
  for(const sample of d.examples){
   await el('#examples button').nth(sample.kind==='early'?1:0).click();
   await el('#chooseExample').selectOption({label:sample.truth});
   assert((await el('#verdict').innerText()).includes('第 '+sample.stop+' 笔停下'));
   assert.equal(await el('#frames button').count(),sample.steps.length);
   await el('#frames button').last().click();
   assert((await el('#stepInfo').innerText()).includes('事后回看'));
  }
  for(const k of [1,2,3,7,15,16]){
   await el('#k').fill(String(k));
   await el('#metric button').first().click();
   assert((await el('#curveRows').innerText()).includes((d.curves.gray.find(x=>x.k===(k===16?'full':k)).acc*100).toFixed(2)+'%'));
   await el('#metric button').last().click();
  }
  await el('#className').selectOption({value:d.names[10]});
  assert((await el('#classInfo').innerText()).includes(d.names[10]));
  await el('#cloud').click();
  for(const k of [1,2,3,4,5]){
   await el('#inkK').fill(String(k));
   assert.equal(await el('#inkB').evaluate(async e=>{await e.decode();return e.naturalWidth}),32);
  }
  for(const button of ['#getD','#getR']){
   const [file]=await Promise.all([page.waitForEvent('download'),el(button).click()]);
   assert(file.suggestedFilename().endsWith('.json'));
   const payload=JSON.parse(fs.readFileSync(await file.path(),'utf8'));
   assert(payload.n>0);
  }
  await page.reload();
  await page.evaluate(()=>document.querySelectorAll('details').forEach(e=>e.open=true));
  for(const w of [1280,960,768,390,340]){
   await page.setViewportSize({width:w,height:850});await validate();
   if(w===390){
     await page.evaluate(()=>scrollTo(0,0));await snap('phone');
     for(const id of ['chartBox','inputBox','pairedBox','classes','policyBox','robustBox','robCase'])await snap('phone-'+id,'#'+id);
   }
  }
  await page.setViewportSize({width:1280,height:900});
  await page.goto(url.pathToFileURL(file).href+'#attack');
  assert((await el('#attack').evaluate(e=>e.getBoundingClientRect().top))<92);
  await page.pdf({path:path.join(out,'print.pdf'),format:'A4',margin:{top:'10mm',bottom:'10mm',left:'10mm',right:'10mm'}});
  assert.deepEqual(errors,[]);console.log('PASS');
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
