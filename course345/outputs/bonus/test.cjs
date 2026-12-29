const {chromium}=require('../../../outputs/webcheck/node_modules/playwright-core'),path=require('path'),assert=require('assert'),{pathToFileURL}=require('url')
;(async()=>{
const b=await chromium.launch({channel:'msedge',headless:true})
try{
const page=await b.newPage(),err=[];page.on('pageerror',e=>err.push(e.message))
await page.goto(pathToFileURL(path.resolve('../../html项目/cs182pj/quick-draw-345-bonus.html')).href)
for(let w of [1300,390]){
await page.setViewportSize({width:w,height:880})
await page.screenshot({path:'outputs/bonus/page'+w+'.png'})
assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
await page.evaluate(()=>document.querySelector('#c').scrollIntoView())
await page.screenshot({path:'outputs/bonus/result'+w+'.png'})
let n=await page.evaluate(()=>{
let n=0
function check(a,b){
for(let x of document.getElementById(a).options)for(let y of document.getElementById(b).options){
document.getElementById(a).value=x.value;document.getElementById(b).value=y.value
document.getElementById(a).onchange()
if(/NaN|undefined|Infinity/.test(document.body.innerText)||document.documentElement.scrollWidth>innerWidth)throw Error('display')
n++}}
check('k','seed');for(let i=0;i<3;i++){document.getElementById('subset').selectedIndex=i;check('eps','pos')}
return n})
console.log(w,n,err);assert.equal(n,38);assert.equal(err.length,0)
await page.reload()
}}finally{await b.close()}
})()
