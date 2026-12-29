
'use strict';
const $=id=>document.getElementById(id),html=(id,s)=>$(id).innerHTML=s,txt=(id,s)=>$(id).textContent=s;
const {d:D,r:R,images,digest,matched}=JSON.parse($('dataset').textContent);
const pcs=(x,n=2)=>x==null?'—':(100*x).toFixed(n)+'%',num=(x,n=2)=>x==null?'—':x.toFixed(n),signed=(x,n=2)=>(x>0?'+':'')+num(x,n),pp=(x,n=2)=>signed(x*100,n),int=x=>x.toLocaleString('en-US');
const col={gray:'#14706a',order:'#b0451e',aug:'#876022',ensemble:'#3b4c9e',geo:'#625c53',hog:'#93658a'},model={gray:'灰度 CNN',order:'笔序 CNN',aug:'增强 CNN',ensemble:'三模型集成',geo:'几何 + 逻辑回归',hog:'HOG + 岭回归'},methods={fixed:'固定预算',confidence:'置信度',stable:'连续一致',margin:'概率间隔',entropy:'熵',value:'等待价值',hard:'置信度＋硬上限'},pos={first:'首笔',last:'末笔',critical:'关键笔'};
const curve=(tag,k)=>D.curves[tag].find(a=>a.k===k),pol=(tag,k,m)=>D.policies.find(a=>a.tag===tag&&a.k===k&&a.method===m),lab=k=>k==='full'?'完整图':k+' 笔';
const tbl=(fields,rows,hi=-1)=>`<table><thead><tr>${fields.map(f=>`<th>${f}</th>`).join('')}</tr></thead><tbody>${rows.map((r,i)=>`<tr${hi===i?' class="hl"':''}>${r.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
function seg(id,items,selected,action){
 const root=$(id);
 root.innerHTML='';
 for(const [value,name] of items){
   const b=document.createElement('button');b.type='button';b.textContent=name;
   b.setAttribute('aria-pressed',String(value===selected));
   b.onclick=()=>{for(const btn of root.children)btn.setAttribute('aria-pressed',String(btn===b));action(value)};
   root.appendChild(b);
 }
}
function pick(id,items,v,f){
 $(id).replaceChildren(...items.map(([key,display])=>new Option(display,key,false,key===v)));
 $(id).onchange=e=>f(e.target.value);
}
function metric(label,x,content=pcs(x),color='var(--c)'){
 return `<div class="metric"><span>${label}</span><div class="rail"><i style="width:${Math.min(100,100*Math.abs(x))}%;background:${color}"></i></div><strong>${content}</strong></div>`;
}
const dot=c=>`<i class="key" style="background:${c}"></i>`;
const svg=(w,h,s,a)=>`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${a}" xmlns="http://www.w3.org/2000/svg" font-size="15" font-family="Consolas,Microsoft YaHei,sans-serif" fill="#655f56">${s}</svg>`;
const line=(x,y,x2,y2,c='#e4ded3',width=1,dash='')=>`<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${width}" stroke-dasharray="${dash}"/>`;
const label=(x,y,s,an='middle',c='#655f56')=>`<text x="${x}" y="${y}" text-anchor="${an}" fill="${c}">${s}</text>`;
const circle=(x,y,r,c,title='')=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="white" stroke-width="1.2">${title?`<title>${title}</title>`:''}</circle>`;
function sketch(strokes,focus=-1,base=null){
 let pieces='';
 strokes.forEach((pts,i)=>{
  const color=i===focus?'#b0451e':'currentColor';
  pieces+=`<polyline points="${pts.map(p=>p.join(',')).join(' ')}" stroke="${color}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>`;
  if(pts.length===1)pieces+=circle(pts[0][0],pts[0][1],3,color);
  if(base&&i===focus)pts.forEach(([x,y],k)=>{if(x!==base[k][0]||y!==base[k][1])pieces+=circle(x,y,5,'#b0451e')});
 });
 return `<svg viewBox="-15 -15 285 285" aria-hidden="true">${pieces}</svg>`;
}
const fixed=curve('gray',3),conf=pol('gray',3,'confidence'),wait=pol('gray',3,'value');
html('answer',`在 345 个类别中，灰度 CNN 最多看 3 笔能答对 <b>${pcs(fixed.acc)}</b>。按等待价值决定何时回答，平均看 <b>${num(wait.mean)} 笔</b>，答对 <b>${pcs(wait.acc)}</b>。`);
const examples=[...D.examples].sort((a,b)=>(b.kind==='mistake')-(a.kind==='mistake')||Math.abs(a.drawing.length-5)-Math.abs(b.drawing.length-5));
let ex=examples[0],mode='confidence',step=ex.stop,q=conf.threshold;
function replayStop(){
 if(mode==='fixed')return Math.min(3,ex.steps.length);
 if(mode==='all')return ex.steps.length;
 const i=ex.steps.findIndex(r=>r.confidence>=q);
 return i===-1?ex.steps.length:i+1;
}
function replay(reset){
 const t=replayStop(),z=ex.steps[t-1];
 if(reset)step=t;
 const focus=ex.steps[step-1],f=$('frames');
 txt('uid',`真实类别 ${ex.truth}　/　ID ${ex.id}`);
 $('qLabel').hidden=mode!=='confidence';txt('qOut',pcs(q));
 const strokes=ex.drawing.map(([x,y])=>x.map((u,j)=>[u,y[j]]));
 if(reset){
  f.replaceChildren();
  ex.steps.forEach((r,j)=>{
   const b=document.createElement('button');
   b.className=j+1===t?'stop':j>=t?'after':'';
   b.innerHTML=`<small>第 ${j+1} 笔${j+1===t?' · 停':''}</small>${sketch(strokes.slice(0,j+1))}<strong>${r.label}</strong><small>${pcs(r.confidence,1)}</small>`;
   b.onclick=()=>{step=j+1;replay(false)};f.appendChild(b);
  });
 }
 for(let j=0;j<f.children.length;j++){
  f.children[j].classList.toggle('focused',j+1===step);
  f.children[j].setAttribute('aria-pressed',j+1===step);
 }
 const b=f.children[step-1];
 if(reset&&b)f.scrollLeft=b.getBoundingClientRect().left-f.getBoundingClientRect().left+f.scrollLeft-(f.clientWidth-b.offsetWidth)/2;
 txt('verdict',`第 ${t} 笔停下 · ${z.label} · ${z.label===ex.truth?'答对':'答错'}`);
 let why=mode==='all'?'看完再回答。':mode==='fixed'?'最多看三笔，短图在终笔回答。':z.confidence>=q?'当前置信度第一次达到阈值。':'到终笔仍未达到阈值，必须回答。';
 if(step<t)why='当前策略还会等待。';
 if(step>t)why='这是事后回看，模型作答时还看不到这一笔。';
 html('stepInfo',`<b>第 ${step} 笔</b>　预测 ${focus.label}，置信度 ${pcs(focus.confidence)}。${why}`);
}
function kinds(v){
 const a=examples.filter(x=>x.kind===v);
 ex=a[0];replay(true);
 const s=document.createElement('select');s.id='chooseExample';s.setAttribute('aria-label','回放的画作');
 $('examples').appendChild(s);
 pick('chooseExample',a.map((x,i)=>[i,x.truth]),0,i=>{ex=a[i];replay(true)});
}
seg('examples',[['mistake','过早误判'],['early','提前答对']],'mistake',v=>{$('chooseExample').remove();kinds(v)});
kinds('mistake');
$('qReset').onclick=()=>{q=conf.threshold;$('q').value=q;replay(true)};
seg('mode',[['confidence','置信度'],['fixed','固定三笔'],['all','看完整图']],'confidence',v=>{mode=v;replay(true)});
$('q').value=q;$('q').oninput=e=>{q=+e.target.value;replay(true)};replay(true);

const modelText={
 geo:'从可见轨迹提取 52 个几何统计量，包括路径长度、方向分布和网格点密度。按训练集统计量标准化，再做多类逻辑回归。',
 hog:'把 32 × 32 的灰度图划分成小块，统计边缘朝向，得到 324 维梯度方向直方图。用岭回归拟合每一类的分数。',
 gray:'基线模型把当前可见墨迹居中缩放为 32 × 32 图像，复制成两个相同通道。卷积层学习局部形状，分类层给出类别分数。',
 order:'保留第一通道的形状，再用亮度标出各笔相对时间。分类目标不变，由同一类模型判断时间信息能否帮助区分形状相似的草图。',
 aug:'沿用灰度网络。训练时约一半样本使用扰动版本，在随机一笔上选至多 8 个连续点，将每个坐标独立加减 4，仍预测原类别。',
 ensemble:'把灰度、笔序和增强三个种子 42 模型的 345 类概率逐类平均，得分最高者获选。看见的笔数相同，但每个前缀需要三次模型推理。'
};
const archs=['geo','hog','gray','order','aug','ensemble'];
function arch(tag){
 html('modelInfo',`<div><h3>${model[tag]}</h3><p>${modelText[tag]}</p></div><div>${[1,3,'full'].map(k=>metric(lab(k),curve(tag,k).acc)).join('')}<small>测试集 Top-1 准确率</small></div>`);
}
seg('arch',archs.map(k=>[k,model[k]]),'gray',arch);arch('gray');

if(matched){
 $('matched').hidden=false;$('getM').hidden=false;
 $('getM').onclick=()=>save('test_matched.json',matched);
 html('matchSrc','，复现三笔受控比较还需 <code>outputs/test_matched.json</code>');
 function switchSize(size){
  const v=(feature,mode)=>matched.find(r=>r.perClass===size&&r.feature===feature&&r.mode===mode).acc;
  const g=v('geo','ridge'),h=v('hog','ridge'),gn=v('geo','nystrom'),hn=v('hog','nystrom');
  html('matchedBars',metric('几何 · 线性',g,pcs(g),'#746c62')+metric('几何 · 核近似',gn,pcs(gn),'#746c62')+metric('HOG · 线性',h)+metric('HOG · 核近似',hn));
  html('matchText',`<b>每类 ${int(size)} 张，共 ${int(size*345)} 张训练图。</b><p>固定线性岭回归，几何换成 HOG 后准确率变化 ${pp(h-g)} 个百分点。</p><p>固定特征，改用核近似后，几何和 HOG 的准确率分别变化 ${pp(gn-g)} 和 ${pp(hn-h)} 个百分点。</p>`);
 }
 seg('size',[140,420,1400].map(i=>[i,int(i*345)+' 张']),1400,switchSize);switchSize(1400);
}

html('budgetIntro',`三笔预算允许每幅图最多看三笔。短图画完就答，所以平均只看 <b>${num(fixed.mean)} 笔</b>。若等到所有图都画完，平均是 <b>${num(D.fullMean)} 笔</b>。`);
let metricKey='acc',k=3;
const X=i=>56+i*35+(i===15?14:0),Y=y=>278-258*y;
function drawCurve(){
 const chosen=k===16?'full':k,grid=[0,.2,.4,.6,.8,1];
 txt('ks',lab(chosen));
 let content=grid.map(v=>line(56,Y(v),595,Y(v))+label(45,Y(v)+5,pcs(v,0),'end')).join('');
 for(let i=0;i<16;i++){
  if(i%2===0||i===15||i===k-1) content+=label(X(i),303,i===15?'全图':i+1,'middle',i===k-1?'#14706a':'#655f56');
 }
 content+=line(X(k-1),17,X(k-1),278,'#b3a797',1.5,'4,4');
 const tags=['geo','hog','gray','order','aug','ensemble'];
 for(const tag of tags){
  const a=Array.from({length:16},(_,i)=>curve(tag,i===15?'full':i+1)[metricKey]);
  content+=`<polyline points="${a.slice(0,15).map((v,i)=>[X(i),Y(v)].join(',')).join(' ')}" stroke="${col[tag]}" stroke-width="2.5" fill="none"/>`;
  content+=line(X(14),Y(a[14]),X(15),Y(a[15]),col[tag],1.8,'3,4');
  content+=circle(X(k-1),Y(a[k-1]),5,col[tag]);
 }
 html('chart',svg(620,314,content,'横轴为笔数上限，纵轴为正确率'));
 html('curveRows',tags.map(t=>`<div class="stat"><span>${dot(col[t])}${model[t]}</span><strong>${pcs(curve(t,chosen)[metricKey])}</strong></div>`).join(''));
 const a=curve('gray',chosen);
 html('curveInfo',`<b>${lab(chosen)}</b>　平均看 ${num(a.mean)} 笔，节省 ${pcs(a.saving)} 的笔画。${a.earlyAcc==null?'全部画完后再回答。':`灰度模型在尚未画完就作答的图中，Top-1 准确率为 ${pcs(a.earlyAcc)}。`}`);
}
seg('metric',[['acc','Top-1'],['top5','Top-5']],metricKey,v=>{metricKey=v;drawCurve()});
$('k').oninput=e=>{k=+e.target.value;drawCurve()};
$('chart').onclick=e=>{
 const box=$('chart').getBoundingClientRect(),x=(e.clientX-box.left)*620/box.width;
 k=Array.from({length:16},(_,i)=>i+1).reduce((u,v)=>Math.abs(X(v-1)-x)<Math.abs(X(u-1)-x)?v:u);
 $('k').value=k;drawCurve();
};drawCurve();


const ix=images.findIndex(a=>a.length>=5);
const sample=D.examples[ix],ink=$('inkK');
txt('inkTruth',sample.truth);txt('inkName',`真实前缀 · ${sample.truth}`);ink.max=sample.steps.length;
function inks(){
 const t=+ink.value;
 txt('inkOut',t+' / '+ink.max);
 $('inkA').src=images[ix][t-1][0];$('inkB').src=images[ix][t-1][1];
 txt('levels',t===1?'仅一笔，两通道相同':`目标灰度约 ${Array.from({length:t},(_,j)=>Math.round(255*(j+1)/t)).join('、')}`);
}
ink.oninput=inks;inks();
const pairKeys=[1,2,3,4,5,7,'full'],pairRows=pairKeys.map(z=>D.paired.find(r=>r.a==='order'&&r.b==='gray'&&r.k===z));
html('orderFinding',`首笔时两个通道相同，模型无法从中获得相对先后信息。三笔时，笔序相对灰度的平均差值为 <b>${pp(pairRows[2].delta)} 个百分点</b>。完整图上差值仍为 <b>${pp(pairRows.at(-1).delta)} 个百分点</b>，旧版小样本的预算结论不能直接套用。`);
function forest(z){
 const row=pairRows.find(r=>r.k===z),lim=Math.max(.1,Math.ceil(Math.max(...pairRows.flatMap(r=>[Math.abs(r.lo),Math.abs(r.hi)]))*1e3)/10);
 const x=u=>278+173*u*100/lim;
 let el=line(x(0),13,x(0),250,'#777263',1.5,'3,4');
 [-lim,0,lim].forEach(a=>el+=label(x(a/100),273,signed(a,1)));
 pairRows.forEach((r,i)=>{
  const y=28+i*34,c=r.k===z?'#b0451e':'#14706a';
  el+=label(72,y+5,lab(r.k),'end',c)+line(x(r.lo),y,x(r.hi),y,c,3)+circle(x(r.delta),y,r.k===z?7:5,c)+label(530,y+5,pp(r.delta),'end',c);
 });
 html('forest',svg(544,282,el,'不同预算下笔序相对灰度的准确率差值和区间'));
 const verdict=row.lo>0?'区间在零以上，笔序模型在该预算下更准。':row.hi<0?'区间在零以下，该预算下灰度模型更准。':'区间包含零，本次不能确定差异方向。';
 html('ciNote',`<strong>${lab(z)} · 三种子平均差值</strong><div class="xl">${pp(row.delta)} <small>个百分点</small></div>95% 区间 [${pp(row.lo)}, ${pp(row.hi)}]。${verdict}<p class="note">种子 42、73、91 各自相差 ${row.bySeed.map(n=>pp(n)).join('、')} 个百分点。</p>`);
 const base=curve('order',z).acc,dup=curve('duplicate',z).acc,rev=curve('reverse',z).acc;
 html('intervention',`<b>推理时只改第二通道。</b> 同一笔序模型在${lab(z)}的原始准确率为 <b>${pcs(base)}</b>。复制第一通道后为 ${pcs(dup)}，逆序重绘第二通道后为 ${pcs(rev)}。这两项都用种子 42 的原权重，反映模型对输入变化的敏感性。`);
}
seg('chanK',pairKeys.map(v=>[v,lab(v)]),3,forest);forest(3);
const cal=D.calibration;
html('calib',tbl(['模型','ECE','NLL','Brier'],[['原始',pcs(cal.raw.ece),num(cal.raw.nll,4),num(cal.raw.brier,4)],['温度缩放',pcs(cal.scaled.ece),num(cal.scaled.nll,4),num(cal.scaled.brier,4)]],1));
html('calibText',`<p>在验证集拟合温度 <b>${num(cal.temperature,3)}</b>。测试集的平均校准误差变化 <b>${pp(cal.scaled.ece-cal.raw.ece)} 个百分点</b>。ECE 使用 15 个等宽置信度区间。</p>`);
let early='k3',focus=D.classes.reduce((a,b)=>a.full-a.k3>b.full-b.k3?a:b);
const cx=x=>50+420*x,cy=y=>318-285*y;
function showClasses(){
 let content='';
 for(const z of [0,.2,.4,.6,.8,1]){
  content+=line(cx(z),cy(0),cx(z),cy(1))+line(cx(0),cy(z),cx(1),cy(z))+label(cx(z),342,pcs(z,0))+label(42,cy(z)+5,pcs(z,0),'end');
 }
 content+=line(cx(0),cy(0),cx(1),cy(1),'#8d857a',1.5,'4,4')+label(51,18,'完整图准确率','start')+label(465,367,`${early==='k1'?'一':'三'}笔准确率`,'end');
 content+=`<g opacity=".6">`+D.classes.map(r=>circle(cx(r[early]),cy(r.full),4.1,'#14706a',r.name+' · '+pcs(r[early])+' / '+pcs(r.full))).join('')+'</g>';
 const x=cx(focus[early]),y=cy(focus.full);
 content+=line(x,cy(0),x,y,'#b0451e',1.5,'4,4')+line(cx(0),y,x,y,'#b0451e',1.5,'4,4')+circle(x,y,7,'#b0451e',focus.name);
 html('cloud',svg(500,378,content,'345 类的早期与完整图准确率关系'));
 $('className').value=focus.name;
 const wrong=focus.count>0?`三笔时最常误认成 <b>${focus.wrong}</b>，共 ${focus.count} 张。`:'三笔时没有误判。';
 html('classInfo',`<h3>${focus.name}</h3>${metric('最多一笔',focus.k1)}${metric('最多三笔',focus.k3)}${metric('完整草图',focus.full)}<p class="call">相比${early==='k1'?'一':'三'}笔，等到完整图后相差 <b>${pp(focus.full-focus[early])} 个百分点</b>。${wrong}</p>`);
 const sortBy=fn=>D.classes.reduce((a,b)=>fn(a)>=fn(b)?a:b);
 const picks=[['增幅最大',sortBy(r=>r.full-r[early])],['早期最准',sortBy(r=>r[early])],['早期最难',sortBy(r=>-r[early])],['三笔混淆最多',sortBy(r=>r.count)]];
 const root=$('classPicks');root.textContent='快速定位';
 picks.forEach(([s,r])=>{const b=document.createElement('button');b.textContent=s+' · '+r.name;b.onclick=()=>{focus=r;showClasses()};root.appendChild(b)});
}
pick('className',[...D.names].sort((a,b)=>a.localeCompare(b)).map(n=>[n,n]),focus.name,v=>{focus=D.classes.find(f=>f.name===v);showClasses()});
seg('classK',[['k1','一笔与全图'],['k3','三笔与全图']],early,v=>{early=v;showClasses()});
$('cloud').onclick=e=>{
 const box=$('cloud').getBoundingClientRect(),x=(e.clientX-box.left)*500/box.width,y=(e.clientY-box.top)*378/box.height;
 const dist=r=>Math.hypot(cx(r[early])-x,cy(r.full)-y);
 focus=D.classes.reduce((u,v)=>dist(u)<dist(v)?u:v);showClasses();
};showClasses();


const tags=[...new Set(D.policies.map(v=>v.tag))],budgets=[...new Set(D.policies.map(v=>v.k))].sort((a,b)=>a-b);
let policyModel='gray',policyK=3;
const pairs=(tag,at,a,b)=>D.policyPairs.find(x=>x.tag===tag&&x.k===at&&x.a===a&&x.b===b);
function trade(){
 const m=policyModel,z=policyK;
 const fixed=pol(m,z,'fixed'),hard=pol(m,z,'hard'),v=pol(m,z,'value'),c=pol(m,z,'confidence');
 const pair=pairs(m,z,'value','confidence'),rows=D.policies.filter(r=>r.tag===m&&r.k===z);
 const lines=[['fixed','#736d63'],['confidence','#14706a'],['value','#3b4c9e'],['stable','#b0451e']];
 const all=D.policies.filter(a=>a.tag===m&&lines.some(([key])=>key===a.method));
 const ymin=Math.floor(Math.min(...all.map(a=>a.acc))*20)/20,ymax=Math.ceil(Math.max(...all.map(a=>a.acc))*20)/20;
 const xmin=Math.floor(Math.min(...all.map(a=>a.mean))*2)/2,xmax=Math.ceil(Math.max(...all.map(a=>a.mean))*2)/2;
 const x=v=>55+406*(v-xmin)/(xmax-xmin),y=v=>253-214*(v-ymin)/(ymax-ymin);
 let s=label(55,20,'准确率','start')+label(466,303,'实际平均笔数','end');
 for(let i=0;i<=4;i++){
  const a=xmin+i*(xmax-xmin)/4,b=ymin+i*(ymax-ymin)/4;
  s+=line(55,y(b),461,y(b))+label(48,y(b)+5,pcs(b,1),'end')+label(x(a),275,num(a,2));
 }
 for(const [method,color] of lines){
  const data=budgets.map(k=>pol(m,k,method)),points=data.map(a=>[x(a.mean),y(a.acc)].join(',')).join(' ');
  s+=`<polyline points="${points}" stroke="${color}" stroke-width="2.5" fill="none"/>`;
  s+=data.map(r=>circle(x(r.mean),y(r.acc),r.k===z?6:3.5,color,`${methods[method]} · ${r.k} 笔档 · ${num(r.mean)} 笔 · ${pcs(r.acc)}`)).join('');
 }
 html('trade',svg(490,314,s,'准确率随实际平均笔数变化')+`<small>${lines.map(([a,c])=>dot(c)+methods[a]).join('　')}</small>`);
 const slight=Math.abs(v.mean-c.mean)>.015?'这两个策略的实际平均笔数有差距，不能视为严格等耗笔。':'两个策略的实际平均笔数接近。';
 html('strategy',`<strong>${model[m]} · ${z} 笔档</strong><div class="xl">${pcs(v.acc)}</div><p>等待价值法平均看 <b>${num(v.mean,3)} 笔</b>。相对置信度法，准确率差 ${pp(pair.delta)} 个百分点，配对 95% 区间 [${pp(pair.lo)}, ${pp(pair.hi)}]。</p><p class="note">平均耗笔差 ${signed(pair.cost.delta,3)} 笔。${slight}</p>`);
 const tr=rows.map(r=>[methods[r.method],r.threshold==null?'—':(r.method==='entropy'||r.method==='value'?'≤ ':'≥ ')+(Math.abs(r.threshold)<1e-5?r.threshold.toExponential(2):num(r.threshold,5)),num(r.valMean,3),num(r.mean,3),pcs(r.acc),pcs(r.top5),pcs(r.saving),pcs(r.earlyAcc)]);
 html('policyTable',tbl(['策略','停止阈值','验证均值','测试均值','Top-1','Top-5','节省率','未画完时准确率'],tr,rows.indexOf(v)));
 const stab=pol(m,z,'stable'),note=Math.abs(stab.valMean-fixed.valMean)>.01?`连续一致在验证集偏离固定目标 ${signed(stab.valMean-fixed.valMean,3)} 笔。`:'';
 html('cap',`<b>平均预算允许有的图看超过 ${z} 笔。</b> 在置信度阈值不变的情况下，另加逐图 ${z} 笔硬上限，平均从 ${num(c.mean)} 笔变为 ${num(hard.mean)} 笔，准确率从 ${pcs(c.acc)} 变为 ${pcs(hard.acc)}。固定 ${z} 笔的准确率为 ${pcs(fixed.acc)}。${note}`);
}
const pa=pairs('gray',3,'value','confidence'),pb=pairs('gray',3,'value','fixed');
const vote3=pol('ensemble',3,'value'),vote7=pol('ensemble',7,'value');
html('ensembleFinding',`对灰度、笔序和增强三个模型的概率取平均，再用同一个价值回归器决定何时回答，三笔档准确率为 <b>${pcs(vote3.acc)}</b>，平均看 ${num(vote3.mean)} 笔。七笔档准确率为 ${pcs(vote7.acc)}，平均看 ${num(vote7.mean)} 笔。集成每一步都要运行三个模型，观察笔数没有计入这部分计算成本。`);
html('aConclusion',`<b>三笔档，灰度 CNN。</b> 与固定三笔相比，等待价值法的准确率相差 <b>${pp(pb.delta)} 个百分点</b>，平均耗笔相差 ${signed(pb.cost.delta,3)} 笔。与置信度法相比，准确率相差 ${pp(pa.delta)} 个百分点。`);
seg('policyModel',tags.map(t=>[t,model[t]]),policyModel,t=>{policyModel=t;trade()});
seg('policyK',budgets.map(z=>[z,z+' 笔档']),policyK,z=>{policyK=z;trade()});trade();

html('robustIntro',`从测试集每类抽 ${R.per_class} 张，共 <b>${int(R.n)} 张</b>。每幅图只改一笔，最多改 8 个连续点。随机组取第一个候选，针对性搜索在包含它的 ${R.candidates} 个候选里优先挑出让模型提前答错的那个。`);
let rt='gray',rm='confidence',ep=8,loc='first';
txt('overlap',`平均修改 ${num(R.mean_points)} 个点。关键笔与首笔重合的比例为 ${pcs(R.critical_at_first)}，与末笔重合的比例为 ${pcs(R.critical_at_last)}。三类位置存在重叠。`);
const first8=R.rows.filter(r=>r.position==='first'&&r.eps===8&&r.attack==='search');
const find8=(tag,m)=>first8.find(r=>r.tag===tag&&r.method===m).early_wrong;
html('defenseFinding',`<b>首笔 ±8 的针对性搜索。</b> 灰度 CNN 配置信度策略的提前答错率为 ${pcs(find8('gray','confidence'))}，换成增强模型为 ${pcs(find8('aug','confidence'))}。增强模型再要求连续一致后为 ${pcs(find8('aug','stable'))}。连续一致在干净图上通常会多等，风险降低伴随额外耗笔。`);
function robust(){
 const match=r=>r.tag===rt&&r.method===rm&&r.eps===ep;
 const row=(p,a)=>R.rows.find(r=>match(r)&&r.position===p&&r.attack===a);
 const clean=row(loc,'clean'),rand=row(loc,'random'),best=row(loc,'search');
 const max=Math.max(.001,...R.rows.filter(match).map(r=>Math.abs(r.delta_acc)));
 const btns=$('locations');
 btns.replaceChildren();
 for(const p of Object.keys(pos)){
  const b=document.createElement('button');b.setAttribute('aria-pressed',p===loc);
  b.innerHTML=`<strong>${pos[p]}</strong>`+[['random','随机','#14706a'],['search','搜索','#b0451e']].map(([a,n,c])=>{const v=row(p,a).delta_acc;return metric(n,v/max,pp(v),c)}).join('');
  b.onclick=()=>{loc=p;robust()};btns.appendChild(b);
 }
 const rows=[clean,rand,best].map((r,i)=>[['干净图','随机改动','针对性搜索'][i],pcs(r.acc),num(r.avg,3),signed(r.delta_avg,3),pcs(r.early_wrong),pcs(r.exposed_acc)]);
 html('robTable',tbl(['条件','准确率','平均笔数','笔数变化','提前答错率','已见子集准确率'],rows,2));
 const cmp=R.comparisons.find(a=>match(a)&&a.position===loc);

 const compare=R.rows.filter(r=>r.eps===ep&&r.position===loc&&r.attack==='search');
 const baseline=r=>R.rows.find(z=>z.tag===r.tag&&z.method===r.method&&z.eps===ep&&z.position===loc&&z.attack==='clean');
 const tr=compare.map(r=>[`${r.tag==='aug'?'增强':'灰度'} · ${methods[r.method]}`,pcs(baseline(r).acc),pcs(r.acc),pp(r.delta_acc),pcs(r.early_wrong),num(r.avg)]);
 html('defense',`<p>${pos[loc]}，每坐标 ±${ep}。按照各自模型和停止策略独立搜索 12 个候选。准确率变化以各自干净图为基准，单位为百分点。终笔前观察到的信息不同，比较时请同时看实际耗笔。</p><div class="tablewrap">${tbl(['模型与策略','干净准确率','搜索准确率','变化','提前答错率','搜索后均笔'],tr,compare.indexOf(best))}</div>`);

 html('robChanges',`<b>${pos[loc]} · 每个坐标 ±${ep}。</b> 搜索相对随机改动的准确率差 ${pp(cmp.search_minus_random)} 个百分点，配对自举 95% 区间 [${cmp.search_minus_random_ci.map(x=>pp(x)).join(', ')}]。干净图上原本答对的 ${int(best.clean_correct_n)} 张中，搜索后有 <b>${int(best.early_wrong_n)} 张</b>更早停下且答错。`);
 const late=loc==='last'?'末笔改动不能让模型在末笔之前停下，提前答错率为零是时间顺序决定的。':'已见子集也包含恰好在被修改那一笔停下的图，它们无法再提前。';
 html('exposure',`<b>${pcs(best.exposed_n/best.n,1)}</b> 的图在停止时已经看到了这笔。只看这 ${int(best.exposed_n)} 张，搜索后准确率相对干净图变化 ${pp(best.exposed_delta_acc)} 个百分点。${late}`);
 const sweep=[rand,...cmp.budgets,best];
 html('searchSweep',`<p>同一模型、策略和改动位置，改变搜索次数。每次都从前若干个候选里选出最不利的改动。</p>${sweep.map((a,i)=>metric([1,2,4,8,12][i]+' 个候选',a.acc)).join('')}<p>若始终采用针对灰度 CNN 置信度策略选出的同一改动，当前模型和策略的准确率为 ${pcs(cmp.transfer.acc)}，提前答错率为 ${pcs(cmp.transfer.early_wrong)}。独立搜索下的准确率为 ${pcs(best.acc)}。</p>`);
}
seg('robTag',[['gray','灰度 CNN'],['aug','增强 CNN']],rt,x=>{rt=x;robust()});
seg('robMethod',[['confidence','置信度'],['stable','连续一致']],rm,x=>{rm=x;robust()});
seg('eps',[[4,'±4'],[8,'±8']],ep,x=>{ep=x;robust()});robust();
function showCase(i){
 const a=R.cases[i],j=a.stroke-1,alt=a.drawing.slice();alt[j]=a.altered;
 txt('caseId',`真实类别 ${a.label}　/　ID ${a.id}`);
 const cards=[['干净图 · 停止时',a.drawing.slice(0,a.clean.t),a.clean],['搜索后 · 停止时',alt.slice(0,a.search.t),a.search],['原始完整图',a.drawing,null]];
 html('perturbed',cards.map(([title,strokes,r],i)=>`<div><small>${title}</small>${sketch(strokes,j,i===1?a.drawing[j]:null)}<strong>${r?r.pred:a.label}</strong><small>${r?'第 '+r.t+' 笔 · '+pcs(r.conf,1):a.drawing.length+' 笔 · 真类'}</small></div>`).join(''));
 html('caseNote',`<b>${model[a.tag]} · ${methods[a.method]}。</b> 第 ${a.stroke} 笔（${pos[a.position]}）用橙色标出，圆点是搜索改动的 ${a.points} 个点，每个坐标 ±${a.eps}。同样幅度的随机版本在第 ${a.random.t} 笔回答 ${a.random.pred}，置信度 ${pcs(a.random.conf)}。此处特意选取干净图和随机版答对、搜索版答错的案例。`);
}
pick('robSelect',R.cases.map((a,i)=>[i,`${a.label} · ${pos[a.position]} · ±${a.eps}`]),0,showCase);showCase(0);
function save(name,data){
 const url=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);
}
$('getD').onclick=()=>save('results.json',D);$('getR').onclick=()=>save('robust.json',R);
html('hashes',[['01-quickdraw-345.zip',R.archive_sha256],['split_ids.json',R.split_sha256],['frozen.json',R.frozen_sha256],['results.json',digest[0]],['robust.json',digest[1]]].map(([n,h])=>`<p>${n}<br><code>${h}</code></p>`).join(''));
const sections=[...document.querySelectorAll('main section')],links=[...document.querySelectorAll('nav a:not(.brand)')];
if(matched)$('hashes').insertAdjacentHTML('beforeend','<p>test_matched.json<br><code>'+digest[2]+'</code></p>');
let current;
function nav(){
 const max=document.documentElement.scrollHeight-innerHeight;
 $('progress').style.width=100*scrollY/max+'%';
 const i=scrollY>=max-3?sections.length-1:Math.max(0,sections.findLastIndex(s=>s.getBoundingClientRect().top<98));
 if(current!==i){
  links.forEach((l,j)=>l.classList.toggle('on',i===j));current=i;
  const n=links[i].parentElement,l=links[i],x=l.getBoundingClientRect().left-n.getBoundingClientRect().left;
  if(x<0||x+l.offsetWidth>n.clientWidth)n.scrollLeft+=x+(l.offsetWidth-n.clientWidth)/2;
 }
}
addEventListener('scroll',nav,{passive:true});addEventListener('resize',nav);nav();
const opened=[];
addEventListener('beforeprint',()=>document.querySelectorAll('details:not([open])').forEach(e=>{opened.push(e);e.open=true}));
addEventListener('afterprint',()=>{opened.splice(0).forEach(e=>e.open=false)});

