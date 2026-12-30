// Shared browser/server evidence workflow. No secrets or network calls here.
const STOP = new Set("a an the and or is are was were be been being in on of for to with by as at from this that these those it its we our their they which how what when why does do can could would should about into than using use based study research evidence paper papers".split(" "));
const SYNONYMS = {rag:["retrieval augmented generation","retrieval grounding"],llm:["large language model","language models"],solar:["photovoltaic","renewable energy"],battery:["energy storage","lithium"],healthcare:["clinical","medicine"],climate:["adaptation","resilience"],evaluation:["benchmark","metrics"]};
export function tokens(value) {return [...String(value??"").toLowerCase().matchAll(/[\p{L}\p{N}]+/gu)].map(x=>x[0]).filter(t=>t.length>1&&!STOP.has(t));}
export function plan(question, limit=6) {
  if(typeof question!=="string"||question.trim().length<5||question.length>500) throw Error("Enter a research question of 5–500 characters.");
  if(!Number.isInteger(limit)||limit<2||limit>10) throw Error("Choose 2–10 sources.");
  const terms=[...new Set(tokens(question))]; if(!terms.length) throw Error("Add a specific research topic.");
  const expanded=[...new Set(terms.flatMap(t=>SYNONYMS[t]||[]))];
  return {question:question.trim(),queries:[question.trim(),...expanded.slice(0,3)],terms:[...new Set([...terms,...expanded.flatMap(tokens)])],limit,facets:["What does the available evidence report?","What methods or applications appear?","What remains uncertain?"]};
}
export function indexPapers(papers) {
  const docs=papers.map(p=>({paper:p,tokens:tokens(p.title+" "+p.title+" "+p.abstract+" "+(p.topics||[]).join(" ")),title:tokens(p.title)}));
  const df=new Map(); for(const d of docs) for(const t of new Set(d.tokens)) df.set(t,(df.get(t)||0)+1);
  return {docs,df,avg:docs.reduce((s,d)=>s+d.tokens.length,0)/Math.max(1,docs.length)};
}
export function retrieve(index, task) {
  const N=index.docs.length, q=task.terms, qset=new Set(q);
  return index.docs.map(d=>{
    const counts=new Map(); for(const t of d.tokens) counts.set(t,(counts.get(t)||0)+1);
    let bm=0, hits=0; for(const t of qset) {const tf=counts.get(t)||0;if(!tf)continue;hits++; const df=index.df.get(t)||0; const idf=Math.log(1+(N-df+.5)/(df+.5)); bm+=idf*tf*2.2/(tf+1.2*(.25+.75*d.tokens.length/Math.max(1,index.avg)));}
    const titleHits=d.title.filter(t=>qset.has(t)).length;
    const coverage=hits/Math.max(1,qset.size);
    return {paper:d.paper,score:bm+titleHits*.8+coverage*2,coverage};
  }).filter(x=>x.score>0).sort((a,b)=>b.score-a.score||a.paper.id.localeCompare(b.paper.id)).slice(0,Math.min(30,N));
}
export function rerank(candidates,limit) {
  const selected=[], remaining=[...candidates];const max=remaining[0]?.score||1;
  const overlap=(a,b)=>{const x=new Set(tokens(a.title)),y=new Set(tokens(b.title));return [...x].filter(t=>y.has(t)).length/Math.max(1,new Set([...x,...y]).size);};
  while(remaining.length&&selected.length<limit){let best=-Infinity,idx=0;remaining.forEach((x,i)=>{
    const duplicate=Math.max(0,...selected.map(y=>overlap(x.paper,y.paper)));const score=.85*x.score/max-.15*duplicate; if(score>best){best=score;idx=i;}
  });selected.push(remaining.splice(idx,1)[0]);}
  return selected;
}
function sentences(text) {return String(text).split(/(?<=[.!?])\s+(?=[A-Z0-9"“])/u).map(s=>s.trim()).filter(s=>s.length>=30);}
export function extract(candidates,task) {
  const q=new Set(task.terms);
  return candidates.flatMap(({paper,score,coverage},i)=>{
    const snippets=sentences(paper.abstract).filter(s=>s.length<=650).map(s=>({s,n:tokens(s).filter(t=>q.has(t)).length})).sort((a,b)=>b.n-a.n);
    if(!snippets.length||!snippets[0].n)return [];
    return [{id:"S"+(i+1),paperId:paper.id,title:paper.title,year:paper.year,authors:paper.authors,doi:paper.doi,url:paper.url,license:paper.license,quote:snippets[0].s,score:Number(score.toFixed(3)),coverage:Number(coverage.toFixed(3))}];
  });
}
export function verify(evidence,papers,task) {
  const byId=new Map(papers.map(p=>[p.id,p]));const seen=new Set(), errors=[];
  const accepted=evidence.filter(e=>{const p=byId.get(e.paperId);const ok=!!p&&!seen.has(e.paperId)&&p.abstract.includes(e.quote)&&p.title===e.title&&p.url===e.url&&/^https:\/\/openalex\.org\/W\d+$/.test(e.url)&&e.license===p.license&&tokens(e.quote).some(t=>task.terms.includes(t));if(!ok){errors.push(e.id);return false;}seen.add(e.paperId);return true;});
  const queryCoverage=new Set(accepted.flatMap(e=>tokens(e.quote)).filter(t=>task.terms.includes(t))).size/Math.max(1,task.terms.length);
  return {accepted,rejected:errors,queryCoverage:Number(queryCoverage.toFixed(3)),status:accepted.length>=2&&queryCoverage>=.25?"review":"insufficient",limitations:["Abstract-only evidence; full-text methods and results have not been independently reviewed.","Lexical retrieval may miss synonyms or newer literature.","Citation integrity is checked against the snapshot, not scientific validity."]};
}
export function runResearch(question,papers,limit=6) {
  const start=performance.now(), trace=[]; const stage=(node,fn)=>{const t=performance.now();const result=fn();trace.push({node,ms:Math.round((performance.now()-t)*100)/100});return result;};
  const task=stage("Planner",()=>plan(question,limit));
  const candidates=stage("Researcher",()=>retrieve(indexPapers(papers),task));
  const shortlist=stage("Reranker",()=>rerank(candidates,limit));
  const evidence=stage("Evidence extractor",()=>extract(shortlist,task));
  const audit=stage("Citation critic",()=>verify(evidence,papers,task));
  return {task,evidence:audit.accepted,audit:{...audit,accepted:undefined},trace,elapsedMs:Math.round((performance.now()-start)*100)/100,candidates:candidates.length,status:audit.status==="review"?"awaiting_review":"insufficient"};
}
export function createReport(run, approvedIds) {
  if(run.status!=="awaiting_review")throw Error("Insufficient evidence; refine your question.");
  const chosen=run.evidence.filter(e=>approvedIds.includes(e.id));
  if(chosen.length<2)throw Error("Approve at least two verified sources.");
  return {question:run.task.question,createdAt:new Date().toISOString(),mode:"Extractive evidence synthesis",summary:"The selected literature contains "+chosen.length+" verified abstract excerpts relevant to the research question. These excerpts are reported as authors’ findings, not independently established facts.",findings:chosen.map(e=>({text:e.quote,citation:e.id})),sources:chosen,limitations:run.audit.limitations,trace:[...run.trace,{node:"Human approval",ms:0},{node:"Report writer",ms:0}]};
}
export function markdownReport(report) {
  return ["# ResearchPilot AI — Evidence brief","## Research question",report.question,report.summary,"## Findings",...report.findings.map(f=>"> "+f.text+" ["+f.citation+"]"),"## Sources",...report.sources.map(s=>"- ["+s.id+"] "+s.title+" ("+(s.year||"n.d.")+"). "+s.authors.join(", ")+". "+s.url+" — "+s.license),"## Limitations",...report.limitations.map(s=>"- "+s)].join("\n\n");
}
