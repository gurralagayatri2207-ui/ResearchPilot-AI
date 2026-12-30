// Optional server: same agent engine as demo; no paid service provisioned.
import {createServer} from "node:http";
import {readFile} from "node:fs/promises";
import {join,extname} from "node:path";
import {fileURLToPath} from "node:url";
import {suggestSources} from "./model.mjs";
import {runResearch,createReport} from "../site/engine.mjs";
const root=fileURLToPath(new URL("../site/",import.meta.url));
const data=JSON.parse(await readFile(join(root,"data/papers.json"),"utf8"));
const files=new Set(["/","/index.html","/styles.css","/app.mjs","/engine.mjs","/data/papers.json"]);
const mime={".html":"text/html; charset=utf-8",".css":"text/css; charset=utf-8",".mjs":"text/javascript; charset=utf-8",".json":"application/json; charset=utf-8"};
const buckets=new Map();const port=Number(process.env.PORT||8000);
function respond(res,status,json){res.writeHead(status,{"Content-Type":"application/json; charset=utf-8","Cache-Control":"no-store"});res.end(JSON.stringify(json));}
async function body(req){if(!String(req.headers["content-type"]).startsWith("application/json"))throw Error("JSON required");let size=0,chunks=[];for await(const c of req){size+=c.length;if(size>8192){const e=Error("Request too large");e.status=413;throw e;}chunks.push(c);}return JSON.parse(Buffer.concat(chunks));}
const server=createServer(async(req,res)=>{
  res.setHeader("X-Content-Type-Options","nosniff");res.setHeader("Referrer-Policy","no-referrer");res.setHeader("X-Frame-Options","DENY");
  try{const url=new URL(req.url,"http://localhost");
    if(req.method==="GET"&&url.pathname==="/healthz")return respond(res,200,{status:"ok",papers:data.papers.length,mode:"extractive"});
    if(req.method==="GET"&&files.has(url.pathname)){
      const name=url.pathname==="/"?"/index.html":url.pathname;res.writeHead(200,{"Content-Type":mime[extname(name)],"Cache-Control":"public, max-age=300"});return res.end(await readFile(join(root,name)));
    }
    if(req.method==="POST"&&["/api/research","/api/report"].includes(url.pathname)){
      const ip=req.socket.remoteAddress||"unknown",now=Date.now();for(const [key,b] of buckets)if(b.until<now)buckets.delete(key);
      const b=buckets.get(ip)||{count:0,until:now+60000};b.count++;buckets.set(ip,b);
      if(b.count>30)return respond(res,429,{error:"Rate limit exceeded"});
      const payload=await body(req);const run=runResearch(payload.question,data.papers,payload.limit??6);
      if(url.pathname==="/api/research")return respond(res,200,{...run,suggestion:run.status==="awaiting_review"?await suggestSources(run):null});
      if(!Array.isArray(payload.approvedIds)||!payload.approvedIds.every(x=>typeof x==="string"))throw Error("approvedIds must be a string array");
      return respond(res,200,createReport(run,payload.approvedIds));
    }
    respond(res,404,{error:"Not found"});
  }catch(err){if(!res.headersSent)respond(res,err.status||400,{error:err.message});else res.end();}
});
server.requestTimeout=15000;server.headersTimeout=10000;
server.listen(port,"0.0.0.0",()=>console.log(JSON.stringify({event:"ready",port,papers:data.papers.length})));
