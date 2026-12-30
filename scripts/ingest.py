"""Fetch licensed, attributable research records from OpenAlex; never ingest arbitrary URLs."""
import argparse, json, pathlib, time, urllib.parse, urllib.request
from datetime import datetime, timezone
TOPICS = ["retrieval augmented generation", "large language model evaluation", "renewable energy storage", "climate change adaptation", "machine learning healthcare"]
FIELDS = "id,doi,display_name,publication_year,authorships,primary_location,abstract_inverted_index,cited_by_count"
def abstract(index):
    if not index: return ""
    return " ".join(w for _,w in sorted((i,w) for w,positions in index.items() for i in positions))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--limit",type=int, default=25)
    p.add_argument("--output",default="site/data/papers.json")
    args=p.parse_args()
    if not 1 <= args.limit <= 100: p.error("limit must be 1–100")
    rows={}
    for topic in TOPICS:
        params={"search":topic,"filter":"primary_location.license:cc-by,has_abstract:true","per-page":args.limit,"select":FIELDS}
        req=urllib.request.Request("https://api.openalex.org/works?"+urllib.parse.urlencode(params),headers={"User-Agent":"ResearchPilotAI/1.0 (public research metadata demo)"})
        with urllib.request.urlopen(req,timeout=30) as response: result=json.load(response)
        for r in result["results"]:
            loc=r.get("primary_location") or {}
            if loc.get("license") != "cc-by": continue
            text=abstract(r.get("abstract_inverted_index"))
            if not text or not r.get("display_name"): continue
            ident=r["id"].split("/")[-1]
            if ident in rows:
                rows[ident]["topics"].append(topic)
                continue
            rows[ident]={"id":ident,"title":r["display_name"],"year":r.get("publication_year"),"authors":[a["author"]["display_name"] for a in r["authorships"][:8]],"doi":r.get("doi"),"url":r["id"],"abstract":text,"license":"CC BY (OpenAlex primary location)","cited":r.get("cited_by_count",0),"topics":[topic]}
        print(topic, len(result["results"]))
        time.sleep(.3)
    out=pathlib.Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({"source":"https://openalex.org","retrieved_at":datetime.now(timezone.utc).isoformat(),"papers":list(rows.values())},ensure_ascii=False,indent=2)+"\n")
    print("Unique papers:",len(rows))
if __name__=="__main__": main()
