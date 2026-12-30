import {readFileSync} from "node:fs";
import {runResearch} from "../site/engine.mjs";
const {papers}=JSON.parse(readFileSync(new URL("../site/data/papers.json",import.meta.url)));
const cases=[
["How does retrieval augmented generation work?","retrieval augmented generation"],
["How are large language models evaluated?","large language model evaluation"],
["What are the methods of renewable energy storage?","renewable energy storage"],
["How do communities adapt to climate change?","climate change adaptation"],
["What are applications of machine learning in healthcare?","machine learning healthcare"]
];
let total=0,integrity=0,count=0;const rows=[];
for(const [q,topic] of cases){const r=runResearch(q,papers,5);const hits=r.evidence.filter(e=>papers.find(p=>p.id===e.paperId).topics.includes(topic)).length;const precision=hits/5;total+=precision;for(const e of r.evidence){count++;if(papers.find(p=>p.id===e.paperId).abstract.includes(e.quote))integrity++;}rows.push({question:q,expectedTopic:topic,topicPrecisionAt5:precision,evidence:r.evidence.length,status:r.status});}
console.log(JSON.stringify({datasetSize:papers.length,metric:"Weak-label retrieval benchmark (topic labels are ingestion queries, not independent relevance judgments)",meanTopicPrecisionAt5:total/cases.length,citationIntegrity:integrity/Math.max(1,count),totalEvidence:count,cases:rows},null,2));
