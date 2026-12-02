import json, sys, html, zipfile
sys.path.insert(0,'scripts')
import ac_stage1_candidate as A, ac_stage15_refine as B, ac_stage2_nuggets as C, ac_stage3_filter as D, ac_stage4_verify as E
L=lambda f: json.load(open('data/processed/'+f))['topics']
pool=L('ac_pool_bitem_only.json')['0001']; s1=L('ac_stage1_bitem_only.json')['0001']
ref=L('ac_pool_bitem_only_refined_sonnet.json')['0001']['passages']
s2=L('ac_stage2_bitem_only_refined_sonnet.json')['0001']; s3=L('ac_stage3_bitem_only_refined_sonnet.json')['0001']
s4=L('ac_stage4_bitem_only_refined_sonnet.json')['0001']
Q=s1['question']; ANS=s1['answer']
E_=html.escape
def cut(t,n): return t if len(t)<=n else t[:n]+' …'
def pre(t): return '<pre class="io">'+E_(t)+'</pre>'
def tmpl(t): return t.replace('{{','{').replace('}}','}')
z=zipfile.ZipFile('data/runs/retrank-AC.zip')
ac2=z.read('retrank-AC-2.txt').decode(); ac3=z.read('retrank-AC-3.txt').decode()
blk=lambda t,q: t[t.index(f'<{q}>'):t.index(f'</{q}>')+len(f'</{q}>')]
bitem=[l for l in open('data/raw/competitor_runs/PRruns/BITEM-PG-1').read().split('\n') if l.startswith('0001;')]
bitem2=[l for l in open('data/raw/competitor_runs/PRruns/BITEM-PG-2').read().split('\n') if l.startswith('0001;')]

def step(n, title, goal, who, prompt, inp, out, use, note=''):
    p=f'<p class="iolab">2 · Prompt — the instructions, exactly as in the code ({{…}} are the blanks filled with the input)</p>{pre(prompt)}' if prompt else '<p class="iolab">2 · Prompt</p><p>None — this step is plain code, no model.</p>'
    return f'''<div class="depth stage">
  <h3>Step {n} · {title}</h3>
  <p class="iolab">1 · What we're trying to do</p><p>{goal}</p>
  <p><strong>Who does it:</strong> {who}</p>
  {p}
  <p class="iolab">3 · Input — what went into the blanks for topic 0001</p>{pre(inp)}
  <p class="iolab">4 · Output — what came back (stored)</p>{pre(out)}
  <p><strong>What we do with the output:</strong> {use}</p>{('<p><strong>Across all 65 questions:</strong> '+note+'</p>') if note else ''}
</div>'''

P=[]
P.append(f'''<div class="depth">
  <h3>Phase 2, step by step: one real question from start to finish</h3>
  <p>Question (official topic 0001): <strong>"{E_(Q)}"</strong>. Everything below is the real data from our main run (AC-2). Each step shows the same four things: what we're trying to do, the prompt, the input, the output.</p>
  <p class="iolab">The whole flow at a glance</p>
  <div class="scroll"><table>
  <thead><tr><th>Step</th><th>Trying to…</th><th>Who</th><th>In</th><th>Out (topic 0001)</th></tr></thead>
  <tbody>
  <tr><td>0 Pool</td><td>collect candidate passages</td><td>code + small ranking model</td><td>BITEM's two retrieval runs</td><td>37 passages, ranked</td></tr>
  <tr><td>1 Answer</td><td>answer, and say how sure</td><td>Sonnet, 1 call</td><td>question + 37 passages</td><td>"Bor Gullet (a Mairan creature)", confidence 99</td></tr>
  <tr><td>1.5 Re-rank</td><td>put passages that support the answer first</td><td>Sonnet, 1 call per passage</td><td>question + answer + one passage</td><td>a 0–3 score per passage → best 30 kept</td></tr>
  <tr><td>2 Nuggets</td><td>write the evidence as short claims, each citing a passage</td><td>Sonnet, 1 call</td><td>question + answer + 30 passages</td><td>5 claims with citations</td></tr>
  <tr><td>3 Check</td><td>throw out claims the cited passage doesn't support</td><td>Sonnet, 1 call per claim</td><td>one claim + its passage</td><td>yes/no per claim → all 5 kept</td></tr>
  <tr><td>4a Re-answer</td><td>see if the claims alone lead to the same answer</td><td>Sonnet, 1 call</td><td>question + 5 claims (no passages, no answer)</td><td>"Bor Gullet, a purple-skinned Mairan creature"</td></tr>
  <tr><td>4b Compare</td><td>do the two answers agree?</td><td>code, else Haiku</td><td>the two answers</td><td>match 2 (agree)</td></tr>
  <tr><td>5 Confidence</td><td>decide the confidence to submit, or refuse</td><td>code</td><td>confidence 99 + match 2</td><td>keep 99</td></tr>
  <tr><td>6 Write</td><td>produce the submission</td><td>code</td><td>answer, 99, 5 claims</td><td>the run-file lines</td></tr>
  </tbody></table></div>
  <p>Every model call: one message, no system prompt, temperature not set, one reply, read as JSON.</p>
</div>''')

P.append(step('0','Pool: collect the passages to read',
 'Our own retrieval was poor, so we read passages that another team (BITEM) retrieved. We merge their two runs, remove duplicates, and rank what is left so the most relevant passages come first.',
 'Code, plus a small ranking model (cross-encoder <code>ms-marco-MiniLM-L-12-v2</code>) that gives each (question, passage) pair a relevance score. Not an LLM, so no prompt.',
 None,
 'From BITEM-PG-1 (topic; rank; article id; passage text), first two of 20 lines:\n'+'\n'.join(cut(l,170) for l in bitem[:2])+'\n…\nFrom BITEM-PG-2, first line of 20:\n'+cut(bitem2[0],170)+'\n…',
 '37 distinct passages (40 lines minus 3 duplicates), sorted by relevance score:\n'+'\n'.join(f"{i+1:>2}. {p['source_run']} rank {p['source_rank']:<3} score {p['ce_score']:.2f}  {cut(p['text'],70)}" for i,p in enumerate(pool[:4]))+'\n …\n37. …',
 'All 37 go to Step 1. Each passage keeps its label (run, rank) because nuggets must cite it later.'))

P.append(step('1','Answer: one answer and the model\'s own confidence',
 'Commit to one answer early, so every later step can be about <em>that</em> answer. The confidence the model gives here is the number we will submit unless Step 5 lowers it or refuses.',
 'Sonnet 4.6, one call per question (max 400 output tokens).',
 tmpl(A.CANDIDATE_PROMPT),
 f'question = {Q}\n\npassages_block = (all 37 passages, each with a header line; first three shown)\n'+A.passage_block([dict(p,text=cut(p['text'],200)) for p in pool[:3]]).rstrip()+'\n…',
 json.dumps({k:s1[k] for k in ('answer','confidence','reason')},ensure_ascii=False,indent=2),
 'Answer = "Bor Gullet (a Mairan creature)". <strong>Confidence 99 = the model\'s own confidence.</strong> An empty answer would end here as "I don\'t know", confidence 5.',
 '63 answered, 2 empty (0020, 0025).'))

P.append(step('1.5','Re-rank: passages that support <em>this</em> answer first',
 'The ranking from Step 0 was about the question. Now that we have an answer, we want the passages that actually support it at the top, so Step 2 finds the evidence easily. This score is only for ordering; it is never submitted.',
 'Sonnet 4.6, one call <em>per passage</em> (37 calls here; max 120 output tokens each).',
 tmpl(B.SONNET_RATE_PROMPT),
 f'question = {Q}\nanswer   = {ANS}\npassage  = (one passage; this call is for the Bor Gullet passage)\n{cut(next(p for p in pool if p["doc_id"]=="557172")["text"],400)}',
 '{"score": 3, "reason": "Passage directly states Saw Gerrera used Bor Gullet (a Mairan) to torture Bodhi Rook"}\n\n(the other 36 calls give 0, 1, 2 or 3; e.g. a passage about Saw\'s breathing mask got 0)',
 'Sort the 37 passages by score, highest first (ties keep the Step 0 order), and keep the top 30: here four scored 3, one 2, six 1, nineteen 0.',
 '1,743 such calls; a call that failed counted as score 0 (85 times).'))

P.append(step('2','Nuggets: write the evidence as short claims, each citing one passage',
 'The task asks for "nuggets": short factual claims, each pointing to the passage that supports it. They are our evidence for the answer, and they are scored (nugget precision). They also feed the check in Step 4.',
 'Sonnet 4.6, one call per question (max 1,500 output tokens).',
 tmpl(C.NUGGET_PROMPT),
 f'question         = {Q}\ncandidate_answer = {ANS}\npassages_block   = (the 30 re-ranked passages, labelled P1…P30; first two shown)\n'+C.passages_block([dict(p,text=cut(p['text'],200)) for p in ref[:2]]).rstrip()+'\n…',
 json.dumps({"nuggets":[{"text":n['text'],"cite":n['cite_label'],"reason":n['reason']} for n in s2['nuggets']]},ensure_ascii=False,indent=2),
 'Each "cite" label is turned back into (run, rank): P1 → BITEM-PG-1 rank 1, P2 → BITEM-PG-2 rank 1, P3 → BITEM-PG-2 rank 13. Then each claim is checked in Step 3.',
 '256 claims for 63 questions, usually 3–5 each.'))

n0=s3['filtered_nuggets'][0]
P.append(step('3','Check: drop claims the cited passage doesn\'t support',
 'Step 2 can over-reach (add a detail the passage doesn\'t say). Each claim is checked on its own against the one passage it cites; unsupported claims are dropped. This protects nugget precision and keeps Step 4 honest.',
 'Sonnet 4.6, one call <em>per claim</em> (5 calls here; max 200 output tokens each).',
 tmpl(D.BOGUS_PROMPT),
 f'passage_text = (the passage the claim cites: BITEM-PG-1, rank 1)\n{cut(n0["passage_text"],400)}\n\nnugget_text  = {n0["text"]}',
 json.dumps({"entailed":True,"reason":n0['_entail_reason']},ensure_ascii=False)+'\n\n(all five claims came back "entailed": true)',
 'Keep the claims marked true, drop the rest. Here all 5 stay.',
 '232 of 256 kept. Example of a drop (topic 0065): "The passage states Malbus was killed by a C-25 fragmentation grenade but does not mention it was released by a dying Imperial death trooper."'))

nb="\n".join(f"[{i+1}] {n['text']}" for i,n in enumerate(s4['filtered_nuggets']))
P.append(step('4a','Re-answer from the claims alone',
 'The key check. If the surviving claims really support the answer, a fresh call that sees <em>only</em> those claims — not the passages, not the Step 1 answer — should reach the same answer. If it can\'t, we shouldn\'t trust the answer.',
 'Sonnet 4.6, a new separate call (max 250 output tokens).',
 tmpl(E.VERIFIER_PROMPT),
 f'question      = {Q}\nnuggets_block =\n{nb}',
 json.dumps({"verifier_answer":s4['verifier_answer'],"verifier_confidence":s4['verifier_confidence'],"reason":s4['verifier_reason']},ensure_ascii=False,indent=2),
 'Only the answer text is used, in Step 4b. The confidence here (99) is stored but <strong>not</strong> used anywhere.'))

P.append(step('4b','Compare: do the two answers agree?',
 'Turn "same answer or not?" into a number Step 5 can use: 2 = same, 1 = partly, 0 = different (or one is empty).',
 'First plain code: lower-case both; if they are equal, or one is contained in the other → 2; if either is empty → 0. Only if that can\'t decide: Haiku 4.5 with this prompt (max 120 output tokens).',
 tmpl(E.MATCH_PROMPT),
 f'answer_a (Step 1)  = {ANS}\nanswer_b (Step 4a) = {s4["verifier_answer"]}\nquestion           = {Q}\n\n(the code check can\'t decide: not equal, neither contains the other → ask Haiku)',
 '{"match_score": 2, "reason": "Both answers identify the same entity (Bor Gullet) with equivalent descriptive details about its species origin, with Answer B providing additional physical description."}',
 'match = 2 goes to Step 5.',
 'The code check decided 55 of 63 questions; Haiku was asked 8 times. Final: 61 agree (2), 4 don\'t (0), never partial (1).'))

P.append(step('5','Confidence: decide what number to submit, or refuse',
 'This is where calibration happens. The model\'s own confidence (Step 1) is kept when the check agrees, and lowered or replaced by a refusal when it doesn\'t — to avoid confident wrong answers.',
 'Plain code. The rule depends on the run.',
 None,
 'topic 0001: model confidence 99, match 2\ntopic 0039: answer "8636", model confidence 90, match 0\ntopic 0065: answer "Imperial death troopers killed both…", model confidence 82, match 0',
 'Rule, written out:\n  no claims left, or empty answer  -> "I don\'t know", confidence 5   (all runs)\n  AC-2: match 0 -> "I don\'t know", 5 ; otherwise keep the model\'s confidence\n  AC-1: like AC-2, then every answered question at 100\n  AC-3/AC-4: match 0 -> min(model confidence, 25) ; match 1 -> min(model confidence, 60) ; match 2 -> keep\n\nResults:\n  0001  AC-2: 99            AC-3: 99         AC-1: 100\n  0039  AC-2: I don\'t know;5  AC-3: 8636;25    (wrong answer -> low confidence either way)\n  0065  AC-2: I don\'t know;5  AC-3: …;25       (correct answer -> refused or low confidence)',
 'The final answer, confidence and kept claims go to Step 6.'))

P.append(step('6','Write the submission',
 'Produce the official format: one block per question with "answer;confidence", then one line per claim: "number;run;rank;claim".',
 'Plain code.',
 None,
 f'answer = {ANS}\nconfidence = 99\n5 kept claims with their (run, rank)',
 blk(ac2,'0001'),
 'All 65 blocks go into retrank-AC-2.txt; the four runs were zipped and emailed on 15 May.'))
open('/tmp/claude-1000/-home-alessandro-workspace-r2c2-retrank/a4358a8f-ff57-4a3c-a9a5-dbb00ff35f95/scratchpad/stages2.html','w').write('\n\n'.join(P))
print('ok')
