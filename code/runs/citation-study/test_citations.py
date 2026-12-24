"""Regression tests for provenance, abstention, alternatives, and budgeted replay."""
import collections
import unittest
from unittest.mock import Mock,patch
from config import *
from evidence import excerpt
from sources import Sources,span,valid,original
from solve import batch
from runner import Calls
from repair_baseline import cite_inline
from matter_conditions import decode_plan, verdict
from matter_additions import add_evidence_only
from matter_calibrated import learn_cutoff
from near_miss_data import alternatives, partition
from near_miss_eval import strongest

class FakeCalls:
    def __init__(self,action,answer=True):
        self.tok=Mock();self.tok.apply_chat_template.side_effect=lambda msgs,**kw:msgs[-1]['content']
        self.action=action;self.answer=answer
    def run(self,jobs,kind,*args,**kwargs):
        if kind=='proof':return [dict(findings=self.action)]*len(jobs)
        if kind=='binary':return [[-2.,0.] if self.answer else [0.,-2.]]*len(jobs)
        if kind=='memo':return [dict(answer=[])]*len(jobs)
        raise ValueError(kind)

class CitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Sources()
        groups=collections.defaultdict(list)
        for p,(_,m,n) in cls.lib.docs.items():groups[n].append(p)
        cls.twins=next(v for v in groups.values() if len(v)>1 and cls.lib.docs[v[0]][1]!=cls.lib.docs[v[1]][1])
        cls.p=cls.twins[0];cls.m=cls.lib.docs[cls.p][1]
    def test_same_original_name_other_matter(self):
        s=self.lib.card(self.p)
        self.assertTrue(valid(s,self.m));self.assertFalse(valid(s,self.lib.docs[self.twins[1]][1]))
        tampered=dict(s,quote='content from another file')
        self.assertFalse(valid(tampered,self.m))
    def test_span_after_context_window(self):
        p=self.p;raw=original(p);s=span(p,max(0,len(raw)-120),len(raw))
        self.assertTrue(valid(s,self.m))
        self.assertTrue(valid(excerpt(s,'closing',60),self.m))
    def render(self,action,answer=True):
        ps=self.lib.by_matter[self.m][:2]
        docs=[dict(path=p,name=self.lib.docs[p][2],spans=[self.lib.card(p)]) for p in ps]
        task=dict(task_id='unit',question='Which record establishes delivery?',selected=[self.m],reopen=[],
                  matters={self.m:dict(old=docs,new=docs)})
        a=dict(pt=0,ct=0,remaining=10000,skips=collections.Counter())
        return batch(FakeCalls(action,answer),[task],[a],'writer',None)[0],ps
    def test_preserve_selected_alternative(self):
        for choice in (1,2):
            row,ps=self.render([dict(source=choice,claim='The selected original records this event.')])
            self.assertIn(ps[choice-1],row['answer']);self.assertNotIn(ps[2-choice],row['answer'])
    def test_invalid_or_unsupported_has_no_first_file_fallback(self):
        for action,supported in [([],True),([dict(source=9,claim='wrong')],True),([dict(source=1,claim='signed rather than draft')],False)]:
            row,ps=self.render(action,supported)
            self.assertFalse(any(p in row['answer'] for p in ps))
            self.assertFalse(row['trace'][self.m]['findings'])
    def test_exact_budget_for_cached_and_uncached(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        class Engine:
            def get_tokenizer(self):
                t=Mock();t.encode.side_effect=lambda s,**kw:[1,2,3] if s.startswith('prompt') else [ord(s[0])]
                return t
            def generate(self,p,params,**kwargs):
                return [SimpleNamespace(prompt_token_ids=[1,2,3],outputs=[SimpleNamespace(token_ids=[9],text='{"findings":[]}')]) for _ in p]
        with tempfile.TemporaryDirectory() as d,patch('runner.HERE',Path(d)):
            calls=Calls(Engine())
            for _ in range(2):
                a=dict(remaining=185,pt=0,ct=0,skips=collections.Counter())
                result=calls.run([(a,'prompt1'),(a,'prompt2')],'proof')
                self.assertEqual(result,[{'findings':[]},None]);self.assertEqual((a['remaining'],a['pt'],a['ct']),(181,3,1))

    def test_reconsideration_runs_after_existing_evidence(self):
        p, q = self.twins[:2]
        existing, reopened = (self.lib.docs[path][1] for path in (p, q))
        documents = {
            matter: {'new': [dict(path=path, name=self.lib.docs[path][2],
                                  spans=[self.lib.card(path)])]}
            for path, matter in [(p, existing), (q, reopened)]
        }
        task = dict(task_id='unit', question='Which record establishes delivery?',
                    selected=[existing], reopen=[reopened], matters=documents)
        account = dict(pt=0, ct=0, remaining=10000, skips=collections.Counter())
        sequence = []

        class RankedCalls(FakeCalls):
            def run(self, jobs, kind, *args, **kwargs):
                if kind == 'rank':
                    sequence.append('rank')
                    return [[1.] + [0.]*12 for _ in jobs]
                return super().run(jobs, kind, *args, **kwargs)

        def record_review(calls, cases):
            sequence.append([case['m'] for case in cases])

        result = batch(RankedCalls([]), [task], [account], 'rescue', None,
                       reader=record_review, protect_existing=True)[0]
        self.assertEqual(sequence, ['rank', [existing], 'rank', [reopened]])
        self.assertEqual(result['selected'], [existing])

    def test_append_preserves_baseline_and_uses_full_original_filename(self):
        name = self.lib.docs[self.p][2]
        answer = (f'## Qualifying matters\n- {self.m} — The transaction closed.\n'
                  '\n## Answer\nThe closing occurred in March.')
        source = dict(name=name,span=self.lib.card(self.p),statement='The notice confirms the closing.')
        rewritten = cite_inline(answer,{self.m:[source]})
        self.assertIn(f'- {self.m} — The transaction closed.',rewritten)
        self.assertIn(name,rewritten)
        self.assertIn(self.p,rewritten)
        self.assertTrue(rewritten.endswith('\n## Answer\nThe closing occurred in March.'))
        self.assertEqual(cite_inline(answer,{}),answer)

    def test_condition_requires_an_actual_passage(self):
        plan=decode_plan(dict(mode='list',proof_query='closing confirmation',conditions=[
            dict(requirement='The transaction closed',query='closing confirmation'),
            dict(requirement='The agreement includes the term',query='executed agreement'),
        ]))
        source=dict(name=self.lib.docs[self.p][2],span=self.lib.card(self.p))
        seen=verdict(dict(conditions=[
            dict(condition=1,status='met',evidence=1),
            dict(condition=2,status='contradicted',evidence=9),
        ],finding='A finding',proof=[1,9]),[source],plan)
        self.assertEqual(seen['conditions'][1]['status'],'met')
        self.assertEqual(seen['conditions'][2],dict(status='unknown',source=0))
        self.assertEqual(seen['proof'],[1])
        self.assertIsNone(verdict(dict(conditions=[
            dict(condition=1,status='met',evidence=1),
        ],finding='A finding',proof=[1]),[source],plan))

    def test_additions_preserve_existing_synthesis(self):
        other=self.twins[1]
        added=self.lib.docs[other][1]
        source=dict(name=self.lib.docs[other][2],span=self.lib.card(other))
        base=dict(selected=[self.m],answer=f'## Qualifying matters\n- {self.m} — Existing.\n\n## Answer\nSummary.')
        reviewed=dict(plan=dict(mode='list'),trace={added:dict(approved=True,
            check=dict(action='add',refs=[source]),decision=dict(finding='A verified example.'))})
        text,selected,new=add_evidence_only(base,reviewed)
        self.assertEqual(selected,[self.m,added])
        self.assertEqual(new,[added])
        self.assertIn(other,text)
        self.assertTrue(text.endswith('\n## Answer\nSummary.'))

    def test_calibration_needs_precision_and_multiple_training_tasks(self):
        false=[dict(task=str(i),qualifies=False,margin=0.0) for i in range(10)]
        positives=[dict(task=str(i),qualifies=True,margin=2.0) for i in range(10)]
        self.assertEqual(learn_cutoff(false+positives)['cutoff'],2.0)
        single_task=[{**r,'task':'one'} for r in positives]
        self.assertIsNone(learn_cutoff(false+single_task)['cutoff'])
        self.assertIsNone(learn_cutoff(false)['cutoff'])

    def test_near_miss_mutation_and_conflicting_evidence(self):
        text='The facility agreement was signed by both parties on April 9, 2025.'
        mutations={kind:text[:start]+change+text[end:] for kind,start,end,change in alternatives(text)}
        self.assertEqual(mutations['signature'],
                         'The facility agreement was not signed by both parties on April 9, 2025.')
        self.assertEqual(mutations['date'],
                         'The facility agreement was signed by both parties on April 10, 2025.')
        self.assertEqual(list(alternatives('The agreement may be signed on April 9, 2025.')),[])
        thresholds={'A':dict(cutoff=.85),'B':dict(cutoff=.85)}
        proofs=[([.91,.03,.06],'signed'),([.03,.92,.05],'unsigned')]
        self.assertEqual(strongest(proofs,thresholds),('contradicted','unsigned'))
        self.assertEqual(strongest([([.60,.10,.30],'vague')],thresholds),('unknown',None))

if __name__=='__main__':unittest.main()

