import base64,io,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kaggle'))
from agent_runtime import start_hint
from comparison_trace import traced_agent


class ComparisonRepairTests(unittest.TestCase):
    def test_real_public_manual_start_and_restart(self):
        games=json.loads((ROOT/'generalist-gaming-agent/games.json').read_text(encoding='utf-8'))
        games=games.get('games',games)
        a=start_hint(games['asteroid_capitalist']['controls'])
        self.assertEqual(a['target_text'].lower(),'play');self.assertIn('restart',a)
        b=start_hint(games['blarglike']['controls'])
        self.assertEqual(b['candidate']['args']['key'],'Enter')
        self.assertEqual(b['restart']['candidate']['args']['key'],'R')
        c=start_hint(games['cavebots']['controls'])
        self.assertEqual(c['restart']['visible_labels_in_order'],['OK','PLAY'])
        d=start_hint(games['off_line']['controls'])
        self.assertEqual(d['candidate']['args']['key'],'Space')
        self.assertEqual(d['restart']['candidate']['args']['key'],'Space')

    def test_firing_binding_does_not_become_start_binding(self):
        self.assertIsNone(start_hint('Hold Space to fire. Move with arrow keys.'))
        self.assertEqual(start_hint('Enter starts. Hold Space to fire.')['candidate']['args']['key'],'Enter')

    def test_any_key_candidate_is_allowed_by_manual_filter(self):
        from submission.public_tools import documented_key
        self.assertTrue(documented_key('Enter','Press any key to begin; arrows move.'))
        self.assertFalse(documented_key('Enter','Use arrows to move.'))

    def test_trace_preserves_real_response_and_links_next_ack(self):
        from gga.protocol import Action
        from PIL import Image
        b=io.BytesIO();Image.new('RGB',(40,30),'blue').save(b,format='JPEG');image=b.getvalue()
        response={'choices':[{'message':{'content':'{"op":"tool","name":"click","args":{"x":12,"y":14}}'}}]}
        class Backend:
            def complete(self,request):return response
        class Agent:
            def __init__(self):self.backend=Backend()
            def step(self,obs,tools):
                self.backend.complete({'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(image).decode()}}]}]})
                return Action('click',{'x':12,'y':14})
        with tempfile.TemporaryDirectory() as d:
            agent=traced_agent(Agent,d)()
            obs=SimpleNamespace(image=image,elapsed_s=0,frame=0,info={'game_id':'test'},held={},program_left_s=0,last_action={})
            self.assertEqual(agent.step(obs,[]).params,{'x':12,'y':14})
            obs.elapsed_s=.2;obs.frame=4;obs.last_action={'tool':'click','params':{'x':12,'y':14},'ok':True}
            agent.step(obs,[]);agent.public_trace.stream.close()
            rows=[json.loads(x) for x in (Path(d)/'decisions.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['model_calls'][0]['response'],response)
            self.assertEqual(rows[0]['requested_action']['params'],{'x':12,'y':14})
            self.assertEqual(rows[1]['previous_decision_id'],rows[0]['decision_id'])
            self.assertTrue(rows[1]['previous_execution_ack']['ok'])
            self.assertEqual((Path(d)/rows[0]['screenshot']['path']).read_bytes(),image)

if __name__=='__main__':unittest.main()
