import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle"), str(ROOT / "scripts")]
import training  # noqa: F401 -- Registers the official protocol import path.
from scene_tools import SceneTools
from training.env import TrainingBrowser
from collect_ui_expansion import accepted


class UIRepairs(unittest.TestCase):
    def scene(self, labels):
        buffer=io.BytesIO();Image.new('RGB',(200,100),'white').save(buffer,format='PNG')
        scene=SceneTools(ocr=lambda raw: labels)
        scene.observe(SimpleNamespace(image=buffer.getvalue(),frame=1,elapsed_s=.05,info={'width':200,'height':100}))
        return scene

    def test_borderless_exact_label_is_actionable_but_requires_verification(self):
        scene=self.scene([{'text':'Start Game','score':.98,'box':[20,20,90,40]}])
        with patch('ui_grounding.rectangles',return_value=[]):
            result=scene.find_ui('Start Game')
        self.assertEqual(result['status'],'unique')
        self.assertEqual(result['target']['center'],[55,30])
        self.assertTrue(result['target']['requires_transition_verification'])

    def test_duplicate_exact_labels_stay_ambiguous_even_if_one_has_border(self):
        scene=self.scene([{'text':'Start','score':.98,'box':[20,20,60,40]},
                          {'text':'Start','score':.97,'box':[120,20,160,40]}])
        with patch('ui_grounding.rectangles',return_value=[{'box':[10,10,70,50],'center':[40,30]}]):
            self.assertEqual(scene.find_ui('Start')['status'],'ambiguous')

    def test_weak_or_partial_borderless_text_is_not_promoted(self):
        for text,score in [('Start',.8),('Restart Start Level',.99)]:
            with patch('ui_grounding.rectangles',return_value=[]):
                self.assertEqual(self.scene([{'text':text,'score':score,'box':[20,20,90,40]}]).find_ui('Start')['status'],'ambiguous')

    def test_success_gate_needs_real_progress_and_survival(self):
        for gid,value in [('independent_diegeist_v1',2),('independent_phaser_platformer_v1',150)]:
            good={'state':'playing','value':value,'metric_valid':True,'details':{'alive':True,'hp':10,'game_over':False}}
            self.assertTrue(accepted(gid,good))
            self.assertFalse(accepted(gid,{**good,'value':0}))
            self.assertFalse(accepted(gid,{**good,'state':'menu'}))
            self.assertFalse(accepted(gid,{**good,'details':{'alive':False,'hp':0,'game_over':True}}))

    def test_idle_star_fall_cannot_become_a_controlled_success(self):
        from ui_expansion_teachers import UIExpansionTeacher
        teacher=UIExpansionTeacher.__new__(UIExpansionTeacher)
        teacher.game='independent_phaser_platformer_v1'
        teacher.inputs=0;teacher.platform_positions=[50,50,50]
        self.assertFalse(teacher.success_ready())
        teacher.inputs=10
        self.assertFalse(teacher.success_ready())
        teacher.platform_positions=[50,100,160]
        self.assertTrue(teacher.success_ready())

    def test_painter_success_counter_tracks_completed_colors(self):
        from ui_expansion_teachers import UIExpansionTeacher
        teacher=UIExpansionTeacher.__new__(UIExpansionTeacher)
        teacher.game='diverse_pixel_painter_v3';teacher.inputs=6
        teacher.paint_color=2;self.assertFalse(teacher.success_ready())
        teacher.paint_color=3;self.assertTrue(teacher.success_ready())


class Readiness(unittest.IsolatedAsyncioTestCase):
    def browser(self,gid,visible=True):
        browser=TrainingBrowser.__new__(TrainingBrowser)
        browser.spec=SimpleNamespace(id=gid)
        browser.definition=SimpleNamespace(init_script='')
        browser._url='http://local/'
        browser._page=SimpleNamespace(goto=AsyncMock(),add_style_tag=AsyncMock(),evaluate=AsyncMock(return_value=visible))
        browser.inputs=SimpleNamespace(focus=AsyncMock(),release=AsyncMock())
        browser.run_frames=AsyncMock();browser.read=AsyncMock(return_value={'state':'menu'})
        browser._capture=AsyncMock(return_value=b'image')
        return browser

    async def test_tower_wait_is_bounded_and_sends_no_start_input(self):
        b=self.browser('general_tower_v2')
        with patch('training.env._blank',return_value=False):await b._load()
        self.assertEqual(b.load_readiness['load_frames'],4)
        self.assertEqual(b.load_readiness['automatic_inputs'],0)
        b=self.browser('general_tower_v2',False)
        with self.assertRaisesRegex(RuntimeError,'start UI'):
            await b._load()
        self.assertLessEqual(b.run_frames.await_count,81)

    async def test_auto_start_game_does_not_inherit_tower_wait(self):
        b=self.browser('independent_phaser_platformer_v1')
        with patch('training.env._blank',return_value=False):await b._load()
        self.assertEqual(b.load_readiness['load_frames'],1)
        self.assertFalse(b.load_readiness['ui_check'])


if __name__=='__main__':unittest.main()
