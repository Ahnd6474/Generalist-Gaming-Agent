import io
import unittest
import torch
from PIL import Image
from human_play.paths import configure_runtime
configure_runtime()
from realtime_repair_harness import normalize_taps
from target_native_labels import matched_target,future_label
from target_motion_mse import TargetMotionHead,encode_public,supervised_loss


class RepairTests(unittest.TestCase):
    def test_windows_image_references_are_portable_and_cannot_escape_dataset(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from target_motion_mse import image_path
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'images').mkdir();(root/'images/frame.jpg').write_bytes(b'picture')
            self.assertEqual(image_path(root,'images\\frame.jpg').read_bytes(),b'picture')
            self.assertEqual(image_path(root,'images/frame.jpg').read_bytes(),b'picture')
            for bad in ['../outside.jpg','..\\outside.jpg','C:\\outside.jpg','/outside.jpg']:
                with self.assertRaises(ValueError):image_path(root,bad)

    def test_documented_tap_gets_release_without_modifying_hold_fire(self):
        value={'op':'tool','name':'sequence','args':{'steps':[{'keys':['Escape'],'buttons':[],'duration_ms':50}]}}
        normalized,proof=normalize_taps(value,'Press 1/2/3 to select a tower. Escape cancels placement.')
        self.assertEqual(normalized['args']['steps'][-1]['keys'],[])
        self.assertEqual(len(value['args']['steps']),1)
        unchanged,proof=normalize_taps(value,'Hold Space to fire.')
        self.assertIsNone(proof);self.assertEqual(unchanged,value)

    def test_future_position_uses_actual_bounced_truth(self):
        target={'id':1,'x':10,'y':10,'r':10,'born':0,'life':3,'dead':False}
        label=future_label(target,{'native_elapsed_s':1},{'native_elapsed_s':1.2,'targets':[{**target,'x':7,'y':18}]})
        self.assertEqual(label['xy'],[7,18]);self.assertTrue(label['alive'])

    def test_intervening_hit_is_censored_not_taught_as_expiry(self):
        target={'id':1,'x':10,'y':10,'r':10,'born':0,'life':3,'dead':False}
        label=future_label(target,{}, {'native_elapsed_s':1,'targets':[]})
        self.assertFalse(label['valid'])
        label=future_label(target,{}, {'native_elapsed_s':3.1,'targets':[]})
        self.assertTrue(label['valid']);self.assertFalse(label['alive']);self.assertIsNone(label['xy'])

    def test_multiple_targets_cannot_be_averaged(self):
        t={'x':10,'y':10,'r':10,'dead':False}
        value=matched_target([5,5,15,15],{'targets':[{**t,'id':1},{**t,'id':2}]})
        self.assertFalse(future_label(value,{}, {'targets':[]})['valid'])

    def test_motion_features_reject_native_information(self):
        b=io.BytesIO();Image.new('RGB',(80,80),'white').save(b,format='JPEG')
        p={'box':[10,10,30,30],'width':80,'height':80,'dt_s':.1,'horizon_s':.2,'velocity_px_s':None,'associated':False}
        image,scalar,base=encode_public(b.getvalue(),None,p)
        self.assertEqual(image.shape,(6,64,64));self.assertEqual(len(scalar),12)
        with self.assertRaisesRegex(ValueError,'private'):encode_public(b.getvalue(),None,{**p,'native_target_id':1})

    def test_native_mse_has_real_gradients_and_masks_nonexistent_positions(self):
        torch.manual_seed(3);torch.set_num_threads(2)
        head=TargetMotionHead();images=torch.zeros(2,6,64,64);scalar=torch.zeros(2,12);base=torch.full((2,2),.5)
        xy,confidence=head(images,scalar,base)
        target=torch.tensor([[.6,.4],[1000.,1000.]])
        loss,stats=supervised_loss(xy,confidence,target,torch.tensor([True,False]),torch.tensor([1.,0.]))
        loss.backward()
        self.assertAlmostEqual(stats['coordinate_mse'],.01,places=5)
        self.assertTrue(torch.isfinite(head.offset.weight.grad).all())
        self.assertGreater(float(head.offset.weight.grad.abs().sum()),0.)


if __name__=='__main__':unittest.main()
