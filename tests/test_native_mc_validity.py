import unittest
from human_play.paths import configure_runtime
configure_runtime()
from critic_gameplay import mc_reward_validity


def point(t,value,best,valid=True):
    return {'elapsed_s':t,'reading':{'state':'playing','value':value,'best_value':best,
                                    'metric_valid':valid,'details':{}}}


class NativeValidityTests(unittest.TestCase):
    def test_reset_preserves_valid_mc_reward_without_paying_twice(self):
        points=[point(0,0,0),point(1,.225,.225),point(2,0,.225),point(3,.1,.225),point(4,.3,.3)]
        proof=mc_reward_validity(points,'mines',{'reference':1},{})
        self.assertTrue(proof['valid']);self.assertAlmostEqual(proof['score_total'],.3)
        self.assertFalse(proof['terminal_score_added_again'])

    def test_native_reader_failure_is_not_bypassed(self):
        self.assertFalse(mc_reward_validity([point(0,0,0,False)],'g',{'reference':1},{})['valid'])

    def test_menu_without_live_score_is_zero_reward_even_with_negative_floor(self):
        menu=point(0,999,None,False);menu['reading']['state']='menu'
        proof=mc_reward_validity([menu,point(1,-1,-1)],'g',{'reference':1,'floor':-1},{})
        self.assertTrue(proof['valid']);self.assertEqual(proof['native_total'],0.)

    def test_clock_rollback_is_not_bypassed(self):
        self.assertFalse(mc_reward_validity([point(2,0,0),point(1,.2,.2)],'g',{'reference':1},{})['valid'])

    def test_missing_probe_or_nonfinite_metric_is_not_bypassed(self):
        self.assertFalse(mc_reward_validity([],'g',{'reference':1},{})['valid'])
        self.assertFalse(mc_reward_validity([point(0,float('nan'),float('nan'))],'g',{'reference':1},{})['valid'])


if __name__=='__main__':unittest.main()
