import json
import shutil
import subprocess
from types import SimpleNamespace
import unittest

from human_play.paths import configure_runtime, RUNTIME
configure_runtime()
import sys
sys.path.insert(0, str(RUNTIME))
from critic_gameplay import repair_lifecycle_reader, native_lifecycle_readers
from training.registry import get_game
from training.delta_telemetry import INPUT_GUARD, GUARDED_READ


class PixelHopLifecycleTests(unittest.TestCase):
    def test_live_reader_and_input_guard_allow_respawn_and_level_transition(self):
        game = get_game('independent_pixel_hop_v1', store=RUNTIME/'data/games')
        repaired = repair_lifecycle_reader(game)
        original = (game.spec.asset_root/'src/main.js').read_bytes()
        patched = repaired.reader.hooks[-1].apply(original).decode()
        line = next(s for s in patched.splitlines() if s.startswith('window.__ggaIndependentRead='))
        node = shutil.which('node')
        self.assertIsNotNone(node, 'Node is required to test the real JS guard semantics')
        script = '''
const vm=require('node:vm');const fs=require('node:fs');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
function check(phase,lives){
 const handlers={};const c={game:{_state:phase,_lives:lives,_score:23,_levelIndex:0}};
 c.window=c;c.addEventListener=(type,fn)=>{handlers[type]=fn};vm.createContext(c);
 vm.runInContext(input.reader,c);
 vm.runInContext('globalThis.__ggaGroundTruthRead=()=>window.__ggaIndependentRead();',c);
 vm.runInContext(input.guard,c);
 const reading=vm.runInContext('('+input.read+')()',c);
 let blocked=false;handlers.keydown({preventDefault(){blocked=true},stopImmediatePropagation(){}});
 return {phase,lives,state:reading.state,value:reading.value,blocked,
  latched:!!c.__ggaDeltaInputGuard.reading};
}
console.log(JSON.stringify([check('dead',1),check('levelComplete',1),check('dead',0),check('gameOver',0)]));
'''
        result = subprocess.run([node, '-e', script], input=json.dumps(
            {'reader': line, 'guard': INPUT_GUARD, 'read': GUARDED_READ}),
            capture_output=True, text=True, check=True, timeout=20)
        rows = json.loads(result.stdout)
        self.assertEqual([r['state'] for r in rows], ['playing', 'playing', 'terminal', 'terminal'])
        self.assertEqual([r['blocked'] for r in rows], [False, False, True, True])
        self.assertEqual([r['latched'] for r in rows], [False, False, True, True])
        self.assertTrue(all(r['value'] == 23 for r in rows))
        self.assertEqual((game.spec.asset_root/'src/main.js').read_bytes(), original)
        with self.assertRaisesRegex(ValueError, 'sha256'):
            repaired.reader.hooks[-1].apply(original+b'changed')

    def test_other_games_unchanged_and_binding_restored_after_error(self):
        game = SimpleNamespace(spec=SimpleNamespace(id='other'))
        self.assertIs(repair_lifecycle_reader(game), game)
        original = lambda *args, **kwargs: game
        rollout = SimpleNamespace(get_game=original)
        with self.assertRaises(RuntimeError):
            with native_lifecycle_readers(rollout):
                self.assertIs(rollout.get_game('other'), game)
                raise RuntimeError('driver failed')
        self.assertIs(rollout.get_game, original)


if __name__ == '__main__':
    unittest.main()
