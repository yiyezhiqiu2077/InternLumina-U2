"""Milestone evaluation retains per-case settings while sharing only model state."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from livemgt import inference
from scripts import livemgt_eval


def defaults(root, phase='sft'):
    parser = argparse.ArgumentParser()
    inference.add_inference_options(parser, phase)
    args = parser.parse_args(['--checkpoint', 'checkpoint', '--atoken', 'atoken'])
    args.phase, args.output, args.cases = phase, str(root / 'output'), str(root / 'cases.jsonl')
    return args


class Inference(unittest.TestCase):
    def test_manifest_settings_and_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = defaults(root)
            self.assertEqual(args.moe_backend, 'auto')
            self.assertTrue(args.ar_kv_cache and args.cfg_batch and args.sparse and args.condition_cache)
            Path(args.cases).write_text(json.dumps(dict(source='image with spaces.png', mask='mask.png',
                instruction='Make it blue.', seed=17, cfg=0, cfg_text=2., cfg_img=1.5, condition_cache=False)) + '\n')
            case = livemgt_eval.load_cases(args.cases, args)[0]
            self.assertEqual(case.source, str(root / 'image with spaces.png'))
            self.assertEqual((case.steps, case.seed, case.cfg_text, case.cfg_img), (64, 17, 2., 1.5))
            self.assertFalse(case.condition_cache)
            row = dict(source='a.png', source_tokens='a.pt', mask='mask.png', instruction='Edit.')
            Path(args.cases).write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                livemgt_eval.load_cases(args.cases, args)

    def test_multi_case_loads_each_component_once(self):
        for phase in ('sft', 'dimo'):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = defaults(root, phase)
                rows = [dict(source='a.png', mask='mask.png', instruction='Edit.', seed=seed) for seed in (7, 19)]
                Path(args.cases).write_text('\n'.join(map(json.dumps, rows)))
                wrapper = Mock()
                wrapper.cuda.return_value = wrapper
                wrapper.bfloat16.return_value = wrapper
                wrapper.eval.return_value = wrapper
                wrapper.requires_grad_.return_value = wrapper
                factory = Mock(return_value=wrapper)
                module = SimpleNamespace(ATokenWrapper=factory)
                with patch.dict('sys.modules', {'atoken_inference.atoken_wrapper': module}), \
                     patch.object(inference, 'load_inference_model') as model, \
                     patch.object(inference.AutoTokenizer, 'from_pretrained') as tokenizer, \
                     patch.object(inference.torch.cuda, 'synchronize'), \
                     patch.object(livemgt_eval, 'run_case', return_value={}) as run:
                    livemgt_eval.evaluate(args)
                model.assert_called_once()
                tokenizer.assert_called_once()
                factory.assert_called_once()
                self.assertEqual(run.call_count, 2)
                first, second = run.call_args_list
                self.assertIs(first.args[0], second.args[0])
                self.assertEqual([first.args[1].seed, second.args[1].seed], [7, 19])
                self.assertEqual(first.args[2], phase)
                self.assertEqual(set(json.loads((root / 'output/loading.json').read_text())),
                                 {'model', 'tokenizer', 'atoken', 'total'})


if __name__ == '__main__':
    unittest.main()
