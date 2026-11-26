"""Focused CPU tests for checkpoint housekeeping and input failure boundaries."""
import errno
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import torch
from PIL import Image
from livemgt import training_state as state
from scripts.livemgt_prepare_data import prepare_records


class Housekeeping(unittest.TestCase):
    def metadata(self, update=8000):
        origin=dict(semantics=dict(precision='fp32_master_bf16_forward'),data=dict(atoken='recorded'))
        return state.metadata('sft',update,dict(train=dict(max_steps=8000)),origin,dict(world=1),{},final=update>=8000)

    def test_disk_plan(self):
        self.assertEqual(state.checkpoint_disk_plan(473_000_000_000)['steady_peak_bytes'],1_419_000_000_000)
        self.assertEqual(state.checkpoint_disk_plan(10,2,7)['steady_peak_bytes'],37)

    def test_publication_identity_and_retention(self):
        def gather(output, value):output[0]=value
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(state.dist,'get_rank',return_value=0), \
             patch.object(state.dist,'get_world_size',return_value=1), \
             patch.object(state.dist,'all_gather_object',side_effect=gather), \
             patch.object(state.dist,'broadcast_object_list'),patch.object(state.dist,'barrier'):
            root=Path(directory)
            for update in (1,2,3):
                meta=self.metadata(update)
                with state.publication(root/f'checkpoint-{update}',meta,keep=2) as staged:
                    if update==3:
                        self.assertTrue((root/'checkpoint-1/COMPLETE').exists())
                        self.assertTrue((root/'checkpoint-2/COMPLETE').exists())
                    (staged/'weights.distcp').write_bytes(bytes([update]))
            self.assertFalse((root/'checkpoint-1').exists())
            self.assertEqual(state.resolve_checkpoint(root/'latest'),root/'checkpoint-3')
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                with state.publication(root/'checkpoint-4',self.metadata(4)):
                    raise RuntimeError('interrupted')
            self.assertEqual(state.resolve_checkpoint(root),root/'checkpoint-3')
            self.assertTrue((root/'checkpoint-2/COMPLETE').exists())
            a=self.metadata();b=self.metadata()
            for name,meta in (('run-a',a),('run-b',b)):
                with state.publication(root/name/'checkpoint-8000',meta) as staged:
                    (staged/'weights.distcp').write_bytes(b'same shape and update')
                _,loaded=state.read_metadata(root/name/'checkpoint-8000')
                self.assertEqual(meta['checkpoint_id'],loaded['checkpoint_id'])
            master=state.provenance(a,'student','float32')
            teacher=state.provenance(a,'student','bfloat16')
            ema=state.provenance(a,'ema','bfloat16')
            self.assertEqual(master['checkpoint_id'],ema['checkpoint_id'])
            state.require_sft_checkpoint_match(teacher,master)
            with self.assertRaisesRegex(ValueError,'actual SFT checkpoint'):
                state.require_sft_checkpoint_match(teacher,state.provenance(b,'student','float32'))
            with self.assertRaises(ValueError):state.require_sft_checkpoint_match({},master)

    def test_old_checkpoint_identity_uses_content(self):
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'a';a.mkdir();(a/'weights.distcp').write_bytes(b'first')
            identity=state.checkpoint_identity(a,{})
            b=Path(directory)/'b';shutil.copytree(a,b)
            self.assertEqual(identity,state.checkpoint_identity(b,{}))
            (b/'weights.distcp').write_bytes(b'other')
            self.assertNotEqual(identity,state.checkpoint_identity(b,{}))
            (a/'hf_ckpt').mkdir();(a/'hf_ckpt/model.safetensors').write_bytes(b'unrelated export')
            self.assertEqual(identity,state.checkpoint_identity(a,{}))

    def test_collective_exhaustion(self):
        def gather(statuses):
            def copy(output, _):output[:]=statuses
            return copy
        with patch.object(state.dist,'get_world_size',return_value=2):
            with patch.object(state.dist,'all_gather_object',side_effect=gather([('end',None)]*2)):
                with self.assertRaises(StopIteration):state.collective_next(iter([]))
            with patch.object(state.dist,'all_gather_object',side_effect=gather([('ready',None),('end',None)])):
                with self.assertRaisesRegex(RuntimeError,'unevenly'):state.collective_next(iter([1]))
            with patch.object(state.dist,'all_gather_object',side_effect=gather([('ready',None),('error','I/O failure')])):
                with self.assertRaisesRegex(RuntimeError,'I/O failure'):state.collective_next(iter([1]))
            with patch.object(state.dist,'all_gather_object',side_effect=gather([('ready',None)]*2)):
                self.assertEqual(state.collective_next(iter([7])),7)

    def test_data_errors_are_separate_from_runtime_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'out';out.mkdir()
            Image.new('RGB',(16,16)).save(root/'source.png')
            Image.new('L',(16,16),255).save(root/'mask.png')
            row=dict(dataset_name='maskedit',split='train',instruction='Make the cup blue.',
                     source='source.png',target='source.png',mask='mask.png')
            manifest=root/'input.jsonl'
            manifest.write_text(json.dumps(dict(row,source='corrupt.png'))+'\n'+json.dumps(row)+'\n')
            (root/'corrupt.png').write_bytes(b'invalid image')
            def encoded(*_):return None,torch.zeros(1,8,dtype=torch.long),torch.zeros(1,5,dtype=torch.long)
            records,excluded=prepare_records(manifest,root,out,None,16,encode=encoded)
            self.assertEqual((len(records),len(excluded)),(1,1))
            manifest.write_text(json.dumps(row)+'\n')
            for error in (RuntimeError('encoder failure'),ValueError('model computation failure'),torch.OutOfMemoryError('synthetic OOM')):
                with self.subTest(error=type(error).__name__):
                    def failed(*_, error=error):raise error
                    with self.assertRaises(type(error)):prepare_records(manifest,root,out,None,16,encode=failed)
            with patch('PIL.Image.Image.save',side_effect=OSError(errno.ENOSPC,'disk full')):
                with self.assertRaises(OSError):prepare_records(manifest,root,out,None,16,encode=encoded)
            with patch('PIL.Image.open',side_effect=OSError('unexpected system read failure')):
                with self.assertRaises(OSError):prepare_records(manifest,root,out,None,16,encode=encoded)
            with patch('PIL.Image.open',side_effect=PermissionError(errno.EACCES,'permission denied')):
                with self.assertRaises(PermissionError):prepare_records(manifest,root,out,None,16,encode=encoded)

    def test_formal_sft_uses_completed_configured_budget(self):
        for target in (1, 8000, 12000):
            for update, final, formal in ((target, True, True), (target-1, True, False),
                                          (target, False, False)):
                with self.subTest(target=target, update=update, final=final):
                    meta=self.metadata(update)
                    meta['config']['train']['max_steps']=target
                    meta['final']=final
                    self.assertEqual(state.provenance(meta,'student','float32')['formal_sft'],formal)
        for target in (None, 0, -1, True):
            meta=self.metadata();meta['config']['train']['max_steps']=target
            self.assertFalse(state.provenance(meta,'student','float32')['formal_sft'])
        for atoken in (None, 'unrecorded_native_tokens', 'unrecorded_legacy_tokens'):
            meta=self.metadata();meta['origin']['data']['atoken']=atoken
            self.assertFalse(state.provenance(meta,'student','float32')['formal_sft'])
        meta=self.metadata();meta['origin']['legacy_unattested']=True
        self.assertFalse(state.provenance(meta,'student','float32')['formal_sft'])
        meta=self.metadata();meta['origin']['semantics']['precision']='bf16_full_state'
        self.assertFalse(state.provenance(meta,'student','float32')['formal_sft'])


if __name__=='__main__':unittest.main()
