"""CPU inference-only regression for immutable, branch-local condition KV."""
import unittest
import torch
from models.internluminau2 import LLaDA2MoeConfig,LLaDA2MoeModel
from livemgt.generator import ConditionedBackbone
from generators.text_understanding_generator import build_t2i_attention_mask_4d


class CacheRegression(unittest.TestCase):
    @torch.no_grad()
    def test_prefix_lifetime_and_shared_target_path(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        config=LLaDA2MoeConfig(hidden_size=256,intermediate_size=512,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=1,head_dim=128,first_k_dense_replace=2,
            num_codebooks=8,vocab_size=157184,pad_token_id=0,rope_theta=600000,
            partial_rotary_factor=.5,embedding_dropout=0.,attention_dropout=0.,output_dropout=0.)
        config._attn_implementation='sdpa'
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.model=LLaDA2MoeModel(config).eval()
            def forward(self,**kwargs):
                kwargs.pop('infer_t2i',None)
                hidden=self.model(**kwargs)[0]
                return hidden[kwargs['type_position_ids']==4][None]
        model=Model().eval()
        prefixes=dict(cond=5,uncond_text=3)
        active={}
        inputs={}
        for branch,p in prefixes.items():
            ids=torch.randint(0,4096,(1,p+4,8))
            types=torch.tensor([[1]+[2]*(p-1)+[1,4,4,1]])
            positions=torch.tensor([list(range(p))+[p+2,p+9,p+17,p+18]])
            spatial=types==4;active[branch]=spatial
            inputs[branch]=dict(input_ids=ids,type_position_ids=types,position_ids=positions,
                attention_mask=build_t2i_attention_mask_4d(types,p,p+1,'cpu',torch.float32),infer_t2i=True)
        cached=ConditionedBackbone(model,prefixes,(2,3),True,active)
        live=ConditionedBackbone(model,prefixes,(2,3),False,active)
        saved={}
        for step in range(2):
            for branch,p in prefixes.items():
                kwargs=inputs[branch]
                kwargs['input_ids'][active[branch]]=5000 if step==0 else 17
                torch.testing.assert_close(cached(cat=branch,**kwargs),live(cat=branch,**kwargs),rtol=0,atol=0)
                keys,values=zip(*(cached.caches[branch][i] for i in sorted(cached.caches[branch])))
                self.assertTrue(all(key.shape[1:3]==(1,p) for key in keys))
                if step==0:saved[branch]=[(key.clone(),value.clone(),key.data_ptr(),value.data_ptr()) for key,value in zip(keys,values)]
                else:
                    for key,value,(k,v,kptr,vptr) in zip(keys,values,saved[branch]):
                        torch.testing.assert_close(key,k,rtol=0,atol=0);torch.testing.assert_close(value,v,rtol=0,atol=0)
                        self.assertEqual((key.data_ptr(),value.data_ptr()),(kptr,vptr))
        self.assertFalse(live.caches)
        self.assertEqual(cached.stats()['backbone_calls'],4)
        self.assertEqual(cached.stats()['processed_tokens'],24)
        self.assertEqual(live.stats()['processed_tokens'],32)
        self.assertEqual(cached.stats()['effective_tokens']['cond']['spatial_tokens'],2)


if __name__=='__main__':unittest.main()
