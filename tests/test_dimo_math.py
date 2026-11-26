"""Focused spatial normalization and eight-codebook gradient check."""
import math
import torch
from livemgt.dimo.core import fkl_injection, codebook_js, cbc_weights, draw_q


def main():
    torch.manual_seed(7)
    z=torch.randn(5,8,4096,requires_grad=True)
    d=torch.randn_like(z)*1e-3
    w=torch.tensor([0.5,1.,1.5,0.7,1.3])
    loss=(fkl_injection(z,d)*w[:,None]).sum()/(8*len(z))
    loss.backward()
    expected=d*w[:,None,None]/(8*len(z))
    torch.testing.assert_close(z.grad,expected,rtol=2e-7,atol=2e-11)
    m=torch.zeros(2,8,8,dtype=torch.bool);m[:,2:5,2:5]=True
    r=torch.nn.functional.max_pool2d(m[:,None].float(),3,1,1)[:,0].bool()
    cfg=dict(G=True,W=True,J=True,core_weight=1.,boundary_weight=2.,evidence_weight=.5,boundary_sigma=1.,core_margin=1.)
    q,ratio=draw_q(m,r,cfg)
    assert not (q & ~r).any()
    torch.testing.assert_close(q.flatten(1).sum(1),(r.flatten(1).sum(1)*ratio).round().long().clamp_min(1))
    weights=cbc_weights(m,r,torch.rand_like(r.float()),cfg)
    torch.testing.assert_close(weights.flatten(1).sum(1),r.flatten(1).sum(1).float())
    same=codebook_js(z.detach(),z.detach())
    torch.testing.assert_close(same,torch.zeros_like(same),atol=1e-6,rtol=0)
    print(dict(fkl_loss=float(loss.detach()),gradient_max_error=float((z.grad-expected).abs().max()),
               Q=q.flatten(1).sum(1).tolist(),R=r.flatten(1).sum(1).tolist(),cbc_mass=weights.flatten(1).sum(1).tolist()))

if __name__=='__main__':main()
