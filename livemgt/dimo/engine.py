"""Alternating full-parameter Student/Auxiliary updates with sharded EMA."""
import json
import time
from pathlib import Path
import torch
import torch.distributed as dist
from models.internluminau2.dimo import DimoRequest
from livemgt.dimo.core import draw_q, cbc_weights
from livemgt.dimo.data import with_target
from livemgt.dimo.runtime import snapshot
from livemgt.training_state import collective_call, finite


def request(action, item, options, **kwargs):
    return DimoRequest(action, bbox=item['region'].bbox, chunk_size=options['head_chunk_size'], **kwargs)


@torch.no_grad()
def sample(student, item, options):
    student.eval()
    result = student(dimo_request=request('sample', item, options, branches=item['branches'][:1],
        temperature=options['temperature'], generator=None, ar_kv_cache=options['ar_kv_cache']))['sample']
    student.reshard()
    return result


def pseudo(item, config):
    region = item['region']
    device = item['source'].device
    original = region.mask.to(device)[None]
    active = region.active.to(device)[None]
    q, ratio = draw_q(original, active, config)
    return q[active], q, ratio, original, active


def update(student, auxiliary, teacher, stream, optimizers, schedulers, idle, ema, step, config, output):
    train, options = config['train'], config['dimo']
    repeats = train['gradient_accumulation'] * train['micro_batch_size']
    metrics = dict(student_fkl=0., gt_ce=0., student_moe=0., auxiliary_ce=0., auxiliary_moe=0.)
    rank = dist.get_rank()
    snapshots = {}
    start = time.perf_counter()
    for _ in range(repeats):
        item = collective_call(stream.next)
        sampled = sample(student, item, options)
        q, _, ratio, original, active = pseudo(item, options['cbc'])
        corrupted = with_target(item['branches'], sampled, q)
        with torch.no_grad():
            teacher.eval(); auxiliary.eval()
            indices = (0,1,2) if options['teacher_cfg_text'] is not None else ((0,1,3) if options['cbc']['J'] else (0,3))
            teacher_branches = [corrupted[i] for i in indices]
            t = teacher(dimo_request=request('teacher', item, options, branches=teacher_branches,
                history=sampled, q=q, dual_cfg=options['teacher_cfg_text'] is not None,
                cfg_text=options['teacher_cfg_text'], cfg_image=options['teacher_cfg_image'],
                cfg_scale=options['teacher_cfg_scale'], evidence=options['cbc']['J']))
            teacher.reshard()
            a = auxiliary(dimo_request=request('predict', item, options, branches=corrupted[:1], history=sampled, q=q))
            auxiliary.reshard()
            direction = a['probability']-t['probability']
            evidence = torch.zeros_like(active, dtype=torch.float32)
            evidence[active] = t['evidence']
            weights = cbc_weights(original, active, evidence, options['cbc'])[active]
            del a, t
        student.train()
        capture = {} if train['snapshot'] and not snapshots else None
        result = student(dimo_request=request('student_loss', item, options, branches=item['branches'][:1],
            history=sampled, q=q, original=item['original'], ground_truth=item['target'],
            direction=direction, weights=weights, gt_weight=options['gt_weight'] if options['gt_ce'] else 0,
            moe_weight=train['moe_balance_weight'], capture=capture))
        finite(result['loss'].detach(), 'Student loss')
        (result['loss']/repeats).backward()
        for key, value in (('student_fkl','main'), ('gt_ce','gt_ce'), ('student_moe','moe')):
            metrics[key] += result[value].float()/repeats
        if train['snapshot'] and not snapshots:
            snapshots['student_before_update'] = snapshot(student)
            snapshots['fkl_logits'] = capture
            snapshots['fkl_logits']['accumulation_divisor'] = repeats
            # Raw spatial states, not logits from a stale target forward.
            snapshots['algorithm'] = dict(uid=item['uid'], sampled=sampled.cpu(), q=q.cpu(),
                M=item['original'].cpu(), R=active.cpu(), ratio=ratio.cpu(), weights=weights.cpu(), ground_truth=item['target'].cpu(),
                absolute_positions=item['branches'][0]['positions'].cpu(),
                evidence=evidence.cpu(), direction_slice=direction[:2].cpu(),
                direction_norm=direction.float().norm().cpu(),
                source=item['source'].cpu(), full_sample=item['region'].scatter(item['source'], sampled).cpu())
        del result, direction, corrupted, sampled, item, weights, evidence
    student.reshard()
    idle[0].restore()
    norm = student.clip_grad_norm_(train['max_grad_norm'], foreach=False)
    finite(norm,'Student gradient norm')
    metrics['student_grad_norm'] = norm.detach()
    optimizers[0].step(); schedulers[0].step(); optimizers[0].zero_grad()
    idle[0].offload()
    if train['snapshot']:
        snapshots['student_after_update'] = snapshot(student)
    # Fresh samples are produced only AFTER the Student optimizer step.
    for _round in range(train['auxiliary_rounds']):
        for _ in range(repeats):
            item = collective_call(stream.next)
            sampled = sample(student, item, options)
            q, _, ratio, _, _ = pseudo(item, options['cbc'])
            corrupted = with_target(item['branches'][:1], sampled, q)
            auxiliary.train()
            result = auxiliary(dimo_request=request('aux_loss', item, options, branches=corrupted,
                history=sampled, q=q, moe_weight=train['moe_balance_weight'], label_smoothing=train['label_smoothing']))
            finite(result['loss'].detach(), 'Auxiliary loss')
            (result['loss']/repeats).backward()
            metrics['auxiliary_ce'] += result['main'].float()/(repeats*train['auxiliary_rounds'])
            metrics['auxiliary_moe'] += result['moe'].float()/(repeats*train['auxiliary_rounds'])
            if train['snapshot'] and 'auxiliary_before_update' not in snapshots:
                snapshots['auxiliary_before_update'] = snapshot(auxiliary)
                snapshots['auxiliary_sample'] = dict(uid=item['uid'], sampled=sampled.cpu(), q=q.cpu(),
                    student_completed_updates=step+1, ratio=ratio.cpu())
            del result, corrupted, sampled, item
        auxiliary.reshard()
        idle[1].restore()
        norm = auxiliary.clip_grad_norm_(train['max_grad_norm'], foreach=False)
        finite(norm,'Auxiliary gradient norm')
        metrics['auxiliary_grad_norm'] = norm.detach()
        optimizers[1].step(); schedulers[1].step(); optimizers[1].zero_grad()
        idle[1].offload()
    metrics['ema_rate'] = ema.update(student, train['ema_decay'], step, train['ema_warmup'])
    if train['snapshot']:
        snapshots['auxiliary_after_update'] = snapshot(auxiliary)
        torch.save(snapshots, Path(output)/f'step{step+1}_rank{rank}_snapshot.pt')
    values = torch.stack([torch.as_tensor(value,device='cuda',dtype=torch.float64) for value in metrics.values()])
    dist.all_reduce(values); values /= dist.get_world_size()
    metrics = dict(zip(metrics, values.tolist()))
    metrics.update(step=step+1, elapsed=time.perf_counter()-start,
                   peak_memory_bytes=torch.cuda.max_memory_allocated(), cursor=stream.cursor, source_counts=stream.state_dict()['dataset_counts'],
                   student_lr=schedulers[0].get_last_lr()[0], auxiliary_lr=schedulers[1].get_last_lr()[0])
    if rank == 0:
        print(json.dumps(metrics), flush=True)
        with (Path(output)/'loss.jsonl').open('a') as file:
            file.write(json.dumps(metrics)+'\n')
    return metrics
