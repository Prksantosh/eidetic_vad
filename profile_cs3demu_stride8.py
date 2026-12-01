"""Publication-audit-friendly profiler for the patched unified CS-3D-EMU VAD model.

Place alongside UPDATED rhc_encoder.py, rhc_decoder.py, unified_vad.py,
cs_3d_emu.py. No third-party FLOP library required.

Outputs: full module tree, stagewise parameters, approximate 2-FLOP/MAC
convolution+linear+memory-dot FLOPs, CUDA latency, GPU peak memory, and
NVML power/energy if the GPU/driver exposes it. GPU data are NEVER inferred
from CPU benchmarks. Figures are for EVAL/INFERENCE, FP32 by default.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

try:
    from torchvision.ops import DeformConv2d
except (ImportError, RuntimeError):
    DeformConv2d = None

MIB = 1024.0 ** 2
GIGA = 1e9


def parse_channels(raw: str) -> Tuple[int, ...]:
    vals = tuple(int(v.strip()) for v in raw.split(",") if v.strip())
    if len(vals) != 4 or any(v < 1 for v in vals):
        raise ValueError("stage channels must be four positive integers")
    return vals


def format_shape(shape: Sequence[int]) -> str:
    return "[" + ",".join(str(v) for v in shape) + "]"


def nparams(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def is_conv(module: nn.Module) -> bool:
    return isinstance(module, (nn.Conv2d, nn.Conv3d)) or (
        DeformConv2d is not None and isinstance(module, DeformConv2d)
    )


def leaf_macs(module: nn.Module, *, calls: int, batch: int, h: int, w: int, t: int = 1) -> int:
    """Conv/Linear MAC count; groups already included in weight.shape[1]."""
    if is_conv(module):
        kern = module.weight.shape
        if len(kern) == 4:
            return (calls * batch * h * w * int(kern[0]) * int(kern[1])
                    * int(kern[2]) * int(kern[3]))
        return (calls * batch * t * h * w * int(kern[0]) * int(kern[1])
                * int(kern[2]) * int(kern[3]) * int(kern[4]))
    if isinstance(module, nn.Linear):
        return calls * batch * module.in_features * module.out_features
    return 0


def block_flops(block: nn.Module, b: int, t: int, h: int, w: int) -> int:
    """One RHCBlock, executed on B*T frame maps, in FLOPs = 2*MACs."""
    total_macs = 0
    for name, child in block.named_modules():
        if not name or not is_conv(child):
            continue
        # SE layers operate on GAP-pooled tensors with spatial size 1x1.
        hs, ws = (1, 1) if name.startswith("se.fc.") else (h, w)
        total_macs += leaf_macs(child, calls=1, batch=b*t, h=hs, w=ws)
    return 2 * total_macs


@dataclass
class Stage:
    name: str
    output_shape: Tuple[int, ...]
    params: int
    trainable: int
    flops: int
    notes: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.name,
            "output_shape": format_shape(self.output_shape),
            "parameters": self.params,
            "trainable_parameters": self.trainable,
            "params_M": round(self.params / 1e6, 6),
            "approx_GFLOPs": round(self.flops / GIGA, 6),
            "output_activation_MiB_FP32": round(math.prod(self.output_shape)*4/MIB, 4),
            "notes": self.notes,
        }


def analytical_stages(model: nn.Module, *, b: int, t: int, image_size: int) -> List[Stage]:
    """Stage-specific arithmetic at requested FULL input size; no forward needed."""
    h = w = image_size
    stages: List[Stage] = []
    s = model.output_stride
    # Frame-wise encoder block at the pre-pooling spatial resolution.
    for i, block in enumerate(model.encoder.stages):
        size = image_size // (2 ** i)
        shape = (b*t, model.encoder.stage_channels[i], size, size)
        stages.append(Stage(
            name=f"Encoder stage {i+1}", output_shape=shape,
            params=nparams(block), trainable=trainable_params(block),
            flops=block_flops(block,b,t,size,size),
            notes="frame-wise pre-pool RHC+SE; includes deform offset conv",
        ))

    c = model.bottleneck_channels
    hb = wb = image_size // s
    temporal = model.temporal
    local = temporal.local_filter
    local_macs = 0
    for _, mod in local.named_modules():
        if isinstance(mod, nn.Conv3d):
            local_macs += leaf_macs(mod,calls=1,batch=b,t=t,h=hb,w=wb)
    stages.append(Stage(
        "CS-3D-EMU / factorized filter", (b,c,t,hb,wb),
        nparams(local),trainable_params(local),2*local_macs,
        "spatial DW+causal temporal DW+pointwise; GN/SiLU excluded",
    ))
    gate = temporal.gate_projection
    stages.append(Stage(
        "CS-3D-EMU / recurrent gates",(b,4*c,hb,wb),
        nparams(gate),trainable_params(gate),
        2*leaf_macs(gate,calls=t,batch=b,h=hb,w=wb),
        "gate projection repeated once for each observed frame",
    ))
    stages.append(Stage(
        "CS-3D-EMU / cell norm",(b,c,hb,wb),
        nparams(temporal.cell_norm),trainable_params(temporal.cell_norm),0,
        "GroupNorm FLOPs excluded",
    ))
    mem_mods=(temporal.query_projection,temporal.memory_encoder,
              temporal.memory_to_spatial)
    memory_projection_flops = 2*sum(
        leaf_macs(mod,calls=t,batch=b,h=1,w=1) for mod in mem_mods
    )
    stages.append(Stage(
        "CS-3D-EMU / memory projections",(b,temporal.memory_capacity,temporal.memory_dim),
        sum(nparams(m) for m in mem_mods),
        sum(trainable_params(m) for m in mem_mods),
        memory_projection_flops,
        "query / write / memory-to-spatial linear projections",
    ))
    # The memory similarity einsum and weighted recall are not nn.Modules.
    # Explicitly count their leading multiply-add operations; topk/softmax,
    # normalization and memory indexing are excluded.
    sparse_ops=2*b*t*(temporal.memory_capacity+temporal.top_k)*temporal.memory_dim
    stages.append(Stage(
        "CS-3D-EMU / recall arithmetic",(b,temporal.top_k,temporal.memory_dim),
        0,0,sparse_ops,
        "cosine dot products and weighted read only; top-k overhead excluded",
    ))
    # Stride-8 decoder: the first block does NOT upsample. The other blocks do.
    decoder_sz=image_size//s
    for i, block in enumerate(model.decoder.stages):
        if model.decoder.upsample_factor==16 or i>0:
            decoder_sz *= 2
        stages.append(Stage(
            f"Decoder stage {i+1}",(b,model.decoder.stage_channels[i],decoder_sz,decoder_sz),
            nparams(block),trainable_params(block),
            block_flops(block,b,1,decoder_sz,decoder_sz),
            "RHC without SE; includes deform offset conv",
        ))
    rgb = model.decoder.to_rgb
    stages.append(Stage(
        "Decoder RGB head",(b,model.out_channels,decoder_sz,decoder_sz),
        nparams(rgb),trainable_params(rgb),
        2*leaf_macs(rgb,calls=1,batch=b,h=decoder_sz,w=decoder_sz),
        "3x3 RGB projection",
    ))
    total = sum(x.params for x in stages)
    expected = nparams(model)
    if total != expected:
        raise AssertionError(
            f"Stage sum {total:,} differs from complete model {expected:,}; "
            "some newly added modules must be included in the accounting."
        )
    return stages


def model_tree(model: nn.Module) -> str:
    lines = [f"UnifiedPredictiveVAD | params={nparams(model):,}"]
    for component in ("encoder", "temporal", "decoder"):
        m = getattr(model,component)
        lines.append(f"  {component}: {type(m).__name__} | params={nparams(m):,}")
        if component in ("encoder", "decoder"):
            for i, stage in enumerate(m.stages):
                lines.append(f"    stage{i+1}: {type(stage).__name__} | params={nparams(stage):,}")
            if component == "decoder":
                lines.append(f"    to_rgb: {nparams(m.to_rgb):,} parameters")
        else:
            for name in ("local_filter","gate_projection","cell_norm", "query_projection",
                         "memory_encoder","memory_to_spatial"):
                child=getattr(m,name)
                lines.append(f"    {name}: {type(child).__name__} | params={nparams(child):,}")
    return "\n".join(lines)


def summary_table(stages: List[Stage]) -> str:
    hdr=("Stage", "Output shape", "Params", "Params (M)", "GFLOPs*", "Output MiB†")
    rows=[]
    for s in stages:
        rows.append((s.name,format_shape(s.output_shape),f"{s.params:,}",
                     f"{s.params/1e6:.4f}",f"{s.flops/GIGA:.4f}",
                     f"{math.prod(s.output_shape)*4/MIB:.2f}"))
    rows.append(("TOTAL","", f"{sum(s.params for s in stages):,}",
                 f"{sum(s.params for s in stages)/1e6:.4f}",
                 f"{sum(s.flops for s in stages)/GIGA:.4f}","not additive"))
    widths=[max(len(str(r[i])) for r in [hdr]+rows) for i in range(len(hdr))]
    def line(row):return "  ".join(str(v).ljust(widths[i]) for i,v in enumerate(row))
    return "\n".join([line(hdr),"-"*(sum(widths)+2*(len(widths)-1))]+[line(r) for r in rows])


class PowerMonitor:
    """NVML is optional. Thread samples GPU board draw, not process-only draw."""
    def __init__(self, gpu_index: int, sample_ms: int):
        self.index=gpu_index
        self.interval=max(10,int(sample_ms))/1000
        self.lib=None; self.handle=None; self.samples=[]
        self.stop=threading.Event(); self.worker=None
        self.error=None
        try:
            import pynvml  # pip install nvidia-ml-py
            self.lib=pynvml
            pynvml.nvmlInit()
            self.handle=pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            # One-time validation before measurements
            pynvml.nvmlDeviceGetPowerUsage(self.handle)
        except Exception as exc:
            self.error=str(exc)
            self.handle=None
            if self.lib is not None:
                try:self.lib.nvmlShutdown()
                except Exception:pass

    def start(self):
        if self.handle is None:return
        def work():
            while not self.stop.is_set():
                try:
                    self.samples.append((time.perf_counter(),
                       float(self.lib.nvmlDeviceGetPowerUsage(self.handle))/1000))
                except Exception as exc:
                    self.error=f"NVML sampling error: {exc}"
                    break
                self.stop.wait(self.interval)
        self.worker=threading.Thread(target=work,daemon=True)
        self.worker.start()

    def finish(self,seconds: float, repeat: int) -> Dict[str,Any]:
        if self.worker is not None:
            self.stop.set()
            self.worker.join(timeout=2)
        power_vals=[v for _,v in self.samples]
        res={"power_available":bool(power_vals),"nvml_index":self.index,
             "power_samples":len(power_vals),"power_error":self.error}
        if power_vals:
            avg=statistics.mean(power_vals)
            res.update({"avg_gpu_power_W":round(avg,4),
                        "peak_gpu_power_W":round(max(power_vals),4),
                        "estimated_energy_J_per_prediction":round(avg*seconds/repeat,5)})
        else:
            res.update({"avg_gpu_power_W":None,"peak_gpu_power_W":None,
                        "estimated_energy_J_per_prediction":None})
        if self.lib is not None and self.handle is not None:
            try:self.lib.nvmlShutdown()
            except Exception:pass
        return res


def _cuda_snapshot(device: torch.device) -> Dict[str, float]:
    return {"peak_gpu_allocated_MiB":round(torch.cuda.max_memory_allocated(device)/MIB,3),
            "peak_gpu_reserved_MiB":round(torch.cuda.max_memory_reserved(device)/MIB,3),
            "gpu_allocated_end_MiB":round(torch.cuda.memory_allocated(device)/MIB,3)}


def inference_profile(model: nn.Module, *, device: torch.device, input_shape: Tuple[int,...],
                      repeats: int, warmup: int, use_amp: bool, nvml_index: int,
                      nvml_sample_ms: int, profile_training_memory: bool) -> Dict[str,Any]:
    if repeats<1 or warmup<0:raise ValueError("repeats>=1 and warmup>=0 required")
    if use_amp and device.type!="cuda":
        raise ValueError("AMP benchmarking is supported here only for CUDA")
    b,t,c,h,w=input_shape
    model.eval().to(device)
    x=torch.rand(input_shape,device=device)
    from contextlib import nullcontext
    def autocast():
        return torch.autocast(device_type="cuda",dtype=torch.float16) if use_amp else nullcontext()
    def do_forward():
        with torch.inference_mode(), autocast():
            prediction,state,aux=model(x,state=None,return_aux=True)
        return prediction,aux
    for i in range(warmup):
        pred, aux=do_forward()
    if device.type=="cuda":torch.cuda.synchronize(device)
    shapes={"actual_encoder":aux["encoder_features_shape"],
            "actual_bottleneck":aux["bottleneck_shape"],
            "actual_output":aux["predicted_frame_shape"]}
    expected=(b,model.bottleneck_channels,t,h//model.output_stride,w//model.output_stride)
    if tuple(shapes["actual_encoder"])!=expected:
        raise AssertionError(f"Encoder shapes inconsistent: {shapes['actual_encoder']} != {expected}")
    res={"tested_input_shape":format_shape(input_shape),
         "encoder_output_shape":format_shape(shapes["actual_encoder"]),
         "bottleneck_output_shape":format_shape(shapes["actual_bottleneck"]),
         "predicted_output_shape":format_shape(shapes["actual_output"])}
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
        _,_=do_forward()
        torch.cuda.synchronize(device)
        res.update(_cuda_snapshot(device))
        if profile_training_memory:
            model.train()
            torch.cuda.reset_peak_memory_stats(device)
            model.zero_grad(set_to_none=True)
            with autocast():
                y,st=model(x,state=None)
                loss=y.square().mean()
            loss.backward()
            torch.cuda.synchronize(device)
            res["training_peak_allocated_MiB_excl_optimizer"]=round(
                torch.cuda.max_memory_allocated(device)/MIB,3)
            model.zero_grad(set_to_none=True)
            model.eval()
    else:
        res.update({"peak_gpu_allocated_MiB":None,"peak_gpu_reserved_MiB":None,
                    "gpu_allocated_end_MiB":None,
                    "training_peak_allocated_MiB_excl_optimizer":None})

    durations=[]
    monitor=PowerMonitor(nvml_index,nvml_sample_ms) if device.type=="cuda" else None
    if monitor is not None:monitor.start()
    wall_start=time.perf_counter()
    for rep in range(repeats):
        if device.type=="cuda":
            a=torch.cuda.Event(enable_timing=True)
            z=torch.cuda.Event(enable_timing=True)
            a.record()
            prediction,_=do_forward()
            z.record()
            z.synchronize()
            ms=a.elapsed_time(z)
        else:
            start=time.perf_counter()
            prediction,_=do_forward()
            ms=(time.perf_counter()-start)*1000
        durations.append(ms)
    wall_seconds=time.perf_counter()-wall_start
    res.update({"latency_mean_ms":round(statistics.mean(durations),3),
                "latency_median_ms":round(statistics.median(durations),3),
                "latency_p95_ms":round(sorted(durations)[max(0,math.ceil(len(durations)*0.95)-1)],3),
                "latency_std_ms":round(statistics.stdev(durations),3) if len(durations)>1 else 0,
                "device":"GPU" if device.type=="cuda" else "CPU",
                "throughput_fps":round(1000*b/statistics.mean(durations),3),
                "benchmark_wall_seconds":round(wall_seconds,3),
                "power_sample_note":"Whole-GPU board telemetry, not exclusive process power; approx energy"})
    res.update(monitor.finish(wall_seconds,repeats) if monitor is not None else
            {"power_available":False,"avg_gpu_power_W":None,"peak_gpu_power_W":None,
             "estimated_energy_J_per_prediction":None,"power_samples":0,
             "power_error":"CPU execution; GPU power unavailable"})
    return res



def stage_timing_profile(model: nn.Module, *, device: torch.device,
                         input_shape: Tuple[int,...], runs: int,
                         use_amp: bool) -> Dict[str, Optional[float]]:
    """Approximate per-module latency; separate pass to avoid biasing main latency.

    These times are NOT exhaustive: Python state bookkeeping, top-k, tensor
    manipulations, and memory reads/writes are not fully assigned to a stage.
    The recurrent projection times are summed over all T calls per clip.
    """
    if runs < 1:
        return {}
    from contextlib import nullcontext
    b,t,c,h,w=input_shape
    targets={}
    for i, stage in enumerate(model.encoder.stages):
        targets[f"Encoder stage {i+1}"]=[stage]
    temp=model.temporal
    targets["CS-3D-EMU / factorized filter"]=[temp.local_filter]
    targets["CS-3D-EMU / recurrent gates"]=[temp.gate_projection]
    targets["CS-3D-EMU / cell norm"]=[temp.cell_norm]
    targets["CS-3D-EMU / memory projections"]=[temp.query_projection,
                                                temp.memory_encoder,temp.memory_to_spatial]
    for i,stage in enumerate(model.decoder.stages):
        targets[f"Decoder stage {i+1}"]=[stage]
    targets["Decoder RGB head"]=[model.decoder.to_rgb]
    hooks=[]
    starts={}
    per_stage={key:[] for key in targets}
    def pre(mod,inputs):
        if device.type=="cuda":
            st=torch.cuda.Event(enable_timing=True)
            st.record()
        else:
            st=time.perf_counter()
        starts[id(mod)]=st
    def post_for(label):
        def post(mod,inputs,outputs):
            st=starts.pop(id(mod))
            if device.type=="cuda":
                en=torch.cuda.Event(enable_timing=True)
                en.record()
                per_stage[label].append((st,en))
            else:
                per_stage[label].append((time.perf_counter()-st)*1000)
        return post
    for label,modules in targets.items():
        for mod in modules:
            hooks.append(mod.register_forward_pre_hook(pre))
            hooks.append(mod.register_forward_hook(post_for(label)))
    x=torch.rand(input_shape,device=device)
    try:
        for _ in range(runs):
            autocast=(torch.autocast(device_type="cuda",dtype=torch.float16)
                if use_amp else nullcontext())
            with torch.inference_mode(),autocast:
                model(x,state=None)
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        values={}
        for label,items in per_stage.items():
            if device.type=="cuda":
                ms=sum(a.elapsed_time(b) for a,b in items)
            else:
                ms=sum(items)
            values[label]=round(ms/runs,4)
        values["CS-3D-EMU / recall arithmetic"]=None
        return values
    finally:
        for hook in hooks:hook.remove()


def combine_stage_timings(stages: List[Stage], measured: Dict[str,Optional[float]]) -> str:
    header=("Stage", "Avg stage time per clip (ms)")
    body=[(s.name, "N/A (non-module ops)" if measured.get(s.name) is None
           else f"{measured[s.name]:.4f}") for s in stages]
    widths=[max(len(str(r[i])) for r in [header]+body) for i in range(2)]
    def fmt(row):return "  ".join(str(v).ljust(widths[i]) for i,v in enumerate(row))
    return "\n".join([fmt(header),"-"*(sum(widths)+2)]+[fmt(r) for r in body])



def stage_gpu_peak_profile(model: nn.Module, device: torch.device,
                           input_shape: Tuple[int,...], use_amp: bool) -> Dict[str,Optional[float]]:
    """Per-stage *incremental* GPU allocator peaks from one instrumented pass.

    Values are max(peak allocated DURING module - allocated AT ENTRY) and
    include transient buffers allocated in that module. They are not additive,
    may depend on allocator history, and are NOT total model peak VRAM.
    """
    if device.type!="cuda":
        return {}
    from contextlib import nullcontext
    groups={}
    for i,m in enumerate(model.encoder.stages):groups[f"Encoder stage {i+1}"]=[m]
    groups["CS-3D-EMU / factorized filter"]=[model.temporal.local_filter]
    groups["CS-3D-EMU / recurrent gates"]=[model.temporal.gate_projection]
    groups["CS-3D-EMU / cell norm"]=[model.temporal.cell_norm]
    groups["CS-3D-EMU / memory projections"]=[model.temporal.query_projection,
                             model.temporal.memory_encoder,model.temporal.memory_to_spatial]
    for i,m in enumerate(model.decoder.stages):groups[f"Decoder stage {i+1}"]=[m]
    groups["Decoder RGB head"]=[model.decoder.to_rgb]
    starts={}; measurements={k:[] for k in groups}
    hooks=[]
    def pre(mod, inp):
        torch.cuda.reset_peak_memory_stats(device)
        starts[id(mod)]=torch.cuda.memory_allocated(device)
    def post_for(label):
        def post(mod, inp, output):
            baseline=starts.pop(id(mod))
            peak=torch.cuda.max_memory_allocated(device)
            measurements[label].append(max(0,peak-baseline)/MIB)
        return post
    for label,modules in groups.items():
        for m in modules:
            hooks.append(m.register_forward_pre_hook(pre))
            hooks.append(m.register_forward_hook(post_for(label)))
    try:
        autocast=(torch.autocast(device_type="cuda",dtype=torch.float16)
                 if use_amp else nullcontext())
        x=torch.rand(input_shape,device=device)
        with torch.inference_mode(),autocast:
            model(x,state=None)
        torch.cuda.synchronize(device)
        out={k:(round(max(vals),3) if vals else None)
             for k,vals in measurements.items()}
        out["CS-3D-EMU / recall arithmetic"]=None
        return out
    finally:
        for hook in hooks:hook.remove()


def write_results(output_dir: Path, stages: List[Stage], config: Dict[str,Any],
                  measurements: Dict[str,Any], summary: str, tree: str,
                  stage_latencies: Dict[str,Optional[float]],
                  stage_gpu_peaks: Dict[str,Optional[float]]) -> None:
    output_dir.mkdir(parents=True,exist_ok=True)
    with (output_dir/"stagewise_complexity.csv").open("w",newline="",encoding="utf-8") as f:
        fields=list(stages[0].as_dict().keys())
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(s.as_dict() for s in stages)
    with (output_dir/"stagewise_latency.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["stage","mean_stage_latency_ms_per_clip"])
        writer.writeheader()
        for stage in stages:
            writer.writerow({"stage":stage.name,
                             "mean_stage_latency_ms_per_clip":stage_latencies.get(stage.name)})
    with (output_dir/"stagewise_gpu_peak_allocation.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["stage","max_incremental_peak_gpu_MiB"])
        writer.writeheader()
        for stage in stages:
            writer.writerow({"stage":stage.name,
                             "max_incremental_peak_gpu_MiB":stage_gpu_peaks.get(stage.name)})
    payload={"configuration":config,"total_parameters":sum(s.params for s in stages),
             "total_trainable_parameters":sum(s.trainable for s in stages),
             "approx_total_GFLOPs":sum(s.flops for s in stages)/GIGA,
             "flops_definition":"2 floating-point operations per MAC; conv/linear + memory dot/weighted read. Excludes deformable bilinear sampling, pooling, normalization, nonlinearities, top-k, memory-management and upsampling.",
             "inference_metrics":measurements,
             "approx_stagewise_latency_ms":stage_latencies,
             "stage_gpu_incremental_peak_MiB":stage_gpu_peaks,
             "stagewise_latency_note":"Non-exhaustive GPU module timings from a separate instrumented pass; not additive to end-to-end latency."}
    (output_dir/"profile_results.json").write_text(json.dumps(payload,indent=2,default=str),encoding="utf-8")
    (output_dir/"model_summary.txt").write_text(
        tree+"\n\n"+summary+"\n\n"+json.dumps(payload,indent=2,default=str),encoding="utf-8")


def profile_model(*, device_name: str="auto", image_size: int=256, clip_length: int=10,
    batch_size: int=1, stride: int=8, memory_dim: int=64, memory_capacity: int=16,
    top_k: int=4, encoder_channels: Tuple[int,...]=(32,64,128,192),
    decoder_channels: Tuple[int,...]=(128,64,32,32), repeats: int=20,
    warmup: int=5, use_amp: bool=False, nvml_index: int=0, nvml_sample_ms: int=50,
    output_dir: str="profile_results_stride8", run_benchmark: bool=True,
    profile_training_memory: bool=False, stage_timing_runs: int=3,
    checkpoint_path: Optional[str]=None, stage_gpu_memory: bool=True) -> Dict[str, Any]:
    from unified_vad import UnifiedPredictiveVAD
    if device_name not in ("auto","cpu","cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if device_name=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_name=="auto" else device_name)
    if image_size%stride or image_size<stride:
        raise ValueError("image_size must be divisible by stride")
    model=UnifiedPredictiveVAD.build_default(
        spatial_stride=stride,encoder_channels=encoder_channels,
        decoder_channels=decoder_channels,memory_dim=memory_dim,
        memory_capacity=memory_capacity,top_k=top_k,
    )
    # Profiling a trained checkpoint is optional: architecture complexity is
    # unchanged, but weights influence some activation-level runtime behavior.
    if checkpoint_path:
        ck_path=Path(checkpoint_path)
        if not ck_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {ck_path}")
        # Full trainer checkpoints include Python/NumPy RNG state. Only load
        # checkpoints generated locally by you or another trusted source.
        payload=torch.load(ck_path,map_location="cpu",weights_only=False)
        if isinstance(payload,dict) and "model_state_dict" in payload:
            state_dict=payload["model_state_dict"]
            saved_cfg=payload.get("config",{})
            for key, actual in (("spatial_stride",stride),
                                ("memory_dim",memory_dim),
                                ("memory_capacity",memory_capacity),
                                ("top_k",top_k)):
                if key in saved_cfg and int(saved_cfg[key]) != actual:
                    raise ValueError(f"Checkpoint {key}={saved_cfg[key]} but profile {key}={actual}")
        elif isinstance(payload,dict):
            state_dict=payload
        else:
            raise TypeError("Checkpoint is not a dict")
        model.load_state_dict(state_dict,strict=True)
        print(f"Loaded trained checkpoint: {ck_path}")
    config={"device":str(device),"torch":torch.__version__,
        "gpu_name":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        "batch_size":batch_size,"clip_length":clip_length,"image_size":image_size,
        "spatial_stride":stride,"encoder_channels":encoder_channels,
        "decoder_channels":decoder_channels,"memory_dim":memory_dim,
        "memory_capacity":memory_capacity,"top_k":top_k,
        "precision":"float16_autocast" if use_amp else "float32",
        "repeats":repeats,"warmup":warmup,"checkpoint":str(checkpoint_path) if checkpoint_path else "randomly_initialized_architecture"}
    stages=analytical_stages(model,b=batch_size,t=clip_length,image_size=image_size)
    tree=model_tree(model)
    tab=summary_table(stages)
    print("\nMODEL HIERARCHY\n"+tree)
    print("\nSTAGEWISE PARAMETER AND COMPLEXITY SUMMARY\n"+tab)
    print("\n*Approx 2 FLOPs per MAC. Excludes deformable sampling, pooling, GN,\n"
          " nonlinearities, softmax/top-k and interpolation. Does not prove GPU speed.\n"
          "†Stage output tensor footprint at FP32, NOT peak GPU memory; not additive.\n")
    measurements={"benchmark_status":"skipped; analytical parameters/GFLOPs only"}
    if run_benchmark:
        # CPU full resolution with 10 clips and deformable Conv2d is expensive.
        if device.type=="cpu" and image_size>=256 and clip_length>=10:
            print("CPU 256x256 T>=10 is likely very slow; consider --no-benchmark "
                  "or a smaller smoke test. Benchmark still runs as requested.")
        measurements=inference_profile(model,device=device,
            input_shape=(batch_size,clip_length,3,image_size,image_size),
            repeats=repeats,warmup=warmup,use_amp=use_amp,
            nvml_index=nvml_index,nvml_sample_ms=nvml_sample_ms,
            profile_training_memory=profile_training_memory)
        print("\nMEASURED INFERENCE METRICS\n"+json.dumps(measurements,indent=2))
    stage_latencies={}
    if run_benchmark and stage_timing_runs>0:
        stage_latencies=stage_timing_profile(model,device=device,
            input_shape=(batch_size,clip_length,3,image_size,image_size),
            runs=stage_timing_runs,use_amp=use_amp)
        print("\nSTAGEWISE APPROXIMATE MODULE LATENCY\n"+
              combine_stage_timings(stages,stage_latencies))
        print("NOTE: Module timings exclude other Python/tensor operations and "
              "must not be summed to infer total end-to-end latency.")
    detailed_tree=tree+"\n\nFULL PYTORCH MODULE DEFINITION\n"+str(model)
    stage_gpu_peaks={}
    if run_benchmark and stage_gpu_memory and device.type=="cuda":
        stage_gpu_peaks=stage_gpu_peak_profile(model,device,
            input_shape=(batch_size,clip_length,3,image_size,image_size),use_amp=use_amp)
        print("\nSTAGEWISE PEAK INCREMENTAL GPU ALLOCATION (MiB)\n")
        for name,value in stage_gpu_peaks.items():
            print(f"  {name:37} : {value if value is not None else 'N/A'}")
        print("Per-stage incremental peaks are not additive and differ from "
              "the full-model peak allocated memory.")
    write_results(Path(output_dir),stages,config,measurements,tab,
                  detailed_tree,stage_latencies,stage_gpu_peaks)
    print("\nSaved results to:",Path(output_dir).resolve())
    return {"stages":stages,"model":model,"measurements":measurements,"config":config}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",default="auto",choices=("auto","cuda","cpu"))
    ap.add_argument("--image-size",type=int,default=256)
    ap.add_argument("--clip-length",type=int,default=10)
    ap.add_argument("--batch-size",type=int,default=1)
    ap.add_argument("--stride",type=int,default=8,choices=(8,16))
    ap.add_argument("--encoder-channels",default="32,64,128,192")
    ap.add_argument("--decoder-channels",default="128,64,32,32")
    ap.add_argument("--memory-dim",type=int,default=64)
    ap.add_argument("--memory-capacity",type=int,default=16)
    ap.add_argument("--top-k",type=int,default=4)
    ap.add_argument("--warmup",type=int,default=5)
    ap.add_argument("--repeats",type=int,default=20)
    ap.add_argument("--stage-timing-runs",type=int,default=3)
    ap.add_argument("--amp",action="store_true")
    ap.add_argument("--nvml-index",type=int,default=0)
    ap.add_argument("--nvml-sample-ms",type=int,default=50)
    ap.add_argument("--train-memory",action="store_true")
    ap.add_argument("--no-stage-memory",action="store_true")
    ap.add_argument("--no-benchmark",action="store_true")
    ap.add_argument("--checkpoint",default=None)
    ap.add_argument("--output-dir",default="profile_results_stride8")
    a=ap.parse_args()
    profile_model(device_name=a.device,image_size=a.image_size,
        clip_length=a.clip_length,batch_size=a.batch_size,stride=a.stride,
        encoder_channels=parse_channels(a.encoder_channels),
        decoder_channels=parse_channels(a.decoder_channels),
        memory_dim=a.memory_dim,memory_capacity=a.memory_capacity,top_k=a.top_k,
        warmup=a.warmup,repeats=a.repeats,use_amp=a.amp,nvml_index=a.nvml_index,
        nvml_sample_ms=a.nvml_sample_ms,profile_training_memory=a.train_memory,
        run_benchmark=not a.no_benchmark,output_dir=a.output_dir,
        stage_timing_runs=a.stage_timing_runs,checkpoint_path=a.checkpoint,
        stage_gpu_memory=not a.no_stage_memory)

if __name__ == "__main__":
    main()
