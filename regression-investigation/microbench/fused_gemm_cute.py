import json,statistics,time,torch,flashinfer
M,K,N1,N2=1104,3072,9216,18432
torch.manual_seed(42)
x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16)
w1=torch.randn(N1,K,device='cuda',dtype=torch.bfloat16)
w2=torch.randn(N2,K,device='cuda',dtype=torch.bfloat16)
def quant(x):return flashinfer.mxfp8_quantize(x,is_sf_swizzled_layout=True)
wq1,ws1=quant(w1);wq2,ws2=quant(w2);wq3,ws3=quant(torch.cat((w1,w2),0))
def mm(q,s,w,ws):return flashinfer.mm_mxfp8(q,w.t(),s,ws,out_dtype=torch.bfloat16,backend='cute-dsl')
def separate():
 q,s=quant(x);a=mm(q,s,wq1,ws1)
 q,s=quant(x);b=mm(q,s,wq2,ws2)
 return a,b
def shared():
 q,s=quant(x);return mm(q,s,wq1,ws1),mm(q,s,wq2,ws2)
def fused():
 q,s=quant(x);return mm(q,s,wq3,ws3).split((N1,N2),dim=-1)
for _ in range(3):
 a=separate(); b=shared();c=fused()
torch.cuda.synchronize()
def diff(x,y):
 delta=(x.float()-y.float());return {'exact':torch.equal(x,y),'max_abs':float(delta.abs().max()),'rms':float(delta.square().mean().sqrt())}
correct={'shared':[diff(i,j) for i,j in zip(a,b)],'fused':[diff(i,j) for i,j in zip(a,c)]}
print('COMPARE',json.dumps(correct),flush=True)
def timebatch(fn):
 t=time.perf_counter();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
 start.record()
 for _ in range(8):fn()
 end.record();end.synchronize()
 return {'gpu_ms':start.elapsed_time(end)/8,'wall_ms':(time.perf_counter()-t)*1000/8}
rows=[]
for i in range(18):
 names=('separate','shared','fused') if i%2==0 else ('fused','shared','separate')
 row={'group':i}
 for name in names:row[name]=timebatch(globals()[name])
 rows.append(row)
summary={name:{unit:statistics.median(r[name][unit] for r in rows) for unit in ('gpu_ms','wall_ms')} for name in ('separate','shared','fused')}
out={'gpu':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),'shape':{'M':M,'K':K,'N1':N1,'N2':N2},'comparison':correct,'summary':summary,'groups':rows}
print('RESULT',json.dumps(out),flush=True)
