import os,time,json,statistics,torch
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
MODE=os.environ['VARIANT']
PROMPT='A photorealistic red fox sitting in a snowy forest at sunrise, soft golden light, detailed fur, cinematic composition.'

def run(model):
 torch.cuda.synchronize(); t=time.perf_counter(); result=model.generate(PROMPT,OmniDiffusionSamplingParams(height=512,width=512,num_inference_steps=16,seed=42));torch.cuda.synchronize();return time.perf_counter()-t,result[0].images[0]
if __name__=='__main__':
 print('VARIANT_START',MODE,flush=True); torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 kw={} if MODE=='bf16' else {'quantization':MODE}
 model=Omni(model='/work/model',enforce_eager=True,**kw)
 load_seconds=time.perf_counter()-start
 for i in range(2):
  t,_=run(model);print('WARMUP',MODE,i,t,flush=True)
 times=[]
 for i in range(8):
  t,img=run(model);times.append(t);print('MEASURE',MODE,i,t,flush=True)
 img.save('/work/'+MODE+'.png')
 for i, prompt in enumerate(['A red sailing boat on a calm blue lake beneath snowy mountains, photorealistic.', 'A bowl of colorful fresh fruit on a wooden table, soft daylight, photorealistic.'], start=2):
  PROMPT=prompt; _,extra=run(model);extra.save('/work/'+MODE+'-'+str(i)+'.png')
 PROMPT='A photorealistic red fox sitting in a snowy forest at sunrise, soft golden light, detailed fur, cinematic composition.'
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:run(model)
 trace='/work/'+MODE+'-trace.json';prof.export_chrome_trace(trace)
 from collections import Counter
 events=json.load(open(trace)).get('traceEvents',[])
 kernels=Counter(str(e.get('name','')) for e in events if e.get('cat')=='kernel')
 fp8=[{'name':k,'count':v} for k,v in kernels.items() if any(x in k.lower() for x in ['e4m3','float8','fp8','mxfp8','e8m0'])]
 res={'mode':MODE,'load_seconds':load_seconds,'samples_seconds':times,'median_seconds':statistics.median(times),'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'kernel_count':sum(kernels.values()),'fp8_named_kernels':fp8,'gpu_name':torch.cuda.get_device_name(),'gpu_capability':torch.cuda.get_device_capability(),'configuration':{'size':'512x512','steps':16,'seed':42,'enforce_eager':True,'cudnn_lib_config':os.getenv('CUDNN_LIB_CONFIG')}}
 json.dump(res,open('/work/'+MODE+'-results.json','w'),indent=2);print('SUMMARY',json.dumps(res),flush=True)

