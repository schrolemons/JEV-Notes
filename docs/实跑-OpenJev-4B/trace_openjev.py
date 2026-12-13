"""Run the local expanded inference with read-only forward hooks, writing a separate JSON."""
import sys, json, runpy, os
from pathlib import Path
import argparse
import torch
base=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--cache',type=Path,default=Path(os.environ.get('LOCALAPPDATA','.'))/'JevResearch')
parser.add_argument('--inputs',type=Path,default=base)
parser.add_argument('--output',type=Path,default=base/'trace-new.json')
args=parser.parse_args()
if args.output.exists():parser.error("Choose a new output filename to preserve the earlier run.")
repo=args.cache/'OpenJev-source-0a651ed'
sys.path.insert(0,str(repo/'src'))
from openjev.runtime.engine import DecisionEngine
trace=[]
original=DecisionEngine.predict
def measured(self,*a,**kw):
    handles=[]
    def watch(module,name):
        def capture(m,inputs,kwargs,out):
            def dims(t):return list(t.shape) if torch.is_tensor(t) else None
            row={'module':name,'inputs':[dims(t) for t in inputs if torch.is_tensor(t)]}
            row.update({k:dims(v) for k,v in kwargs.items() if torch.is_tensor(v)})
            if hasattr(out,'last_hidden_state'):row['hidden']=dims(out.last_hidden_state)
            if torch.is_tensor(out):row['output']=dims(out)
            if name=='head':
                row['valid_options']=out.option_mask.detach().cpu().tolist()
                row['probabilities']=out.probabilities.detach().cpu().tolist()
                row['valid_logits']=[v[mask].detach().cpu().tolist() for v,mask in zip(out.logits,out.option_mask)]
            trace.append(row)
        handles.append(module.register_forward_hook(capture,with_kwargs=True))
    watch(self.model.adapter.backbone,'backbone')
    for k,m in self.model.head.named_modules():
        if k in ('','question_projection','option_projection','interactor','interactor.blocks.0','interactor.blocks.1','option_compatibility','question_compatibility'):
            watch(m,k or 'head')
    try:return original(self,*a,**kw)
    finally:
        for h in handles:h.remove()
DecisionEngine.predict=measured
sys.argv=['run_openjev.py','--source',str(repo),'--artifact',str(args.cache/'OpenJev-4B-c02e462'),'--verify-hashes','--execution','expanded','--kernels','torch','--input',str(args.inputs/'decision.json'),'--output',str(args.output)]
runpy.run_path(str(args.inputs/'run_openjev.py'),run_name='__main__')
data=json.loads(args.output.read_text(encoding='utf-8'))
data['trace']=trace
data['trace_note']='PyTorch expanded. Instrumented forward. Do not use this run as a latency baseline.'
args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(trace))
