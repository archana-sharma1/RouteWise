"""Optional real-model collector; requires network and model downloads."""
import argparse,json,time,re
from pathlib import Path

def main():
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from datasets import load_dataset
    p=argparse.ArgumentParser(); p.add_argument('--limit',type=int,default=100); p.add_argument('--out',default='results/real.jsonl'); a=p.parse_args()
    ids=['google/flan-t5-small','google/flan-t5-base','google/flan-t5-large']
    ds=load_dataset('openai/gsm8k','main',split='test').select(range(min(a.limit,1319)))
    rows=[dict(prompt=r['question'],group=str(i),category='math',quality=[],cost=[],latency=[],responses=[]) for i,r in enumerate(ds)]
    def number(s):
        nums=re.findall(r'-?\d+(?:\.\d+)?',s.replace(',','')); return float(nums[-1]) if nums else None
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for mid in ids:
        tok=AutoTokenizer.from_pretrained(mid); model=AutoModelForSeq2SeqLM.from_pretrained(mid).to(device).eval()
        for row,example in zip(rows,ds):
            inputs=tok(row['prompt']+'\nGive the final numerical answer.',return_tensors='pt',truncation=True,max_length=512).to(device)
            if device=='cuda': torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.inference_mode(): output=model.generate(**inputs,max_new_tokens=128,do_sample=False)
            if device=='cuda': torch.cuda.synchronize()
            elapsed=time.perf_counter()-start; text=tok.decode(output[0],skip_special_tokens=True)
            row['quality'].append(float(number(text)==number(example['answer'].split('####')[-1]))); row['latency'].append(elapsed)
            row['cost'].append(float(sum(p.numel() for p in model.parameters())/1e9*(inputs['input_ids'].numel()+output.numel())))
            row['responses'].append(text)
        del model
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
if __name__=='__main__': main()
