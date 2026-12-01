import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--input',default='results/demo.csv'); p.add_argument('--out',default='results/demo.png'); a=p.parse_args()
rows=list(csv.DictReader(open(a.input))); groups=defaultdict(list)
for r in rows:
    if float(r['alpha'])==.04: groups[r['router']].append(r)
fig,ax=plt.subplots(figsize=(11,6))
lines=['| Router | Quality | Cost | Latency | Utility |','|---|---:|---:|---:|---:|']
for name,rs in groups.items():
    q,c,l,u=[np.mean([float(r[k]) for r in rs]) for k in ['quality','cost','latency','utility']]
    lines.append(f'| {name} | {q:.3f} | {c:.3f} | {l:.3f} | {u:.3f} |')
    ax.scatter(c,q); ax.annotate(name,(c,q),xytext=(4,4),textcoords='offset points',fontsize=8)
ax.set(xlabel='Mean cost (input units)',ylabel='Mean answer quality',title='Routing quality–cost trade-off | '+('synthetic fixture' if 'demo' in a.input else 'provided outcomes')); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(a.out,dpi=160)
Path(a.out).with_suffix('.md').write_text('\n'.join(lines)+'\n')
