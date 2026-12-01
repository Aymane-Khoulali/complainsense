"""Render archived aggregates only; never imports inference or evaluation runners."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'aggregate_results.json').read_text())
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
bars=ax.bar(d['names'],np.array(d['correct'])/15*100,color=['#295c85','#5d9193','#147d68','#c58b43'])
ax.bar_label(bars,labels=[f'{n}/15\n{n/15:.1%}' for n in d['correct']],padding=5)
ax.set(ylim=(0,112),ylabel='Correct category recommendations (%)',title='Archived category accuracy · 15 labeled cases')
fig.savefig(OUT/'category_accuracy.png',dpi=180); plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for ax,name,matrix in zip(axes.flat,d['names'],d['confusion']):
    ax.imshow(matrix,cmap='Blues',vmin=0,vmax=8)
    ax.set(title=name,xticks=range(4),xticklabels=['Bank','Credit','Debt','Missing'],yticks=range(3),yticklabels=['Bank','Credit','Debt'],xlabel='Predicted',ylabel='Reference')
    for i,row in enumerate(matrix):
        for j,v in enumerate(row): ax.text(j,i,str(v),ha='center',va='center',color='white' if v>4 else 'black')
fig.suptitle('Archived confusion matrices · missing predictions retained')
fig.savefig(OUT/'confusion_matrices.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained');x=np.arange(4);w=.25
for offset,key,label,color in [(-w,'routing_correct','Correct final decisions','#295c85'),(0,'human_reviews','Human reviews','#147d68'),(w,'failures','Processing failures','#c58b43')]:
    bars=ax.bar(x+offset,d[key],w,label=label,color=color);ax.bar_label(bars,padding=2)
ax.set(xticks=x,xticklabels=d['names'],ylim=(0,25),ylabel='Cases / 20',title='Routing and reliability · permissions differ across architectures')
ax.legend(ncols=3,loc='upper center',fontsize=9)
fig.savefig(OUT/'routing_reliability.png',dpi=180);plt.close(fig)
print('Three figures rendered from archived aggregate counts. No inference.')
