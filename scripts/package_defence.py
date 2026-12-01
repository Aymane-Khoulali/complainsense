"""Package explicit public source and optional PRIVATE runtime, without Git operations."""
import argparse, hashlib, json, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--private-runtime',action='store_true');args=p.parse_args()
out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
paths=[]
for folder in ['src','tests','demo','report','notebooks/defence']:
    paths.extend(f for f in (ROOT/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix in {'.py','.html','.md','.json','.ipynb','.png','.txt','.tex','.pdf','.tex','.pdf','.txt'})
paths.extend(ROOT/n for n in ['requirements.txt','requirements-lock.txt','docs/final-experimental-results.md','docs/experimental-analysis-methodology.md','docs/routing-followup.md','docs/defence-runbook.md','scripts/package_defence.py','scripts/build_reports.sh','README.md'])
paths = [path for path in paths if 'submission' not in path.relative_to(ROOT).parts
         and path.name != 'ComplainSense-professor-report.tex']
with zipfile.ZipFile(out/'complainsense-defence-source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(set(paths)):z.write(f,f.relative_to(ROOT))
print('Public source bundle created. Review contents before publication.')
if args.private_runtime:
    names=['models/classifier/logreg_tfidf.joblib','models/retrieval/cases.csv','models/retrieval/embeddings.npy','models/retrieval/metadata.json','data/evaluation/exclusion_manifest.csv']
    hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}
    with zipfile.ZipFile(out/'complainsense-private-runtime.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in names:z.write(ROOT/n,n)
        z.writestr('runtime_hashes.json',json.dumps(hashes,indent=2))
    print('PRIVATE runtime created. Contains complaint corpus/model artifacts. Never publish or commit.')
