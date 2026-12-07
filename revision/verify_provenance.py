"""Match target images to recovered dataset source; audit exact cross-domain duplicates."""
import argparse,hashlib,json
from pathlib import Path, PureWindowsPath
import pandas as pd
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--cache-source',required=True);ap.add_argument('--target',required=True)
ap.add_argument('--source-root',required=True,help='CIPLAB folder containing training_real and training_fake');a=ap.parse_args()
root=Path(__file__).resolve().parent;source=Path(a.cache_source);target=Path(a.target)
records=[]
for label,sub in [('fake','fake/stable_diffusion'),('real','ffhq')]:
    for p in sorted((target/label).glob('*.jpg')):
        origin=source/sub/p.name; h=sha(p)
        records.append({'label':label,'filename':p.name,'source_relative_path':(Path(sub)/p.name).as_posix(),'sha256':h,'source_match':origin.exists() and sha(origin)==h})
pd.DataFrame(records).to_csv(root/'target_provenance_manifest.csv',index=False)
sources=[]
for split in ['train','val','test']:
    d=pd.read_csv(root/'archive/recovered_outputs/splits'/f'{split}.csv')
    for p in d.path:sources.append({'split':split,'path':p,'sha256':sha(Path(a.source_root)/PureWindowsPath(p).parent.name/PureWindowsPath(p).name)})
pd.DataFrame(sources).to_csv(root/'source_sha256_manifest.csv',index=False)
lookup={r['sha256']:r for r in sources}; overlaps=[r for r in records if r['sha256'] in lookup]
result={'target_files':len(records),'matched':sum(r['source_match'] for r in records),'source_files':len(sources),'exact_source_target_overlaps':overlaps,'dataset':'philosopher0808/real-vs-ai-generated-faces-dataset','version':1}
(root/'provenance_verification.json').write_text(json.dumps(result,indent=2));print(result)
assert len(records)==1531 and all(r['source_match'] for r in records)
