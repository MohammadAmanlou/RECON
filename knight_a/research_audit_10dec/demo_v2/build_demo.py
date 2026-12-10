"""Build the offline standalone HTML with exact frozen data and fitted parameters."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent/'multiskill/results/fit_manifest.json'
bank=json.loads((D/'bank.json').read_text())
fit=json.loads(P.read_text())['fit']
data=dict(bank=bank,fit=fit,skills=['Vector spaces and vector operations','Matrices and matrix representations','Linear mappings and transformations','Determinants and invertibility','Eigenvalues and eigenvectors',"Matrix-based linear systems and Cramer's rule"],parents={2:[0,1],3:[1],4:[1,2],5:[1,3]})
(D/'demo.html').write_text((D/'template.html').read_text().replace('/* DATA */',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),encoding='utf-8')
