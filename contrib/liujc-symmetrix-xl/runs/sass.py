"""Count static SASS instruction sites in the R1 fused reverse body of each cubin."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

root=Path(sys.argv[1])
results={}
for variant in ("control","warp4","warp-pair","adj-l2","reg"):
    cu=root/(variant+".cubin")
    raw=subprocess.check_output(["cuobjdump","--dump-sass","--function","symmetrix_factorized_reverse_fused_v2",str(cu)],text=True)
    ins=re.findall(r"/\*[0-9a-fA-F]{4,}\*/\s+((?:@!?U?P[0-9T]+\s+)?[A-Z][^;]*?);",raw)
    assert len(ins)>100,(cu,len(ins))
    ops=Counter(re.sub(r"^@!?U?P[0-9T]+\s+","",s.strip()).split()[0].split(".")[0] for s in ins)
    results[variant]=dict(sass_text_sha256=hashlib.sha256("\n".join(ins).encode()).hexdigest(),instruction_sites=len(ins),opcodes=ops)
(root/"sass.json").write_text(json.dumps(results,indent=2)+"\n")
