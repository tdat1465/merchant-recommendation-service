from atomic_publish import replace_pointer
"""HTTP concurrency and snapshot replacement check."""
import concurrent.futures
import json
import subprocess
import sys
import time
import os
import shutil
from pathlib import Path
import numpy as np
import requests

def query(_):
 start=time.perf_counter()
 r=requests.get("http://127.0.0.1:8765/recommendations/470",timeout=10)
 r.raise_for_status()
 data=r.json()
 assert len(data["items"])==10
 return (time.perf_counter()-start)*1000,data["model_version"]

p=subprocess.Popen([sys.executable,"-m","uvicorn","api:app","--port","8765","--no-access-log"])
try:
 for _ in range(100):
  try:
   if requests.get("http://127.0.0.1:8765/health",timeout=1).ok:break
  except requests.RequestException:pass
  time.sleep(.2)
 report={}
 pointer=Path("artifacts/current.json")
 original=pointer.read_bytes()
 original_meta=json.loads(original)
 alternate=dict(original_meta,version="benchmark-copy")
 alternate_path=Path("artifacts/benchmark-copy.db")
 shutil.copyfile(Path("artifacts") / (original_meta["version"]+".db"),alternate_path)
 try:
  for concurrency in [1,10,50]:
   restore=pointer.with_suffix(".start.tmp")
   restore.write_bytes(original)
   replace_pointer(restore,pointer)
   with concurrent.futures.ThreadPoolExecutor(concurrency) as ex:
    for _ in ex.map(query,range(25)):pass
    started=time.perf_counter()
    jobs=[ex.submit(query,i) for i in range(500)]
    tmp=pointer.with_suffix(".benchmark.tmp")
    tmp.write_text(json.dumps(alternate))
    replace_pointer(tmp,pointer)
    result=[job.result() for job in jobs]
    assert query(-1)[1]==alternate["version"]
    report[str(concurrency)]=dict(requests=500,p50_ms=float(np.percentile([v[0] for v in result],50)),
      p95_ms=float(np.percentile([v[0] for v in result],95)),requests_per_second=500/(time.perf_counter()-started),
      versions=sorted(set(v[1] for v in result)))
 finally:
  tmp=pointer.with_suffix(".restore.tmp")
  tmp.write_bytes(original)
  replace_pointer(tmp,pointer)
  alternate_path.unlink(missing_ok=True)
 Path("concurrency-results.json").write_text(json.dumps(report,indent=2))
 print(json.dumps(report,indent=2))
finally:
 p.terminate();p.wait()
