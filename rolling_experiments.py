import json
import numpy as np
import lightgbm as lgb
from compare_batch import Batch
from reranking_experiments import rows,score,events
methods=["cosine","repeat25","geo50"]
batches={m:Batch(events,f"2012-{m:02}-01") for m in range(7,13)}
matrices={}
for m,b in batches.items():
 for method in methods:
  xs,ys,groups=[],[],[]
  for user,target in b.targets:
   venues,x=rows(b,user,method)
   if x is not None and target in venues:
    xs.append(x);ys.extend(np.asarray(venues)==target);groups.append(len(venues))
  matrices[m,method]=(np.vstack(xs),np.asarray(ys,dtype=int),groups)
report={}
for testmonth in [10,11,12]:
 validation,test=batches[testmonth-1],batches[testmonth]
 fold={}
 for method in methods:
  matrices_before=[matrices[m,method] for m in range(7,testmonth-1)]
  x=np.vstack([t[0] for t in matrices_before]);y=np.concatenate([t[1] for t in matrices_before])
  groups=sum([t[2] for t in matrices_before],[])
  model=lgb.train(dict(objective="lambdarank",verbosity=-1,num_threads=2,num_leaves=7,learning_rate=.05,seed=42),
    lgb.Dataset(x,label=y,group=groups),num_boost_round=50)
  v=score(validation,method,model);t=score(test,method,model)
  fold[method]=dict(validation_ndcg10=float(v[:,1].mean()),test_ndcg10=float(t[:,1].mean()),test_recall100=float(t[:,0].mean()))
 winner=max(methods,key=lambda k:fold[k]["validation_ndcg10"])
 report[str(testmonth)]=dict(selected=winner,methods=fold)
 print(testmonth,report[str(testmonth)],flush=True)
open("rolling-results.json","w").write(json.dumps(report,indent=2))
