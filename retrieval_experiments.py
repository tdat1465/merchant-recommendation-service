import json
import numpy as np
import pandas as pd
from train import queries,load_events
events=load_events()
coords=pd.read_csv("data/nyc.csv",encoding="latin1").drop_duplicates("venueId").set_index("venueId")
report={}
for month in ["2012-10-01","2012-11-01","2012-12-01","2013-01-01"]:
 s,targets=queries(events,month)
 xy=coords.loc[s.venues,["latitude","longitude"]].to_numpy()
 values={m:[] for m in ["cosine","repeat","geo","mix25","mix50"]}
 errors=dict(unseen_venue=0,seen_venue_new_to_user=0,repeat_target=0,missed100=0)
 for user,target in targets:
  hist,days=s.history.get(user,(np.array([],dtype=int),np.array([])))
  cf,_=s.candidates(user)
  counts=np.bincount(hist,minlength=len(s.venues))
  recent=np.full(len(s.venues),999.)
  np.minimum.at(recent,hist,days)
  repeat=np.lexsort((s.venues,recent,-counts))
  if len(hist):
   center=np.median(xy[hist[-20:]],axis=0)
   dist=((xy-center)*[111,84])**2
   geo=np.argsort(dist.sum(axis=1),kind="stable")
  else:geo=s.popular
  def combine(a,b,n):return list(dict.fromkeys([*a[:n],*b]))[:100]
  orders=dict(cosine=list(cf),repeat=list(repeat[:100]),geo=list(geo[:100]),
              mix25=combine(repeat,cf,25),mix50=combine(geo,cf,50))
  for name,order in orders.items():
   ranked=list(s.venues[order]);rank=ranked.index(target) if target in ranked else 1000
   values[name].append([int(rank<100),1/np.log2(rank+2) if rank<10 else 0])
  known=target in set(s.venues)
  personal=known and target in s.venues[hist]
  errors["unseen_venue"]+=int(not known)
  errors["repeat_target"]+=int(personal)
  errors["seen_venue_new_to_user"]+=int(known and not personal)
  errors["missed100"]+=int(target not in s.venues[cf])
 report[month]=dict(users=len(targets),errors=errors,methods={k:dict(zip(["recall100","ndcg10"],np.mean(v,axis=0))) for k,v in values.items()})
winner=max(report["2012-12-01"]["methods"],key=lambda k:report["2012-12-01"]["methods"][k]["ndcg10"])
report["validation_winner"]=winner
open("retrieval-experiments.json","w").write(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
