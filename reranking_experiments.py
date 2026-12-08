import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from compare_batch import Batch
from train import load_events
events=load_events()
coords=pd.read_csv("data/nyc.csv",encoding="latin1").drop_duplicates("venueId").set_index("venueId")
def rows(batch,user,method):
 s=batch.snapshot
 cf,_=s.candidates(user)
 hist,days=s.history.get(user,(np.array([],dtype=int),np.array([])))
 counts=np.bincount(hist,minlength=len(s.venues))
 recent=np.full(len(s.venues),999.)
 np.minimum.at(recent,hist,days)
 repeat=np.lexsort((s.venues,recent,-counts))
 if not hasattr(batch,"coordinates"):
  batch.coordinates=coords.loc[s.venues,["latitude","longitude"]].to_numpy()
 xy=batch.coordinates
 geo=np.argsort((((xy-np.median(xy[hist[-20:]],axis=0))*[111,84])**2).sum(axis=1),kind="stable") if len(hist) else s.popular
 if method=="cosine": ids=list(cf)
 elif method=="repeat25":ids=list(dict.fromkeys([*repeat[:25],*cf]))[:100]
 else:ids=list(dict.fromkeys([*geo[:50],*cf]))[:100]
 venues=list(s.venues[ids])
 if user not in batch.features:return venues,None
 personal=batch.features[user]
 subset=personal.reindex(venues)
 global_rows=batch.venue.loc[venues]
 preferences=personal.drop_duplicates("category").set_index("category").category_share
 features=np.column_stack((np.arange(len(venues)),global_rows.visits,global_rows.recent_visits,
    subset.user_visits.fillna(0),global_rows.category.map(preferences).fillna(0),subset.days_since_visit.fillna(999)))
 return venues,features
def score(batch,method,model):
 result=[]
 for user,target in batch.targets:
  venues,x=rows(batch,user,method)
  if x is not None:venues=list(np.asarray(venues)[np.argsort(-model.predict(x,num_threads=1),kind="stable")])
  rank=venues.index(target) if target in venues else 1000
  result.append([int(rank<100),1/np.log2(rank+2) if rank<10 else 0])
 return np.asarray(result)
def main():
    train=[Batch(events,f"2012-{m:02}-01") for m in range(7,12)]
    valid,test=Batch(events,"2012-12-01"),Batch(events,"2013-01-01")
    report={}; gains={}
    for method in ["cosine","repeat25","geo50"]:
     x,y,groups=[],[],[]
     for b in train:
      for user,target in b.targets:
       venues,features=rows(b,user,method)
       if features is not None and target in venues:
        x.append(features);y.extend(np.asarray(venues)==target);groups.append(len(venues))
     model=lgb.train(dict(objective="lambdarank",verbosity=-1,num_threads=2,num_leaves=7,learning_rate=.05,seed=42),
         lgb.Dataset(np.vstack(x),label=np.asarray(y,dtype=int),group=groups),num_boost_round=50)
     v=score(valid,method,model);t=score(test,method,model)
     gains[method]=t[:,1]
     report[method]=dict(training_groups=len(groups),validation=dict(zip(["recall100","ndcg10"],v.mean(axis=0))),
                        test=dict(zip(["recall100","ndcg10"],t.mean(axis=0))))
     print(method,report[method],flush=True)
    winner=max(report,key=lambda k:report[k]["validation"]["ndcg10"])
    rng=np.random.default_rng(42)
    for method in ["repeat25","geo50"]:
     delta=gains[method]-gains["cosine"]
     samples=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
     report[method]["paired_ndcg_delta_ci95"]=np.quantile(samples,[.025,.975]).tolist()
    open("reranking-experiments.json","w").write(json.dumps(dict(validation_winner=winner,methods=report),indent=2))

if __name__ == "__main__":
    main()
