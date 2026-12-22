"""Development truth diagnostics are separate from score calculation."""
import numpy as np
from src.ssm.multiscore_screens import SCORES,PAIRS


def score_rows(values,meta):
    m=len(values["ranks"][SCORES[0]])
    return [{**meta,"target":i,"source":j,"score":s,"value":float(values["scores"][s][i,j]),
        "rank":int(values["ranks"][s][i,j])} for s in SCORES for i in range(m) for j in range(m) if i!=j]


def active_edges(selector,values,true_spectra,meta):
    from src.ssm.synthetic_meg_geometry import geometry_summary
    fit,data=selector["fit"],selector["data"]
    _,obs,_=geometry_summary(data["C"],data["R"])
    integral=np.trapezoid(true_spectra,np.linspace(0,np.pi,len(true_spectra)),axis=0)
    edges=[]
    for i,j in zip(*np.where(data["mask"])):
        edges.append({**meta,"target":int(i),"source":int(j),"true_five_lag_norm":float(np.linalg.norm(data["A"][:,i,j])),
            "true_integrated_spectral_GC":float(integral[i,j]),"source_observability":float(obs[j]),
            "target_observability":float(obs[i]),"edge_observability":float(min(obs[i],obs[j])),
            "IND_estimated_norm":float(np.linalg.norm(fit["A"][:,i,j])),"IND_alpha_mean":float(fit["alpha_mean"][i,j]),
            **{s+"_rank":int(values["ranks"][s][i,j]) for s in SCORES},
            **{s+"_score":float(values["scores"][s][i,j]) for s in SCORES}})
    return edges


def rank_summary(edges,by_network=False):
    rows=[]
    for network in (sorted({e["network"] for e in edges}) if by_network else [None]):
        selected=[e for e in edges if network is None or e["network"]==network]
        for s in SCORES:
            ranks=np.array([e[s+"_rank"] for e in selected])
            ordered=np.sort(ranks)
            rows.append({"network":network,"score":s,"active_edge_dataset_count":len(ranks),
                "median_rank":float(np.median(ranks)),"q75_rank":float(np.quantile(ranks,.75)),
                "q90_rank":float(np.quantile(ranks,.90)),"q95_rank":float(np.quantile(ranks,.95)),"maximum_rank":int(ranks.max()),
                **{f"smallest_K_for_{int(100*p)}pct":int(ordered[int(np.ceil(p*len(ordered)))-1]) for p in (.90,.95,1.)}})
    return rows


def missed_edges(edges):
    return [{**e,"score":s,"K":k,"score_value":e[s+"_score"],"score_rank":e[s+"_rank"]}
            for e in edges for s in SCORES for k in (8,16) if e[s+"_rank"]>k]


def complementarity(cases):
    correlations,jaccards,rescues,decisions=[],[],[],[]
    for a,b in PAIRS:
        pair_rho,pair_j8=[],[]
        for case in cases:
            ranks,truth,meta=case["values"]["ranks"],case["truth"],case["meta"]
            m=len(truth)
            for i in range(m):
                other=[j for j in range(m) if i!=j]
                diff=ranks[a][i,other]-ranks[b][i,other]
                rho=1-6*float(diff@diff)/((m-1)*((m-1)**2-1))
                correlations.append({**meta,"target":i,"score_1":a,"score_2":b,"Spearman_rho":rho})
                pair_rho.append(rho)
                for k in (4,8,12):
                    first={j for j in other if ranks[a][i,j]<=k}
                    second={j for j in other if ranks[b][i,j]<=k}
                    jac=len(first&second)/len(first|second)
                    jaccards.append({**meta,"target":i,"score_1":a,"score_2":b,"K":k,"Jaccard":jac})
                    if k==8:
                        pair_j8.append(jac)
                    active={j for j in other if truth[i,j]}
                    for s1,s2,fst,snd in ((a,b,first,second),(b,a,second,first)):
                        missed=active-fst
                        rescued=len(missed&snd)
                        rescues.append({**meta,"target":i,"primary_score":s1,"rescue_score":s2,"K":k,
                            "missed_active":len(missed),"rescued_active":rescued,
                            "rescue_fraction":rescued/len(missed) if missed else np.nan})
        absolute=np.abs(pair_rho)
        decisions.append({"score_1":a,"score_2":b,"median_Spearman_rho":float(np.median(pair_rho)),
            "q10_Spearman_rho":float(np.quantile(pair_rho,.1)),"q90_Spearman_rho":float(np.quantile(pair_rho,.9)),
            "mean_absolute_Spearman_rho":float(np.mean(absolute)),"median_absolute_Spearman_rho":float(np.median(absolute)),
            "mean_Jaccard_8":float(np.mean(pair_j8)),
            "COMPLEMENTARY":bool(np.median(absolute)<=.90 or np.mean(pair_j8)<=.75)})
    return correlations,jaccards,rescues,decisions


def pair_summaries(jaccards,rescues):
    overlap=[]
    rescue=[]
    for a,b in PAIRS:
        for k in (4,8,12):
            values=[r["Jaccard"] for r in jaccards if r["score_1"]==a and r["score_2"]==b and r["K"]==k]
            overlap.append({"score_1":a,"score_2":b,"K":k,"mean_Jaccard":float(np.mean(values)),"median_Jaccard":float(np.median(values))})
            for first,second in ((a,b),(b,a)):
                rows=[r for r in rescues if r["primary_score"]==first and r["rescue_score"]==second and r["K"]==k]
                missed=sum(r["missed_active"] for r in rows)
                saved=sum(r["rescued_active"] for r in rows)
                rescue.append({"primary_score":first,"rescue_score":second,"K":k,"missed_active":missed,"rescued_active":saved,
                    "rescue_fraction":saved/missed if missed else np.nan})
    return overlap,rescue
