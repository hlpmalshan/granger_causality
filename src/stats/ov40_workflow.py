from src.stats.ov40_support import unit, atomic_csv, atomic_json, jobs, name, LAMBDAS
from src.stats.ov40_selection import select_lambda

def run(root,cfg,digest,executor,progress):
    def execute(items,phase,kind='FIT'):
        progress.phase(phase,len(items))
        values=[]
        for index,item in enumerate(items,1):
            key=name(item)
            values.append(executor.run(key if kind=='FIT' else 'EVAL_'+key,dict(kind=kind,item=item,meta=item))[0])
            progress.set(key,index)
        return values
    development=execute(jobs('DEV'),'DEVELOPMENT')
    penalty,table=select_lambda([dict(penalty=r['item']['penalty'],selected=r['selected']) for r in development],LAMBDAS,cfg['whiteness_tie'])
    frozen=unit(root,digest,'LAMBDA_FREEZE',lambda:dict(penalty=penalty,scores=table))
    if frozen['penalty']!=penalty:
        raise ValueError('Frozen lambda disagrees with saved development selection')
    atomic_csv(table,root/'lambda_selection.csv')
    atomic_json(frozen,root/'lambda_freeze.json')
    confirmation=execute(jobs('CONF',penalty),'CONFIRMATION')
    selections={name(r['item']):r['selected']['sweep'] for r in confirmation}
    freeze=dict(penalty=penalty,selections=selections)
    if unit(root,digest,'CONFIRMATION_FREEZE',lambda:freeze)!=freeze:
        raise ValueError('Frozen confirmation choices disagree')
    atomic_json(freeze,root/'confirmation_freeze.json')
    execute(jobs('CONF',penalty)+jobs('DEV'),'FROZEN EVALUATION','EVAL')
    return 'COMPLETED'
