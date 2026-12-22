"""Freeze prospective choices before opening prospective test data."""
from src.stats.fwl40_support import unit,jobs,name,atomic_json

def run(root,cfg,digest,executor,progress):
    networks=unit(root,digest,'NETWORKS')['seeds']
    retrospective=jobs('RET')
    confirmation=jobs('CONF',networks)
    def run_units(items,label,kind='FIT'):
        progress.phase(label,len(items))
        values=[]
        for number,item in enumerate(items,1):
            key=name(item)
            values.append(executor.run(key if kind=='FIT' else 'EVAL_'+key,dict(kind=kind,item=item,meta=item))[0])
            progress.set(key,number)
        return values
    run_units(retrospective,'RETROSPECTIVE')
    fits=run_units(confirmation,'PROSPECTIVE FITS')
    selections={name(r['item']):r['selected']['sweep'] for r in fits}
    frozen=dict(selections=selections,methods=['C','FWL','TRUEB'],penalty=.012,
        rule='40C one standard error and minimum whiteness. TRUEB inherits paired C sweep.')
    if unit(root,digest,'CONFIRMATION_FREEZE',lambda:frozen)!=frozen:
        raise ValueError('Frozen confirmation choices disagree')
    atomic_json(frozen,root/'confirmation_freeze.json')
    run_units(confirmation+retrospective,'FROZEN EVALUATION','EVAL')
    return 'COMPLETED'
