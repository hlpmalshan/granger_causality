from src.stats.cv40_support import jobs, name, atomic_json

def run(root,cfg,digest,executor,progress):
    work = jobs()
    atomic_json(work,root/'work_manifest.json')
    progress.phase('PRODUCTION',len(work))
    for index,item in enumerate(work,1):
        executor.run(name(item),dict(kind='FIT',item=item,meta=item))
        progress.set(name(item),index)
    return 'COMPLETED'
