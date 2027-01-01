"""Local free serverless SDK setup for GLM, plus cookbook import on Windows."""
import os,sys,types,inspect
MODEL="accounts/fireworks/models/glm-5p3-flash"
def check():
    if os.environ.get('FIREWORKS_TRAINING_TIER')!='free':raise RuntimeError('This project permits only free-tier Fireworks sessions.')
    if not os.environ.get('FIREWORKS_API_KEY'):raise RuntimeError('Use With-Fireworks.ps1 locally.')
def new_trainer(service,*,rank=8,seed=1):
    check()
    return service.create_lora_training_client(base_model=MODEL,rank=rank,seed=seed,training_tier='free')
def cookbook():
    # Windows lacks the Unix-only resource module imported by the memory logger.
    # Supply only its main-process peak working set, in the Linux unit KiB.
    replace=sys.platform=='win32' and 'resource' not in sys.modules
    if replace:
        import psutil
        mod=types.ModuleType('resource')
        mod.RUSAGE_SELF=0
        def getrusage(who):
            if who!=0:raise NotImplementedError('Only peak memory of this process is supported')
            return types.SimpleNamespace(ru_maxrss=psutil.Process().memory_info().peak_wset//1024)
        mod.getrusage=getrusage
        sys.modules['resource']=mod
    try:
        from training.recipes import rl_loop
        return rl_loop
    finally:
        if replace:sys.modules.pop('resource',None)
if __name__=='__main__':
    check()
    from fireworks.training.sdk.client import FiretitanServiceClient
    assert 'training_tier' in inspect.signature(FiretitanServiceClient.create_lora_training_client).parameters
    print('Fireworks SDK, free tier and local credential loading ready. No job submitted.')
    print('Cookbook import',cookbook().__name__)
