"""Single local model, bounded outstanding requests, versioned command admission."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from queue import SimpleQueue

class Mailbox:
    def __init__(self, infer, limit=4):
        self.infer=infer
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.ready=SimpleQueue()
        self.version=0
        self.pending={}
        self.limit=limit

    def request(self,text,expires):
        self.version+=1
        for v,f in list(self.pending.items()):
            if f.cancel():del self.pending[v]
        if len(self.pending)>=self.limit:raise BufferError('Model queue full')
        def run(v):
            start=perf_counter()
            try:answer=self.infer(text)
            except Exception as exc:answer={'error':str(exc)}
            self.ready.put((v,start,perf_counter(),expires,answer))
        self.pending[self.version]=self.pool.submit(run,self.version)
        return self.version

    def poll(self):
        while not self.ready.empty():
            v,start,finish,expires,response=self.ready.get()
            self.pending.pop(v,None)
            state=('stale' if v!=self.version else 'expired' if perf_counter()>expires
                   else 'accepted' if response.get('marker') in tuple('ABCD') else 'invalid')
            yield v,state,start,finish,response

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
