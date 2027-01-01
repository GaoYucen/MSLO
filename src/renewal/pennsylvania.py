from train_models import *
class Pennsylvania(Front):
 def __init__(self):
    self.name='PA';self.home=Path('transfer63/PA')
    self.dst=Path('renewal/PA')
    data=root/'renewal/PA'
    self.h=int(np.load(data/'step.npy'));self.order=np.load(data/'order.npy')
    self.inv=np.argsort(self.order).astype('u4')
    self.n=len(self.inv);self.N=(self.n+127)//128;self.cap=self.n*24
    self.T,self.V=[np.load(self.home/(s+'.npy')) for s in ['train','valid']]
    assert len(self.T)==200000 and len(self.V)==30000
    self.pool=np.memmap(data/'codes.bin',mode='r',dtype='u1').reshape(640,2,self.N,140)
    self.ids=np.arange(640,dtype='i4')
    self.keys=np.empty((640,self.N,4),'u2')
    A.classes(self.pool.ctypes.data,self.n,640,self.keys.ctypes.data)
    self.q=np.vstack([self.T,self.V])
    self.query=np.ascontiguousarray(self.inv[self.q[:,:2]],'u4')
    self.od=np.ascontiguousarray(self.q[:,:2],'u4')
 def initial(self,width=76):
    x,d=self.training()
    y=np.ascontiguousarray((x[:,:16384,:2,:2].sum(-1)//2).transpose(0,2,1),'i4')
    z=np.ascontiguousarray(y[:8].sum(1).min(0),'i4')
    for mode in (0,1):
       out=np.empty((width-8,2),'i4')
       lib.select_cols(len(z),len(y)-8,len(out),-mode,*args(y[8:],d,z,out))
       g=np.full((width,8),-1,'i4');g[:8,0]=np.arange(8);g[8:,0]=out[:,0]+8
       g[8:,1]=np.where(out[:,0]==out[:,1],-1,out[:,1]+8)
       np.save(self.dst/f'base{mode}.npy',g)
       print('start',mode,len(self.maxbase(mode)),self.sizes(g,np.zeros_like(g))[-1],self.cap,flush=True)
if __name__=='__main__':
 s=Pennsylvania()
 if len(sys.argv)==1:s.initial();run(s)
 freeze(s)
