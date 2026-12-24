import numpy as np
def partition(x,size):
    n=len(x)
    # Recursively split along widest feature range, balanced by block count.
    order=np.arange(n);group=np.empty(n,'u4')
    def split(i,j,g):
        count=(j-i+size-1)//size
        if count==1:
            group[order[i:j]]=g
            return
        z=x[order[i:j]];col=np.ptp(z,axis=0).argmax()
        mid=size*(count//2)
        order[i:j]=order[i:j][np.argpartition(z[:,col],mid)]
        del z
        split(i,i+mid,g);split(i+mid,j,g+count//2)
    assert (n+size-1)//size<2**32
    split(0,n,0)
    return order,group
