from pathlib import Path
import numpy as np
with np.load('runs/vote48/cal.npz') as z:
    n=z['n'];y=np.repeat(z['y'],n);t=np.arange(len(y))-np.repeat(n.cumsum()-n,n)+1
    old=z['old']==y
    print('t,n,old,base25,base39,same,history,potential gain,loss')
    for j in [1,2,3,4,5,6,99]:
        ix=t==j if j<99 else t>=7
        b=z['base39'][:,0]==y
        print(j,ix.sum(),round(old[ix].mean(),4),*(round((z[k][:,0][ix]==y[ix]).mean(),4) for k in ('base25','base39','same','history')),int((ix&b&~old).sum()),int((ix&~b&old).sum()))
