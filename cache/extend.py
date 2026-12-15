from pathlib import Path
p=Path("study/experiment.py")
s=p.read_text().replace("def predict(z,q,weights,alphas,tip=None,chunk=3072):",'''def gda(s,t):
    """Equal priors, single view, fixed unit coefficient on the visual term."""
    b,c,k,d=s.shape
    assert k>1
    centers=s.mean(2)
    residual=(s-centers[:,:,None,:]).flatten(1,2)
    gram=residual.mT@residual
    diag=gram.diagonal(dim1=1,dim2=2)
    diag.add_(diag.sum(-1,keepdim=True)/(c*k-1))
    w=d*torch.cholesky_solve(centers.mT,torch.linalg.cholesky(gram)).mT
    return w+100*t, -.5*(centers*w).sum(-1,keepdim=True)

def predict(z,q,weights,alphas,tip=None,chunk=3072,bias=None):''')
s=s.replace('logits=w@zz.T','logits=w@zz.T\n            if bias is not None: logits=logits+bias')
s=s.replace('def save(key,w,tip=None):','def save(key,w,tip=None,bias=None):').replace('predict(z,q,w,alphas,tip)','predict(z,q,w,alphas,tip,bias=bias)')
s=s.replace("            if 'tip' in args.heads", """            if 'gda' in args.heads:
                ow,ob=gda(sub,t)
                nw,nb=gda(union[None],t)
                save('gda',torch.cat([ow,nw]),bias=torch.cat([ob,nb]))
            if 'tip' in args.heads""")
p.write_text(s)
