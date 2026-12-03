"""H6 M0: hidden-base recovery probe. For each puzzle, find B such that many targets t = q*B + r with small q,|r|.
Method: pairwise continued-fraction convergents of t_i/t_j -> (q_i,q_j) small with |q_j t_i - q_i t_j| small
-> B ~ round(t_i/q_i); then count targets with |t - round(t/B)*B| <= R and t/B <= Q.  Also pairwise gcd structure."""
import csv, json, sys, math, collections
from fractions import Fraction

def conv(a, b, qmax):
    # convergents p/q of a/b with q<=qmax
    h0,h1,k0,k1=0,1,1,0
    x,y=a,b
    out=[]
    while y:
        c=x//y; x,y=y,x-c*y
        h0,h1=h1,c*h1+h0; k0,k1=k1,c*k1+k0
        if k1>qmax or h1>qmax: break
        out.append((h1,k1))
    return out

def analyze(T, Q=4096, Rfrac=1e-6):
    T=sorted(set(T)); best=(0,None)
    n=len(T)
    cands=collections.Counter()
    for i in range(n):
        for j in range(i+1,n):
            for p,q in conv(T[j],T[i],Q):   # T[j]/T[i] ~ p/q  -> T[i]=q*B+.., T[j]=p*B+..
                if q==0: continue
                e=abs(q*T[j]-p*T[i])
                B=T[i]//q
                if B<1000: continue
                if e <= Rfrac*T[j]*q:  # residue small relative
                    cands[B]+=1
    for B,_ in cands.most_common(30):
        for Bx in (B,):
            R=max(1,int(Bx*1e-3))
            cnt=sum(1 for t in T if t//Bx<=Q and min(t%Bx, Bx-t%Bx)<=R)
            if cnt>best[0]: best=(cnt,Bx)
    return best

def gcdstats(T):
    big=0;n=0
    for i in range(len(T)):
        for j in range(i+1,len(T)):
            n+=1
            if math.gcd(T[i],T[j])>10**4: big+=1
    return big/max(n,1)

if __name__=='__main__':
    path=sys.argv[1]; lim=int(sys.argv[2]) if len(sys.argv)>2 else 10**9
    fam=collections.defaultdict(list)
    for k,r in enumerate(csv.DictReader(open(path))):
        if k>=lim: break
        T=json.loads(r['targets']); f=r.get('family') or 'scored'
        cnt,B=analyze(T)
        g=gcdstats(T)
        fam[f].append((cnt/len(T),g))
        if len(sys.argv)>3: print(r['id'],f,len(T),cnt,B,round(g,3))
    for f,v in fam.items():
        print(f, len(v), 'mean frac covered by best B %.3f'%(sum(a for a,_ in v)/len(v)), 'frac>=0.5: %d'%sum(a>=0.5 for a,_ in v), 'gcd>1e4 pair frac %.3f'%(sum(b for _,b in v)/len(v)))
