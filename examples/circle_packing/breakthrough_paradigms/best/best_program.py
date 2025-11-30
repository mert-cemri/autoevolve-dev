# EVOLVE-BLOCK-START
import numpy as np
try:
    from scipy.optimize import minimize
    _HAVE_SCIPY=True
except Exception:
    _HAVE_SCIPY=False

def _build_centers(counts, offs, m=0.06, alpha=0.866, jitter=0.0):
    """
    Deterministic near-hex templates with:
      - per-row counts (len=5, sum=26)
      - per-row fractional offsets in units of dx
      - horizontal margin m
      - vertical spacing dy = min((1-2m)/4, alpha*dx) centered in [0,1]
      - optional tiny stagger jitter for symmetry breaking (deterministic)
    """
    R=len(counts); assert R==5 and sum(counts)==26 and len(offs)==R
    kmax=max(counts)
    dx=(1.0-2.0*m)/(kmax-1)
    dy=min((1.0-2.0*m)/4.0, alpha*dx)
    y0=(1.0-4.0*dy)/2.0
    centers=[]
    for r,(k,o) in enumerate(zip(counts,offs)):
        y=y0+r*dy
        x_base=m+o*dx
        # deterministic micro-jitter pattern, bounded to 2% dx
        jscale=min(0.02*dx, abs(jitter)*dx)
        row_j=( (r*37+17)%13 - 6 )/6.0  # in [-1,1] deterministically
        for i in range(k):
            # gentle alternating jitter along x and y
            sgn = -1.0 if (i%2==0) else 1.0
            jx = sgn*jscale*0.5*row_j
            jy = -sgn*jscale*0.25
            x = x_base + i*dx + jx
            yy = y + jy
            centers.append([min(max(x,0.0),1.0), min(max(yy,0.0),1.0)])
    return np.asarray(centers,dtype=float)

def compute_max_radii(C,tol=1e-12,max_iter=1000):
    n=C.shape[0]
    b=np.minimum.reduce([C[:,0],C[:,1],1-C[:,0],1-C[:,1]])
    b=np.maximum(b,0.0); r=b.copy()
    D=np.linalg.norm(C[:,None,:]-C[None,:,:],axis=2)
    for _ in range(max_iter):
        ch=False
        for i in range(n):
            for j in range(i+1,n):
                dij=D[i,j]
                if dij<=0:
                    if r[i]>=r[j]:
                        if r[i]>tol: r[i]=0.0; ch=True
                    else:
                        if r[j]>tol: r[j]=0.0; ch=True
                    continue
                ex=r[i]+r[j]-dij
                if ex>tol:
                    if r[i]>=r[j]:
                        nr=max(0.0,dij-r[j])
                        if nr<r[i]-tol: r[i]=nr; ch=True
                    else:
                        nr=max(0.0,dij-r[i])
                        if nr<r[j]-tol: r[j]=nr; ch=True
        np.minimum(r,b,out=r)
        if not ch: break
    return np.clip(r,0.0,None)

def _slsqp_optimize_from(C0,maxiter=1000,ftol=5e-10):
    n=C0.shape[0]
    r0=0.92*compute_max_radii(C0)
    x0=np.concatenate([C0.ravel(),r0])
    bnds=[(0.0,1.0)]*(2*n)+[(0.0,0.5)]*n
    pairs=[(i,j) for i in range(n) for j in range(i+1,n)]
    def unp(v): return v[:2*n].reshape((n,2)), v[2*n:]
    def obj(v): return -float(np.sum(unp(v)[1]))
    def cons_fun(v):
        C,r=unp(v); x=C[:,0]; y=C[:,1]
        g=np.concatenate([x-r,y-r,1-x-r,1-y-r])
        dx=x[:,None]-x[None,:]; dy=y[:,None]-y[None,:]
        dist=np.sqrt(dx*dx+dy*dy)
        g2=[dist[i,j]-(r[i]+r[j]) for i,j in pairs]
        return np.concatenate([g,np.array(g2,dtype=float)])
    res=minimize(obj,x0,method='SLSQP',bounds=bnds,constraints=[{'type':'ineq','fun':cons_fun}],
                 options={'maxiter':int(maxiter),'ftol':float(ftol),'disp':False})
    v=res.x if res.success and np.all(np.isfinite(res.x)) else x0
    C,R=unp(v); C=np.clip(C,0.0,1.0); R=np.clip(R,0.0,0.5)
    # Final exact repair at fixed centers
    R=compute_max_radii(C)
    return C,R

def _multi_start_opt():
    # Deterministic, diverse templates emphasizing hex staggering and edge relief
    templates=[
        # canonical near-hex
        ([6,5,6,5,4],[0.0,0.5,0.0,0.5,1.0],0.060,0.866,0.004),
        # slightly smaller margin, same alpha
        ([6,5,6,5,4],[0.0,0.5,0.0,0.5,0.5],0.055,0.866,0.006),
        # balanced last row near center
        ([6,5,6,5,4],[0.1,0.6,0.1,0.6,0.1],0.055,0.880,0.005),
        # emphasize vertical compactness
        ([6,5,6,5,4],[0.0,0.5,0.0,0.5,0.0],0.060,0.900,0.004),
        # alternative row counts (6 on top, then fours of 5)
        ([6,5,5,5,5],[0.0,0.5,0.0,0.5,0.0],0.058,0.866,0.006),
        # swap long rows
        ([5,6,5,6,4],[0.5,0.0,0.5,0.0,0.5],0.060,0.870,0.005),
        # tighter margins
        ([6,5,6,5,4],[0.0,0.5,0.2,0.7,0.4],0.050,0.866,0.003),
    ]
    best=None
    for counts,offs,m,alpha,jit in templates:
        C0=_build_centers(counts,offs,m=m,alpha=alpha,jitter=jit)
        if _HAVE_SCIPY:
            try:
                C,R=_slsqp_optimize_from(C0,maxiter=1200,ftol=5e-10)
            except Exception:
                C=C0; R=compute_max_radii(C)
        else:
            C=C0; R=compute_max_radii(C)
        s=float(np.sum(R))
        if (best is None) or (s>best[2]+1e-12):
            best=(C,R,s)
    return best

def construct_packing():
    C,R,s=_multi_start_opt()
    return C,R,s
# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def run_packing():
    """Run the circle packing constructor for n=26"""
    centers, radii, sum_radii = construct_packing()
    return centers, radii, sum_radii


def visualize(centers, radii):
    """
    Visualize the circle packing

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates
        radii: np.array of shape (n) with radius of each circle
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw unit square
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)

    # Draw circles
    for i, (center, radius) in enumerate(zip(centers, radii)):
        circle = Circle(center, radius, alpha=0.5)
        ax.add_patch(circle)
        ax.text(center[0], center[1], str(i), ha="center", va="center")

    plt.title(f"Circle Packing (n={len(centers)}, sum={sum(radii):.6f})")
    plt.show()


if __name__ == "__main__":
    centers, radii, sum_radii = run_packing()
    print(f"Sum of radii: {sum_radii}")
    # AlphaEvolve improved this to 2.635

    # Uncomment to visualize:
    # visualize(centers, radii)