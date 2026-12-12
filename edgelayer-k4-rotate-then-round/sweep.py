import importlib, numpy as np, sys
sys.argv=['x']
res = {}
for seed in range(3):
    import k4_rotation_qjl_demo as m
    m.rng = np.random.default_rng(seed)
    importlib.reload(m) if False else None
    # rebuild data with this seed
    m.rng = np.random.default_rng(seed)
    m.signs = m.rng.choice([-1.0,1.0], size=m.d); m.R = m.H @ np.diag(m.signs)
    oc = m.rng.choice(m.d, m.n_outlier, replace=False); sc = np.ones(m.d); sc[oc]=m.outlier_scale
    m.K = m.rng.standard_normal((m.n_keys,m.d))*sc + 0.5*sc*(m.rng.random(m.d)-0.5)
    m.Q = m.rng.standard_normal((m.n_q,m.d))*0.3; m.V = m.rng.standard_normal((m.n_keys,m.d))
    m.true_scores = m.Q@m.K.T; m.true_out = m.attn(m.true_scores)
    for b in (2,3,4):
        import io, contextlib
        f=io.StringIO()
        with contextlib.redirect_stdout(f):
            r=[m.report("A",m.Q@m.uniform_per_token(m.K,b).T),
               m.report("B",m.Q@(m.uniform_per_token(m.K@m.R.T,b)@m.R).T),
               m.report("C",m.Q@m.tq_mse(m.K,b).T),
               m.report("D",m.Q@m.tq_mse(m.K,b,True).T),
               m.report("E",m.tq_prod_scores(m.Q,m.K,b))]
        for x in r: res.setdefault((b,x['name']),[]).append((x['slope'],x['attn_err']))
for (b,n),v in sorted(res.items()):
    v=np.array(v); print(f"{b}-bit {n}: slope {v[:,0].mean():.3f}  attn err {100*v[:,1].mean():5.1f}% (±{100*v[:,1].std():.1f})")
