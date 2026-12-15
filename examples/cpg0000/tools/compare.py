import pandas as pd, numpy as np, subprocess, io, sys
REPO="/project/cell_paint_mono/2024_Chandrasekaran_NatureMethods"
OUT="/project/cell_paint_mono/downstream_reproduction/cpg0000/original_full/output"
def head(rel):
    return pd.read_csv(io.BytesIO(subprocess.check_output(["git","-C",REPO,"show",f"HEAD:benchmark/output/{rel}"])))
def ours(rel): return pd.read_csv(f"{OUT}/{rel}")
def cmp(rel, keys, nums, flags=()):
    a=head(rel); b=ours(rel)
    print(f"\n### {rel}: published {a.shape}, ours {b.shape}; columns equal: {list(a.columns)==list(b.columns)}")
    if list(a.columns)!=list(b.columns): print("  pub cols", list(a.columns)); print("  our cols", list(b.columns))
    m=a.merge(b,on=keys,how="outer",suffixes=("_pub","_our"),indicator=True)
    print("  rows only in published:", (m._merge=="left_only").sum(), " only ours:", (m._merge=="right_only").sum(), " duplicated keys pub/our:", a.duplicated(keys).sum(), b.duplicated(keys).sum())
    m=m[m._merge=="both"]
    for c in nums:
        if f"{c}_pub" not in m: continue
        x=pd.to_numeric(m[f"{c}_pub"],errors="coerce"); y=pd.to_numeric(m[f"{c}_our"],errors="coerce")
        d=(x-y).abs()
        print(f"  {c}: max |diff| {d.max():.3g}, rows with |diff|>1e-9: {(d>1e-9).sum()} of {len(d)}; exactly equal: {(x==y).sum()}")
    for c in flags:
        if f"{c}_pub" not in m: continue
        print(f"  {c}: agree {(m[f'{c}_pub']==m[f'{c}_our']).sum()} of {len(m)}")
    return m
if __name__=="__main__":
    exec(open(sys.argv[1]).read())
