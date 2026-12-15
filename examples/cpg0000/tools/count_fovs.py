import pandas as pd, glob, os
base="/project/cell_paint_mono/cellprofiler_runs"
for s in ["original","mmse"]:
    for d in ["gene_subset","random_wells"]:
        for c in ["A549","U2OS"]:
            n=0; wells=set(); sites=set(); excl=0; ncells=0
            for p in sorted(glob.glob(f"{base}/{s}/cpg0000/{d}/{c}/*/merged/Image.csv")):
                hdr=pd.read_csv(p,nrows=0).columns
                cols=[x for x in hdr if x in ("Metadata_Plate","Metadata_Well","Metadata_Site","Count_Cells")]
                im=pd.read_csv(p,usecols=cols)
                n+=len(im); ncells+=im.Count_Cells.sum()
                bc=os.path.basename(os.path.dirname(os.path.dirname(p))).split("__")[0]
                wells|=set(zip([bc]*len(im),im.Metadata_Well)); sites|=set(im.Metadata_Site)
                e=im[(bc=="BR00116995")&(((im.Metadata_Well=="I07")&(im.Metadata_Site==3))|((im.Metadata_Well=="C03")&(im.Metadata_Site==7)))]
                excl+=len(e)
            print(s,d,c,"fovs",n,"wells",len(wells),"sites",sorted(sites),"excluded_present",excl,"cells",ncells, "cols",cols)
