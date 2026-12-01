"""Print fixed-cell descriptive contrast tables from audited JSON; no filtering/averaging of fits."""
import argparse,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
FITS=(41101001,41101002)
C,S,D,W,T,P,L="eat_cow","make_iron_sword","collect_diamond","collect_wood","place_table","make_wood_pickaxe","make_wood_sword"
def gen(kind):
    where=HERE.parent/"complex_structures" if kind=="complex" else HERE
    q=json.loads((where/(kind+"_independent.json")).read_text())
    def cell(part,fit,s,cond,arm,ph="frozen"):
        data=q["panel"]["|".join(map(str,(part,fit,s,cond,arm,ph)))]
        return data["measures"],data["last_graph"]
    def row(t):print(" | ".join(map(str,t)))
    print(kind,q["episodes"],"new native episodes;",q["actions"],"native actions;",q["distinct_map_resets"],"source maps.")
    if kind=="types":
        print("Individual: proposal | initial active edge count raw -> projected | per fit cow hits raw/projected | per fit coverage sum raw/projected")
        for name in ["archive_1","archive_2","archive_3","new_1","new_2","new_3","new_pro_1","new_pro_2","new_pro_3"]:
            part="individual" if name.startswith("archive") else "fresh"
            ledger=q["projections"][name+"_projection.json"]
            vals=[[cell(part,f,0,name,a)[0] for a in ("raw_fixed","projected_fixed")] for f in FITS]
            row((name,f'{ledger["active_raw"]}->{ledger["active_projected"]}',*[f'{a[C]}/{b[C]}' for a,b in vals],*[f'{a["coverage_sum"]}/{b["coverage_sum"]}' for a,b in vals]))
    if kind in ("mean","types"):
        print("Mean projected/raw from the same 3 historical priors: procedure | cow hits/24 in fit-stream order | coverage sums")
        for a in ("raw_fixed","projected_fixed","raw_paired","projected_paired","raw_type_witness"):
            data=[cell("mean",f,s,a,a)[0] for f in FITS for s in range(2)]
            row((a,[u[C] for u in data],[u["coverage_sum"] for u in data]))
    if kind=="closed":
        print("Fresh closed: slot | two fits: cow raw/typed,coverage raw/typed | focal posterior | edge movements (activated,deactivated) | stone->place")
        for name in ["new_1","new_2","new_3","new_pro_1","new_pro_2","new_pro_3"]:
            for f in FITS:
                vals=[cell("closed",f,0,name,a) for a in ("N_paired","type_witness")]
                row((name,f,[m[C] for m,g in vals],[m["coverage_sum"] for m,g in vals],[round(g[S+"->"+C],3) for m,g in vals],
                    [(g["activated_offdiag"],g["deactivated_offdiag"]) for m,g in vals],[round(g["collect_stone->place_stone"],3) for m,g in vals]))
    if kind=="complex":
        print("Complex: scenario | method | final cow hits/24 (four fit-streams) | table hits/24 | coverage sums | final scores sword,diamond,wood->table | acquisition cow candidate,probe,both disputed unmet,paired wood-before-table")
        for name in ["intact","single","double","missing","combined"]:
            for arm in ["N_paired","ES_paired","N_witness"]:
                part="complex_witness" if arm=="N_witness" else "complex"
                vals=[cell(part,f,s,name,arm) for f in FITS for s in range(2)]
                acq=[cell(part,f,s,name,arm,"acquisition")[0] for f in FITS for s in range(2)]
                row((name,arm,[m[C] for m,g in vals],[m[T] for m,g in vals],[m["coverage_sum"] for m,g in vals],
                     [[round(g[a+"->"+b],3) for a,b in [(S,C),(D,C),(W,T)]] for m,g in vals],
                     [sum(m.get(x,0) for m in acq) for x in ("cow_candidate","cow_probe","decisions_both_disputed_unmet","wood_strictly_before_table")]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("mean","types","complex","closed"));gen(p.parse_args().kind)
