"""Run from RECON root: python -m knight_a.structure_pilot"""
import re
from graphlib import TopologicalSorter
from . import assessment as a
import numpy as np

# Georgia Tech, Interactive Linear Algebra 5.2, objective 2 and definition paragraph.
# Short text spans, in printed order. Retain the source spelling.
spans = ["eigenvalues of a matrix using the characteristic polynomial",
         "characterestic polynomial means computing the determinant"]
aliases = {"eigenvalues":"E", "matrix":"M", "characteristic polynomial":"P",
           "characterestic polynomial":"P","determinant":"D"}
pattern = re.compile("|".join(map(re.escape,sorted(aliases,key=len,reverse=True))))
order, edges = [],set()
for number,span in enumerate(spans,1):
    concepts = [(aliases[m[0]],m.span()) for m in pattern.finditer(span)]
    order.extend(c for c,_ in concepts if c not in order)
    for cue in (" using ", " means computing "):
        if cue in span:
            left,right=span.split(cue)
            parent=pattern.search(right)
            child=pattern.search(left)
            edge=(aliases[parent[0]],aliases[child[0]])
            edges.add(edge)
            print(number,concepts,cue,edge)
baseline=set(zip(order,order[1:]))
graph=TopologicalSorter()
for parent,child in edges:
    graph.add(child,parent)
print("topological order",list(graph.static_order()))
print("mention adjacency",sorted(baseline),"evidence",sorted(edges))
# Contract the explicitly observed intermediate concept into a proposed S4->S5.
projected = (("D","P") in edges and ("P","E") in edges)
mapped = [q for q in a.BANK if "S5" in q["skills"]]
print("existing S5-tagged IDs",[(q["id"],q["item_family"]) for q in mapped])
item=a.BANK.index(mapped[0])
for name,parents in [("independent",{}),("extracted path",{4:(3,)} if projected else {})]:
    prior=a.prior("hyperedge",a.DEFAULT,parents)
    like=a.likelihood(a.DEFAULT)[:,item]
    post=a.posterior_update(prior,like,True)
    print(name,"P(correct)",round(float(prior@like),5),"S4,S5 following correct",np.round((post@a.STATES)[[3,4]],5))
