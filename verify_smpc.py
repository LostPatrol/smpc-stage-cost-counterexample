#!/usr/bin/env python3
"""Exact rational certificate against McAllister–Rawlings Conjecture 21.
Only Python standard library is required. No simulation.
"""
from fractions import Fraction as F
from itertools import product

q, P, a = F(4,5), F(4), F(2)
R, umax, vmax = F(2), F(4), F(10)
e = F(1,4)
points = [-e,F(0),e]
prob = [F(1,4),F(1,2),F(1,4)]
W = list(product(points, repeat=2))
assert sum(prob)==1 and sum(p*w for p,w in zip(prob,points))==0
s = sum(p*w*w for p,w in zip(prob,points))
assert s == F(1,32)
kn = P*a/(1+P)
ks = P*a/(1+P*(1+s))
assert (kn,ks)==(F(8,5),F(64,41))
assert P*(1-(a-kn)**2)==q+kn**2 # terminal Lyapunov equality
assert vmax>=umax+kn*F(3) # any feasible input is representable
for name,k in [('MPC',kn),('SMPC',ks)]:
    assert k*R<=umax
    # Check extrema in x and all disturbances for robust invariance.
    worst=max(abs((a-(1+w)*k)*x+d) for x in [-R,R] for w,d in W)
    assert worst<R
    A2 = sum(p*(a-(1+w)*k)**2 for p,w in zip(prob,points))
    assert A2==(a-k)**2+s*k*k and 0<=A2<1
    cost=(q+k*k)*s/(1-A2)
    print(f'{name}: gain={k}, max |x+|={worst}, E[A^2]={A2}, limit={cost} ({float(cost):.12f})')
    if name=='MPC': Jn=cost
    else: Js=cost
assert (Jn,Js)==(F(21,152),F(6801,49160))
assert Js-Jn==F(87,467020)>0
print('Difference =', Js-Jn, float(Js-Jn))
print('Relative difference (%) =',float((Js-Jn)/Jn*100))
print('PASS')
