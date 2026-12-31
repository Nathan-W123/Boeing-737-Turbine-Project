"""Rerun every check on the final design and print each margin (0 or more passes).
Run:  python3 check_design.py      needs numpy, scipy and matplotlib"""
import json, os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from engine import *
M = sys.modules['model']
def show(title, g):
    bad = [k for k, v in g.items() if v < -1e-3]
    print(f'\n{title}: {len(g)-len(bad)} of {len(g)} checks pass')
    for k, v in sorted(g.items(), key=lambda a: a[1]): print(f'  {"FAIL" if v < -1e-3 else "pass"}  {k:<22} margin {100*float(v):7.1f}%')
hx = np.array(json.load(open('hpt_best.json'))['x']); J, g, r = M.evaluate(hx, True); show('High-pressure turbine', g)
J, g, r = engine(np.array(json.load(open('eng_best.json'))['x']), hpt_iface(hx), True); show('Whole engine', g)
print(f'\nThrust {r["F"]/4.44822:,.0f} lbf, exhaust {r["EGT"]:.0f} C')
