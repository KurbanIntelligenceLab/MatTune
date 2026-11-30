"""Apply MatTune count correction to saved composition--cell proposals."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys

from mattune.crystal.mp20 import CrystalVocab, ELEMENTS
from mattune.crystal.correction import correct, refine, pick

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--target',type=float,required=True)
    parser.add_argument('--ceiling',action='store_true')
    parser.add_argument('--single-only',action='store_true')
    args=parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0: parser.error('Target must be positive and finite.')
    if args.output.exists(): parser.error('Choose a new output path; existing results are not overwritten.')
    opener=gzip.open if args.input.suffix=='.gz' else open
    with opener(args.input,'rt') as stream: pool=json.load(stream)
    rows=pool.get('rows',pool.get('attempt_records'))
    if rows is None: parser.error('Input requires rows or attempt_records.')
    vocab=CrystalVocab(ELEMENTS);counts=Counter();out=[]
    for x in rows:
        y=correct(x,args.target,vocab,stats=counts,ceiling=args.ceiling,single_only=args.single_only)
        out.append(y)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream: json.dump({'target':args.target,'ceiling':args.ceiling,'rows':out},stream)

if __name__=='__main__': main()
