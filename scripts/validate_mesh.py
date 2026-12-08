"""Reconcile saved keywords; no model fitting, downloads or historical writes."""
import argparse
from pathlib import Path

def main():
    from biodkm.mesh_audit import reconcile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    reconcile(args.root,args.root/'docs/audits/step10e_mesh')

if __name__=='__main__':main()
