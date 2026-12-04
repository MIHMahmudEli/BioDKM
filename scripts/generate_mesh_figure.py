"""Render only the four independently exported Figure 7 panels."""
from pathlib import Path
import argparse

def main():
    from biodkm.mesh_figures import generate
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args();generate(args.root)

if __name__=='__main__':main()
