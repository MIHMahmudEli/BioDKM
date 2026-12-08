"""Thin evidence entry point; install the local package first."""
from biodkm.cli import main

if __name__=='__main__':
    raise SystemExit(main(['verify-primary']))
