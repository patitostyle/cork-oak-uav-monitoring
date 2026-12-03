"""Extract source/target predictors using a private relative-path scene manifest."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import argparse
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',default='configs/extraction.example.json')
    args=parser.parse_args()
    # Keep GDAL optional for --help and statistical-only environments.
    from crown_monitoring.extraction import run
    print(run(args.manifest))
if __name__=='__main__':
    main()
