"""Rebuild manuscript displays and supporting tables from private archives only."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from crown_monitoring.io import arguments,load_config
from crown_monitoring.reporting import generate

def main():
    parser=arguments(__doc__)
    parser.set_defaults(config='configs/reporting.json')
    args=parser.parse_args()
    print(generate(load_config(args.config)))

if __name__=="__main__":
    main()
