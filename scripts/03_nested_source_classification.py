"""Run final nested spatial source validation and all matched information contrasts."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from crown_monitoring.io import arguments,load_config
from crown_monitoring.source_analysis import run

def main():
    args=arguments(__doc__).parse_args()
    print(run(load_config(args.config)))

if __name__=="__main__":
    main()
