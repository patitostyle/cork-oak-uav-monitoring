"""Report existing thermal contrasts and their controls; no new experiments."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from crown_monitoring.io import arguments,load_config
from crown_monitoring.reporting import information_report

def main():
    parser=arguments(__doc__)
    parser.set_defaults(config='configs/reporting.json')
    args=parser.parse_args()
    print(information_report(load_config(args.config),'thermal'))

if __name__=="__main__":
    main()
