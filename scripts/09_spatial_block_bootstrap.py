"""Calculate final conditional spatial intervals from saved predictions."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from crown_monitoring.io import arguments,load_config
from crown_monitoring.spatial_analysis import run,paired_classifier_contrasts

def main():
    parser=arguments(__doc__)
    parser.add_argument('--classifier-contrasts',action='store_true',help='Use the archived additional DT-minus-RF contrast procedure.')
    args=parser.parse_args()
    config=load_config(args.config)
    print(paired_classifier_contrasts(config) if args.classifier_contrasts else run(config))

if __name__=="__main__":
    main()
