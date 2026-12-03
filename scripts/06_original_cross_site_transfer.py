"""Apply original private source models, separately from later nested selection."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from crown_monitoring.io import arguments,load_config
from crown_monitoring.transfer_analysis import original_transfer,fixed_source_models

def main():
    parser=arguments(__doc__)
    parser.add_argument('--fit-original-source',action='store_true',help='Explicitly reproduce the original source-model fits; does not evaluate target labels.')
    args=parser.parse_args()
    config=load_config(args.config)
    print(fixed_source_models(config) if args.fit_original_source else original_transfer(config))

if __name__=="__main__":
    main()
