"""Run the archived exploratory local/mixed procedure after target inspection."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from crown_monitoring.io import arguments,load_config
from crown_monitoring.transfer_analysis import local_mixed

def main():
    args=arguments(__doc__).parse_args()
    print(local_mixed(load_config(args.config)))

if __name__=="__main__":
    main()
