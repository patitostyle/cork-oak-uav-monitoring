"""Prepare the archived annual and historical feature definitions."""

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from crown_monitoring.io import arguments,load_config,load_cohorts,output_directory,save_table,record_environment
from crown_monitoring.features import prepare_features

def main():
    parser=arguments(__doc__)
    args=parser.parse_args()
    config=load_config(args.config)
    output=output_directory(config,'multitemporal_features')
    _,cohorts=load_cohorts(config)
    for cohort,data in cohorts.items():
        directory=output/cohort
        directory.mkdir()
        save_table(prepare_features(data,config,directory),directory/'predictors.csv')
    record_environment(config,output,'multitemporal_features')
    print(output)

if __name__=="__main__":
    main()
