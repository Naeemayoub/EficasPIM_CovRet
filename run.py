"""Run from raw logs or resume at a named stage. No evaluation fitting."""
import argparse, json, os, sys, subprocess, zipfile
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def prepare():
    import pandas as pd
    from src.conveyor_pm.data_ingestion.ingestion_pipeline import IngestionPipeline
    from src.conveyor_pm.synchronization.synchronization_pipeline import SynchronizationPipeline
    from src.conveyor_pm.preprocessing.preprocessing_pipeline import PreprocessingPipeline
    from src.conveyor_pm.feature_engineering.feature_pipeline import FeaturePipeline
    from src.conveyor_pm.physics_models.reference_split import create_reference_split
    IngestionPipeline(ROOT/'configs/ingestion.yaml',ROOT/'configs/sensors.yaml').run()
    SynchronizationPipeline(ROOT/'configs/synchronization.yaml').run()
    PreprocessingPipeline(ROOT/'configs/preprocessing.yaml').run()
    FeaturePipeline(ROOT/'configs/features.yaml',mode='causal').run()
    f=pd.read_parquet('data/processed/conveyor_features_causal.parquet',columns=['timestamp','segment_id','acquisition_date'])
    split=create_reference_split(f)
    p=Path('data/interim/reference/reference_partitions.parquet');p.parent.mkdir(parents=True,exist_ok=True);split.assignments.to_parquet(p,index=False)
    split.summary.to_csv(p.parent/'summary.csv',index=False)
    # Freeze the original published predictor allowlist. Scenario reference models are refit on original training observations.
    manifest=json.loads(Path('configs/published_predictors.json').read_text())
    p=Path('outputs/reports/physics/integrated/physics_predictor_manifest.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps({'candidate_predictors':manifest['causal_predictors'],'mode':'causal'},indent=2))
def scenarios():
    from src.conveyor_pm.labelling.scenario_pipeline import run
    print(run(ROOT))
def train(protocol,device):
    from src.conveyor_pm.models.training_pipeline import TrainingPipeline
    from src.conveyor_pm.models.deep_learning_pipeline import DeepLearningPipeline
    seeds=[42] if protocol=='published' else [42,123,2026]
    for seed in seeds:
        cfg=yaml.safe_load(Path('configs/models.yaml').read_text());cfg['supervised_learning']['random_seed']=seed
        p=Path(f'configs/models_seed_{seed}.yaml');p.write_text(yaml.safe_dump(cfg,sort_keys=False))
        TrainingPipeline(ROOT,p).run(run_name=f'{protocol}_{seed}')
    cfg=yaml.safe_load(Path('configs/deep_learning.yaml').read_text());cfg['deep_learning']['training']['device']=device
    p=Path('configs/deep_learning_run.yaml');p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    DeepLearningPipeline(ROOT,p).run(seeds=[42,123,2026],sequence_length=60,run_name=protocol,resume=False,evaluate=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['all','prepare','scenarios','train','evaluate'],default='all');p.add_argument('--protocol',choices=['published','equal'],default='equal');p.add_argument('--device',choices=['cpu','mps','cuda','auto'],default='cpu');a=p.parse_args()
    if a.stage in ('all','prepare'):prepare()
    if a.stage in ('all','scenarios'):scenarios()
    if a.stage in ('all','train'):train(a.protocol,a.device)
    if a.stage in ('all','evaluate'):subprocess.run([sys.executable,'evaluation/evaluate.py','--protocol',a.protocol],check=True)
if __name__=='__main__':main()
