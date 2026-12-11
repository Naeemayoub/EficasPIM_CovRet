from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.conveyor_pm.labelling.scenario_pipeline import run
if __name__=='__main__':
    print(json.dumps(run(ROOT),indent=2))
