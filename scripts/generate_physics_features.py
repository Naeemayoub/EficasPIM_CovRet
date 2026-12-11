from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.conveyor_pm.physics_models.physics_feature_pipeline import PhysicsFeaturePipeline

if __name__ == '__main__':
    PhysicsFeaturePipeline(ROOT/'configs/physics.yaml').run()
