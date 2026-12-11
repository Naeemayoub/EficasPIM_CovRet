"""Integrate frozen physics outputs; never fit models or impute values."""
from pathlib import Path
import json
import os
import tempfile
import numpy as np
import pandas as pd
import yaml

KEY = ['segment_id', 'timestamp']
META = ['acquisition_date', 'data_available_timestamp', 'reference_partition']
PARTITIONS = {'train', 'calibration', 'evaluation'}


def canonicalize(frame, source, require_availability=True, require_partition=True):
    frame = frame.copy(deep=False)
    required = KEY + ['acquisition_date']
    if require_availability:
        required += ['data_available_timestamp']
    if require_partition:
        required += ['reference_partition']
    if not frame.columns.is_unique or set(required) - set(frame.columns):
        raise ValueError(f'{source}: duplicate or missing columns: {set(required)-set(frame.columns)}')
    for col in ['timestamp', 'data_available_timestamp']:
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], utc=True, errors='raise').astype('datetime64[ns, UTC]')
    for col in ['segment_id', 'acquisition_date', 'reference_partition']:
        if col in frame:
            if frame[col].isna().any():
                raise ValueError(f'{source}: missing {col}')
            frame[col] = frame[col].astype(str)
    frame['acquisition_date'] = pd.to_datetime(frame['acquisition_date'], errors='raise').dt.strftime('%Y-%m-%d')
    if frame[KEY + ['acquisition_date']].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError(f'{source}: missing or duplicate keys')
    if 'data_available_timestamp' in frame:
        if not frame['data_available_timestamp'].eq(frame['timestamp'] + pd.Timedelta(seconds=1)).all():
            raise ValueError(f'{source}: invalid availability timestamp')
    if 'reference_partition' in frame and not set(frame.reference_partition).issubset(PARTITIONS):
        raise ValueError(f'{source}: invalid partition')
    return frame.set_index(KEY, verify_integrity=True)


def align(base, other, source):
    if len(base) != len(other) or not base.index.isin(other.index).all():
        raise ValueError(f'{source}: observation keys differ')
    other = other.reindex(base.index)
    for col in base.columns.intersection(other.columns):
        if col not in META:
            raise ValueError(f'{source}: unexpected column collision: {col}')
        if not base[col].eq(other[col]).fillna(False).all():
            raise ValueError(f'{source}: metadata mismatch: {col}')
    return other.drop(columns=base.columns.intersection(other.columns))


def validate_partitions(frame):
    if set(frame.reference_partition) != PARTITIONS:
        raise ValueError('All three partitions required')
    for group in ['acquisition_date', 'segment_id']:
        if frame.reset_index().groupby(group).reference_partition.nunique().gt(1).any():
            raise ValueError(f'Partition overlap: {group}')
    bounds = frame.groupby('reference_partition').acquisition_date.agg(['min','max'])
    if not (bounds.loc['train','max'] < bounds.loc['calibration','min'] and bounds.loc['calibration','max'] < bounds.loc['evaluation','min']):
        raise ValueError('Nonchronological partitions')


def integrate(features, partitions, residuals, health):
    base = canonicalize(features, 'features', require_partition=False)
    p = canonicalize(partitions, 'partitions', require_availability=False)
    base = pd.concat([base, align(base, p, 'partitions')], axis=1)
    validate_partitions(base)
    provenance = {c:'causal_features' for c in features.columns}
    provenance.update({c:'partition_manifest' for c in partitions.columns if c not in provenance})
    for name, frame in [('residuals',residuals), ('health_index',health)]:
        aligned = align(base, canonicalize(frame,name),name)
        provenance.update({c:name for c in aligned.columns})
        base = pd.concat([base, aligned], axis=1)
    return base.reset_index(), provenance


def build_registry(data, provenance, manifest):
    if manifest.get('mode') != 'causal':
        raise ValueError('Causal predictor manifest required')
    candidates = manifest['candidate_predictors']
    if len(set(candidates)) != len(candidates) or set(candidates)-set(data.columns):
        raise ValueError('Invalid predictor manifest')
    train = data.reference_partition.eq('train')
    rows = []
    hashes = {}
    for col in data.columns:
        source = provenance[col]
        numeric = pd.api.types.is_numeric_dtype(data[col]) or pd.api.types.is_bool_dtype(data[col])
        eligible = col in candidates and source == 'causal_features' and numeric and col not in KEY+META
        reason = 'causal_candidate' if eligible else 'not_in_causal_allowlist'
        if source in ('residuals','health_index'):
            reason = 'frozen_physics_requires_fold_safe_regeneration'
        duplicate = ''
        if numeric:
            values = data[col].to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                raise ValueError(f'Infinite values: {col}')
        if eligible:
            series = data.loc[train,col]
            if series.nunique(dropna=True) <= 1:
                eligible, reason = False, 'training_constant_or_missing'
            else:
                # Exact training-value duplicates only; no evaluation-driven selection.
                import hashlib
                arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
                arr[np.isnan(arr)] = np.nan
                arr[arr == 0] = 0
                digest = hashlib.sha256(arr.tobytes()).hexdigest()
                if digest in hashes:
                    duplicate = hashes[digest]
                    eligible, reason = False, 'training_exact_duplicate'
                else:
                    hashes[digest] = col
        rows.append(dict(column=col, source=source, dtype=str(data[col].dtype),
                         available_rows=int(data[col].notna().sum()),
                         training_available_rows=int(data.loc[train,col].notna().sum()),
                         ml_candidate=eligible, exclusion_reason=reason,
                         training_duplicate_of=duplicate))
    return pd.DataFrame(rows)


def atomic_write(path, writer):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        writer(Path(tmp)); os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


class PhysicsFeaturePipeline:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.root = self.config_path.parent.parent
        self.config = yaml.safe_load(self.config_path.read_text())['physics_feature_integration']

    def run(self):
        cfg = self.config; storage = cfg['storage']
        path = lambda key: self.root / storage[key]
        inputs = [path(k) for k in ['feature_file','partition_file','residual_file','health_file']]
        output = path('output_file'); reports = path('report_directory')
        if output.resolve() in [p.resolve() for p in inputs]:
            raise ValueError('Output would overwrite input')
        frames = []
        for p in inputs:
            print(f'Loading {p}', flush=True)
            frames.append(pd.read_parquet(p))
        data, provenance = integrate(*frames)
        del frames
        if len(data) != cfg['expected_rows']:
            raise ValueError('Unexpected observation count')
        manifest = json.loads(path('predictor_manifest').read_text())
        registry = build_registry(data, provenance, manifest)
        score = 'phys_hi7_rms_calibrated_anomaly_score'
        if score not in data:
            raise ValueError('Primary health score missing')
        evaluation = data.reference_partition.eq('evaluation')
        n = int(data.loc[evaluation,score].notna().sum())
        if n != cfg['expected_evaluation_scores']:
            raise ValueError(f'Unexpected primary evaluation score count: {n}')
        summary = data.groupby('reference_partition').agg(rows=('timestamp','size'), dates=('acquisition_date','nunique'), primary_scored=(score,'count')).reset_index()
        summary['primary_coverage'] = summary.primary_scored / summary.rows
        candidates = registry.loc[registry.ml_candidate,'column'].tolist()
        physics = registry.loc[registry.source.isin(['residuals','health_index']),'column'].tolist()
        result = dict(status='completed', rows=len(data), columns=len(data.columns), ml_candidate_count=len(candidates), frozen_physics_columns=len(physics), evaluation_scored=n, evaluation_coverage=n/int(evaluation.sum()), model_fitting_performed=False, labels_generated=False, final_training_selection_completed=False)
        atomic_write(output, lambda p: data.to_parquet(p,index=False,compression='zstd'))
        atomic_write(reports/'physics_feature_registry.csv',lambda p: registry.to_csv(p,index=False))
        atomic_write(reports/'physics_partition_summary.csv',lambda p: summary.to_csv(p,index=False))
        atomic_write(reports/'physics_predictor_manifest.json',lambda p: p.write_text(json.dumps(dict(mode='causal',candidate_predictors=candidates,candidate_predictor_count=len(candidates),frozen_physics_excluded=physics,final_feature_selection_completed=False,training_partition_required=True,scaling_applied=False),indent=2)))
        atomic_write(reports/'physics_integration_report.json',lambda p: p.write_text(json.dumps(result,indent=2)))
        print(json.dumps(result,indent=2),flush=True)
        return result
