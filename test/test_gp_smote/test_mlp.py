import sys

from config import datasetnames
from test.experiment_runner import run_experiment
from test.mlp_params import MLP_PARAMS_RESAMPLED, MLP_PARAMS_ORIGINAL

# 运行时选择版本：'resampled'（过采样，默认）或 'original'（不过采样）
#   python -m test.test_gp_smote.test_mlp             -> resampled
#   python -m test.test_gp_smote.test_mlp original    -> original
MLP_VERSION = sys.argv[1] if len(sys.argv) > 1 else 'resampled'

if MLP_VERSION == 'original':
    _params = MLP_PARAMS_ORIGINAL
    _sampler = 'none'
else:
    _params = MLP_PARAMS_RESAMPLED
    _sampler = 'gp'

if __name__ == '__main__':
    print(f'MLP_VERSION = {MLP_VERSION}  (sampler_type = {_sampler})')
    run_experiment('mlp', _sampler, datasetnames, n_runs=2,
                   sampler_params=dict(pop_size=30, cx_prob=0.8,
                                       mut_prob=0.2, n_gen=100, verbose=False),
                   clf_params=_params)
