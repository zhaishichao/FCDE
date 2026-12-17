from config import datasetnames
from test.experiment_runner import run_experiment
from test.mlp_params import MLP_PARAMS_RESAMPLED

if __name__ == '__main__':
    run_experiment('mlp', 'dg', datasetnames, n_runs=2,
                   sampler_params=dict(pop_size=30, cx_prob=0.8,
                                       mut_prob=0.2, n_gen=100, verbose=False),
                   clf_params=MLP_PARAMS_RESAMPLED)
