from config import datasetnames
from test.experiment_runner import run_experiment
from test.mlp_params import MLP_PARAMS_RESAMPLED

if __name__ == '__main__':
    run_experiment('mlp', 'bs', datasetnames, n_runs=15,
                   sampler_params=dict(pop_size=30, n_gen=30),
                   clf_params=MLP_PARAMS_RESAMPLED)
