from config import datasetnames
from test.experiment_runner import run_experiment
from test.mlp_params import MLP_PARAMS_RESAMPLED

if __name__ == '__main__':
    run_experiment('mlp', 'mtgp', datasetnames, n_runs=15,
                   sampler_params=dict(pop_size=30, n_generations=100,
                                       cx_rate=0.7, mut_rate=0.3,
                                       tournament_k=3, max_depth=4),
                   clf_params=MLP_PARAMS_RESAMPLED)
