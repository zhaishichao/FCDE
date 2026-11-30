from config import datasetnames
from test.experiment_runner import run_experiment

if __name__ == '__main__':
    run_experiment('knn', 'gp_so', datasetnames, n_runs=2, variant='keep_obj2',
                   sampler_params=dict(pop_size=30, cx_prob=0.8,
                                       mut_prob=0.2, n_gen=100, verbose=False,
                                       keep_objective=2))
