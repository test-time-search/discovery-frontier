# Erdős Minimum Overlap

The [task configuration](configs/erdos.yaml) selects `upstream_erdos`, the initialization used for the paper experiments.
For each initial root, the search samples 40–99 points and forms a new construction by adding mean-centered random perturbations to a height of 0.5 at each point. [Initialization code](../../openevolve/evolving_gym/single_task_gym.py)
