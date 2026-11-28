from mattune.common.paths import REVISION_RESULTS, CHECKPOINTS
"""Run the packaged density-conditioned trainer."""
from mattune.train.conditioned import DensityDecoder, load_conditioned, main, cli

if __name__ == "__main__":
    cli()
