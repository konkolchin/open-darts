import os

import numpy as np

from darts.engines import redirect_darts_output
from model import Model


if __name__ == "__main__":
    redirect_darts_output("run.log")
    n = Model()
    n.init()
    n.set_output()
    n.run(100)
    n.print_timers()
    n.print_stat()
    n.output.store_well_time_data(save_output_files=True)

    xn = np.array(n.physics.engine.X, copy=False)
    nc = n.physics.nc + n.physics.thermal
    nb = n.reservoir.mesh.n_res_blocks

    import matplotlib.pyplot as plt

    plt.figure(num=1, figsize=(12, 8), dpi=100)
    for i in range(3):
        plt.subplot(330 + (i + 1))
        plt.plot(xn[i : nb * nc : nc])
    plt.savefig(os.path.join(n.output_folder, "out.png"))
