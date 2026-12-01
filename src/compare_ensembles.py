"""Compare regenerated paired readouts and lattice coefficients to the deposited observations."""
import sys
from pathlib import Path
import numpy as np

reference, replay = map(Path, sys.argv[1:])
for name in ("OZ96","OZ96b","HU96","OZ64","OZ128"):
    filename = "source_real_"+name+".npz"
    with np.load(reference/filename, allow_pickle=False) as a, np.load(replay/filename, allow_pickle=False) as b:
        for key in ("N","h","xi","L","sigma","spectrum","Qcut","ws","nreal"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=filename+":"+key)
        if "seed" in a:
            np.testing.assert_equal(a["seed"], b["seed"])
        for key in a:
            if key.startswith(("X","Var1")):
                np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=5e-13,err_msg=filename+":"+key)
        assert int(b["cg_nfail"]) == 0 and np.max(b["true_residuals"]) <= 1e-9
        print(f"{name}: {int(b['nreal'])} pairs reproduced")
