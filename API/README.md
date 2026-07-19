# tensor_surface API

Public Python wrapper for **Livewire Tensor Liquid Surface**.

Attribution (required for all uses):

    © 2026 Jeremy Harford & Lilian Harford

## Dev install

From the Tensor Surface project root:

```bat
pip install -e API
```

Ensure the project root is on `PYTHONPATH` (or set `WET_TENSOR_ROOT`), and that `tu_gemm` is installed.

## Quick start

```python
import numpy as np
import tensor_surface as ts

tu = ts.boot()
a = np.random.randn(256, 256).astype(np.float32)
b = np.random.randn(256, 256).astype(np.float32)
c = tu.matmul(a, b)
print(tu.status())
tu.close()
```
