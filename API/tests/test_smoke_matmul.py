"""API smoke: tiny matmul."""
import numpy as np
import tensor_surface as ts

def main():
    tu = ts.boot()
    a = np.eye(64, dtype=np.float32)
    b = np.eye(64, dtype=np.float32)
    c = tu.matmul(a, b)
    assert c.shape == (64, 64)
    assert abs(float(c[0, 0]) - 1.0) < 1e-4
    print("SMOKE_OK", tu.status().get("cuda_available"))
    tu.close()

if __name__ == "__main__":
    main()
