# Binary-scaled sLSTM scan

The experimental scans support rectangular batches of diagonal ParaSLSTM.
The PyTorch versions accept FP32 and FP64. The Triton version requires CUDA
and FP32. They replace the forward linear solve and its backward adjoint.
The default backend, cell equations and Picard initializer are unchanged.
Existing CUDA kernels may still be used by the initializer and the cell VJP.

```python
from pararnn import NewtonConfig, ParaSLSTMBlock

cfg = NewtonConfig(
    scan_backend="scaled_element_triton", max_iters=3, picard_iters=3,
    picard_adapt=False, residual_atol=None,
)
block = ParaSLSTMBlock(128, mix="diag", recurrence="sigmoid", config=cfg).cuda()
```

The scan solves `delta[t] = J[t] @ delta[t-1] + r[t]`. It composes adjacent
affine maps in parallel, solves the odd endpoints recursively, and fills the
even endpoints using the preceding solution. The reverse scan uses the same
algorithm on shifted transposed Jacobians in reverse time order.

- `scaled` stores one exponent for each matrix and another for its vector.
  With `[B,T,4,4,H]` Jacobians the two int32 tensors have shapes
  `[B,T,1,1,H]` and `[B,T,1,H]`. The exponent comes from `frexp(max(abs(x)))`
  over the state slots. A large spread within a matrix can silently zero a
  smaller direction. At length 512 with `diag(2,1,1,1)` and an impulse on
  the second coordinate, the final value in FP32 can be zero instead of one.
- `scaled_element` stores an int32 exponent per entry of both tensors.
  Use this path to check large differences in magnitude. It uses more memory.
  Each scalar product adds exponents and multiplies signed mantissas. Before
  reducing the four terms and any offset, shift them to the largest exponent
  among nonzero terms. Split the sum again with `frexp`.
- `scaled_element_triton` keeps the same 20 independent exponents per map.
  It splits the 16 Jacobian and 4 offset entries in registers on load.
  Each tree level uses one kernel to compose maps and one to recover the
  solution. The reverse pass reads shifted, transposed entries in place.
  With native coordinates and analytic Jacobians the forward step writes
  predictions and Jacobians together. The reverse step only writes Jacobians.

## Storage and accuracy

The CUDA scan stores no exponent arrays for the input leaves. Internal maps
use FP32 mantissas and int16 exponents for spans of up to 64 leaves, then
int32 exponents. Exponent arithmetic and intermediate solution exponents
use int32. A nonzero finite FP32 leaf has a binary exponent in [-148, 128].
Each internal node adds two exponents and renormalizes a sum of at most
five aligned terms. The shift is bounded by [-148, 3] for a nonzero sum.
A conservative absolute bound for a span of 64 is `148 * (2 * 64 - 1) = 18796`.
For longer spans this bound can exceed int16.

At B=256, T=160, H=128 the internal levels contain 80, 40, 20, 10, 5, 2
and 1 maps per sequence and channel. Their exponents occupy 198.75 MiB
and their mantissas 395 MiB in total. These counts exclude input tensors,
temporary solution vectors and any copies needed for noncontiguous inputs.

Exponents are temporary device tensors. Only the final correction or adjoint
is reconstructed with `ldexp`. All variants round the mantissas,
can lose precision under cancellation, require finite inputs and can overflow
when the actual result exceeds the output dtype. Newton damping is unchanged.

Run the CUDA controls with
`PYTHONPATH=src python -m pytest -q tests/numerics/test_scaled_scan.py`.
The expanding-cell stress case deliberately disables the recurrent weight cap.

## Register-resident solver

Select `scan_backend="scaled_register"` for rectangular CUDA FP32 inputs,
`mix="diag"`, native coordinates, analytic Jacobians, and either recurrence.
Keep `residual_atol=None` to run three fixed Newton steps in one launch.
Picard initialization, the input projection, and the final residual check
remain separate. The default backend is unchanged.

Each lane walks time sequentially for one sample and channel. It applies
the current Jacobian directly to a four-entry correction using a separate
binary exponent per entry. It never constructs a matrix prefix product.
At token t, step k uses its previous input state and correction, plus the
current output of step k-1. This lets up to three steps advance together
without storing intermediate trajectories. Larger fixed iteration counts
are grouped into launches of at most three steps. Early stopping runs one
step per launch to preserve the residual check before each update.

One reverse kernel walks the final trajectory backward. It evaluates each
Jacobian at the final solution and applies its transpose once. The same
kernel writes gate gradients, per-sample recurrent gradients and the initial
state gradient. The reduction across samples and linear projection gradients
are separate. Neither direction allocates a Jacobian tensor or chunk matrix.
The parallelism comes from batch and channel width. Long sequences with small
batches may expose the sequential dependency. State outputs, gate gradients
and their reductions still need to fit in FP32.

## Parallelism over batch, channel and time

Use `scan_backend="scaled_parallel"` with the same restrictions as
`scaled_register`. One Triton program owns a sample and channel. Each
time window is scanned in parallel by doubling the span on every pass.
The window is selected by `scaled_window` (32, 64, 128 or 256). Short
sequences use a smaller power-of-two tile with at least 32 positions.

Every lane retains a 4x4 map and a four-component correction. Each
component has its own mantissa and exponent. The correction of the
last token seeds the next tile. No Jacobian buffer is allocated.
Each Newton iteration launches one kernel and reads the previous
iteration's states. The adjoint scans transposed maps from right to
left and computes gate gradients in the same kernel.
