<h1 align="center">CUDA Reductions: Sum, Max, Softmax and Layer Norm from Scratch</h1>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/precision-fp32-404040" alt="fp32">
  <img src="https://img.shields.io/badge/GPU-RTX%203060%20Ti%20(Ampere%2C%20CC%208.6)-404040" alt="GPU">
</p>

A reduction boils a whole array down to one value, like a sum or a max, and it's the building block under softmax,
layer norm and attention. This repo builds six reductions in CUDA, one file each and in order, as the warm-up for a
[FlashAttention kernel](https://github.com/amapara27/flash-attention). Every kernel uses the same reduction tree, and
each one changes only what gets combined at each step.

<p align="center">
  <a href="#whats-here">What's here</a> ·
  <a href="#reductions-on-a-gpu">Reductions</a> ·
  <a href="#the-kernels">Kernels</a> ·
  <a href="#what-each-step-showed">Lessons</a> ·
  <a href="#how-its-verified">Verification</a> ·
  <a href="#quick-start">Setup</a> ·
  <a href="#whats-next">Next</a> ·
  <a href="#references">References</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/overview_dark.svg">
    <img width="1000" alt="Left: one halving tree, 8 partial results merging down to 1, with four combine operations: sum keeps 1 float and merges with a + b, max keeps 1 float and merges with max(a, b), softmax keeps (m, s) and merges with m = max(m_a, m_b) and s = s_a·e^(m_a − m) + s_b·e^(m_b − m), and layer norm keeps (n, mean, M2) and merges with M2 = M2_a + M2_b + δ²·n_a·n_b / n. Middle: one block of 128 threads reducing 256 inputs, as bars proportional to the values left: 128, 64 and 32 in shared memory with a __syncthreads() after each step, then 16, 8, 4, 2 and 1 in registers with __shfl_down_sync, 5 steps and no barriers; sum_naive keeps all 8 steps in shared memory with 8 barriers, sum_shuffle uses 3 barriers and then 5 shuffles. Right: tree reductions of sum and max lead to online softmax, a running (m, s) rescaled by e^(m − m_new), which leads to FlashAttention's inner loop, (m, ℓ, O_acc) per K/V tile with S never stored." src="assets/diagrams/overview_light.svg">
  </picture>
</p>

---

## What's here

Each kernel in [`kernels/`](kernels) computes something different, but they all share one shape: every thread builds a
small partial result, and the partials get merged pairwise until one is left. This table lists what each one keeps as
its partial result and how many launches it takes. The input is always 32,768 floats.

| Kernel | Computes | Partial result it merges | Launches × blocks |
|---|---|---|---|
| [`sum_naive`](kernels/sum_naive.cuh) | Sum of each block's 256 inputs | 1 float, with `+` | 1 × 128 blocks of 128 threads¹ |
| [`sum_shuffle`](kernels/sum_shuffle.cuh) | The same, last 5 steps in registers | 1 float, with `+` | 1 × 128 blocks of 128 threads¹ |
| [`max_reduce`](kernels/max_reduce.cuh) | Max of each block's 256 inputs | 1 float, with `max` | 1 × 128 blocks of 128 threads¹ |
| [`softmax_two_pass`](kernels/softmax_two_pass.cuh) | Softmax of the whole array | a max, then a sum, through global memory | 5 launches: 128, 1, 128, 1 and 256 blocks of 128 threads |
| [`softmax_online`](kernels/softmax_online.cuh) | Softmax of the whole array | `(m, s)`: running max and rescaled sum | 1 × 1 block of 1,024 threads |
| [`layer_norm`](kernels/layer_norm.cuh) | `(x − mean) / sqrt(var + 1e-5)` | `(n, mean, M2)`: Welford's state | 1 × 1 block of 1,024 threads |

¹ The sum and max kernels each write one partial per block (128 of them), not a single total. Their shared array is
sized for 128 threads per block, and 32,768 / 256 = 128 blocks covers the input. No runner launches them on their
own; see [How it's verified](#how-its-verified).

## Reductions on a GPU

### What a reduction is

A **reduction** takes many values and combines them into one with an operation like `+` or `max`. On a CPU it's a
loop with one running total. On a GPU, thousands of threads (independent streams of instructions) run at once, so
the work gets split up: each thread combines a couple of values, then pairs of threads combine their results, then
pairs of those, and so on. Every step halves the number of values left, so 256 values take 8 steps to reach 1. That
shape is called a **reduction tree**.

The tree only gives the right answer if the operation doesn't care how you group it. `(a + b) + c` has to equal
`a + (b + c)`, which is called being **associative**. Sum and max are. The trick behind softmax and layer norm below is
finding a partial result for them that is too.

### Where the values live

Threads are grouped into **blocks**, and each block runs on one SM (streaming multiprocessor, one of the GPU's
independent cores; the 3060 Ti has 38). A **kernel launch** runs one function on a whole grid of blocks.

- **Global memory** is the card's main memory. Every block can read and write it, and it's the slowest place to keep
  something.
- **Shared memory** is a small on-chip scratchpad that only the threads of one block can see. The tree's middle
  steps happen here.
- **`__syncthreads()`** is a **barrier**: every thread in the block waits there until all of them arrive. The tree
  needs one after every shared-memory step, so no thread reads a value its neighbor hasn't written yet.
- **Registers** are private to each thread and the fastest storage there is.

There's no barrier across blocks inside a kernel. The only way to be sure every block is done is to end the kernel
and launch another, which is why the two-pass softmax needs five launches.

### Warp shuffles: the last 5 steps

A **warp** is 32 threads that the GPU schedules together, and each thread in it is called a **lane**. Once the tree is
down to 32 values, they can all sit in one warp, one per lane. A **warp shuffle** (`__shfl_down_sync`) lets a lane read
another lane's register directly. `__shfl_down_sync(mask, reg, 16)` hands lane *i* the value from lane *i* + 16, so
`reg += __shfl_down_sync(mask, reg, 16)` does one whole tree step in one instruction.

That gets rid of two costs at once. Values move register to register, so there's no shared memory, and the `_sync`
in the name means the instruction itself waits for the 32 lanes in the mask, so there's no block-wide barrier. 32
values take 5 steps (offsets 16, 8, 4, 2, 1), and all 5 become shuffles.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/tree_reduction_dark.svg">
  <img alt="One block of sum_shuffle reducing 256 inputs, row by row. 256 inputs in global memory; each of the 128 threads adds in[i] and in[i + 128] as it loads them, giving 128 values in shared memory, then __syncthreads(). if (t < 64) sdata[t] += sdata[t + 64] gives 64 values, then __syncthreads(). if (t < 32) sdata[t] += sdata[t + 32] gives 32 values, then __syncthreads(). Then reg = sdata[t]: 32 values left, one warp, one value per lane, and the rest happens in registers: reg += __shfl_down_sync(mask, reg, 16) gives 16 lanes, then offsets 8, 4, 2 and 1 give 8, 4, 2 and 1, and lane 0 holds the block's sum and writes out[blockIdx.x]. Each row is drawn as its lower half + its upper half: slot i of each half adds into slot i of the next row, for every i at once. Totals: 3 barriers + 5 shuffles in sum_shuffle, 8 barriers in sum_naive with no shuffles, and 128 blocks for 32,768 inputs, 1 partial each." src="assets/diagrams/tree_reduction_light.svg">
</picture>

## The kernels

The kernels were built in three phases, one file each in [`kernels/`](kernels). Each row says what it adds over the
one before it, and links to its file.

<table>
  <thead>
    <tr>
      <th>#</th>
      <th>Kernel</th>
      <th>What it adds</th>
      <th align="right">Launches</th>
      <th align="right">Barriers per block²</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="5"><strong>Phase 1: Reduction primitives</strong></td>
    </tr>
    <tr>
      <td>1</td>
      <td><a href="kernels/sum_naive.cuh">Sum, naive</a></td>
      <td>Add 2 inputs on load, then a shared-memory tree down to 1</td>
      <td align="right">1</td>
      <td align="right">8</td>
    </tr>
    <tr>
      <td>2</td>
      <td><a href="kernels/sum_shuffle.cuh">Sum, shuffle</a></td>
      <td>Stop the tree at 32, finish with 5 warp shuffles</td>
      <td align="right">1</td>
      <td align="right">3</td>
    </tr>
    <tr>
      <td>3</td>
      <td><a href="kernels/max_reduce.cuh">Max</a></td>
      <td><code>max</code> in place of <code>+</code></td>
      <td align="right">1</td>
      <td align="right">3</td>
    </tr>
    <tr>
      <td colspan="5"><strong>Phase 2: Softmax</strong></td>
    </tr>
    <tr>
      <td>4</td>
      <td><a href="kernels/softmax_two_pass.cuh">Softmax, two-pass</a></td>
      <td>Max, then sum of exponentials, then normalize, one launch per step</td>
      <td align="right">5</td>
      <td align="right">3</td>
    </tr>
    <tr>
      <td>5</td>
      <td><a href="kernels/softmax_online.cuh">Softmax, online</a></td>
      <td>Running max and sum together, merged as <code>(m, s)</code> pairs</td>
      <td align="right">1</td>
      <td align="right">2</td>
    </tr>
    <tr>
      <td colspan="5"><strong>Phase 3: Layer norm</strong></td>
    </tr>
    <tr>
      <td>6</td>
      <td><a href="kernels/layer_norm.cuh">Layer norm</a></td>
      <td>Welford's running <code>(n, mean, M2)</code>, merged the same way</td>
      <td align="right">1</td>
      <td align="right">2</td>
    </tr>
  </tbody>
</table>

² `__syncthreads()` calls each block makes. For the two-pass softmax it's per reduction kernel (`normalize` has
none). The online softmax and layer norm need one after the warps write their partials to shared memory, and one after
warp 0 writes the final state.

### Phase 1: reduction primitives

**`sum_naive`** gives each of 128 threads two inputs, 128 apart, and adds them as it loads them, so 256 inputs become
128 values in shared memory. Then the tree halves the active threads (`if (tid < i) sdata[tid] += sdata[tid + i]`)
for i = 64, 32, …, 1, with a `__syncthreads()` after every step: 8 barriers in all. Thread 0 writes the block's sum.

**`sum_shuffle`** runs the same tree but stops at 32 values. Those get loaded into registers and finished with 5
`__shfl_down_sync` steps, which leaves 3 barriers. **`max_reduce`** is `sum_shuffle` with `max` in place of `+`.

### Phase 2: softmax

Softmax turns an array into weights that are positive and sum to 1:

$$\mathrm{softmax}(x)_i = \frac{e^{\,x_i - m}}{\sum_j e^{\,x_j - m}}, \qquad m = \max_j x_j$$

Subtracting the max doesn't change the answer, but it keeps every exponent at 0 or below so nothing overflows. The
catch is that you need the max before you can start the sum.

**`softmax_two_pass`** does it the direct way, in five launches:

1. `partial_max`: 128 blocks, each reduces 256 inputs to one max (the same code as `max_reduce`).
2. `full_max`: 1 block reduces the 128 partial maxes to the max.
3. `exp_sum`: 128 blocks write `exp(x − max)` for every element to a global array, and reduce them to 128 partial
   sums.
4. `full_sum`: 1 block reduces the partial sums to the sum.
5. `normalize`: 256 blocks divide the exp array by the sum.

Every intermediate goes to global memory and gets read back by the next launch.

**`softmax_online`** uses online softmax (Milakov & Gimelshein, 2018), the same trick FlashAttention is built on.
Each thread keeps a running max $m$ and a running sum $s$ as it walks its elements. When a new element raises the
max, the sum so far is rescaled to the new max:

$$m_{\text{new}} = \max(m,\ x), \qquad s \leftarrow s \cdot e^{\,m - m_{\text{new}}} + e^{\,x - m_{\text{new}}}$$

Two partial results merge the same way, which makes `(m, s)` associative, so it fits the same tree:

$$m = \max(m_a,\ m_b), \qquad s = s_a\, e^{\,m_a - m} + s_b\, e^{\,m_b - m}$$

The kernel is one block of 1,024 threads. Each thread strides over 32 elements and keeps `(m, s)` in registers. The
pairs merge across each warp with 5 shuffles, then lane 0 of each of the 32 warps writes its pair to shared memory,
and warp 0 merges those with 5 more shuffles. Then a second strided loop writes `exp(x − m) / s`. So the max and the
sum come from **one pass over the input instead of two**, and there's no intermediate exp array, but the input still
gets read a second time to write the output.

<details>
<summary>Worked example: two threads, two elements each</summary>

Inputs `[1, 3 | 5, 2]`: thread A sees `1, 3` and thread B sees `5, 2`.

| | m | rescale factor | s |
|---|---:|---:|---:|
| A after `1` | 1 | — | e⁰ = 1 |
| A after `3` | 3 | e¹⁻³ = 0.1353 | 1 × 0.1353 + e⁰ = 1.1353 |
| B after `5` | 5 | — | e⁰ = 1 |
| B after `2` | 5 | e⁰ = 1 | 1 + e⁻³ = 1.0498 |
| merge A and B | 5 | e³⁻⁵ = 0.1353 for A | 1.1353 × 0.1353 + 1.0498 = **1.2034** |
| all four at once | 5 | — | e⁻⁴ + e⁻² + e⁰ + e⁻³ = **1.2034** |

Same sum, and no thread ever saw the whole array. The outputs are then e^(x − 5) / 1.2034.

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/softmax_two_pass_vs_online_dark.svg">
  <img alt="Side by side. Two-pass softmax, 5 kernel launches: 1 partial_max, 128 blocks, reads in and writes 128 partial maxes to global memory; 2 full_max, 1 block, reads them back and writes 1 float max; 3 exp_sum, 128 blocks, reads in and max and writes the 32,768-float exp(x − max) array and 128 partial sums; 4 full_sum, 1 block, reads the partial sums and writes 1 float sum; 5 normalize, 256 blocks, reads the exp array and sum and writes out. Every write is read back by a later launch. Totals: 5 kernel launches, 5 global arrays besides out (33,026 floats), 2 passes over in. Online softmax, 1 launch of 1 block of 1,024 threads: in, then loop 1 keeps a running (m, s) in registers over 32 elements per thread, then a warp merge with 5 shuffles, then a block merge of 32 warp results via shared memory in warp 0, then loop 2 writes out[i] = exp(in[i] − m) / s, reading in a second time. Totals: 1 kernel launch, 0 global arrays besides out, 2 passes over in." src="assets/diagrams/softmax_two_pass_vs_online_light.svg">
</picture>

### Phase 3: layer norm

Layer norm rescales an array to mean 0 and variance 1. The kernel computes the normalization step of LayerNorm (Ba,
Kiros & Hinton, 2016), without the learned scale and shift (γ and β):

$$y_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + 10^{-5}}}$$

That needs two reductions, the mean $\mu$ and the variance $\sigma^2$. **`layer_norm`** gets both from one pass with
**Welford's algorithm**, which keeps three values per thread: a count $n$, the mean so far, and $M_2$, the sum of
squared distances from that mean. Each new element updates them:

$$n \leftarrow n + 1, \qquad \delta = x - \bar{x}, \qquad \bar{x} \leftarrow \bar{x} + \frac{\delta}{n}, \qquad M_2 \leftarrow M_2 + \delta\,(x - \bar{x})$$

Two partial states merge with the parallel formula from Chan, Golub & LeVeque, where $\delta = \bar{x}_b - \bar{x}_a$:

$$n = n_a + n_b, \qquad \bar{x} = \bar{x}_a + \delta\,\frac{n_b}{n}, \qquad M_2 = M_{2,a} + M_{2,b} + \delta^2\,\frac{n_a\, n_b}{n}$$

The structure is the online softmax's exactly: one block of 1,024 threads, a strided loop over 32 elements per thread,
5 shuffles per warp, 32 warp states through shared memory, 5 more shuffles in warp 0. Then every thread reads the final
state, computes `rsqrtf(M2 / n + 1e-5)` (`rsqrtf` is a fast 1 / √x) and writes `(x − mean) · rsqrt` in a second
strided loop. The variance is $M_2 / n$, the population variance, which is what layer norm uses.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/welford_merge_dark.svg">
  <img alt="Two Welford states merging into one. A = [1, 3] has n_a = 2, mean_a = 2, M2_a = 2. B = [5, 7, 9] has n_b = 3, mean_b = 7, M2_b = 8. The merge: n = n_a + n_b = 2 + 3 = 5; δ = mean_b − mean_a = 7 − 2 = 5; mean = mean_a + δ · n_b / n = 2 + 5 · 3/5 = 5; M2 = M2_a + M2_b + δ² · n_a · n_b / n = 2 + 8 + 25 · 6/5 = 40. The result n = 5, mean = 5, M2 = 40 gives variance M2 / n = 8, the same as computing [1, 3, 5, 7, 9] directly. layer_norm runs this merge 5 times across a warp's lanes with shuffles, then 5 more times in warp 0 over the 32 warps' states." src="assets/diagrams/welford_merge_light.svg">
</picture>

## What each step showed

These come from the code and the math, not from timings; nothing here is benchmarked yet.

- **Stopping the tree at 32 drops 5 of 8 barriers.** `sum_naive` makes 8 `__syncthreads()` calls per block and
  `sum_shuffle` makes 3. The last 5 steps become shuffles, which need neither shared memory nor a barrier.
- **Max is a one-word change.** The tree only needs an associative operation, so swapping `+` for `max` is the whole
  kernel. That idea is what the rest of the repo builds on: find the right partial result, and the tree stays the same.
- **Two-pass softmax pays for its data dependency in launches.** The sum can't start until the max is known, and
  there's no barrier across blocks, so it takes five launches. Every intermediate, 33,026 floats across 5 arrays,
  goes to global memory and comes back.
- **Online softmax needs one, because `(m, s)` merges associatively.** The max and the sum come out of the same pass,
  and the exp array never exists. It still reads the input twice, once for `(m, s)` and once to write the output.
- **One block is part of why one launch works here.** With a single block, `__syncthreads()` is enough to share the
  final `(m, s)` with every thread. Splitting the array across blocks would bring back a cross-block merge, either a
  second launch or a merge in global memory.
- **Layer norm is the same pattern with a three-value state.** Welford's `(n, mean, M2)` merges like `(m, s)` does,
  so the mean and variance come from one pass. It also skips the textbook `E[x²] − E[x]²` formula, which subtracts two
  large, nearly equal numbers and loses precision in fp32 (Chan, Golub & LeVeque cover this).
- **The state is what grows, not the tree.** Sum and max carry 1 value, softmax 2, layer norm 3. FlashAttention
  carries `(m, ℓ, O_acc)`, and rescales its output by the same e^(m − m_new) factor.

## How it's verified

Each runner fills the input with `rand() % 100` (integers 0–99, unseeded, so the same array every run on a given C
library) and checks the GPU result against a plain CPU version, element by element.

- **Softmax, both versions.** [`scripts/two-pass/runner.cu`](scripts/two-pass/runner.cu) and
  [`scripts/online/runner.cu`](scripts/online/runner.cu) compute softmax on the CPU (subtract the max, exponentiate,
  divide by the sum) and fail on the first of the 32,768 outputs with a relative error over 1e-3, printing it.³
- **Layer norm.** [`scripts/layer-norm/runner.cu`](scripts/layer-norm/runner.cu) computes the mean and the population
  variance the two-pass way on the CPU, applies the same 1e-5 epsilon, and fails on the first element where
  `|gpu − ref| / (|ref| + 1e-4)` is over 1e-3. It prints the mean and variance when it passes. It also prints one
  kernel time from CUDA events, which is a single run with no warmup and nothing to compare it against.
- **What doesn't get its own check.** The two-pass runner `#include`s `sum_naive`, `sum_shuffle` and `max_reduce` and
  defines `sum_check` (relative error under 1e-3) and `max_check` (exact equality), but it only launches the softmax
  pipeline, and neither check is called. (The online runner carries copies of both, also unused.) `max_reduce` is the
  same code as `partial_max` and `sum_shuffle` is the same tree as `exp_sum`, so both get exercised through the
  softmax check. `sum_naive` isn't run by anything yet.

³ The check is relative, so it's only as strong as the reference is large. With inputs 0–99 the max is 99, and for
inputs up to about 17 the true output is below float32's smallest normal number (about 1.2e-38); for 0 and 1 it rounds to
exactly 0. Where both sides are 0, the error is 0 / 0 = NaN, which never compares greater than 1e-3, so those
elements pass without really being tested.

## Quick start

```bash
# softmax, two-pass: 5 launches, prints the first output and "Correct!" or the first mismatch
nvcc -O3 -arch=sm_86 scripts/two-pass/runner.cu -o two_pass && ./two_pass

# softmax, online: 1 launch of 1 block
nvcc -O3 -arch=sm_86 scripts/online/runner.cu -o online && ./online

# layer norm: prints one kernel time, then the CPU mean and variance if it matches
nvcc -O3 -arch=sm_86 scripts/layer-norm/runner.cu -o layer_norm && ./layer_norm
```

<details>
<summary>Requirements</summary>

**Requirements:** an NVIDIA GPU and the CUDA toolkit (`nvcc`). `-arch=sm_86` is the 3060 Ti; use your card's
compute capability. The kernels use `__shfl_down_sync`, so they need CUDA 9 or newer.

- **Sizes are fixed.** `SIZE` (32,768) and the block sizes are `#define`s, and the kernels assume powers of two with no
  bounds checks. Changing them means changing the kernel, the runner and the shared-array sizes together.
- **One block for online softmax and layer norm.** Both run as a single block of 1,024 threads, so they use one of
  the card's SMs.

</details>

<details>
<summary>Repository layout</summary>

```
.
├── kernels/                        # one kernel per step
│   ├── sum_naive.cuh               #   1. shared-memory tree down to 1
│   ├── sum_shuffle.cuh             #   2. the same, last 5 steps as warp shuffles
│   ├── max_reduce.cuh              #   3. max in place of +
│   ├── softmax_two_pass.cuh        #   4. five kernels: partial max, max, exp + partial sums, sum, normalize
│   ├── softmax_online.cuh          #   5. one kernel, running (m, s)
│   └── layer_norm.cuh              #   6. one kernel, Welford's (n, mean, M2)
├── scripts/
│   ├── two-pass/runner.cu          # runs the two-pass softmax and checks it on the CPU
│   ├── online/runner.cu            # runs the online softmax and checks it on the CPU
│   └── layer-norm/runner.cu        # runs layer norm, times it once and checks it on the CPU
└── assets/diagrams/                # README diagrams, light and dark (python make_diagrams.py, standard library only)
```

</details>

## What's next

### Into FlashAttention

These kernels feed into [FlashAttention](https://github.com/amapara27/flash-attention). Its inner loop is the online
softmax above with one more value in the state: each query row keeps a running max $m$, a running sum $\ell$ and an
unnormalized output $O_{acc}$, and rescales both $\ell$ and $O_{acc}$ by $e^{\,m - m_{\text{new}}}$ every time a new
tile of keys raises the max. That's what lets it compute attention one tile at a time without ever storing the full
matrix of scores.

### What's left to add

| Change | What it fixes | Status |
|---|---|---|
| **Arbitrary sizes** | Bounds checks and a runtime size, so the kernels aren't limited to hardcoded powers of two | planned |
| **Multi-block online softmax and layer norm** | Both run as one block on one SM; a grid of blocks needs a cross-block merge of `(m, s)` and `(n, mean, M2)` | planned |
| **Benchmarks** | Nothing is timed against a library yet, and the layer-norm timer is a single run with no baseline | planned |

## References

**Reductions and warp shuffles**
- Mark Harris, [*Optimizing Parallel Reduction in CUDA*](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) (NVIDIA)
- NVIDIA Technical Blog, [*Using CUDA Warp-Level Primitives*](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)

**Softmax and layer norm**
- Milakov, Gimelshein. [*Online normalizer calculation for softmax*](https://arxiv.org/abs/1805.02867) (2018)
- Ba, Kiros, Hinton. [*Layer Normalization*](https://arxiv.org/abs/1607.06450) (2016)

**Variance**
- Welford. *Note on a method for calculating corrected sums of squares and products*. Technometrics 4(3), 1962
- Chan, Golub, LeVeque. [*Algorithms for computing the sample variance: analysis and recommendations*](https://www.cs.yale.edu/publications/techreports/tr222.pdf) (Yale technical report 222; published in The American Statistician, 1983)
- Wikipedia, [*Algorithms for calculating variance*](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance): Welford's online algorithm and the parallel merge
