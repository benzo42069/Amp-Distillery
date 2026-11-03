//! Causal, dilated 1-D convolution with a pre-allocated ring buffer.
//!
//! This is the one stateful primitive in the WaveNet forward pass. Weight layout
//! matches NAM's `export_weights` (PyTorch `Conv1d`): `[out_ch][in_ch][kernel]`
//! row-major, followed by an optional `[out_ch]` bias.
//!
//! A 1x1 convolution (`kernel = 1`, `dilation = 1`) degenerates to a per-sample
//! matrix multiply; the same type is reused for the rechannel / input-mixer /
//! 1x1 / head-rechannel layers.
//!
//! Two equivalent entry points share one streaming history (the ring): the
//! per-sample [`Conv1d::process_sample`], and the block [`Conv1d::process_block`],
//! which stages `[history ++ block]` into a contiguous planar scratch so the hot
//! loop runs sample-inner over a stationary weight row (cache-friendly, and the
//! compiler can autovectorize it). The block path is the lever behind
//! `WaveNet::process_buffer`.

/// Largest block the planar kernel processes in one call; `process_buffer` chunks
/// longer inputs to this. Scratch is sized to it up front (off the audio thread).
pub(super) const MAX_BLOCK: usize = 1024;

/// A dilated causal convolution that processes one sample at a time, keeping the
/// receptive-field history in a pre-allocated ring buffer (no allocation on the
/// audio thread).
#[derive(Debug, Clone)]
pub(super) struct Conv1d {
    block_kernel: BlockKernel,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    dilation: usize,
    /// `out_ch / groups`.
    out_per_group: usize,
    /// `in_ch / groups`.
    in_per_group: usize,
    /// `[out_ch][in_ch][kernel]`, row-major.
    weights: Vec<f32>,
    bias: Option<Vec<f32>>,
    /// Planar ring: `in_ch` rows of the most recent `ring_len` values.
    ring: Vec<f32>,
    ring_len: usize,
    /// Index of the column written most recently.
    pos: usize,
    /// Planar `[in_ch][hist_len + MAX_BLOCK]` staging for the block path, where
    /// `hist_len = ring_len - 1`. Pre-allocated; the inner loop reads it contiguously
    /// over time. `staged_stride` is the per-channel row length.
    staged: Vec<f32>,
    staged_stride: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKernel {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}
impl BlockKernel {
    fn prepare() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return Self::from_support(std::is_x86_feature_detected!("avx2"));
        }
        #[cfg(not(target_arch = "x86_64"))]
        Self::Portable
    }
    #[cfg(target_arch = "x86_64")]
    fn from_support(supported: bool) -> Self {
        if supported {
            Self::Avx2
        } else {
            Self::Portable
        }
    }
}

impl Conv1d {
    fn kernel_for_block(&self, n: usize) -> BlockKernel {
        if n < 64 || (self.kernel == 1 && self.in_per_group > 1) {
            BlockKernel::Portable
        } else {
            self.block_kernel
        }
    }

    /// Dense (ungrouped) convolution — `groups = 1`.
    pub(super) fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        dilation: usize,
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        Self::new_grouped(in_ch, out_ch, kernel, dilation, 1, weights, bias)
    }

    /// Grouped convolution. Weights are **compact** (no off-block zeros), laid out in
    /// NAMCore order: group-major, then out-per-group, then in-per-group, then tap —
    /// i.e. `idx(g,i,j,k) = (((g*out_per_group + i)*in_per_group) + j)*kernel + k`.
    /// `groups = 1` reduces this to the dense `[out][in][kernel]` layout exactly.
    pub(super) fn new_grouped(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        dilation: usize,
        groups: usize,
        weights: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert!(groups >= 1, "conv groups must be >= 1");
        assert_eq!(in_ch % groups, 0, "in_ch must be divisible by groups");
        assert_eq!(out_ch % groups, 0, "out_ch must be divisible by groups");
        assert_eq!(
            weights.len(),
            out_ch * in_ch * kernel / groups,
            "grouped conv weight count"
        );
        if let Some(b) = &bias {
            assert_eq!(b.len(), out_ch, "conv bias count");
        }
        let ring_len = (kernel - 1) * dilation + 1;
        let staged_stride = (ring_len - 1) + MAX_BLOCK;
        Self {
            block_kernel: BlockKernel::prepare(),
            in_ch,
            out_ch,
            kernel,
            dilation,
            out_per_group: out_ch / groups,
            in_per_group: in_ch / groups,
            weights,
            bias,
            ring: vec![0.0; in_ch * ring_len],
            ring_len,
            pos: ring_len - 1,
            staged: vec![0.0; in_ch * staged_stride],
            staged_stride,
        }
    }

    // Geometry accessors consumed by the post-stack head (`head.rs`).
    pub(super) fn out_ch(&self) -> usize {
        self.out_ch
    }

    pub(super) fn in_ch(&self) -> usize {
        self.in_ch
    }

    #[cfg(test)]
    pub(super) fn kernel(&self) -> usize {
        self.kernel
    }

    /// Push one input column (`in_ch` values) and write the convolution result
    /// (`out_ch` values) into `out`.
    pub(super) fn process_sample(&mut self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_ch);
        debug_assert_eq!(out.len(), self.out_ch);

        // Advance and store the newest column.
        self.pos = (self.pos + 1) % self.ring_len;
        for (j, value) in input.iter().copied().enumerate() {
            self.ring[j * self.ring_len + self.pos] = value;
        }

        let opg = self.out_per_group;
        let ipg = self.in_per_group;
        for o in 0..self.out_ch {
            let mut acc = self.bias.as_ref().map_or(0.0, |b| b[o]);
            // `in_base` = first input channel of this output's group; `wo` = start of
            // output o's rows in the compact buffer (same offset the block path uses).
            let g = o / opg;
            let in_base = g * ipg;
            let wo = o * ipg * self.kernel;
            for k in 0..self.kernel {
                let back = (self.kernel - 1 - k) * self.dilation;
                let col = (self.pos + self.ring_len - back) % self.ring_len;
                for jl in 0..ipg {
                    // jl is the local (in-group) input index; jl*kernel+k walks taps.
                    acc += self.weights[wo + jl * self.kernel + k]
                        * self.ring[(in_base + jl) * self.ring_len + col];
                }
            }
            out[o] = acc;
        }
    }

    /// Process `n` input columns at once, in **planar** layout: `block_in` is
    /// `in_ch * n` laid out `[channel * n + t]`, and `block_out` is `out_ch * n` the
    /// same way. Bit-for-bit equivalent to `n` calls of [`Self::process_sample`] and
    /// leaves the streaming history in the identical state, so the two entry points
    /// are freely interchangeable across calls.
    ///
    /// `n` must be `<= MAX_BLOCK`; callers chunk longer runs. Allocation-free.
    pub(super) fn process_block(&mut self, block_in: &[f32], block_out: &mut [f32], n: usize) {
        debug_assert!(n <= MAX_BLOCK);
        debug_assert_eq!(block_in.len(), self.in_ch * n);
        debug_assert_eq!(block_out.len(), self.out_ch * n);
        if n == 0 {
            return;
        }

        let hist_len = self.ring_len - 1;
        let s = self.staged_stride;

        // Stage the history tail (chronological: oldest at time 0, newest at
        // hist_len-1) followed by this block, one contiguous row per input channel.
        for j in 0..self.in_ch {
            let row = j * s;
            // Only two contiguous copies, even for a large dilation. The oldest
            // of ring_len-1 preceding values is two slots after the latest value.
            let first = (self.pos + 2) % self.ring_len;
            let tail = hist_len.min(self.ring_len - first);
            let ring = &self.ring[j * self.ring_len..(j + 1) * self.ring_len];
            self.staged[row..row + tail].copy_from_slice(&ring[first..first + tail]);
            self.staged[row + tail..row + hist_len].copy_from_slice(&ring[..hist_len - tail]);
            let src = &block_in[j * n..j * n + n];
            self.staged[row + hist_len..row + hist_len + n].copy_from_slice(src);
        }

        // Paired Windows measurements favor the portable loop for short blocks
        // and 1x1 reductions with multiple input channels.
        match self.kernel_for_block(n) {
            BlockKernel::Portable => self.compute_portable(block_out, n),
            #[cfg(target_arch = "x86_64")]
            BlockKernel::Avx2 => {
                // SAFETY: private immutable capability established once by CPU/OS
                // feature detection during construction. The geometry gate above
                // can only demote this capability to the portable path.
                unsafe {
                    self.compute_avx2(block_out, n);
                }
            }
        }

        // Advance the ring by pushing every block column (state update only, so a
        // later `process_sample`/`process_block` continues seamlessly).
        // Only the final ring_len input values survive when n exceeds the ring.
        // Preserve the same write position for interchangeable sample/block calls.
        let keep = n.min(self.ring_len);
        let skip = n - keep;
        let first = (self.pos + 1 + skip) % self.ring_len;
        let tail = keep.min(self.ring_len - first);
        for j in 0..self.in_ch {
            let src = &block_in[j * n + skip..(j + 1) * n];
            let ring = &mut self.ring[j * self.ring_len..(j + 1) * self.ring_len];
            ring[first..first + tail].copy_from_slice(&src[..tail]);
            ring[..keep - tail].copy_from_slice(&src[tail..]);
        }
        self.pos = (self.pos + n) % self.ring_len;
    }

    fn compute_portable(&self, block_out: &mut [f32], n: usize) {
        let hist_len = self.ring_len - 1;
        let s = self.staged_stride;
        // Compute. Weight-stationary: for each (out channel, tap, in channel) the
        // inner loop streams contiguously over time in both `staged` and `block_out`.
        for o in 0..self.out_ch {
            let b = self.bias.as_ref().map_or(0.0, |bias| bias[o]);
            block_out[o * n..o * n + n].fill(b);
        }
        let opg = self.out_per_group;
        let ipg = self.in_per_group;
        for o in 0..self.out_ch {
            let g = o / opg;
            let in_base = g * ipg;
            let wo = o * ipg * self.kernel; // compact: rows are opg-by-ipg per group, contiguous in o
            let out = &mut block_out[o * n..o * n + n];
            for k in 0..self.kernel {
                let back = (self.kernel - 1 - k) * self.dilation;
                for jl in 0..ipg {
                    let w = self.weights[wo + jl * self.kernel + k];
                    // staged time for output t is `hist_len + t`; tap k reads `- back`.
                    let base = (in_base + jl) * s + hist_len - back;
                    let src = &self.staged[base..base + n];
                    for t in 0..n {
                        out[t] += w * src[t];
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn compute_avx2(&self, block_out: &mut [f32], n: usize) {
        use std::arch::x86_64::*;
        let hist_len = self.ring_len - 1;
        let s = self.staged_stride;
        // Compute. Weight-stationary: for each (out channel, tap, in channel) the
        // inner loop streams contiguously over time in both `staged` and `block_out`.
        for o in 0..self.out_ch {
            let b = self.bias.as_ref().map_or(0.0, |bias| bias[o]);
            block_out[o * n..o * n + n].fill(b);
        }
        let opg = self.out_per_group;
        let ipg = self.in_per_group;
        for o in 0..self.out_ch {
            let g = o / opg;
            let in_base = g * ipg;
            let wo = o * ipg * self.kernel; // compact: rows are opg-by-ipg per group, contiguous in o
            let out = &mut block_out[o * n..o * n + n];
            for k in 0..self.kernel {
                let back = (self.kernel - 1 - k) * self.dilation;
                for jl in 0..ipg {
                    let w = self.weights[wo + jl * self.kernel + k];
                    // staged time for output t is `hist_len + t`; tap k reads `- back`.
                    let base = (in_base + jl) * s + hist_len - back;
                    let src = &self.staged[base..base + n];
                    let vector_end = n & !7;
                    let mut t = 0;
                    let weight = _mm256_set1_ps(w);
                    while t < vector_end {
                        // Eight independent time outputs; no horizontal reduction.
                        // Each lane retains exactly the existing k-then-j order.
                        unsafe {
                            let x = _mm256_loadu_ps(src.as_ptr().add(t));
                            let y = _mm256_loadu_ps(out.as_ptr().add(t));
                            let product = _mm256_mul_ps(weight, x);
                            let sum = _mm256_add_ps(y, product);
                            _mm256_storeu_ps(out.as_mut_ptr().add(t), sum);
                        }
                        t += 8;
                    }
                    for t in vector_end..n {
                        out[t] += w * src[t];
                    }
                }
            }
        }
    }

    /// Clear the history to silence.
    pub(super) fn reset(&mut self) {
        self.ring.iter_mut().for_each(|x| *x = 0.0);
        self.pos = self.ring_len - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_threshold_only_demotes_detected_capability() {
        for (ic, oc, k) in [(1, 16, 1), (16, 1, 1), (8, 8, 3)] {
            let mut conv = Conv1d::new(ic, oc, k, 1, vec![0.125; ic * oc * k], None);
            assert_eq!(conv.kernel_for_block(63), BlockKernel::Portable);
            if conv.force_avx2() {
                #[cfg(target_arch = "x86_64")]
                assert_eq!(
                    conv.kernel_for_block(64),
                    if k == 1 && ic > 1 {
                        BlockKernel::Portable
                    } else {
                        BlockKernel::Avx2
                    }
                );
            }
            conv.simulate_unsupported();
            assert_eq!(conv.kernel_for_block(64), BlockKernel::Portable);
            assert_eq!(conv.kernel_for_block(MAX_BLOCK), BlockKernel::Portable);
        }
    }

    #[test]
    fn runtime_dispatch_matches_portable_bits_and_history() {
        for (ic, oc, k, d, groups) in [(1, 1, 1, 1, 1), (3, 5, 3, 7, 1), (4, 8, 3, 17, 4)] {
            let weights = (0..ic * oc * k / groups)
                .map(|i| ((i * 17 % 31) as f32 - 15.0) / 32.0)
                .collect();
            let mut portable =
                Conv1d::new_grouped(ic, oc, k, d, groups, weights, Some(vec![0.125; oc]));
            let mut dispatched = portable.clone();
            portable.force_portable();
            for round in 0..3 {
                if round == 1 {
                    portable.reset();
                    dispatched.reset();
                }
                for n in (0..=65).chain([127, 128, 239, 441, 1023, 1024]) {
                    let input: Vec<_> = (0..ic * n)
                        .map(|i| ((i * 13 % 67) as f32 - 33.0) / 64.0)
                        .collect();
                    let mut expected = vec![0.0; oc * n];
                    let mut actual = expected.clone();
                    portable.process_block(&input, &mut expected, n);
                    dispatched.process_block(&input, &mut actual, n);
                    assert_eq!(
                        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(portable.state_bits(), dispatched.state_bits());
                    let column = vec![0.375; ic];
                    let mut a = vec![0.0; oc];
                    let mut b = a.clone();
                    portable.process_sample(&column, &mut a);
                    dispatched.process_sample(&column, &mut b);
                    assert_eq!(
                        a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(portable.state_bits(), dispatched.state_bits());
                }
            }
            dispatched.simulate_unsupported();
            assert!(!dispatched.selected_avx2());
            let input = vec![0.25; ic * 15];
            let mut a = vec![0.0; oc * 15];
            let mut b = a.clone();
            portable.process_block(&input, &mut a, 15);
            dispatched.process_block(&input, &mut b, 15);
            assert_eq!(a, b);
            assert_eq!(portable.state_bits(), dispatched.state_bits());
        }
    }

    /// Independent unbounded-history oracle: no circular indexing or staging.
    /// Covers the product's small host blocks and transitions between both APIs.
    #[test]
    fn mixed_calls_match_naive_causal_history_across_groups_and_wraps() {
        let mut seed = 0x061d_1532_u32;
        let mut value = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 0.3
        };
        for (input, output, groups) in [(1, 1, 1), (3, 3, 1), (4, 8, 1), (6, 9, 3), (4, 8, 4)] {
            for (kernel, dilation) in [(1, 1), (2, 17), (3, 101), (6, 239), (15, 13)] {
                let weights: Vec<_> = (0..input * output * kernel / groups)
                    .map(|_| value())
                    .collect();
                let bias: Vec<_> = (0..output).map(|_| value()).collect();
                let mut conv = Conv1d::new_grouped(
                    input,
                    output,
                    kernel,
                    dilation,
                    groups,
                    weights.clone(),
                    Some(bias.clone()),
                );
                let mut history: Vec<Vec<f32>> = Vec::new();
                for round in 0..6 {
                    if round == 3 {
                        conv.reset();
                        history.clear();
                    }
                    for (case, n) in [0, 1, 13, 128, 3, 1024, 127, 239, 512, 1]
                        .into_iter()
                        .enumerate()
                    {
                        let block: Vec<_> = (0..input * n).map(|_| value()).collect();
                        let mut actual = vec![0.0; output * n];
                        if case == 9 {
                            conv.process_sample(&block, &mut actual);
                        } else {
                            conv.process_block(&block, &mut actual, n);
                        }
                        for t in 0..n {
                            history.push((0..input).map(|j| block[j * n + t]).collect());
                            let time = history.len() - 1;
                            for o in 0..output {
                                let ipg = input / groups;
                                let in_base = (o / (output / groups)) * ipg;
                                let mut expected = bias[o];
                                for k in 0..kernel {
                                    let back = (kernel - 1 - k) * dilation;
                                    for jl in 0..ipg {
                                        let x = time
                                            .checked_sub(back)
                                            .map_or(0.0, |at| history[at][in_base + jl]);
                                        expected += weights[o * ipg * kernel + jl * kernel + k] * x;
                                    }
                                }
                                assert_eq!(
                                    actual[o * n + t].to_bits(),
                                    expected.to_bits(),
                                    "shape {input}/{output}/{groups}/{kernel}/{dilation}, round {round}, block {n}, frame {t}, lane {o}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn run(conv: &mut Conv1d, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        let mut out = vec![0.0; conv.out_ch()];
        xs.iter()
            .map(|x| {
                conv.process_sample(x, &mut out);
                out.clone()
            })
            .collect()
    }

    /// Expected values taken verbatim from NeuralAmpModelerCore's
    /// `tools/test/test_conv1d.cpp` (MIT) — an oracle independent of our numpy
    /// fixture generator.
    #[test]
    fn matches_namcore_conv1d_vectors() {
        // test_process_basic: weights {1,2}, input [1,2,3,4] -> [2,5,8,11].
        let mut basic = Conv1d::new(1, 1, 2, 1, vec![1.0, 2.0], None);
        assert_eq!(
            run(&mut basic, &[&[1.0], &[2.0], &[3.0], &[4.0]]),
            vec![vec![2.0], vec![5.0], vec![8.0], vec![11.0]]
        );

        // test_process_with_bias: weights {1,0}, bias 5, input [2,3] -> [5,7].
        let mut biased = Conv1d::new(1, 1, 2, 1, vec![1.0, 0.0], Some(vec![5.0]));
        assert_eq!(
            run(&mut biased, &[&[2.0], &[3.0]]),
            vec![vec![5.0], vec![7.0]]
        );

        // test_process_dilation: weights {1,2}, dilation 2, [1,2,3,4] -> [2,4,7,10].
        let mut dil = Conv1d::new(1, 1, 2, 2, vec![1.0, 2.0], None);
        assert_eq!(
            run(&mut dil, &[&[1.0], &[2.0], &[3.0], &[4.0]]),
            vec![vec![2.0], vec![4.0], vec![7.0], vec![10.0]]
        );
    }

    #[test]
    fn kernel2_dilation1_single_channel() {
        // out[t] = a*x[t-1] + b*x[t] + c, history starts at silence.
        // weights [out][in][k] = [a (oldest tap), b (current tap)].
        let mut conv = Conv1d::new(1, 1, 2, 1, vec![0.5, 2.0], Some(vec![0.1]));
        let got = run(&mut conv, &[&[1.0], &[2.0], &[3.0]]);
        assert_eq!(got, vec![vec![2.1], vec![4.6], vec![7.1]]);
    }

    #[test]
    fn kernel2_dilation2_skips_a_sample() {
        // out[t] = 0.5*x[t-2] + 2*x[t], no bias.
        let mut conv = Conv1d::new(1, 1, 2, 2, vec![0.5, 2.0], None);
        let got = run(&mut conv, &[&[1.0], &[2.0], &[3.0], &[4.0]]);
        assert_eq!(got, vec![vec![2.0], vec![4.0], vec![6.5], vec![9.0]]);
    }

    #[test]
    fn one_by_one_is_a_matmul() {
        // kernel=1, dilation=1: out[o] = sum_j W[o][j]*x[j] + bias[o].
        // W (2x2) = [[1,2],[3,4]], bias=[10,20].
        let mut conv = Conv1d::new(2, 2, 1, 1, vec![1.0, 2.0, 3.0, 4.0], Some(vec![10.0, 20.0]));
        let got = run(&mut conv, &[&[1.0, 1.0], &[2.0, 0.0]]);
        // x=[1,1]: [1+2+10, 3+4+20] = [13,27]; x=[2,0]: [2+10, 6+20]=[12,26]
        assert_eq!(got, vec![vec![13.0, 27.0], vec![12.0, 26.0]]);
    }

    /// Independent naive causal convolution oracle (single channel).
    fn naive(xs: &[f32], w: &[f32], dilation: usize) -> Vec<f32> {
        let k = w.len();
        (0..xs.len())
            .map(|t| {
                (0..k)
                    .map(|tap| {
                        let back = (k - 1 - tap) * dilation;
                        let x = if t >= back { xs[t - back] } else { 0.0 };
                        w[tap] * x
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn ring_buffer_matches_naive_over_long_signal() {
        // kernel=3, dilation=4 -> ring_len=9; feed 32 samples to wrap repeatedly.
        let w = vec![0.3, -1.1, 2.0];
        let mut conv = Conv1d::new(1, 1, 3, 4, w.clone(), None);
        let xs: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let got: Vec<f32> = xs
            .iter()
            .map(|&x| {
                let mut o = [0.0];
                conv.process_sample(&[x], &mut o);
                o[0]
            })
            .collect();
        let want = naive(&xs, &w, 4);
        for (g, e) in got.iter().zip(&want) {
            assert!((g - e).abs() < 1e-6, "got {g}, want {e}");
        }
    }

    /// The block path must reproduce the per-sample path exactly, including history
    /// carried across successive (differently sized) blocks. Planar in/out.
    #[test]
    fn process_block_equals_process_sample_loop() {
        // A few shapes: multi-channel, kernels 1..3, dilations that wrap the ring.
        let cases = [
            (1_usize, 1_usize, 1_usize, 1_usize),
            (2, 3, 1, 1),
            (3, 2, 2, 1),
            (2, 2, 3, 4),
            (4, 5, 2, 7),
        ];
        for (in_ch, out_ch, kernel, dilation) in cases {
            let wlen = out_ch * in_ch * kernel;
            // Deterministic pseudo-random weights/bias/input.
            let w: Vec<f32> = (0..wlen)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.1)
                .collect();
            let bias: Vec<f32> = (0..out_ch).map(|o| (o as f32 + 1.0) * 0.05).collect();
            let total = 200_usize;
            let xs: Vec<Vec<f32>> = (0..total)
                .map(|t| {
                    (0..in_ch)
                        .map(|j| ((t * in_ch + j) as f32 * 0.31).sin())
                        .collect()
                })
                .collect();

            // Reference: per-sample.
            let mut a = Conv1d::new(
                in_ch,
                out_ch,
                kernel,
                dilation,
                w.clone(),
                Some(bias.clone()),
            );
            let mut want = vec![0.0; out_ch];
            let want_all: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| {
                    a.process_sample(x, &mut want);
                    want.clone()
                })
                .collect();

            // Under test: block path, split into uneven chunks to exercise history.
            let mut b = Conv1d::new(in_ch, out_ch, kernel, dilation, w, Some(bias));
            let chunks = [50usize, 1, 99, 50];
            let mut t0 = 0;
            for &len in &chunks {
                // Planar block_in: [channel][time].
                let mut bin = vec![0.0; in_ch * len];
                for (lt, x) in xs[t0..t0 + len].iter().enumerate() {
                    for (j, &v) in x.iter().enumerate() {
                        bin[j * len + lt] = v;
                    }
                }
                let mut bout = vec![0.0; out_ch * len];
                b.process_block(&bin, &mut bout, len);
                for lt in 0..len {
                    for o in 0..out_ch {
                        let got = bout[o * len + lt];
                        let exp = want_all[t0 + lt][o];
                        assert!(
                            (got - exp).abs() < 1e-5,
                            "shape {in_ch}x{out_ch} k{kernel} d{dilation} t{} o{o}: got {got}, want {exp}",
                            t0 + lt
                        );
                    }
                }
                t0 += len;
            }
        }
    }

    #[test]
    fn grouped_constructor_accepts_compact_weight_count() {
        // out=4, in=4, kernel=2, groups=2 -> out_per_group=2, in_per_group=2.
        // Compact weight count = 4*4*2 / 2 = 16. Plus 4 bias entries.
        let w: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let conv = Conv1d::new_grouped(4, 4, 2, 1, 2, w, Some(vec![0.0; 4]));
        assert_eq!(conv.out_ch(), 4);
    }

    #[test]
    fn grouped_process_block_equals_process_sample_loop() {
        // (in_ch, out_ch, kernel, dilation, groups) — all divisible by groups.
        let cases = [
            (4_usize, 4_usize, 1_usize, 1_usize, 2_usize),
            (4, 4, 2, 2, 2), // grouped, dilated
            (4, 4, 3, 1, 4), // depthwise (groups == in == out)
            (6, 4, 2, 1, 2), // out_per_group=2, in_per_group=3
            (4, 6, 2, 3, 2), // out_per_group=3, in_per_group=2, dilation wraps
        ];
        for (in_ch, out_ch, kernel, dilation, groups) in cases {
            let wlen = out_ch * in_ch * kernel / groups;
            let w: Vec<f32> = (0..wlen)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.1)
                .collect();
            let bias: Vec<f32> = (0..out_ch).map(|o| (o as f32 + 1.0) * 0.05).collect();
            let total = 200_usize;
            let xs: Vec<Vec<f32>> = (0..total)
                .map(|t| {
                    (0..in_ch)
                        .map(|j| ((t * in_ch + j) as f32 * 0.31).sin())
                        .collect()
                })
                .collect();

            // Reference: per-sample.
            let mut a = Conv1d::new_grouped(
                in_ch,
                out_ch,
                kernel,
                dilation,
                groups,
                w.clone(),
                Some(bias.clone()),
            );
            let mut want = vec![0.0; out_ch];
            let want_all: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| {
                    a.process_sample(x, &mut want);
                    want.clone()
                })
                .collect();

            // Under test: block path, uneven chunks to exercise history.
            let mut b = Conv1d::new_grouped(in_ch, out_ch, kernel, dilation, groups, w, Some(bias));
            let chunks = [50usize, 1, 99, 50];
            let mut t0 = 0;
            for &len in &chunks {
                let mut bin = vec![0.0; in_ch * len];
                for (lt, x) in xs[t0..t0 + len].iter().enumerate() {
                    for (j, &v) in x.iter().enumerate() {
                        bin[j * len + lt] = v;
                    }
                }
                let mut bout = vec![0.0; out_ch * len];
                b.process_block(&bin, &mut bout, len);
                for lt in 0..len {
                    for o in 0..out_ch {
                        let got = bout[o * len + lt];
                        let exp = want_all[t0 + lt][o];
                        assert!(
                            (got - exp).abs() < 1e-5,
                            "shape {in_ch}x{out_ch} k{kernel} d{dilation} g{groups} t{} o{o}: got {got}, want {exp}",
                            t0 + lt
                        );
                    }
                }
                t0 += len;
            }
        }
    }

    #[test]
    fn grouped_1x1_is_block_diagonal_matmul() {
        // in=4, out=4, kernel=1, groups=2. out_per_group = in_per_group = 2.
        // Block-diagonal: out[0,1] read in[0,1]; out[2,3] read in[2,3].
        // Compact weights (group-major, out_pg, in_pg, tap):
        //   g0: W[[1,2],[3,4]]   g1: W[[5,6],[7,8]]
        let w = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let bias = vec![10.0, 20.0, 30.0, 40.0];
        let mut conv = Conv1d::new_grouped(4, 4, 1, 1, 2, w, Some(bias));
        let mut out = vec![0.0; 4];
        conv.process_sample(&[1.0, 1.0, 1.0, 1.0], &mut out);
        // out0 = 1*1 + 2*1 + 10 = 13 ; out1 = 3*1 + 4*1 + 20 = 27
        // out2 = 5*1 + 6*1 + 30 = 41 ; out3 = 7*1 + 8*1 + 40 = 55
        assert_eq!(out, vec![13.0, 27.0, 41.0, 55.0]);

        // Cross-group isolation: perturbing in[2,3] must not change out[0,1].
        let mut out2 = vec![0.0; 4];
        conv.reset();
        conv.process_sample(&[1.0, 1.0, 9.0, -9.0], &mut out2);
        assert_eq!(out2[0], 13.0);
        assert_eq!(out2[1], 27.0);
    }

    #[test]
    fn grouped_depthwise_kernel2() {
        // Depthwise: in=out=groups=2, kernel=2 -> out_per_group=in_per_group=1.
        // Channel 0 weights {1,2}; channel 1 weights {10,20}. No bias.
        // Compact order: g0(i0,j0): taps {1,2}; g1(i0,j0): taps {10,20}.
        let w = vec![1.0, 2.0, 10.0, 20.0];
        let mut conv = Conv1d::new_grouped(2, 2, 2, 1, 2, w, None);
        let mut out = vec![0.0; 2];
        // t=0, history silent: ch0 = 2*1 = 2 ; ch1 = 20*3 = 60
        conv.process_sample(&[1.0, 3.0], &mut out);
        assert_eq!(out, vec![2.0, 60.0]);
        // t=1: ch0 = 1*1 + 2*5 = 11 ; ch1 = 10*3 + 20*7 = 170
        conv.process_sample(&[5.0, 7.0], &mut out);
        assert_eq!(out, vec![11.0, 170.0]);
    }

    #[test]
    fn reset_clears_history() {
        let mut conv = Conv1d::new(1, 1, 2, 1, vec![0.5, 2.0], None);
        let _ = run(&mut conv, &[&[1.0], &[2.0]]);
        conv.reset();
        // After reset, history is silence again: out[0] = 2*1 = 2.0
        let got = run(&mut conv, &[&[1.0]]);
        assert_eq!(got, vec![vec![2.0]]);
    }
}

// Qualification-only observations/control; absent from distribution builds.
#[cfg(test)]
impl Conv1d {
    pub(super) fn force_portable(&mut self) {
        self.block_kernel = BlockKernel::Portable;
    }
    pub(super) fn simulate_unsupported(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            self.block_kernel = BlockKernel::from_support(false);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.block_kernel = BlockKernel::Portable;
        }
    }
    pub(super) fn force_avx2(&mut self) -> bool {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            self.block_kernel = BlockKernel::Avx2;
            return true;
        }
        false
    }
    pub(super) fn selected_avx2(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            matches!(self.block_kernel, BlockKernel::Avx2)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
    pub(super) fn state_bits(&self) -> (usize, Vec<u32>, Vec<u32>) {
        (
            self.pos,
            self.ring.iter().map(|x| x.to_bits()).collect(),
            self.staged.iter().map(|x| x.to_bits()).collect(),
        )
    }
}
