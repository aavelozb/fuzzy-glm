"""The method on simulated voxels with a delayed response (time-to-peak 7 s).

Uses the simulation design of Section V of the paper (HRF sampled every TR,
Laguerre weight t^5 exp(-t)).

    python examples/simulated_voxel.py
"""
import numpy as np

from fglm import SimDesign, fuzzy_glm, gamma_hrf

d = SimDesign()                                   # 240 scans, TR = 2 s, events every 16-28 s
rng = np.random.default_rng(0)
Y, theta = d.simulate(gamma_hrf(d.t_h, 7.0), snr=0.5, rng=rng, n=500)
o = fuzzy_glm(Y, [d.U], d.W, d.t_h, contrast=[1.0], disp_grid=(1.0,),
              ttp_grid=np.arange(2.0, 10.01, 0.25), laguerre_a=5.0, hrf_cuts=True)

v = 0
print(f"true amplitude {theta:.3f}")
print(f"voxel {v}: most possible time-to-peak {o['ttp_mode'][v]:.2f} s")
print(f"  estimate {o['amp'][v]:.3f}, t = {o['t'][v]:.2f} (canonical t = {o['t_canonical'][v]:.2f})")
print(f"  fuzzy amplitude, cut at 0.5: [{o['ampL_0.5'][v]:.3f}, {o['ampU_0.5'][v]:.3f}]")
print(f"  fuzzy t, cut at 0.5: [{o['tL_0.5'][v]:.2f}, {o['tU_0.5'][v]:.2f}]")
print(f"  necessity / possibility of t > {o['threshold']:.2f}: {o['necessity'][v]:.3f} / {o['possibility'][v]:.3f}")
print(f"all voxels: median time-to-peak {np.median(o['ttp_mode']):.2f} s, "
      f"median canonical t {np.median(o['t_canonical']):.2f}, median fuzzy GLM t {np.median(o['t']):.2f}")
