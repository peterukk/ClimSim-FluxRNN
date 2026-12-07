#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch data loader based on indexing HDF5 file, and other utils
"""
import ctypes
import os
import multiprocessing as mp
import psutil
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 
from numba import config, njit, threading_layer
import numpy as np
import gc
import metrics as metrics
from torchmetrics.regression import R2Score
import time
from metrics import corrcoeff_pairs_batchfirst
from norm_coefficients import lbd_qi_lev, lbd_qi_mean,  lbd_qc_lev, lbd_qc_mean, lbd_qn_lev, lbd_qn_mean
# from norm_coefficients import gasopt_lw_inp_max, gasopt_lw_inp_min, gasopt_lw_outp_mean, gasopt_lw_outp_std
import matplotlib
import matplotlib.pyplot as plt
import random
import types
from typing import List, Tuple, Final, Optional
from torchinfo import summary
from pickle import dump
import xarray as xr

# # RRTMGP's 14 SW bands: wavenumber limits and g-point ranges
# RRTMGP_WAVENUM_LOW  = [820, 2680, 3250, 4000, 4650, 5150, 6150, 7700, 8050, 12850, 16000, 22650, 29000, 38000]
# RRTMGP_WAVENUM_HIGH = [2680, 3250, 4000, 4650, 5150, 6150, 7700, 8050, 12850, 16000, 22650, 29000, 38000, 50000]
# RRTMGP_GPT_BOUNDS   = [0, 10, 18, 29, 37, 46, 56, 67, 71, 80, 89, 96, 102, 109, 112]  # g-pt boundary of each RRTMGP band

# # Custom NN SW gas optics model in data/sw_gasopt_ng16_nh32_alpha0.10_*.pt
# # Band	Wavenum (cm⁻¹)	Wavelength (µm)	Summary
# # 1	250–4,200	40–2.38		Slingo band 4; thermal NIR, FSCK across weak-sun region
# # 2	4,200–14,500	2.38–0.69	Slingo bands 2+3; H₂O dominated NIR, bulk of solar absorption
# # 3	14,500–16,000	0.69–0.625	~ecCKD boundary; PAR boundary for surface scheme
# # 4	16,000–22,000	0.625–0.45	Chappuis O3, visible, following ecCKD
# # 5	22,000–50,000	0.45–0.20	UV O3, following ecCKD
# RRTMGP_SPLITS = [29, 80, 89, 102]
# WAVENUM_SPLITS = [4200, 14500, 16000, 22000]
# RRTMGP_BOUNDS = [0] + RRTMGP_SPLITS + [112]

# RRTMGP's 14 SW bands: wavenumber limits and g-point range
RRTMGP_WAVENUM_LOW_SW  = [820, 2680, 3250, 4000, 4650, 5150, 6150, 7700, 8050, 12850, 16000, 22650, 29000, 38000]
RRTMGP_WAVENUM_HIGH_SW = RRTMGP_WAVENUM_LOW_SW[1:] + [50000] 
RRTMGP_GPT_BOUNDS_SW   = [0, 10, 18, 29, 37, 46, 56, 67, 71, 80, 89, 96, 102, 109, 112]  # g-pt boundary of each RRTMGP band

# RRTMGP's 16 LW bands
RRTMGP_WAVENUM_LOW_LW = [10, 250, 500, 630, 700, 820, 980, 1080, 1180, 1390, 1480, 1800, 2080, 2250, 2390, 2680]
RRTMGP_WAVENUM_HIGH_LW = RRTMGP_WAVENUM_LOW_LW[1:] + [3250]
RRTMGP_GPT_BOUNDS_LW = [0,   12,  26,  38,  50,  63,  68,  75, 81, 92, 99, 107, 114, 119, 122, 124, 128]


rrtmgp_sw_solar_source = np.array([6.12820864e+00, 1.93554282e+00, 1.54319978e+00, 1.27690256e+00,
       1.40652704e+00, 1.16460764e+00, 7.08927751e-01, 2.38267854e-01,
       2.80746706e-02, 1.17694791e-02, 4.77334785e+00, 1.41289794e+00,
       1.27293468e+00, 1.10050285e+00, 9.01854932e-01, 6.76128566e-01,
       5.17218471e-01, 1.23624638e-01, 2.81381297e+00, 3.00557232e+00,
       5.66863489e+00, 2.44220829e+00, 2.09293270e+00, 1.71142864e+00,
       1.28709555e+00, 8.72746885e-01, 2.37142861e-01, 7.54792467e-02,
       1.25183547e-02, 1.40394878e+01, 2.73803902e+00, 2.34667730e+00,
       1.90899801e+00, 1.42354560e+00, 9.49162960e-01, 1.84395134e-01,
       1.53603226e-01, 1.25837536e+01, 2.71180558e+00, 2.37335634e+00,
       1.95642138e+00, 1.47559214e+00, 1.00123644e+00, 2.00747490e-01,
       1.24302901e-01, 4.75294888e-02, 2.67113037e+01, 7.30958319e+00,
       6.03631353e+00, 5.62061834e+00, 4.40609169e+00, 3.24445391e+00,
       2.19964290e+00, 5.95927954e-01, 1.87860548e-01, 3.17995884e-02,
       3.11403217e+01, 1.48090706e+01, 1.36785355e+01, 1.23429213e+01,
       1.07050667e+01, 8.77786350e+00, 6.60867500e+00, 4.48462725e+00,
       1.21475983e+00, 3.84859681e-01, 6.44040853e-02, 2.31949425e+01,
       1.04604650e+00, 3.37283015e-01, 4.99171652e-02, 1.98208115e+02,
       4.07028351e+01, 3.51520119e+01, 2.87725449e+01, 2.16779995e+01,
       1.48008184e+01, 2.95600963e+00, 1.83643174e+00, 7.06379771e-01,
       6.58818970e+01, 1.23536774e+02, 1.37265377e+01, 9.39773273e+00,
       1.87982345e+00, 6.74995661e-01, 4.97291356e-01, 3.21864963e-01,
       1.38940498e-01, 6.36371384e+01, 5.73344421e+01, 5.15667915e+01,
       4.37320633e+01, 6.95452805e+01, 2.47851944e+01, 3.38764839e+01,
       3.05026073e+01, 2.82955513e+01, 2.06681805e+01, 2.53317261e+01,
       9.47013569e+00, 1.57328901e+01, 1.47178793e+01, 1.07003822e+01,
       7.69078016e+00, 5.15457249e+00, 3.30269527e+00, 1.45801985e+00,
       2.81662321e+00, 6.26855314e-01, 6.99905515e-01, 1.50084317e+00], dtype=np.float32)

def build_e3sm_sw_band_weights(
    band_bounds: List[int],
    rrtmgp_bounds: List[int] = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Build a (4, ng) mapping matrix from E3SM's 4 Slingo/EC bands to model g-points.
    - When rrtmgp_bounds is None (full RRTMGP, ng=112): exact one-hot matching E3SM Fortran.
    - When rrtmgp_bounds is provided (reduced gas optics): exact solar-irradiance-weighted
      mapping over the constituent RRTMGP g-points [rrtmgp_bounds[b], rrtmgp_bounds[b+1]).
    """
    # Map each of the 14 RRTMGP bands to its E3SM Slingo/EC index (0..3)
    # Using right=False matches Fortran: <= 0.7 -> 0, <= 1.25 -> 1, <= 2.38 -> 2, > 2.38 -> 3
    nu_low = torch.tensor(RRTMGP_WAVENUM_LOW_SW, dtype=dtype)
    wavmax_um = 10000.0 / nu_low
    band_slingo_idx = torch.bucketize(
        wavmax_um, torch.tensor([0.7, 1.25, 2.38], dtype=dtype), right=False
    )  # [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0]

    # Expand to all 112 RRTMGP g-points: shape (112,)
    rrtmgp_repeats = torch.tensor(
        [RRTMGP_GPT_BOUNDS_SW[i + 1] - RRTMGP_GPT_BOUNDS_SW[i] for i in range(14)],
        dtype=torch.long,
    )
    gpt112_slingo_idx = torch.repeat_interleave(band_slingo_idx, rrtmgp_repeats)

    if rrtmgp_bounds is None:
        # Full RRTMGP (ng=112): exact one-hot (4, 112)
        W_gpt = torch.nn.functional.one_hot(gpt112_slingo_idx, num_classes=4).to(dtype=dtype)
        return W_gpt.transpose(0, 1).to(device=device).contiguous()

    # Spectrally reduced gas optics: sum exact LUT solar weights per Slingo index in each super-band
    solar_112 = torch.as_tensor(rrtmgp_sw_solar_source, dtype=dtype)
    n_bands = len(band_bounds) - 1
    W_band = torch.zeros((n_bands, 4), dtype=dtype)

    for ib in range(n_bands):
        g0, g1 = rrtmgp_bounds[ib], rrtmgp_bounds[ib + 1]
        for s in range(4):
            mask = gpt112_slingo_idx[g0:g1] == s
            W_band[ib, s] = solar_112[g0:g1][mask].sum()
        W_band[ib] /= W_band[ib].sum()

    model_repeats = torch.tensor(
        [band_bounds[i + 1] - band_bounds[i] for i in range(n_bands)],
        dtype=torch.long,
    )
    W_gpt = torch.repeat_interleave(W_band, model_repeats, dim=0).transpose(0, 1)
    return W_gpt.to(device=device).contiguous()

def build_e3sm_sw_visible_weights(
    ng_sw: int,
    band_bounds: List[int] = None,
    rrtmgp_bounds: List[int] = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
  """
  Returns:
    w_vis_base:       (ng_sw,) exact E3SM visible weights (0.0 on 0:80, 0.5 on 80:89, 1.0 on 89:112)
                      for all pure/unmerged super-bands, and 0.0 on any merged transition band.
    w_vis_trans_mask: (ng_sw,) 1.0 on a super-band that merges Band 10 (80:89) with neighboring
                      bands (0.0 elsewhere). All zeros if no bands straddle across 80 or 89.
    init_vis_frac:    Solar-weighted E3SM visible fraction for the merged transition band (0.5 default).
  """
  # Exact E3SM 112-gpoint visible weights
  w_vis_112 = torch.zeros(112, dtype=dtype)
  w_vis_112[80:89] = 0.5
  w_vis_112[89:112] = 1.0

  if rrtmgp_bounds is None:
    if ng_sw == 112:
      return w_vis_112.to(device=device), torch.zeros(112, dtype=dtype, device=device), 0.5
    # Fallback proportional mapping for non-band-based reduced models
    gpoint = torch.arange(ng_sw, device=device)
    iend_ir = int(round((80 / 112) * ng_sw))
    iend_mix = int(round((89 / 112) * ng_sw))
    w_base = (gpoint >= iend_mix).to(dtype=dtype) + 0.5 * ((gpoint >= iend_ir) & (gpoint < iend_mix)).to(dtype=dtype)
    return w_base, torch.zeros(ng_sw, dtype=dtype, device=device), 0.5

  from utils import rrtmgp_sw_solar_source
  solar_112 = torch.as_tensor(rrtmgp_sw_solar_source, dtype=dtype)

  n_bands = len(band_bounds) - 1
  w_band_base = torch.zeros(n_bands, dtype=dtype)
  w_band_trans = torch.zeros(n_bands, dtype=dtype)
  init_vis_frac = 0.5

  # for ib in range(n_bands):
  #   g0, g1 = rrtmgp_bounds[ib], rrtmgp_bounds[ib + 1]
  #   sub_w = w_vis_112[g0:g1]
  #   if torch.all(sub_w == sub_w[0]):
  #     # Pure band (0.0, 0.5, or 1.0): exact E3SM value, no learning needed
  #     w_band_base[ib] = sub_w[0]
  #   else:
  #     # Super-band merges Band 10 (80:89) with Band 9 (<80) and/or Band 11 (>89)
  #     w_band_trans[ib] = 1.0
  #     init_vis_frac = float((solar_112[g0:g1] * sub_w).sum() / solar_112[g0:g1].sum())
  for ib in range(n_bands):
      g0, g1 = rrtmgp_bounds[ib], rrtmgp_bounds[ib + 1]
      sub_w = w_vis_112[g0:g1]
      if torch.all(sub_w == 0.0) or torch.all(sub_w == 1.0):
        # Strictly NIR (0.0) or strictly VIS/UV (1.0): exact E3SM value, no learning needed
        w_band_base[ib] = sub_w[0]
      else:
        # Contains Band 10 (80:89, straddling 0.7 um): initialize at exact E3SM solar-weighted
        # fraction (0.500 for pure Band 10) and allow 1 scalar parameter to absorb reduced-band drift
        w_band_trans[ib] = 1.0
        init_vis_frac = float((solar_112[g0:g1] * sub_w).sum() / solar_112[g0:g1].sum())
        
  repeats = torch.tensor(
      [band_bounds[i + 1] - band_bounds[i] for i in range(n_bands)],
      dtype=torch.long,
  )
  w_vis_base = torch.repeat_interleave(w_band_base, repeats).to(device=device)
  w_vis_trans_mask = torch.repeat_interleave(w_band_trans, repeats).to(device=device)
  return w_vis_base, w_vis_trans_mask, init_vis_frac

class model_wrapper(nn.Module):
    qinput_prune: Final[bool]
    rh_prune: Final[bool]
    snowhice_fix: Final[bool]
    v5_input: Final[bool]
    mp_constraint: Final[bool]
    perturb: Final[bool]
    return_det: Final[bool]
    rh_to_q: Final[bool]
    include_q_input: Final[bool]
    use_ar_noise: Final[bool]
    nx: Final[int]
    nmem: Final[int]
    nlev_mem: Final[int]
    is_stochastic: Final[bool]
    add_stochastic_layer: Final[bool]
    predict_fluxes: Final[bool]

    qinput_prune, snowhice_fix, v5_input, perturb, rh_prune = False, True, False, False, False

    def __init__(self, original_model, mp_mode=1,
                 qinput_prune=False, rh_prune=False,
                 rh_to_q=False, include_q_input=True, use_ar_noise=False, 
                 snowhice_fix=True, v5_input=False,  is_stochastic=False, add_stochastic_layer=False, 
                 predict_fluxes=True, perturb=False, return_det=False,):
        
        super(model_wrapper, self).__init__()
        self.original_model = original_model
        self.mp_mode = mp_mode
        if self.mp_mode==0: # predict qliq, qice
            self.mp_constraint = False 
        elif self.mp_mode>0: # predict qn, DIAGNOSE liquid fraction
            self.mp_constraint = True 
        else: # < 0  predict qn and liquid fraction
            self.mp_constraint = True       
        nx = original_model.xmean_lev.shape[1]
        if nx in [16,21]:
            self.include_q_input = True 
        else:
            self.include_q_input = False 
        # print("DEV", self.original_model.hybm.device)
        self.nx             = nx
        self.nmem           = original_model.nh_mem
        self.nlev_mem       = original_model.nlev_mem
        self.rh_to_q        = rh_to_q
        self.include_q_input = include_q_input
        self.use_ar_noise   = use_ar_noise
        self.hardtanh       = nn.Hardtanh(0.0, 1.0)
        self.qinput_prune   = qinput_prune
        self.rh_prune       = rh_prune
        self.snowhice_fix   = snowhice_fix
        self.v5_input       = v5_input
        self.predict_fluxes = predict_fluxes
        self.perturb        = perturb
        self.return_det     = return_det
        self.add_stochastic_layer = add_stochastic_layer 
        self.is_stochastic = is_stochastic
        if use_ar_noise:
            self.forward = types.MethodType(model_wrapper.forward_with_x1, self)
        else:
            self.forward = types.MethodType(model_wrapper.forward_base, self)

    def torch_polyval(self, coeffs, x):
        """Evaluate polynomial (coeffs in same order as numpy.polyval) using Horner's method."""
        out = torch.zeros_like(x, dtype=coeffs.dtype)
        for c in coeffs:
            out = out * x + c
        return out
    
    def eliq_torch(self, T):
        """T: torch tensor (K). Returns saturation (hPa scaled by 100 as in original)."""
        a_liq = torch.tensor([-0.976195544e-15, -0.952447341e-13, 0.640689451e-10,
                              0.206739458e-7, 0.302950461e-5, 0.264847430e-3,
                              0.142986287e-1, 0.443987641, 6.11239921], dtype=T.dtype, device=T.device)
        c_liq = -80.0
        T0 = 273.16
        x = torch.clamp(T - T0, min=c_liq)  # equivalent to np.maximum(c_liq, T-T0)
        return 100.0 * self.torch_polyval(a_liq, x)
    
    def eice_torch(self, T):
        a_ice = torch.tensor([0.252751365e-14, 0.146898966e-11, 0.385852041e-9,
                              0.602588177e-7, 0.615021634e-5, 0.420895665e-3,
                              0.188439774e-1, 0.503160820, 6.11147274], dtype=T.dtype, device=T.device)
        c_ice = torch.tensor([273.15, 185.0, -100.0, 0.00763685, 0.000151069, 7.48215e-07],
                             dtype=T.dtype, device=T.device)
        T0 = 273.16
    
        cond1 = (T > c_ice[0])
        cond2 = ((T <= c_ice[0]) & (T > c_ice[1]))    
        branch1 = self.eliq_torch(T)
        branch2 = 100.0 * self.torch_polyval(a_ice, T - T0)
        tmp = torch.clamp(T - T0, min=c_ice[2])
        branch3 = 100.0 * (c_ice[3] + tmp * (c_ice[4] + tmp * c_ice[5]))
    
        result = torch.where(cond1, branch1, torch.where(cond2, branch2, branch3))
        return result
    
    def relative_to_specific_humidity_torch(self, rh, temp, pressure):
        """rh: torch tensor (0..1), temp: K tensor, pressure: Pa tensor -> specific humidity."""
        T0 = 273.16
        T00 = 253.16
        omega = (temp - T00) / (T0 - T00)
        omega = torch.clamp(omega, min=0.0, max=1.0)
        esat = omega * self.eliq_torch(temp) + (1.0 - omega) * self.eice_torch(temp)
        Rd = 287.0
        Rv = 461.0
        qvs = (Rd * esat) / (Rv * pressure)
        q = rh * qvs
        return q

    def preprocessing(self, x_main, x_sfc):
        if self.snowhice_fix:
            x_sfc = torch.where(torch.ge(x_sfc,1e10), torch.tensor(-1.0), x_sfc)
            
        if self.v5_input: 
            qn   = x_main[:,:,2]  + x_main[:,:,3]
            if self.qinput_prune:
                qn[:,0:15] = 0.0
            qn = 1 - torch.exp(-qn * self.original_model.lbd_qn)
            x_main[:,:,2] = qn
            liq_frac_constrained  = self.original_model.temperature_scaling(x_main[:,:,0])

            x_main[:,:,3] = liq_frac_constrained

            #                            mean     max - min
            x_main = (x_main - self.original_model.xmean_lev)/(self.original_model.xdiv_lev)
            x_sfc =  (x_sfc -  self.original_model.xmean_sca)/(self.original_model.xdiv_sca)
           
        else: # v4 inputs
            # cloud liq, ice
            x_main[:,:,2] = 1 - torch.exp(-x_main[:,:,2] * self.original_model.lbd_qc)
            x_main[:,:,3] = 1 - torch.exp(-x_main[:,:,3] * self.original_model.lbd_qi)   
            
            #                            mean                      max - min
            x_main = (x_main - self.original_model.xmean_lev)/(self.original_model.xdiv_lev)
            x_sfc =  (x_sfc -  self.original_model.xmean_sca)/(self.original_model.xdiv_sca)
            
            if self.qinput_prune:
                x_main[:,0:15,2:3] = 0.0
                
        if self.rh_prune:         # clip RH 
            x_main[:,:,1] = torch.clamp(x_main[:,:,1], 0, 1.2)

        x_main = torch.where(torch.isnan(x_main), torch.tensor(0.0, device=x_main.device), x_main)
        x_main = torch.where(torch.isinf(x_main), torch.tensor(0.0, device=x_main.device), x_main)
        return x_main, x_sfc 
  
    def forward_eps(self, x_main0, x_sfc0, rnn1_mem, eps_prev):            

        if self.rh_to_q or self.include_q_input:
            temp = x_main0[:,:,0]
            rh = x_main0[:,:,1]  
            sp = x_sfc0[:,0:1] 
            pres = self.original_model.hyam*100000.0 + sp*self.original_model.hybm
            pres = torch.squeeze(pres)
            q = self.relative_to_specific_humidity_torch(rh, temp, pres)
            if self.include_q_input:
                x_main0 = torch.cat((x_main0, torch.unsqueeze(q,2)),dim=2)
            else:
                x_main0[:,:,1] = q
                    
        x_main = x_main0.clone(); x_sfc = x_sfc0.clone()
        x_main, x_sfc = self.preprocessing(x_main, x_sfc)

        inp_list = [x_main, x_sfc]
        inp_list.append(rnn1_mem)
        inp_list.append(eps_prev)
        if self.predict_fluxes:
            inp_list.append(x_main0)
        inp_list.append(x_main0)
        
        if self.perturb:
            out_lev, out_sfc, rnn1_mem, out_lev_det, eps_prev = self.original_model(inp_list)
        else:
            out_lev, out_sfc, rnn1_mem, eps_prev = self.original_model(inp_list)
    

        out_lev, out_sfc = self.original_model.postprocessing(out_lev, out_sfc, x_main0)
        if self.perturb:
            out_lev_det, out_sfc_tmp = self.original_model.postprocessing(out_lev_det, out_sfc, x_main0)

        out_lev = torch.where(torch.isnan(out_lev), torch.tensor(0.0, device=x_main.device), out_lev)
        if self.perturb and self.return_det:
            out_lev_det = torch.where(torch.isnan(out_lev_det), torch.tensor(0.0, device=x_main.device), out_lev_det)
            return out_lev, out_lev_det, out_sfc, rnn1_mem, eps_prev
        else:
            return out_lev, out_sfc, rnn1_mem, eps_prev
 
    def forward_base(self, x_main0, x_sfc0, rnn1_mem):

        if self.rh_to_q or self.include_q_input:
            temp = x_main0[:,:,0]
            rh = x_main0[:,:,1]  
            sp = x_sfc0[:,0:1] 
            pres = self.original_model.hyam*100000.0 + sp*self.original_model.hybm
            pres = torch.squeeze(pres)
            q = self.relative_to_specific_humidity_torch(rh, temp, pres)
            if self.include_q_input:
                x_main0 = torch.cat((x_main0, torch.unsqueeze(q,2)),dim=2)
            else:
                x_main0[:,:,1] = q
        
        x_main = x_main0.clone(); x_sfc = x_sfc0.clone()
        x_main, x_sfc = self.preprocessing(x_main, x_sfc)
    
        if self.perturb:
            out_lev, out_sfc, rnn1_mem, out_lev_det = self.original_model(x_main, x_sfc, rnn1_mem)
        else:
            inp_list = [x_main, x_sfc]
            inp_list.append(rnn1_mem)
            if self.predict_fluxes:
                inp_list.append(x_main0)
            out_lev, out_sfc, rnn1_mem = self.original_model(inp_list)
    
        out_lev, out_sfc = self.original_model.postprocessing(out_lev, out_sfc, x_main0)
        if self.perturb:
            out_lev_det, out_sfc_tmp = self.original_model.postprocessing(out_lev_det, out_sfc, x_main0)

        out_lev = torch.where(torch.isnan(out_lev), torch.tensor(0.0, device=x_main.device), out_lev)
        if self.perturb and self.return_det:
            out_lev_det = torch.where(torch.isnan(out_lev_det), torch.tensor(0.0, device=x_main.device), out_lev_det)
            return out_lev, out_lev_det, out_sfc, rnn1_mem
        else:
            return out_lev, out_sfc, rnn1_mem
        
def ccc(y_true, y_pred):
    """Calculates Lin's Concordance Correlation Coefficient."""
    # 1. Means
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    
    # 2. Variances
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    
    # 3. Covariance
    cov = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    
    # 4. CCC Formula: 2 * cov / (var_true + var_pred + (mean_true - mean_pred)^2)
    ccc = 2 * cov / (var_true + var_pred + (mean_true - mean_pred)**2)
    return ccc


# class mlp_gasopt_inlined_processing(nn.Module):
#     """
#     Gas optics neural networks: differs from GasOpticsMLP in that the post-processing is inlined.
#     Can be used for a pre-trained gas optics model, in which case weights (nn_w1,..) and 
#     solar_source must be provided.
#     Contains the normalisation coefficients for pre-processing the inputs (xmin, xmax), 
#     and if using pre-trained models, also output scaling coefficients ymean, ystd. 
#     If we are training a new model from scratch, ny (number of g-points) and nh (hidden neurons) are hyperparameters.
#     """
#     lock_weights: Final[bool]
#     do_norm: Final[bool]
#     is_rrtmgp: Final[bool]
#     def __init__(self, device, 
#                 xmin, xmax, ymean=None, ystd=None,
#                 nn_w1=None, nn_w2=None, nn_w3=None,
#                 nn_b1=None, nn_b2=None, nn_b3=None, 
#                 solar_source=None,
#                 lock_weights = True,
#                 do_norm=False,
#                 ny=16, nh=32,
#                 band_bounds=None,
#                 rrtmgp_bounds_in=None, 
#                 wavenum_splits_in=None):
#         super(mlp_gasopt_inlined_processing, self).__init__()
#         self.nx = xmin.shape[0]
#         self.do_norm = False
#         if ymean is not None:
#           self.ny = ymean.shape[0]
#           self.ng = self.ny
#           ymean = torch.from_numpy(ymean[0:self.ny])
#           ystd  = torch.from_numpy(ystd[0:self.ny])
#           self.register_buffer('ymean', ymean)
#           self.register_buffer('ystd',  ystd)
#           print("Loaded existing y normalisation coefficients")
#           self.do_norm = True
#         else:
#           self.ny = ny 
#           self.ng = self.ny  
#           self.do_norm = do_norm
#           if self.do_norm:
#             self.ymean = 0 # # nn.Parameter(torch.zeros(self.ng)) 
#             self.ystd = 1# 0.00060 # nn.Parameter(torch.zeros(1)) 
#             print("Using learnable y normalisation coefficients (may not work)")
#         if self.ng==112:
#           self.is_rrtmgp=True #
#         else:
#           self.is_rrtmgp=False
#         if band_bounds is not None:
#           print("mlp_gasopt_inlined_processing band bounds:", band_bounds)
#           print("mlp_gasopt_inlined_processing RRTMGP bounds:",rrtmgp_bounds_in )
#           self.band_bounds = band_bounds
#           if rrtmgp_bounds_in is not None:
#             self.rrtmgp_bounds = rrtmgp_bounds_in
#             self.wavenum_splits = wavenum_splits_in  
#           else:
#             self.rrtmgp_bounds = RRTMGP_BOUNDS
#             self.wavenum_splits = WAVENUM_SPLITS

#           self.num_bands = len(band_bounds) - 1 
#           print("Number of bands: {}".format(self.num_bands))
#           # self.register_buffer("band_bounds", band_bounds)
#         else:
#           self.num_bands = 1
#           raise NotImplementedError()
        
#         print("band bounds is {} and rrtmgp_bounds is {}, now deriving wavenumber bounds from these".format(band_bounds, self.rrtmgp_bounds))
    
#         # self.wavenum_bounds: List[int] = wavenum_bounds
#         self.wavenum_bounds: List[int] = rrtmgp_bounds_to_wavenum_bounds(self.rrtmgp_bounds)
#         print(f"Derived wavenumber bounds: {self.wavenum_bounds}")

#         # Precompute NIR/visible split for surface flux computation
#         # E3SM NIR/visible boundary: 0.7 µm = 14286 cm-1
#         NIR_VIS_BOUNDARY: int = 14286
#         self.wavenum_nir_vis_boundary: int = NIR_VIS_BOUNDARY
#         self.i_gpt_nir_end: int = 0
#         self.i_gpt_vis_start: int = self.ng
#         self.vis_transition_fraction: float = 0.0

#         for b in range(self.num_bands):
#             wlo = self.wavenum_bounds[b]
#             whi = self.wavenum_bounds[b + 1]
#             if whi <= NIR_VIS_BOUNDARY:
#                 self.i_gpt_nir_end = band_bounds[b + 1]
#             elif wlo >= NIR_VIS_BOUNDARY:
#                 if self.i_gpt_vis_start == self.ng:  # first fully visible band
#                     self.i_gpt_vis_start = band_bounds[b]
#             else:
#                 # Transition band straddles the boundary
#                 self.i_gpt_nir_end = band_bounds[b]
#                 self.i_gpt_vis_start = band_bounds[b + 1]
#                 self.vis_transition_fraction = float(whi - NIR_VIS_BOUNDARY) / float(whi - wlo)

#         print(f"NIR g-points: 0:{self.i_gpt_nir_end}, "
#             f"transition: {self.i_gpt_nir_end}:{self.i_gpt_vis_start} "
#             f"(vis fraction={self.vis_transition_fraction:.3f}), "
#             f"visible: {self.i_gpt_vis_start}:{self.ng}")
    
#         SLINGO_BOUNDS = [0, 4200, 8000, 14286, 50000]      # wavenumber edges of Slingo bands
#         SLINGO_TO_COEFFS = [3, 2, 1, 0]                     # Slingo wavenum-index -> coeffs index

#         # slingo_weights: (num_bands, 4) — weight of each Slingo coeffs index for each custom band
#         slingo_weights = torch.zeros(self.num_bands, 4, dtype=torch.float32)
#         for b in range(self.num_bands):
#             wlo_band = float(self.wavenum_bounds[b])
#             whi_band = float(self.wavenum_bounds[b + 1])
#             total_overlap = 0.0
#             for s in range(4):
#                 wlo_s = float(SLINGO_BOUNDS[s])
#                 whi_s = float(SLINGO_BOUNDS[s + 1])
#                 overlap = max(0.0, min(whi_band, whi_s) - max(wlo_band, wlo_s))
#                 if overlap > 0.0:
#                     coeffs_idx = SLINGO_TO_COEFFS[s]
#                     slingo_weights[b, coeffs_idx] += overlap
#                     total_overlap += overlap
#             if total_overlap > 0.0:
#                 slingo_weights[b] /= total_overlap
#         print("slingo weights:", slingo_weights)
#         self.register_buffer('slingo_weights', slingo_weights)  # (num_bands, 4)

#         print("do norm", do_norm)
#         if nn_w1 is not None:
#           self.nh = nn_w1.shape[1]
#         else:
#           self.nh = nh
#         xmin  = torch.from_numpy(xmin)
#         xmax  = torch.from_numpy(xmax)
#         xdiv = xmax - xmin
#         self.register_buffer('xmin', xmin)
#         self.register_buffer('xmax', xmax)
#         self.register_buffer('xdiv', xdiv)
#         self.softsign =  nn.Softsign()
#         self.softmax = nn.Softmax(dim=-1)
#         self.mlp1 = nn.Linear(self.nx, self.nh)
#         self.mlp2 = nn.Linear(self.nh, self.nh)
#         self.mlp3 = nn.Linear(self.nh, self.ny)
#         self.lock_weights=lock_weights
#         print("gasopt_mlp number of g-points: {}, hidden neurons: {}, inputs: {}".format(self.ng, self.nh, self.nx)) 
#         if solar_source is not None:
#           sw_solar_weights = torch.tensor(solar_source, device=device).unsqueeze(0)
#           self.register_buffer('sw_solar_weights', sw_solar_weights)
#         else:
#           self.sw_solar_weights = nn.Parameter(torch.zeros(1, self.ng)) 
#           self.softmax_dim1 = nn.Softmax(dim=1)
#           rrtmgp_sw_solar_weights = torch.tensor(rrtmgp_sw_solar_source, device=device).unsqueeze(0)
#           self.register_buffer('rrtmgp_sw_solar_weights', rrtmgp_sw_solar_weights)

#         if nn_w1 is not None:
#           self.mlp1.weight = torch.nn.Parameter(torch.from_numpy(nn_w1.T))
#           self.mlp2.weight = torch.nn.Parameter(torch.from_numpy(nn_w2.T))
#           self.mlp1.bias = torch.nn.Parameter(torch.from_numpy(nn_b1.T))
#           self.mlp2.bias = torch.nn.Parameter(torch.from_numpy(nn_b2.T))
#           self.mlp3.weight = torch.nn.Parameter(torch.from_numpy(nn_w3.T))
#           self.mlp3.bias = torch.nn.Parameter(torch.from_numpy(nn_b3.T))
#           if self.lock_weights:
#             self.mlp1.weight.requires_grad = False; self.mlp1.bias.requires_grad = False
#             self.mlp2.weight.requires_grad = False; self.mlp2.bias.requires_grad = False
#             self.mlp3.weight.requires_grad = False; self.mlp3.bias.requires_grad = False

#         self.to(device)

#     def forward(self, x, col_dry):
#         x = self.mlp1(x)
#         x = self.softsign(x)
#         x = self.mlp2(x)
#         x = self.softsign(x)
#         x = self.mlp3(x)
#         tau = x 
#         # print("x shape", x.shape, "coldry", col_dry.shape, "ystd",self.ystd.shape)
#         # Postprocessing inlined: reverse standard scaling and square root scaling, multiply with number of dry air molecules
#         if self.do_norm:
#           tau = col_dry * torch.pow(self.ystd*tau + self.ymean,8)
#         else:
#           tau = col_dry * torch.pow(tau,8)
#           # print("mean tau after coldry, pow8", tau.mean().item())

#         coeff=1e-17
#         return tau*coeff

#     def get_solar_weights(self):
#         if self.is_rrtmgp:
#           return self.sw_solar_weights
#         else:
#           if self.num_bands==1:
#             solar_weights = torch.softmax(self.sw_solar_weights,dim=-1)
#           else:
#             # Compute target band fractions from RRTMGP solar source
#             # self.rrtmgp_sw_solar_source: (1, 112) or (112,)
#             rrtmgp_src = self.rrtmgp_sw_solar_weights.reshape(-1)  # (112,)
#             total = rrtmgp_src.sum()
#             p_b = torch.stack([
#                 rrtmgp_src[self.rrtmgp_bounds[b]:self.rrtmgp_bounds[b+1]].sum() / total
#                 for b in range(self.num_bands)
#             ])  # (nband,) — target fraction of total flux for each band

#             # For each band: softmax over the raw learned weights within that band,
#             # then scale so the band sums to its RRTMGP target fraction p_b
#             raw = self.sw_solar_weights.reshape(-1)  # (ng,)
#             band_weights = torch.cat([
#                 torch.softmax(raw[self.band_bounds[b]:self.band_bounds[b+1]], dim=0) * p_b[b]
#                 for b in range(self.num_bands)
#             ], dim=0)  # (ng,) — sums to 1.0 overall
#             # print("shape band weights", band_weights.shape)
#             return band_weights.unsqueeze(0)  # (1, ng) matching RRTMGP format
#         return solar_weights

class mlp_gasopt_inlined_processing(nn.Module):
    """
    Gas optics neural networks: differs from GasOpticsMLP in that the post-processing is inlined.
    This version if meant for training new gas optics in which case we don't have output normalisation coefficients (do_norm=false),
    but it can also used with pre-trained gas optics model, in which case output scaling coefficients, weights (nn_w1,..) and 
    solar_source must be provided.
    If we are training a new model from scratch, ny (number of g-points) and nh (hidden neurons) are hyperparameters.
    """
    lock_weights: Final[bool]
    do_norm: Final[bool]
    is_rrtmgp: Final[bool]
    monotonic_prior: Final[bool]
    is_longwave: Final[bool]
    # extra_layer: Final[bool]
    do_final_tau_sigmoid: Final[bool]
    has_layer3: Final[bool]
    has_layer4: Final[bool]
    has_layer5: Final[bool]
    needs_planck_table: Final[bool]
    def __init__(self, device, 
                xmin, xmax, ymean=None, ystd=None,
                nn_w1=None, nn_w2=None, nn_w3=None,
                nn_b1=None, nn_b2=None, nn_b3=None, 
                solar_source=None,
                lock_weights = True,
                do_norm=False,
                ng=16, # number of spectral terms
                num_layers=2, # number of hidden layers
                nh=32, # number of neurons in each hidden layer
                band_bounds=None,
                rrtmgp_bounds_in=None, 
                wavenum_splits_in=None,
                is_longwave=None,
                rrtmgp_coeff_file_lw=None):
        super(mlp_gasopt_inlined_processing, self).__init__()
        self.nx = xmin.shape[0]
        self.use_fp16: bool = True  # Set False for pure FP32
        self.do_norm = False
        self.monotonic_prior=False
        self.do_final_tau_sigmoid=True
        if is_longwave is not None:
          self.is_longwave=is_longwave 
        else:
          if solar_source is None:
            self.is_longwave=True
            print("neither is_longwave nor solar_source provided, setting is_longwave to True")
          else:
            self.is_longwave=False
        if ymean is not None:
          self.ny = ymean.shape[0]
          # self.ng = self.ny
          if self.is_longwave:
              self.ng = self.ny//2
          else:
              self.ng = self.ny
              
        #   print("init ymean", ymean[0:self.ng])
          ymean = torch.from_numpy(ymean[0:self.ng])
          ystd  = torch.from_numpy(ystd[0:self.ng])
          self.register_buffer('ymean', ymean)
          self.register_buffer('ystd',  ystd)
        #   print("mean", self.ymean[:5].double(), "std", self.ystd[:5].double())
        #   print("self.ymean", self.ymean[0]*1000)
          print("Loaded existing y normalisation coefficients")
          self.do_norm = True
        else:
          if self.is_longwave:
            self.ny = 2*ng 
          else:
            self.ny = ng 
          self.ng = ng
          self.do_norm = do_norm
          if self.do_norm:
            self.ymean = 0 # # nn.Parameter(torch.zeros(self.ng)) 
            self.ystd = 1# 0.00060 # nn.Parameter(torch.zeros(1)) 
            print("Using learnable y normalisation coefficients (may not work)")
        print("Is_longwave", self.is_longwave, "Ng:", self.ng, "Ny:", self.ny, "num_layers", num_layers)
        self.num_layers=num_layers
        if self.num_layers not in [2,3,4,5]:
            raise NotImplementedError("Number of hidden layers must be within [2,3,4,5]")
        self.has_layer3 = self.num_layers > 2
        self.has_layer4 = self.num_layers > 3
        self.has_layer5 = self.num_layers > 4
        if self.ng in [112,128]:
          self.is_rrtmgp=True #
          print("Model is RRTMGP-NN")
          self.do_final_tau_sigmoid=False
        else:
          self.is_rrtmgp=False
          print("Model is NOT RRTMGP-NN")
        if band_bounds is not None:
          print("mlp_gasopt_inlined_processing band bounds:", band_bounds)
          print("mlp_gasopt_inlined_processing RRTMGP bounds:",rrtmgp_bounds_in )
          self.band_bounds = band_bounds
          if rrtmgp_bounds_in is not None:
            self.rrtmgp_bounds = rrtmgp_bounds_in
            self.wavenum_splits = wavenum_splits_in  
          else:
            # self.rrtmgp_bounds = RRTMGP_BOUNDS
            # self.wavenum_splits = WAVENUM_SPLITS
            raise ValueError(
                            "rrtmgp_bounds_in must be provided")
          self.num_bands = len(band_bounds) - 1 
          print("Number of bands: {}".format(self.num_bands))
          # self.register_buffer("band_bounds", band_bounds)

          print("band bounds is {} and rrtmgp_bounds is {}, now deriving wavenumber bounds from these".format(band_bounds, self.rrtmgp_bounds))
          
          # self.wavenum_bounds: List[int] = wavenum_bounds
          self.wavenum_bounds: List[int] = rrtmgp_bounds_to_wavenum_bounds(self.rrtmgp_bounds, self.is_longwave)
          print(f"Derived wavenumber bounds: {self.wavenum_bounds}")

          # Precompute NIR/visible split for surface flux computation
          # E3SM NIR/visible boundary: 0.7 µm = 14286 cm-1
          NIR_VIS_BOUNDARY: int = 14286
          self.wavenum_nir_vis_boundary: int = NIR_VIS_BOUNDARY
          self.i_gpt_nir_end: int = 0
          self.i_gpt_vis_start: int = self.ng
          self.vis_transition_fraction: float = 0.0

          for b in range(self.num_bands):
              wlo = self.wavenum_bounds[b]
              whi = self.wavenum_bounds[b + 1]
              if whi <= NIR_VIS_BOUNDARY:
                  self.i_gpt_nir_end = band_bounds[b + 1]
              elif wlo >= NIR_VIS_BOUNDARY:
                  if self.i_gpt_vis_start == self.ng:  # first fully visible band
                      self.i_gpt_vis_start = band_bounds[b]
              else:
                  # Transition band straddles the boundary
                  self.i_gpt_nir_end = band_bounds[b]
                  self.i_gpt_vis_start = band_bounds[b + 1]
                  self.vis_transition_fraction = float(whi - NIR_VIS_BOUNDARY) / float(whi - wlo)

          print(f"NIR g-points: 0:{self.i_gpt_nir_end}, "
                f"transition: {self.i_gpt_nir_end}:{self.i_gpt_vis_start} "
                f"(vis fraction={self.vis_transition_fraction:.3f}), "
                f"visible: {self.i_gpt_vis_start}:{self.ng}")
  
          if self.monotonic_prior:
              band_index, band_coord = make_band_coordinate_vectors(
                  self.band_bounds,
                  ng=self.ng,
                  device=device,
                  dtype=torch.float32,
              )

              self.register_buffer("band_index", band_index)
              self.register_buffer("band_coord", band_coord.reshape(1, 1, self.ng))

              # One learned steepness per band.
              # raw parameter is unconstrained; softplus makes steepness positive.
              self.band_log_slope = nn.Parameter(torch.zeros(self.num_bands))
        else:
          self.num_bands = 1
          self.band_bounds = None 
          if self.monotonic_prior: 
             self.band_log_slope = nn.Parameter(torch.zeros(1))
        print("do norm", do_norm)
        if nn_w1 is not None:
          self.nh = nn_w1.shape[1]
        else:
          self.nh = nh
        xmin  = torch.from_numpy(xmin)
        xmax  = torch.from_numpy(xmax)
        xdiv = xmax - xmin
        self.register_buffer('xmin', xmin)
        self.register_buffer('xmax', xmax)
        self.register_buffer('xdiv', xdiv)
        self.nonlin =  nn.Softsign()
        # self.nonlin =  nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)
        self.mlp1 = nn.Linear(self.nx, self.nh)
        self.mlp2 = nn.Linear(self.nh, self.nh)
        if self.num_layers>2:
          self.mlp22 = nn.Linear(self.nh, self.nh)
        if self.num_layers>3:
          self.mlp23 = nn.Linear(self.nh, self.nh)
        if self.num_layers>4:
          self.mlp24 = nn.Linear(self.nh, self.nh)
        self.mlp3 = nn.Linear(self.nh, self.ny)
        self.lock_weights=lock_weights
        print("Number of g-points: {}, hidden neurons: {}, layers: {}, inputs: {}".format(self.ng, self.nh, self.num_layers, self.nx)) 
        if solar_source is not None:
          sw_solar_weights = torch.tensor(solar_source, device=device).unsqueeze(0)
          self.register_buffer('sw_solar_weights', sw_solar_weights)
        else:
          self.sw_solar_weights = nn.Parameter(torch.zeros(1, self.ng)) 
          self.softmax_dim1 = nn.Softmax(dim=1)
          rrtmgp_sw_solar_weights = torch.tensor(rrtmgp_sw_solar_source, device=device).unsqueeze(0)
          self.register_buffer('rrtmgp_sw_solar_weights', rrtmgp_sw_solar_weights)
          print("registered buffer rrtmgp_sw_solar_weights")

        if nn_w1 is not None: # this manual loading of parameters is only for rrtmgp
          if not self.is_rrtmgp:
            raise NotImplementedError("NN weights (from netCDF?) provided manually, only supported for RRTMGP-NN")
          self.mlp1.weight = torch.nn.Parameter(torch.from_numpy(nn_w1.T))
          self.mlp2.weight = torch.nn.Parameter(torch.from_numpy(nn_w2.T))
          self.mlp1.bias = torch.nn.Parameter(torch.from_numpy(nn_b1.T))
          self.mlp2.bias = torch.nn.Parameter(torch.from_numpy(nn_b2.T))
          self.mlp3.weight = torch.nn.Parameter(torch.from_numpy(nn_w3.T))
          self.mlp3.bias = torch.nn.Parameter(torch.from_numpy(nn_b3.T))

        if self.lock_weights:
            self.mlp1.weight.requires_grad = False; self.mlp1.bias.requires_grad = False
            self.mlp2.weight.requires_grad = False; self.mlp2.bias.requires_grad = False
            self.mlp3.weight.requires_grad = False; self.mlp3.bias.requires_grad = False
            if self.num_layers>2:
                self.mlp22.weight.requires_grad = False; self.mlp22.bias.requires_grad = False
            if self.num_layers>3:
                self.mlp23.weight.requires_grad = False; self.mlp23.bias.requires_grad = False
            if self.num_layers>4:
                self.mlp24.weight.requires_grad = False; self.mlp24.bias.requires_grad = False
            if not is_longwave:
                self.sw_solar_weights.requires_grad = False     
            print("weights locked")

        self.to(device)
        if self.is_rrtmgp:
            self.powfac = 8 
        else:
            if self.do_final_tau_sigmoid:
                self.powfac = 8
            else:
                self.powfac = 8
        # coeff=1e-17
        if self.is_longwave:
            if self.do_final_tau_sigmoid:
                self.coeff=1e-21
            else:
                self.coeff=1e-18
        else:
            if self.do_final_tau_sigmoid:
                self.coeff=1e-21
            else:
                self.coeff=1e-17

        # RRTMGP Planck lookup information is needed for both the original
        # 128-g-point RRTMGP(-NN) representation and reduced learned LW
        # representations with more than one physical band.
        self.needs_planck_table = self.is_longwave and (
            self.is_rrtmgp
            or self.num_bands > 1)

        if self.needs_planck_table:
            if rrtmgp_coeff_file_lw is None:
                raise ValueError(
                    "rrtmgp_coeff_file_lw must be provided for the native "
                    "RRTMGP LW model or a reduced multi-band LW model"
                )

            with xr.open_dataset(rrtmgp_coeff_file_lw) as ds:
                totplnk = np.asarray(ds["totplnk"].values, dtype=np.float32)
                temp_ref = np.asarray(ds["temp_ref"].values, dtype=np.float32)
                if self.is_rrtmgp:
                    bnd_limits_gpt = np.asarray(
                        ds["bnd_limits_gpt"].values, dtype=np.int64
                    )

            # totplnk shape: (nband=16, ntemp=196)
            self.nbnd_lw = totplnk.shape[0]
            ntemp_planck = totplnk.shape[1]
            self.register_buffer("totplnk", torch.from_numpy(totplnk))

            self.temp_ref_min_planck = float(temp_ref[0])
            self.temp_ref_max_planck = float(temp_ref[-1])
            self.totplnk_delta = (
                (self.temp_ref_max_planck - self.temp_ref_min_planck)
                / float(ntemp_planck - 1)
            )

            print(
                f"LW Planck lookup: Tmin={self.temp_ref_min_planck}, "
                f"Tmax={self.temp_ref_max_planck}, "
                f"dT={self.totplnk_delta}, "
                f"shape={totplnk.shape}"
            )

            if self.is_rrtmgp:
                # bnd_limits_gpt is (16, 2), 1-based inclusive in the RRTMGP file.
                # Build zero-based g-point -> native LW band mapping.
                gpt_to_band = np.empty(self.ng, dtype=np.int64)
                for ibnd, (gpt_start, gpt_end) in enumerate(bnd_limits_gpt):
                    i0 = int(gpt_start) - 1
                    i1 = int(gpt_end)
                    gpt_to_band[i0:i1] = ibnd
                self.register_buffer("gpt_to_band", torch.from_numpy(gpt_to_band))

            else:
                ref_bounds = self.rrtmgp_bounds
                model_bounds = self.band_bounds

                grouped_totplnk = []
                for ib in range(len(ref_bounds) - 1):
                    g0 = ref_bounds[ib]
                    g1 = ref_bounds[ib + 1]
                    i0 = RRTMGP_GPT_BOUNDS_LW.index(g0)
                    i1 = RRTMGP_GPT_BOUNDS_LW.index(g1)
                    grouped_totplnk.append(self.totplnk[i0:i1].sum(dim=0))

                self.register_buffer(
                    "totplnk_model_bands",
                    torch.stack(grouped_totplnk, dim=0),
                )

                model_gpt_to_band = torch.empty(self.ng, dtype=torch.long)
                for ib in range(len(model_bounds) - 1):
                    model_gpt_to_band[model_bounds[ib]:model_bounds[ib + 1]] = ib
                self.register_buffer("model_gpt_to_band", model_gpt_to_band)

                print(
                    "Reduced LW Planck bands:", ref_bounds,
                    "learned g-point bounds:", model_bounds,
                    "grouped totplnk shape:", tuple(self.totplnk_model_bands.shape),
                )


    def normalize_planck_fraction(self, raw):
        if self.band_bounds is None:
            return torch.softmax(raw, dim=-1)

        pieces = []

        for iband in range(len(self.band_bounds) - 1):
            i0 = self.band_bounds[iband]
            i1 = self.band_bounds[iband + 1]

            pieces.append(
                torch.softmax(raw[..., i0:i1], dim=-1)
            )

        return torch.cat(pieces, dim=-1)

    def get_monotonic_shape_factor(self, device, dtype):
        """
        Returns shape factor of shape (1, 1, ng), increasing within each band.

        Each band has its own learned exponential steepness.
        The factor is normalized so the mean within each band is ~1, avoiding
        a strong change in overall optical-depth scale.
        """
        # if self.band_bounds is None:
        #     return 1.0

        # Positive steepness per band
        slope_per_band = torch.nn.functional.softplus(self.band_log_slope)

        if self.band_bounds is None:
            band_coord = torch.linspace(0.0, 1.0, self.ng, device=device, dtype=dtype)
            # Exponential ramp within each band
            # print("shape 1", band_coord.shape, "2", slope_per_band.shape)
            shape = torch.exp(slope_per_band * band_coord)
            return shape
        else:
            # Map each g-point to its band's slope
            slope_g = slope_per_band[self.band_index].reshape(1, 1, self.ng)

            # Exponential ramp within each band
            shape = torch.exp(slope_g * self.band_coord)

            # Normalize each band so mean factor in that band is 1.
            pieces = []
            for iband in range(self.num_bands):
                i0 = self.band_bounds[iband]
                i1 = self.band_bounds[iband + 1]

                s = shape[..., i0:i1]
                s = s / s.mean(dim=-1, keepdim=True)
                pieces.append(s)

        return torch.cat(pieces, dim=-1)

    def get_solar_weights(self):
        if self.is_rrtmgp:
          return self.sw_solar_weights
        else:
          if self.num_bands==1:
            solar_weights = torch.softmax(self.sw_solar_weights,dim=-1)
          else:
            # Compute target band fractions from RRTMGP solar source
            # self.rrtmgp_sw_solar_source: (1, 112) or (112,)
            rrtmgp_src = self.rrtmgp_sw_solar_weights.reshape(-1)  # (112,)
            total = rrtmgp_src.sum()
            p_b = torch.stack([
                rrtmgp_src[self.rrtmgp_bounds[b]:self.rrtmgp_bounds[b+1]].sum() / total
                for b in range(self.num_bands)
            ])  # (nband,) — target fraction of total flux for each band

            # For each band: softmax over the raw learned weights within that band,
            # then scale so the band sums to its RRTMGP target fraction p_b
            raw = self.sw_solar_weights.reshape(-1)  # (ng,)
            band_weights = torch.cat([
                torch.softmax(raw[self.band_bounds[b]:self.band_bounds[b+1]], dim=0) * p_b[b]
                for b in range(self.num_bands)
            ], dim=0)  # (ng,) — sums to 1.0 overall
            # print("shape band weights", band_weights.shape)
            return band_weights.unsqueeze(0)  # (1, ng) matching RRTMGP format
        return solar_weights
    
    def _forward_mlp(self, x: torch.Tensor) -> torch.Tensor:
            x = self.mlp1(x)
            x = self.nonlin(x)
            x = self.mlp2(x)
            x = self.nonlin(x)
            if self.has_layer3:
                x = self.mlp22(x)
                x = self.nonlin(x)
            if self.has_layer4:
                x = self.mlp23(x)
                x = self.nonlin(x)
            if self.has_layer5:
                x = self.mlp24(x)
                x = self.nonlin(x)
            x = self.mlp3(x)
            return x

    def forward(self, x: torch.Tensor, col_dry: torch.Tensor):
        if not torch.jit.is_scripting() and x.is_cuda and self.use_fp16:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                x = self._forward_mlp(x)
            x = x.float()
        else:
            x = self._forward_mlp(x)

        if self.is_longwave:
            tau, pfrac = x.chunk(2, -1)
            if self.is_rrtmgp:
                pfrac = torch.square(pfrac)
            else:
                pfrac = self.normalize_planck_fraction(pfrac)
        else:
            tau = x

        if self.monotonic_prior:
            tau = tau * self.get_monotonic_shape_factor(tau.device, tau.dtype)

        if self.do_final_tau_sigmoid:
            tau = F.sigmoid(tau)

        if self.do_norm:
            tau = self.ystd * tau + self.ymean

        tau = col_dry * torch.pow(tau, self.powfac)

        if not self.is_rrtmgp:
            tau = tau * self.coeff

        if self.is_longwave:
            return tau, pfrac
        return tau
        

class rrtmgp_gasopt_mlp(nn.Module):
    # additional_mlp: Final[bool]
    is_longwave: Final[bool]
    lock_weights: Final[bool]
    change_last_layer: Final[bool]
    is_rrtmgp: Final[bool]
    needs_planck_table: Final[bool]
    def __init__(self, device,
                xmin, xmax, ymean, ystd,
                nn_w1, nn_w2, nn_w3,
                nn_b1, nn_b2, nn_b3, 
                # lock_weights=True,
                num_outputs_desired,
                is_longwave=True,
                rrtmgp_coeff_file_lw=None):
        super(rrtmgp_gasopt_mlp, self).__init__()
        self.nx = xmin.shape[0]
        self.ny = ymean.shape[0]
        self.is_longwave=is_longwave
        if self.is_longwave:
            self.ng = self.ny//2
        else:
            self.ng = self.ny
        self.is_rrtmgp=True
        self.change_last_layer = False
        if self.ng != num_outputs_desired:
            print("Number of g-points in existing gas optics model doesn't match desired, changing last layer so that ng={}".format(num_outputs_desired))
            self.ng = num_outputs_desired
            self.change_last_layer=True
            if self.is_longwave:
                self.ny = 2*self.ng
                self.softmax = nn.Softmax(dim=2)
            else:
                self.ny = self.ng
        self.nh = nn_w1.shape[1]
        xmin  = torch.from_numpy(xmin)
        xmax  = torch.from_numpy(xmax)
        xdiv = xmax - xmin
        self.register_buffer('xmin', xmin)
        self.register_buffer('xmax', xmax)
        self.register_buffer('xdiv', xdiv)
        ymean = torch.from_numpy(ymean[0:self.ng])
        ystd  = torch.from_numpy(ystd[0:self.ng])
        if self.change_last_layer:
            # ymean[:] = 0.0
            # ystd[:] = 1.0# 0.0005#1.0
            if self.is_longwave:
              self.ymean = nn.Parameter(torch.Tensor(self.ng))
              self.ystd  = nn.Parameter(torch.Tensor(self.ng))
              print("Changing last layer and using adaptable normalization coefficients!!")
            else:
              # ymean[:] = 0.0
              # ystd[:] = 1.0# 0.0005#1.0  
              self.register_buffer('ymean', ymean)
              self.register_buffer('ystd', ystd)
        else:
            self.register_buffer('ymean', ymean)
            self.register_buffer('ystd', ystd)
        self.softsign =  nn.Softsign()
        self.mlp1 = nn.Linear(self.nx, self.nh)
        self.mlp2 = nn.Linear(self.nh, self.nh)
        self.mlp3 = nn.Linear(self.nh, self.ny)
        self.lock_weights=True #lock_weights
        # if self.ng != self.ng0:
        #     self.additional_mlp = True
        #     self.mlp4 = nn.Linear(self.ny, self.ng*2)
        #     print("Number of spectral points in model doesn't match desired, adding additional mLP")
        # else:
        #     self.additional_mlp = False 
        print("gasopt_mlp_lw number of g-points: {}, hidden neurons: {}, inputs: {}".format(self.ng, self.nh, self.nx)) 

        self.mlp1.weight = torch.nn.Parameter(torch.from_numpy(nn_w1.T))
        self.mlp2.weight = torch.nn.Parameter(torch.from_numpy(nn_w2.T))
        self.mlp1.bias = torch.nn.Parameter(torch.from_numpy(nn_b1.T))
        self.mlp2.bias = torch.nn.Parameter(torch.from_numpy(nn_b2.T))
        if not self.change_last_layer:
            self.mlp3.weight = torch.nn.Parameter(torch.from_numpy(nn_w3.T))
            self.mlp3.bias = torch.nn.Parameter(torch.from_numpy(nn_b3.T))
        if self.lock_weights:
          self.mlp1.weight.requires_grad = False; self.mlp1.bias.requires_grad = False
          self.mlp2.weight.requires_grad = False; self.mlp2.bias.requires_grad = False
          if not self.change_last_layer:
            self.mlp3.weight.requires_grad = False; self.mlp3.bias.requires_grad = False

        self.needs_planck_table = self.is_longwave 

        if self.needs_planck_table:
            if rrtmgp_coeff_file_lw is None:
                raise ValueError("rrtmgp_coeff_file_lw must be provided for the native RRTMGP LW model")

            with xr.open_dataset(rrtmgp_coeff_file_lw) as ds:
                totplnk = np.asarray(ds["totplnk"].values, dtype=np.float32)
                temp_ref = np.asarray(ds["temp_ref"].values, dtype=np.float32)
                if self.is_rrtmgp:
                    bnd_limits_gpt = np.asarray(
                        ds["bnd_limits_gpt"].values, dtype=np.int64
                    )

            # totplnk shape: (nband=16, ntemp=196)
            self.nbnd_lw = totplnk.shape[0]
            ntemp_planck = totplnk.shape[1]
            self.register_buffer("totplnk", torch.from_numpy(totplnk))

            self.temp_ref_min_planck = float(temp_ref[0])
            self.temp_ref_max_planck = float(temp_ref[-1])
            self.totplnk_delta = (
                (self.temp_ref_max_planck - self.temp_ref_min_planck)
                / float(ntemp_planck - 1)
            )

            print(
                f"LW Planck lookup: Tmin={self.temp_ref_min_planck}, "
                f"Tmax={self.temp_ref_max_planck}, "
                f"dT={self.totplnk_delta}, "
                f"shape={totplnk.shape}"
            )

            # bnd_limits_gpt is (16, 2), 1-based inclusive in the RRTMGP file.
            # Build zero-based g-point -> native LW band mapping.
            gpt_to_band = np.empty(self.ng, dtype=np.int64)
            for ibnd, (gpt_start, gpt_end) in enumerate(bnd_limits_gpt):
                i0 = int(gpt_start) - 1
                i1 = int(gpt_end)
                gpt_to_band[i0:i1] = ibnd
            self.register_buffer("gpt_to_band", torch.from_numpy(gpt_to_band))


        self.to(device)
  
    def interpolate_totplnk(self, temperature: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        """
        Interpolate RRTMGP total Planck irradiance by band.

        Parameters
        ----------
        temperature
            Any shape (...), in K.

        Returns
        -------
        planck_band
            Shape (..., nbnd_lw), in the same units as totplnk.
        """
        if self.needs_planck_table:
          if table is None:
              table = self.totplnk

          # Match the lookup-table range.
          T = torch.clamp(
              temperature,
              min=self.temp_ref_min_planck,
              max=self.temp_ref_max_planck,
          )

          # Floating-point location in the 196-point table.
          fidx = (
              (T - self.temp_ref_min_planck)
              / self.totplnk_delta
          )

          idx0 = torch.floor(fidx).long()
          idx0 = torch.clamp(idx0, 0, table.shape[1] - 2)

          idx1 = idx0 + 1
          frac = fidx - idx0.to(fidx.dtype)

          # table: (nband, ntemp)
          #
          # Indexing by idx0 gives:
          #     (nband, ...)
          p0 = table[:, idx0]
          p1 = table[:, idx1]

          frac = frac.unsqueeze(0)

          planck = p0 + frac * (p1 - p0)
          # RRTMGP totplnk contains band-integrated Planck radiance.
          # Convert radiance to hemispheric irradiance/flux:
          #     F_band = pi * B_band
          planck = torch.pi * planck
          # Move band dimension from first to last:
          #     (nband, ...) -> (..., nband)
          # dims = list(range(1, planck.ndim)) + [0]
          return planck.movedim(0, -1) #planck.permute(*dims)
        else:
          return temperature # dummy
        
    def forward(self, x, col_dry):
        x = self.mlp1(x)
        x = self.softsign(x)
        x = self.mlp2(x)
        x = self.softsign(x)
        x = self.mlp3(x)
        # if self.additional_mlp:
        #     x = self.mlp4(x)

        if self.is_longwave:
            tau, pfrac = x.chunk(2,-1)
            pfrac = torch.square(pfrac)
            if self.change_last_layer:
                pfrac = self.softmax(pfrac)
        else:
            tau = x 

        # if col_dry is not None:
        # print("shape coldry", col_dry.shape, "tau", tau.shape, "ystd", self.ystd.shape)
        tau = col_dry * torch.pow(self.ystd*tau + self.ymean,8)
        # if self.change_last_layer:
        #     tau = 1e-19*tau 
    #    ! Postprocess absorption output: reverse standard scaling and square root scaling
    #    tau(igpt,ilay,icol) = (ystd(igpt) * outp_both(igpt,ilay,icol) + ymeans(igpt))**8
    #    ! Optical depth from cross-sections
    #    tau(igpt,ilay,icol) = tau(igpt,ilay,icol)*col_dry_wk(ilay,icol)
        if self.is_longwave:
            return tau, pfrac
        else:
            return tau
        

def rrtmgp_bounds_to_wavenum_bounds(rrtmgp_band_bounds, is_longwave):
    """
    Convert custom band boundaries expressed in RRTMGP g-point space
    (e.g. [0, 29, 80, 89, 102, 112]) to wavenumber boundaries (cm-1),
    using the actual RRTMGP band edges — not nominal design targets.

    Each boundary g must coincide with an RRTMGP band edge (i.e. g must
    appear in RRTMGP_GPT_BOUNDS_SW); raises if not, since a non-aligned
    boundary cannot be represented exactly in RRTMGP g-point space.
    """
    wavenum_bounds = []
    for g in rrtmgp_band_bounds:
        if g == 0:
            wavenum_bounds.append(RRTMGP_WAVENUM_LOW_SW[0])      # 820
        elif g == 112:
            wavenum_bounds.append(RRTMGP_WAVENUM_HIGH_SW[-1])    # 50000
        elif g == 128:
            wavenum_bounds.append(RRTMGP_WAVENUM_HIGH_LW[-1])  
        else:
            if is_longwave:
              assert g in RRTMGP_GPT_BOUNDS_LW, (
                  f"g-point boundary {g} does not align with any RRTMGP band edge "
                  f"{RRTMGP_GPT_BOUNDS_LW}. Custom band boundaries must coincide with "
                  f"RRTMGP band edges."
              )
              band_idx = RRTMGP_GPT_BOUNDS_LW.index(g)
              # g is the END of band (band_idx - 1) and START of band band_idx
              # Use the wavenumber at that shared edge
              wavenum_bounds.append(RRTMGP_WAVENUM_LOW_LW[band_idx])
            else:
              assert g in RRTMGP_GPT_BOUNDS_SW, (
                  f"g-point boundary {g} does not align with any RRTMGP band edge "
                  f"{RRTMGP_GPT_BOUNDS_SW}. Custom band boundaries must coincide with "
                  f"RRTMGP band edges."
              )
              band_idx = RRTMGP_GPT_BOUNDS_SW.index(g)
              # g is the END of band (band_idx - 1) and START of band band_idx
              # Use the wavenumber at that shared edge
              wavenum_bounds.append(RRTMGP_WAVENUM_LOW_SW[band_idx])
    return wavenum_bounds

def load_reduced_gas_optics_model(
    checkpoint_path: str,
    device: torch.device,
    is_longwave=False,
) -> mlp_gasopt_inlined_processing:
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model_state_dict"]
    # print(ckpt)
    # print("state", state)
    if "mlp24.weight" in state:
        print("Key mlp24 exists, setting num_layers to 5")
        num_layers = 5
    elif "mlp23.weight" in state:
        print("Key mlp23 exists, setting num_layers to 4")
        num_layers = 4
    elif "mlp22.weight" in state:
        print("Key mlp22 exists, setting num_layers to 3")
        num_layers = 3
    else:
        print("Weights for mlp_23, mlp_22 missing; setting num_layers to 2")
        num_layers = 2

    # Recover architecture from weight shapes
    ng = state["mlp3.weight"].shape[0]
    nh = state["mlp1.weight"].shape[0]
    if is_longwave: ng = ng // 2

    do_norm     = ckpt.get("do_norm",     False)
    band_bounds = ckpt.get("band_bounds", None)
    rrtmgp_band_bounds = ckpt.get("rrtmgp_band_bounds", None)

    if rrtmgp_band_bounds == None:
        print("rrtmgp_band_bounds was missing from state, trying to infer from filename")

        import re

        match = re.search(r"bnd([0-9-]+)_ng", checkpoint_path)
        if is_longwave:
            rrtmgp_gpt_bounds = RRTMGP_GPT_BOUNDS_LW
        else:
            rrtmgp_gpt_bounds = RRTMGP_GPT_BOUNDS_SW

        if match:
            rrtmgp_band_bounds = [int(x) for x in match.group(1).split("-")]
            rrtmgp_band_bounds = [0] + rrtmgp_band_bounds + rrtmgp_gpt_bounds[-1:]
        else:
            rrtmgp_band_bounds = []
        
    # # wavenum_bounds = ckpt.get("wavenum_bounds", None)
    # wavenum_bounds = rrtmgp_bounds_to_wavenum_bounds(rrtmgp_band_bounds, is_longwave)
  
    print("BAND BOUNDS", band_bounds, "RRTMGP BANDS", rrtmgp_band_bounds)#, "wavenum_bounds", wavenum_bounds)

    xmin = state["xmin"].cpu().numpy()
    xmax = state["xmax"].cpu().numpy()

    if is_longwave:
        lock_weights=True
        # lock_weights=False 
    else:
        # lock_weights=False 
        lock_weights=True

    rrtmgp_coeff_file_lw=None
    if is_longwave and "bnd" in checkpoint_path:
            rrtmgp_coeff_file_lw="data/rrtmgp-data-lw-g128-210809.nc"

    model = mlp_gasopt_inlined_processing(
        device=device,
        xmin=xmin,
        xmax=xmax,
        ymean=None,
        ystd=None,
        nn_w1=None, nn_w2=None, nn_w3=None,
        nn_b1=None, nn_b2=None, nn_b3=None,
        solar_source=None,
        band_bounds=band_bounds,
        rrtmgp_bounds_in=rrtmgp_band_bounds,
        lock_weights=lock_weights,
        ng=ng,
        num_layers=num_layers,
        nh=nh,
        do_norm=do_norm,
        is_longwave=is_longwave,
        rrtmgp_coeff_file_lw=rrtmgp_coeff_file_lw,
    )

    # model.load_state_dict(state)
    model.load_state_dict(state, strict=False)
    model.eval()
    summary(model)

    print(f"Loaded gas optics model from {checkpoint_path}")
    print(f"  ng={ng}, nh={nh}, do_norm={do_norm}, band_bounds={band_bounds}")

    return model
    

def load_gas_optics_model(gasopt_file, device, num_outputs_desired):#, lock_weights):
    import xarray as xr
    ds = xr.open_dataset(gasopt_file)
    input_str = ds.nn_inputs
    if 'cfc11' in input_str.values:
        is_longwave=True 
    else: 
        is_longwave=False 

    nn_w1 = ds['nn_weights_1'][:].values
    nn_w2 = ds['nn_weights_2'][:].values
    nn_w3 = ds['nn_weights_3'][:].values

    nn_b1 = ds['nn_bias_1'][:].values
    nn_b2 = ds['nn_bias_2'][:].values
    nn_b3 = ds['nn_bias_3'][:].values

    ynorm_lw_mean = ds['nn_output_coeffs_mean'][:].values 
    ynorm_lw_std =  ds['nn_output_coeffs_std'][:].values 

    xnorm_lw_max = ds['nn_input_coeffs_max'][:].values 
    xnorm_lw_min =  ds['nn_input_coeffs_min'][:].values 
    # ng = 32

    rrtmgp_coeff_file_lw=None
    if is_longwave:
        rrtmgp_coeff_file_lw="data/rrtmgp-data-lw-g128-210809.nc"
        
    nn = rrtmgp_gasopt_mlp(device, xnorm_lw_min, xnorm_lw_max, 
                        ynorm_lw_mean, ynorm_lw_std,
                        nn_w1, nn_w2, nn_w3,
                        nn_b1, nn_b2, nn_b3, num_outputs_desired=num_outputs_desired, 
                        is_longwave=is_longwave, 
                        rrtmgp_coeff_file_lw=rrtmgp_coeff_file_lw)#, lock_weights=lock_weights)
    infostr = summary(nn)
    return nn 

def eliq(T):
    """
    Function taking temperature (in K) and outputting liquid saturation
    pressure (in hPa) using a polynomial fit
    """
    a_liq = np.array([-0.976195544e-15,-0.952447341e-13,0.640689451e-10,
                              0.206739458e-7,0.302950461e-5,0.264847430e-3,
                              0.142986287e-1,0.443987641,6.11239921])
    c_liq = -80
    T0 = 273.16
    return 100*np.polyval(a_liq,np.maximum(c_liq,T-T0))

def eice(T):
    """
    Function taking temperature (in K) and outputting ice saturation
    pressure (in hPa) using a polynomial fit
    """
    a_ice = np.array([0.252751365e-14,0.146898966e-11,0.385852041e-9,
                      0.602588177e-7,0.615021634e-5,0.420895665e-3,
                      0.188439774e-1,0.503160820,6.11147274])
    c_ice = np.array([273.15,185,-100,0.00763685,0.000151069,7.48215e-07])
    T0 = 273.16
    return (T>c_ice[0])*eliq(T)+\
    (T<=c_ice[0])*(T>c_ice[1])*100*np.polyval(a_ice,T-T0)+\
    (T<=c_ice[1])*100*(c_ice[3]+np.maximum(c_ice[2],T-T0)*\
                       (c_ice[4]+np.maximum(c_ice[2],T-T0)*c_ice[5]))
     

def relative_to_specific_humidity_climsim(rh, temp, pressure):
    """
    Convert relative humidity to specific humidity using numpy arrays
    
    Args:
        rh : Relative humidity as a fraction (0-1)
        temp : Temperature in Kelvin
        pressure : Pressure in Pa (Pascals)
    
    Returns:
        Specific humidity (kg water vapor / kg total air)
    """

    T0 = 273.16 # Freezing temperature in standard conditions
    T00 = 253.16 # Temperature below which we use e_ice
    omega = (temp - T00) / (T0 - T00)
    omega = np.maximum( 0, np.minimum( 1, omega ))
    esat =  omega * eliq(temp) + (1-omega) * eice(temp)
    Rd = 287 # Specific gas constant for dry air
    Rv = 461 # Specific gas constant for water vapor    
    qvs = (Rd*esat)/(Rv*pressure)
    # state_rh = ds['state_q0001']/qvs
    # rh = q / qvs 
    q = rh*qvs
    
    # print("q new max mean", np.max(q), np.mean(q))

    return q


def relative_to_specific_humidity(rh, temp, pressure):
    """
    Convert relative humidity to specific humidity using PyTorch tensors.
    
    Args:
        rh (torch.Tensor): Relative humidity as a fraction (0-1)
        temp (torch.Tensor): Temperature in Kelvin
        pressure (torch.Tensor): Pressure in Pa (Pascals)
    
    Returns:
        torch.Tensor: Specific humidity (kg water vapor / kg total air)
    
    Notes:
        - Uses Clausius-Clapeyron relation for saturation vapor pressure
        - Computes temperature-dependent latent heat of vaporization
        - All calculations performed in Kelvin (no temperature conversion)
    """
    
    # Constants
    es0 = 611.2  # Reference saturation vapor pressure at T0 (Pa)
    T0 = 273.15  # Reference temperature (K) - triple point of water
    Rv = 461.5   # Specific gas constant for water vapor (J/(kg·K))
    
    # Gas constant ratio (water vapor / dry air)
    epsilon = 0.622  # kg/kg
    
    # Temperature-dependent latent heat of vaporization (J/kg)
    # Linear relationship: Lv = Lv0 + a * (T - T0)
    # where Lv0 = 2.501e6 J/kg at 273.15K, and a ≈ -2370 J/(kg·K)
    Lv0 = 2.501e6  # Latent heat at reference temperature (J/kg)
    a = -2370.0    # Temperature coefficient (J/(kg·K))
    
    Lv = Lv0 + a * (temp - T0)
    
    # Calculate saturation vapor pressure using Clausius-Clapeyron relation
    # es = es0 * exp((Lv/Rv) * (1/T0 - 1/T))
    e_sat = es0 * torch.exp((Lv / Rv) * (1/T0 - 1/temp))
    
    # Calculate actual vapor pressure
    e_actual = rh * e_sat
    
    # Calculate specific humidity
    # q = (epsilon * e) / (p - e * (1 - epsilon))
    specific_humidity = (epsilon * e_actual) / (pressure - e_actual * (1 - epsilon))
    
    return specific_humidity
    

def specific_to_relative_humidity(sh, temp, pressure, return_excess=False):
    """
    Convert specific humidity to relative humidity using PyTorch tensors.
    
    Args:
        sh (torch.Tensor): Specific humidity (kg water vapor / kg total air)
        temp (torch.Tensor): Temperature in Kelvin
        pressure (torch.Tensor): Pressure in Pa (Pascals)
        return_excess (bool): If True, return excess humidity instead of clamped RH
    
    Returns:
        torch.Tensor: 
            If return_excess=False: Relative humidity as a fraction (0-1), clamped
            If return_excess=True: Excess specific humidity (kg/kg) when supersaturated,
                                   0 when RH <= 1.0
    
    Notes:
        - Uses Clausius-Clapeyron relation for saturation vapor pressure
        - Latent heat of vaporization varies linearly with temperature
        - All calculations performed in Kelvin
        - Excess humidity represents water that would condense out
    """
    
    # Constants
    # Reference temperature and saturation vapor pressure
    T0 = 273.16  # K (triple point of water)
    es0 = 611.2  # Pa (saturation vapor pressure at T0)
    
    # Gas constant for water vapor
    Rv = 461.5  # J/(kg·K)
    
    # Latent heat of vaporization with temperature dependence
    # Lv = Lv0 + a * (T - T0)
    Lv0 = 2.501e6  # J/kg (latent heat at 0°C/273.15K)
    a = -2370.0  # J/(kg·K) (temperature coefficient)
    
    Lv = Lv0 + a * (temp - T0)
    
    # Calculate saturation vapor pressure using Clausius-Clapeyron
    # es = es0 * exp((Lv/Rv) * (1/T0 - 1/T))
    e_sat = es0 * torch.exp((Lv / Rv) * (1.0 / T0 - 1.0 / temp))
    
    # Gas constant ratio (water vapor / dry air)
    epsilon = 0.622  # kg/kg
    
    # Calculate actual vapor pressure from specific humidity
    # From: q = (epsilon * e) / (p - e * (1 - epsilon))
    # Solving for e: e = (q * p) / (epsilon + q * (1 - epsilon))
    e_actual = (sh * pressure) / (epsilon + sh * (1 - epsilon))
    
    if return_excess:
      # Calculate saturation specific humidity
      # q_sat = (epsilon * e_sat) / (p - e_sat * (1 - epsilon))
      sh_sat = (epsilon * e_sat) / (pressure - e_sat * (1 - epsilon))
      
      # Excess is the amount above saturation (0 if not supersaturated)
      excess = torch.where(sh > sh_sat, sh - sh_sat, torch.zeros_like(sh))
      return excess
    else:
      # Calculate relative humidity (unclamped)
      rh = e_actual / e_sat
      rh = torch.clamp(rh, 0.0, 1.0)
      return rh

class train_or_eval_one_epoch:
    def __init__(self, dataloader, 
                 model, 
                 device, dtype,
                 cfg, 
                 metrics_det, metric_h_con, metric_wcon, metric_rh,
                 batch_size = 384, train=True, model_is_stochastic=False):
        super().__init__()
        self.loader = dataloader
        self.batch_size = batch_size
        self.train = train
        self.report_freq = 800
        self.model = model
        self.device = device
        self.dtype = dtype
        self.cfg = cfg 
        if self.cfg.use_scaler:
            # scaler = torch.amp.GradScaler(autocast = True)
            self.scaler = torch.amp.GradScaler(self.device.type)
        if self.train:
            self.replay = self.cfg.train_replay 
        else:
            self.replay = self.cfg.val_replay
        if (not self.cfg.include_prev_outputs) and self.replay in ["full", "mixed"]:
            raise NotImplementedError()
        # if self.cfg.mp_mode>0:
        self.ny_pp = 6 # Regardless of MP constraint, 6 postprocessed output features per level
        # Loss functions to be computed, possibly part of overall loss or just monitored
        self.metrics_det = metrics_det
        self.metric_h_con = metric_h_con
        self.metric_wcon = metric_wcon
        self.metric_rh = metric_rh
        self.metric_R2 =  R2Score().to(self.device) 
        gel_lambda_prec = cfg.gel_lambda_prec
        self.metric_precip_gel = metrics.get_GEL_precip(gel_lambda_prec)
        self.metric_gel = metrics.get_GEL(250.0)
        # The computed values of various metrics are stored at the end
        self.metrics = {}
        
        if self.cfg.ensemble_size>1:
            self.use_ensemble=True
        else:
            self.use_ensemble=False
            
        if abs(self.cfg.mp_mode)>0:
            self.use_mp_constraint=True
        else:
            self.use_mp_constraint=False 

        self.model_is_stochastic = model_is_stochastic 
        if self.batch_size==384:
            self.epoch_bias_collev = np.zeros((384,  self.model.nlev,  self.ny_pp))
            self.epoch_bias_collev_night = np.zeros((384,  self.model.nlev,  self.ny_pp))

    def eval_one_epoch(self, lossf, optim, epoch, timesteps=1, lr_scheduler=None):
        report_freq = self.report_freq
        # Initialize per-epoch metrics to zero (there's LOTS!)
        running_loss = running_energy = running_water = running_wcon = running_wcon_true=0.0
        running_var = running_det = running_bias = running_precip = running_rh_mse= running_cldpath=0.0
        running_qv_pos = running_qn_pos = running_precip_neg = 0.0
        epoch_loss = epoch_mse = epoch_huber = epoch_mae = 0.0
        epoch_R2precc = epoch_R2netsw = epoch_R2netsw_clearsky = epoch_R2flwds = 0.0
        epoch_R2flwds_clearsky = epoch_bias_heating_top = epoch_r2_lev = 0.0
        epoch_hcon = epoch_wcon = epoch_wcon_long = epoch_rh_mse = 0.0
        epoch_ens_var = epoch_det_skill = epoch_spreadskill = 0.0
        epoch_bias_lev = epoch_bias_sfc = epoch_bias_heating = epoch_bias_heating_night_top = 0.0
        epoch_bias_clw = epoch_bias_cli = epoch_bias_flwds = 0.0
        epoch_bias_flwds_clearsky = epoch_bias_netsw = epoch_bias_netsw_clearsky = 0.0
        epoch_bias_lev_tot = epoch_bias_perlev= 0.0
        epoch_mae_lev_clw = epoch_mae_lev_cli = 0.0
        epoch_rmse_perlev = epoch_prec_std_frac = epoch_hum_std_ratio = 0.0
        epoch_prec_99p_ratio = epoch_tend_99p_ratio = 0.0
        epoch_prec_99p_day = epoch_prec_99p_hour = 0.0
        epoch_prec_50p_day = epoch_accumprec = epoch_qn_pos=0.0; epoch_qv_pos=0.0
        prec_true_daily = []; prec_pred_daily = []
        prec_true_hourly = []; prec_pred_hourly = []; precip_neg_mse = 0.0
        epoch_dt_std = epoch_dq_std = epoch_q_err_corr = 0.0
        t_comp =0 
        t0_it = time.time()
        j = j2 = k = k2 = k3 = k_n = 0 
        mixing_ratio = 0.0
        device = self.device
        if self.train:
            enable_autocast = self.cfg.mp_autocast
        else:
            enable_autocast = False
        # torch.cuda.memory._record_memory_history(enabled='all')

        if self.cfg.optimizer == "adamwschedulefree":
            if self.train:
                optim.train()
            else:
                optim.eval()
        
        if self.cfg.autoregressive:
            preds_lay = []; preds_sfc = []
            targets_lay = []; targets_sfc = [] 
            x_sfc = [];  x_lay_raw = []
            yto_lay = []; yto_sfc = []
            x_true_prev = []; y_true_prev = []; y_pred_prev = []
            inds_rnd = 0; prev_outputs = 0 
            # rnn_mem = torch.zeros(self.batch_size*self.cfg.ensemble_size, self.model.nlev_mem, self.model.nh_mem, device=device)
            rnn_mem = torch.zeros(self.model.nlev_mem, self.batch_size*self.cfg.ensemble_size, self.model.nh_mem, device=device)

            if self.cfg.do_semi_online_training:
              x_pred = torch.zeros(self.batch_size*self.cfg.ensemble_size, self.model.nlev, 6, device=device)
              
            loss_update_start_index = 0# 60
        else:
            loss_update_start_index = 0
            
        # torch.autograd.set_detect_anomaly(True)
        losses=[]
        grads=[]     
        num_loss = 1
        if self.cfg.use_precip_accum_loss:
            num_loss += 1
        if self.cfg.use_precip_gel_loss:
            num_loss += 1
        if self.cfg.use_energy_loss: 
            num_loss += 1
        if self.cfg.use_water_loss:
            num_loss += 1
        if self.model_is_stochastic and self.cfg.use_det_loss:
            num_loss += 1

        # Option ar_noise_mode for training stochastic RNNs
        # 0 : Fully uncorrelated noise. The sampled noise (eps) used in the stochastic RNN has no temporal correlation, is
        # redrawn at every vertical level and for each RNN. Therefore no need to keep track of it outside the model
        # 1: Eps has temporal correlation (correlation time scale set by tau_t), 
        # but no vertical correlation (eps has a vertical dimension) and is not shared by the two RNNs 
        # 2: Eps has temporal correlation and no vertical correlation, and is shared between the two RNNs
        # 3: Fully correlated noise: temporal correlation, and eps is shared between the two RNN models and at all vertical levels
        if self.cfg.ar_noise_mode>0:
            use_ar_noise = True
            if self.cfg.ar_noise_mode==1:
                eps_prev = torch.rand(self.model.nlev, self.batch_size*self.cfg.ensemble_size, self.cfg.nneur[0], device=device)
                eps_prev2 = torch.rand(self.model.nlev, self.batch_size*self.cfg.ensemble_size, self.cfg.nneur[1], device=device)
                eps_prev = torch.stack((eps_prev,eps_prev2))
            elif self.cfg.ar_noise_mode==2:
                eps_prev = torch.rand(self.model.nlev, self.batch_size*self.cfg.ensemble_size, self.cfg.nneur[1], device=device)
            elif self.cfg.ar_noise_mode==3:
                eps_prev = torch.rand(self.batch_size*self.cfg.ensemble_size, self.cfg.nneur[1], device=device)
            eps_prev.requires_grad = False 
        else:
            use_ar_noise = False 

        # print("sw_solar_weights 0", self.model.gas_optics_model_sw1.get_solar_weights())    
        for i,data in enumerate(self.loader):
            # print("shape mem 2 {}".format(model.rnn_mem.shape))
            x_lay_chk, x_sfc_chk, targets_lay_chk, targets_sfc_chk, x_lay_raw_chk, yto_lay_chk, yto_sfc_chk  = data 

            x_lay_chk       = x_lay_chk.to(device)
            x_lay_raw_chk   = x_lay_raw_chk.to(device)
            x_sfc_chk       = x_sfc_chk.to(device)
            targets_sfc_chk = targets_sfc_chk.to(device)
            targets_lay_chk = targets_lay_chk.to(device)
            yto_lay_chk     = yto_lay_chk.to(device)
            yto_sfc_chk     = yto_sfc_chk.to(device)

            x_lay_chk       = torch.split(x_lay_chk, self.batch_size)
            x_lay_raw_chk   = torch.split(x_lay_raw_chk, self.batch_size)
            x_sfc_chk       = torch.split(x_sfc_chk, self.batch_size)
            targets_sfc_chk = torch.split(targets_sfc_chk, self.batch_size)
            targets_lay_chk = torch.split(targets_lay_chk, self.batch_size)
            yto_lay_chk     = torch.split(yto_lay_chk, self.batch_size)
            yto_sfc_chk     = torch.split(yto_sfc_chk, self.batch_size)

            torch.compiler.cudagraph_mark_step_begin()
            
            # to speed-up IO, we loaded chk=many batches, which now need to be divided into batches
            # each batch is one time step
            for ichunk in range(len(x_lay_chk)):
                x_lay0 = x_lay_chk[ichunk]
                x_lay_raw0 = x_lay_raw_chk[ichunk]
                x_sfc0 = x_sfc_chk[ichunk]
                target_lay0 = targets_lay_chk[ichunk]
                target_sfc0 = targets_sfc_chk[ichunk]
                yto_lay0 = yto_lay_chk[ichunk]
                yto_sfc0 = yto_sfc_chk[ichunk]

                tcomp0= time.time()    
                if self.cfg.do_semi_online_training:
                    if j>100:
                        # initialize X_pred = X_true where X = [T, qv, qliq, qice, u, v]
                        #
                        # at current time step k, use the time series of state variables and physics tendencies 
                        # to work out what the dynamics contribution was:
                        #  X_pred[k] = X_pred[k-1] + dX_phys_nn[k-1] + dX_dyn_k,
                        #       where the dynamics contribution
                        #  dX_dyn_k = (X_true[k] - X_true[k-1]) - dX_phys_true[k-1]
                        #           = (X_true[k] - X_true[k-1]) - y[k-1]
                            
                        #   NN is used autoregressively for k2 timesteps (rollout window)
                        #       dX_phys_nn[k], ysfc_phys_nn = NN(X_pred[k], L.S. forcings, surface inp., hidden memory)
                        #   until k=k2 then reset:
                        #      X_pred = X_true     
                        #      dX_phys = dX_phys_true 
                        # 

                    
                        dx_tot = x_lay_raw0[:,:,0:6] - x_true_prev
                        #                 dx_phys_true ( previous yto_lay0[:,:,0:6] )
                        dx_dyn = dx_tot - 1200*y_true_prev
                        #                      dx_phys_pred_prev
                        # print("j", j, "xpred1, ypred, dyn 1 mean",x_pred[:,:,1].mean().item(), y_pred_prev[:,:,1].mean().item(), dx_dyn[:,:,1].mean().item() )

                        # print("xpred0 1 min max mean", x_pred[:,:,1].min(), x_pred[:,:,1].max(), x_pred[:,:,1].mean() )
                        # print("xpred0 2 min max mean", x_pred[:,:,2].min(), x_pred[:,:,2].max(), x_pred[:,:,2].mean() )
                        x_pred = x_pred + 1200*y_pred_prev + dx_dyn
                        # print("y_pred_prev 2 min", 1200*y_pred_prev[:,:,2].min(), "max",1200*y_pred_prev[:,:,2].max() )

                        # print("xpred1 1 min max mean", x_pred[:,:,1].min(), x_pred[:,:,1].max(), x_pred[:,:,1].mean() )
                        # print("xpred1 2 min max mean", x_pred[:,:,2].min(), x_pred[:,:,2].max(), x_pred[:,:,2].mean() )

                        # x_lay_raw0[:,:,0:6] = x_pred
                        # x_lay_raw0 = torch.cat((x_pred, x_lay_raw0[:,:,6:]),dim=2)
                        # normalize 
                        # print("x0 true min max mean", x_lay0[:,:,0].min().item(), x_lay0[:,:,0].max().item(), x_lay0[:,:,0].mean().item())
                        # print("x1 true min max mean", x_lay0[:,:,1].min().item(), x_lay0[:,:,1].max().item(), x_lay0[:,:,1].mean().item())
                        # print("x1 true RAW min max mean", x_lay_raw0[:,:,1].min().item(), x_lay_raw0[:,:,1].max().item(), x_lay_raw0[:,:,1].mean().item())
                        # print("x2 true min max mean", x_lay0[:,:,2].min().item(), x_lay0[:,:,2].max().item(), x_lay0[:,:,2].mean().item())
                        # print("x3 true min max mean", x_lay0[:,:,3].min().item(), x_lay0[:,:,3].max().item(), x_lay0[:,:,3].mean().item())
                        # print("x4 true min max mean", x_lay0[:,:,4].min().item(), x_lay0[:,:,4].max().item(), x_lay0[:,:,4].mean().item())
                        # print("x5 true min max mean", x_lay0[:,:,5].min().item(), x_lay0[:,:,5].max().item(), x_lay0[:,:,5].mean().item())

                        x_pred_norm = x_pred.clone()
                        x_pred_norm = torch.clamp(x_pred_norm, min=0.0)
                        if self.cfg.cld_inp_transformation=="exp":
                            x_pred_norm[:,:,2] = 1 - torch.exp(-x_pred_norm[:,:,2] * self.model.lbd_qc)
                            x_pred_norm[:,:,3] = 1 - torch.exp(-x_pred_norm[:,:,3] * self.model.lbd_qi)
                        # print("xpred2 1 min max mean", x_pred_norm[:,:,1].min(), x_pred_norm[:,:,1].max(), x_pred_norm[:,:,1].mean() )
                        # print("xpred3 2 min max mean", x_pred_norm[:,:,2].min(), x_pred_norm[:,:,2].max(), x_pred_norm[:,:,2].mean() )
     
                        x_pred_norm = (x_pred_norm-self.model.xmean_lev[:,0:6])/self.model.xdiv_lev[:,0:6]
                        
                        x_lay0 = torch.cat((x_pred_norm, x_lay_raw0[:,:,6:]),dim=2)
                        # print("x0 pred min max mean", x_lay0[:,:,0].min().item(), x_lay0[:,:,0].max().item(), x_lay0[:,:,0].mean().item())
                        # print("x1 pred min max mean", x_lay0[:,:,1].min().item(), x_lay0[:,:,1].max().item(), x_lay0[:,:,1].mean().item())
                        # print("x2 pred min max mean", x_lay0[:,:,2].min().item(), x_lay0[:,:,2].max().item(), x_lay0[:,:,2].mean().item())
                        # print("x3 pred min max mean", x_lay0[:,:,3].min().item(), x_lay0[:,:,3].max().item(), x_lay0[:,:,3].mean().item())
                        # print("x4 pred min max mean", x_lay0[:,:,4].min().item(), x_lay0[:,:,4].max().item(), x_lay0[:,:,4].mean().item())
                        # print("x5 pred min max mean", x_lay0[:,:,5].min().item(), x_lay0[:,:,5].max().item(), x_lay0[:,:,5].mean().item())

                    else:
                        x_pred = x_lay_raw0[:,:,0:6] 
                        
                    y_true_prev = yto_lay0[:,:,0:6]
                    x_true_prev = x_lay_raw0[:,:,0:6]

                # x_lay_raw0 = x_lay_raw0[:,:,0:8]
                        
                if self.use_ensemble:
                  x_lay0 = torch.repeat_interleave(x_lay0.unsqueeze(0),repeats=self.cfg.ensemble_size,dim=0)
                  x_lay0 = x_lay0.flatten(0,1)
                  x_sfc0 = torch.repeat_interleave(x_sfc0.unsqueeze(0),repeats=self.cfg.ensemble_size,dim=0)
                  x_sfc0 = x_sfc0.flatten(0,1)
                  if self.cfg.model_type in ["physrad", "radflux"] or self.cfg.predict_fluxes: #or self.cfg.mp_mode==-2:
                    x_lay_raw1 = x_lay_raw0.unsqueeze(0)
                    x_lay_raw1 = torch.repeat_interleave(x_lay_raw1,repeats=self.cfg.ensemble_size,dim=0)
                    x_lay_raw1 = x_lay_raw1.flatten(0,1)
                else:
                    x_lay_raw1 = x_lay_raw0
                  # print("shape inp main", inputs_main.shape)          
                
                with torch.autocast(device_type=device.type, dtype=self.dtype, enabled=enable_autocast):#self.cfg.mp_autocast):
                    if j>timesteps:
                      if self.replay=="full":
                        # x_lay0 = torch.cat((x_lay0[:,:,0:-5], prev_outputs),dim=2)
                        if x_lay0.shape[-1] > 20:
                          x_lay0 = torch.cat((x_lay0[:,:,0:15], prev_outputs, x_lay0[:,:,20:]),dim=2)
                        else:
                          x_lay0 = torch.cat((x_lay0[:,:,0:-5], prev_outputs),dim=2)
                        # x_lay0[:,:,15:20] = prev_outputs 

                      elif self.replay=="mixed":
                        # x_lay0[:,:,-5:] = preds_lay0[:,:,0:5]
                        # x_lay0 = torch.cat((x_lay0[:,:,0:-5], prev_outputs),dim=2)
                        # use random_inds here
                        x_lay0_new = torch.clone(x_lay0)
                        # print("shape x0", x_lay0.shape, "[rnd], ", x_lay0_new[inds_rnd].shape)
                        # x_lay0_new[inds_rnd,:,-5:] = prev_outputs[inds_rnd,:,0:5]
                        x_lay0_new[inds_rnd,:,15:20] = prev_outputs[inds_rnd]
                        x_lay0 = x_lay0_new
                        
                    inp_list = [x_lay0, x_sfc0]
                    # rnn_mem[:,:,-1] = 0.0
                    if self.cfg.autoregressive:
                        # if self.cfg.model_type=="physrad":
                        #   if self.model.track_explicit_subgrid_states and (j%100==0):#j==0:
                        #   # if self.model.track_explicit_subgrid_states and j==0:
                        #     T_crm = torch.repeat_interleave(x_lay_raw1[:,self.model.ilev_crm:,0:1],repeats=self.model.nreg,dim=-1)
                        #     qn_crm = x_lay_raw1[:,self.model.ilev_crm:,2:3] + x_lay_raw1[:,self.model.ilev_crm:,3:4]
                        #     qn_crm = torch.repeat_interleave(qn_crm,repeats=self.model.nreg,dim=-1)
                        #     qv_crm = torch.repeat_interleave(x_lay_raw1[:,self.model.ilev_crm:,-1:],repeats=self.model.nreg,dim=-1)
                        #     if j==0:
                        #       rnn_mem = torch.stack((rnn_mem, T_crm, qv_crm, qn_crm),dim=0)
                        #     else:
                        #       # print("reset")
                        #       # T_crm0 = rnn_mem[1]; qv_crm0 = rnn_mem[2]; qn_crm0 = rnn_mem[3]; rnn_mem = rnn_mem[0]
                        #       # # bias_T = T_crm - T_crm0.mean(dim=-1,keepdim=True)
                        #       # # print("old T crm 100 40", T_crm0[100,40,:], "true",T_crm[100,40,0:1] )
                        #       # T_crm = F.relu(T_crm0 + (T_crm - T_crm0.mean(dim=-1,keepdim=True)))
                        #       # # print("cor T crm 100 40", T_crm[100,40,:])
                        #       # qv_crm = F.relu(qv_crm0 + (qv_crm - qv_crm0.mean(dim=-1,keepdim=True)))
                        #       # qn_crm = F.relu(qn_crm0 + (qn_crm - qn_crm0.mean(dim=-1,keepdim=True)))
                        #       rnn_mem = torch.stack((rnn_mem[0], T_crm, qv_crm, qn_crm),dim=0)
                        #     # print("shape rnn mem", rnn_mem.shape)
                        inp_list.append(rnn_mem)
                    if use_ar_noise:
                        inp_list.append(eps_prev)
                    # if self.cfg.model_type in ["physrad", "radflux"] or self.cfg.predict_fluxes: #or self.cfg.mp_mode==-2:
                    if self.cfg.predict_fluxes: 
                        inp_list.append(x_lay_raw1)
                        # if self.cfg.model_type=="physrad" and self.cfg.predict_fluxes and self.train:
                        if self.train:
                          inp_list.append(target_lay0)
                    # print("1 xlayraw shape", x_lay_raw0.shape)
                    outs = self.model(inp_list)

                    del x_lay0, inp_list
                        
                    preds_lay0, preds_sfc0 = outs[0], outs[1]
                    if self.cfg.autoregressive:
                      rnn_mem = outs[2]
                      if use_ar_noise:
                        eps_prev = outs[3]
                        if self.cfg.model_type=="RNN_autoreg_torchscript_perturb" and self.model_is_stochastic:
                          dummy = outs[4]
                      else:
                        if self.cfg.model_type=="RNN_autoreg_torchscript_perturb" and self.model_is_stochastic:
                          dummy=outs[3]
                      if self.cfg.predict_fluxes:
                        if self.model.return_neg_precip:
                          precip_negative = outs[3]
                          precip_neg_mse += torch.mean(torch.square(precip_negative))
                          # print("mean max prec neg", torch.mean(precip_negative).item(), torch.max(precip_negative), "mse", precip_neg_mse.item())

                    # if self.cfg.autoregressive:
                    #     if use_ar_noise:
                    #         if self.cfg.model_type=="RNN_autoreg_torchscript_perturb" and self.model_is_stochastic:
                    #             preds_lay0, preds_sfc0, rnn_mem, eps_prev, dummy = outs
                    #         else:
                    #             preds_lay0, preds_sfc0, rnn_mem, eps_prev = outs
                    #     else:
                    #         if self.cfg.model_type=="RNN_autoreg_torchscript_perturb" and self.model_is_stochastic:
                    #             preds_lay0, preds_sfc0, rnn_mem, dummy = outs
                    #         else:
                    #             preds_lay0, preds_sfc0, rnn_mem = outs

                    # else:
                    #     preds_lay0, preds_sfc0 = outs
                    prev_outputs = preds_lay0[:,:,0:5].float()

                if self.cfg.autoregressive:
                    # In the autoregressive training case are gathering many time steps before computing loss
                    preds_lay.append(preds_lay0); preds_sfc.append(preds_sfc0)
                    targets_lay.append(target_lay0); targets_sfc.append(target_sfc0)
                    x_sfc.append(x_sfc0)
                    x_lay_raw.append(x_lay_raw0)
                    yto_lay.append(yto_lay0); yto_sfc.append(yto_sfc0)
                else:
                    preds_lay = preds_lay0; preds_sfc = preds_sfc0
                    targets_lay = target_lay0; targets_sfc = target_sfc0
                    x_lay_raw = x_lay_raw0
                    x_sfc = x_sfc0
                    
                if self.cfg.do_semi_online_training:
                  if self.use_mp_constraint:
                      # y_pred_prev, ypo_sfc = self.model.pp_mp(preds_lay0, preds_sfc0, x_lay_raw0)
                      y_pred_prev, ypo_sfc = self.model.postprocessing(preds_lay0, preds_sfc0, x_lay_raw0)


                      # with torch.no_grad(): 
                      #     yto_lay, yto_sfc = self.model.pp_mp(targets_lay, targets_sfc, x_lay_raw )
                      # ypo_lay, ypo_sfc, yto_lay, yto_sfc = model.pp_mp(preds_lay, preds_sfc, targets_lay, targets_sfc, x_lay_raw )
                      # if i>10: print ("yto lay true lev 35  dqliq {:.2e} ".format(ypo_lay[200,35,2].item()))
                      # if i>10: print ("yto lay pp-true lev 35  dqliq {:.2e} ".format(ypo_lay[200,35,2].item()))

                  else:
                      y_pred_prev, ypo_sfc = self.model.postprocessing(preds_lay0, preds_sfc0)
                      # yto_lay, yto_sfc = self.model.postprocessing(targets_lay, targets_sfc)

                if (not self.cfg.autoregressive) or (self.cfg.autoregressive and (j+1) % timesteps==0):
            
                    if self.cfg.autoregressive:
                        preds_lay   = torch.cat(preds_lay)
                        preds_sfc   = torch.cat(preds_sfc)
                        targets_lay = torch.cat(targets_lay)
                        targets_sfc = torch.cat(targets_sfc)
                        x_sfc       = torch.cat(x_sfc)
                        x_lay_raw   = torch.cat(x_lay_raw)
                        yto_lay     = torch.cat(yto_lay)
                        yto_sfc     = torch.cat(yto_sfc)

                    with torch.autocast(device_type=device.type, dtype=self.dtype, enabled=enable_autocast):#self.cfg.mp_autocast):
                        
                        # print("means pred sfc", torch.mean(preds_sfc,dim=-2))
                        # print("std pred sfc", torch.std(preds_sfc,dim=-2))

                        if self.model_is_stochastic:
                            loss = lossf(targets_lay, targets_sfc, preds_lay, preds_sfc, timesteps)
                            ens_var, det_skill = metrics.compute_spread_skill_ratio(targets_lay, targets_sfc, preds_lay, preds_sfc, timesteps)
                        else:
                            loss = lossf(targets_lay, targets_sfc, preds_lay, preds_sfc)
                            huber, mse, mae = loss 
                            if self.cfg.loss_fn_type == "huber":
                                loss = huber
                            else:
                                loss = mse

                        if self.use_ensemble:
                            # use only first ensemble member from here on 
                            preds_lay = torch.reshape(preds_lay, (timesteps, self.cfg.ensemble_size, self.batch_size,  self.model.nlev,  self.model.ny))
                            dt_std    = torch.mean(torch.std(preds_lay[:,:,:,:,0], dim=1)).detach()
                            dq_std    = torch.mean(torch.std(preds_lay[:,:,:,:,1], dim=1)).detach()
                            preds_lay1 = preds_lay[:,0,:,:]
                            dq_ens1 = preds_lay1[:,:,:,1].detach().cpu().numpy()
                            dq_ens2 = preds_lay[:,1,:,:,1].detach().cpu().numpy()
                            dq_true = targets_lay[:,:,1].detach().cpu().numpy()
                            preds_lay = torch.reshape(preds_lay1, shape=targets_lay.shape)
                            preds_sfc = torch.reshape(preds_sfc, (timesteps, self.cfg.ensemble_size, self.batch_size,  self.model.ny_sfc))
                            preds_sfc = torch.reshape(preds_sfc[:,0,:], shape=targets_sfc.shape)
                            x_sfc = torch.reshape(x_sfc,(timesteps, self.cfg.ensemble_size, self.batch_size, -1))
                            x_sfc = torch.reshape(x_sfc[:,0,:,:], (timesteps*self.batch_size,-1))

                        if self.use_mp_constraint:
                            # ypo_lay, ypo_sfc = self.model.pp_mp(preds_lay, preds_sfc, x_lay_raw)
                            ypo_lay, ypo_sfc = self.model.postprocessing(preds_lay, preds_sfc, x_lay_raw)
                        else:
                            ypo_lay, ypo_sfc = self.model.postprocessing(preds_lay, preds_sfc)

                        with torch.no_grad():
                            # x_sfc = x_sfc*self.model.xdiv_sca + self.model.xmean_sca 
                            surf_pres_denorm = x_sfc[:,0:1]*self.model.xdiv_sca[0:1] + self.model.xmean_sca[0:1]
                            lhf = x_sfc[:,2]*self.model.xdiv_sca[2] + self.model.xmean_sca[2]

                        # Energy conservation metric
                        # h_con           = self.metric_h_con(yto_lay, ypo_lay, surf_pres_denorm, 1) #timesteps)
                        # h_con           = self.metric_h_con(yto_lay, ypo_lay, surf_pres_denorm, timesteps)
                        h_con           = self.metric_h_con(yto_lay, yto_sfc, ypo_lay, ypo_sfc,  surf_pres_denorm, timesteps) #timesteps)

                        # Water conservation metric (compute over multiple timesteps since the CRM has a prognostic,falling precip not exposed here?)
                        wcon_p, cld_pred    = self.metric_wcon(ypo_lay, ypo_sfc, surf_pres_denorm, lhf, x_lay_raw, 1, return_cloudpath=True)
                        wcon_t, cld_tot     = self.metric_wcon(yto_lay, yto_sfc, surf_pres_denorm, lhf, x_lay_raw, 1, return_cloudpath=True)#,printdebug=True)
                        wcon       = torch.mean(torch.square(wcon_p - wcon_t))
                        cloudpath_err   = torch.mean(torch.square(cld_pred - cld_tot))
                        del wcon_p, wcon_t, cld_pred, cld_tot
                        wcon_p_long     = self.metric_wcon(ypo_lay, ypo_sfc, surf_pres_denorm, lhf, x_lay_raw, timesteps)
                        wcon_t_long     = self.metric_wcon(yto_lay, yto_sfc, surf_pres_denorm, lhf, x_lay_raw, timesteps)#,printdebug=True)
                        wcon_long       = timesteps*torch.mean(torch.square(wcon_p_long - wcon_t_long))
                        running_wcon += torch.mean(wcon_p_long).detach().cpu().numpy()
                        running_wcon_true += torch.mean(wcon_t_long).detach().cpu().numpy()
                        del wcon_p_long, wcon_t_long 

                        # Relative humidity metric 
                        # if self.cfg.use_rh_loss:
                        if self.cfg.include_q_input:
                          qv_before = x_lay_raw[:,:,-1:]
                        elif self.rh_input_to_q:
                          qv_before = x_lay_raw[:,:,1]

                        rh_mse = self.metric_rh(ypo_lay, yto_lay, x_lay_raw, qv_before, surf_pres_denorm)
                        running_rh_mse += rh_mse.detach().cpu().numpy()

                        # Positive cloud water metric 

                        if True: #self.cfg.predict_fluxes:
                          # Metrics for the predicted vapor and cloud water being positive after tendency update
                          # Note: if mp_mode=-2, we are predicting only total water, qv_new is actually qtot_new
                          # and no point measuring positivity of both
                          if self.cfg.mp_mode != -2:
                            if self.cfg.mp_mode==1:
                              # y (dT, dqv, dqn, u, v) (liq_frac_diagnosed)
                              dqn = 1200*(preds_lay[:,:,2])/self.model.yscale_lev[:,2]
                            elif self.cfg.mp_mode==-1:
                              dqn =  1200*(preds_lay[:,:,2])/self.model.yscale_lev[:,2]
                            #   dqn =  1200*(preds_lay[:,:,2])/self.model.yscale_lev[:,2] +  1200*(preds_lay[:,:,3])/self.model.yscale_lev[:,3]
                            elif self.cfg.mp_mode==0:
                              dqn =  1200*(preds_lay[:,:,2])/self.model.yscale_lev[:,2] +  1200*(preds_lay[:,:,3])/self.model.yscale_lev[:,3]
                            else:
                              # y (dT, dqv, dqliq, dqice u, v)
                              # dqn =  1200*(preds_lay[:,:,2])/self.model.yscale_lev[:,2] +  1200*(preds_lay[:,:,3])/self.model.yscale_lev[:,3]
                              raise NotImplementedError()

                            qn_new = (x_lay_raw[:,:,2] +  x_lay_raw[:,:,3]) + dqn  
                            qn_pos_loss = torch.mean(torch.square(F.relu(-qn_new)))
                            del qn_new
                          # qv_old = x_lay_raw[:,:,-1] 
                          qv_new = x_lay_raw[:,:,-1] + 1200*ypo_lay[:,:,1]

                          # print("min qv_old",qv_old.min().item(), "max", qv_old.max().item())
                          # print("min qv new",qv_new.min().item(), "max", qv_new.max().item())
                          qv_pos_loss = torch.mean(torch.square(F.relu(-qv_new)))
                          if self.cfg.predict_fluxes:
                            if self.model.return_neg_precip: 
                              precip_neg_mse = precip_neg_mse / timesteps
                          del qv_new

                        # precipitation accumulation
                        precip_sum_mse  = metrics.precip_sum_mse(yto_sfc, ypo_sfc, timesteps)
                            
                        precip_sum_gel  = self.metric_precip_gel(yto_sfc, ypo_sfc, timesteps)

                        targets_lay2 = targets_lay[:,12:]; preds_lay2 = preds_lay[:,12:]
                        # gel_lev        = self.metric_gel(targets_lay2, preds_lay2)
                            
                        raw_bias_lev, raw_bias_sfc = metrics.compute_absolute_biases(targets_lay2, targets_sfc, preds_lay2, preds_sfc)
                        bias_tot = torch.cat((raw_bias_lev, raw_bias_sfc))
                        bias_tot = torch.nanmean(bias_tot)

                    if self.train:
                        losses.append(loss)

                        if self.cfg.use_precip_accum_loss:
                            losses.append(self.cfg.w_precmse*precip_sum_mse)

                        if self.cfg.use_precip_gel_loss:
                            losses.append(self.cfg.w_precgel*precip_sum_gel)

                        if self.cfg.use_energy_loss: 
                            losses.append(self.cfg.w_hcon*h_con)
                            
                        if self.cfg.use_water_loss:
                            losses.append(self.cfg.w_wcon * wcon)
                            # losses.append(self.cfg.w_wcon * wcon_long)

                        if self.cfg.use_rh_loss and j>100:
                            losses.append(self.cfg.w_rh * rh_mse)

                        if self.cfg.use_cloudpath_loss:
                            losses.append(self.cfg.w_cld * cloudpath_err)

                        if self.cfg.use_qv_positivity_loss and self.model.predict_fluxes:
                            losses.append(self.cfg.w_qvpos * qv_pos_loss)

                        if self.cfg.use_qn_positivity_loss and self.cfg.mp_mode!=-2 and self.model.predict_fluxes:
                            losses.append(self.cfg.w_qnpos * qn_pos_loss)

                        if self.cfg.predict_fluxes:
                            if self.cfg.use_neg_precip_loss:
                                losses.append(self.cfg.w_precip_neg * precip_neg_mse)

                        if self.model_is_stochastic and self.cfg.use_det_loss:
                            losses.append(self.cfg.w_det * (det_skill**2))

                        # optim.zero_grad()
                        optim.zero_grad(set_to_none=True)
                        # for param in self.model.parameters():
                        #     param.grad = None
                        loss = torch.stack(losses).sum()

                        if self.cfg.use_scaler:
                            self.scaler.scale(loss).backward(retain_graph=True)
                        else:
                            loss.backward(retain_graph=True)      

                        if self.cfg.use_scaler:
                            self.scaler.step(optim)
                            self.scaler.update()
                        else:
                            optim.step()

                    loss = loss.detach()
                    if self.model_is_stochastic:
                        det_skill = det_skill.detach(); ens_var = ens_var.detach()
                    else: 
                        huber = huber.detach(); mse = mse.detach(); mae = mae.detach()
                    h_con = h_con.detach() 
                    wcon = wcon.detach()
                    wcon_long = wcon_long.detach()
                    # if self.cfg.use_rh_loss: 
                    rh_mse = rh_mse.detach()
                    cloudpath_err = cloudpath_err.detach()
                    # if self.cfg.use_water_positivity_loss and self.cfg.mp_mode!=-2:
                    if True: # self.cfg.predict_fluxes: 
                        qv_pos_loss = qv_pos_loss.detach()
                        if self.cfg.mp_mode != -2: 
                            qn_pos_loss = qn_pos_loss.detach()
                    precip_sum_mse = precip_sum_mse.detach()
                    precip_sum_gel = precip_sum_gel.detach()

                    # gel_lev = gel_lev.detach()
                    losses = []; grads = []

                    if self.cfg.do_semi_online_training:
                      # y_pred_prev = y_pred_prev.detach()
                      # x_pred = x_pred.detach()
                      # print("j", j, "resetting yp=", y_pred_prev[:,:,1].mean().item(), "to yt=", y_true_prev[:,:,1].mean().item())
                      # print("j", j, "resetting xpred=", x_pred[:,:,1].mean().item(), "to xt=", x_lay_raw0[:,:,1].mean().item())
                      y_pred_prev = y_true_prev
                      x_pred = x_lay_raw0[:,:,0:6] 

                    j2 += 1           
                    ypo_lay = ypo_lay.detach(); ypo_sfc = ypo_sfc.detach()
                    yto_lay = yto_lay.detach(); yto_sfc = yto_sfc.detach()
                    prev_outputs = prev_outputs.detach()
     
                    running_loss    += loss.item()
                    running_energy  += h_con.item()
                    running_water   += wcon.item()
                    running_cldpath += cloudpath_err.item()
                    running_bias    += bias_tot.item() 
                    running_precip  += precip_sum_mse.item()
                    if True: #self.cfg.predict_fluxes:
                        running_qv_pos  += qv_pos_loss.item()
                        if self.cfg.mp_mode != -2: 
                            running_qn_pos  += qn_pos_loss.item()

                    if self.model_is_stochastic: 
                        running_var += ens_var.item() 
                        running_det += det_skill.item() 

                    if self.cfg.predict_fluxes:
                      if self.model.return_neg_precip:
                        precip_neg_mse = precip_neg_mse.detach()
                        running_precip_neg += precip_neg_mse.item()
                        
                    if j>loss_update_start_index:
                        with torch.no_grad():
                            epoch_loss      += loss.item()
                            if self.model_is_stochastic: 
                                huber, mse, mae       = self.metrics_det(targets_lay, targets_sfc, preds_lay, preds_sfc)

                            epoch_huber += huber.item()
                            epoch_mse += mse.item()
                            epoch_mae += mae.item()
                            # epoch_gel += gel_lev.item()                 
                            epoch_hcon  += h_con.item()
                            epoch_wcon  += wcon.item()
                            epoch_wcon_long += wcon_long.item()
                            # if self.cfg.use_rh_loss:
                            epoch_rh_mse  += rh_mse.item()
                            epoch_accumprec += precip_sum_mse.item()
                            if True: #self.cfg.predict_fluxes:
                                epoch_qv_pos += qv_pos_loss.item()
                                if self.cfg.mp_mode != -2:
                                    epoch_qn_pos += qn_pos_loss.item()

                            if self.model_is_stochastic:
                                epoch_ens_var += ens_var.item()
                                epoch_det_skill += det_skill.item()
                                epoch_spreadskill += ens_var.item() / det_skill.item()
                                epoch_dt_std += dt_std.item()
                                epoch_dq_std += dq_std.item()
                                err_dq_ens1 = dq_true.flatten() - dq_ens1.flatten()
                                err_dq_ens2 = dq_true.flatten() - dq_ens2.flatten() 
                                epoch_q_err_corr += np.corrcoef(err_dq_ens1,err_dq_ens2)[0,1]**2
                                
                            biases_lev, biases_sfc = metrics.compute_absolute_biases(yto_lay, yto_sfc, ypo_lay, ypo_sfc, numpy=True)
                            epoch_bias_lev += np.mean(biases_lev)
                            epoch_bias_heating += biases_lev[0]
                            epoch_bias_clw += biases_lev[2]
                            epoch_bias_cli += biases_lev[3]
                            epoch_bias_sfc += np.mean(biases_sfc)

                            biases_nolev, biases_perlev, biases_collev = metrics.compute_biases(yto_lay, ypo_lay, timesteps)
                            if self.batch_size==384:
                                self.epoch_bias_collev += biases_collev
                            epoch_bias_lev_tot += np.mean(biases_nolev)
                            epoch_bias_perlev += biases_perlev
                            epoch_rmse_perlev += metrics.rmse(yto_lay, ypo_lay)
                            x_sfc_raw_t = (x_sfc*self.model.xdiv_sca) + self.model.xmean_sca
                            coszrs = x_sfc_raw_t[:,6]
                            # print("yto shape", yto_lay.shape, "x shape", x_sfc_raw_t.shape, "cos shape", coszrs.shape)
                            # print("min max coszrs", coszrs.min(), coszrs.max())
                            inds_night = torch.reshape(coszrs < 0.01,(-1,1,1))
                            yto_lay_n = yto_lay*inds_night
                            ypo_lay_n = ypo_lay*inds_night
                            dummy, dummy, biases_collev_n = metrics.compute_biases(yto_lay_n, ypo_lay_n, timesteps)
                            if self.batch_size==384:
                                self.epoch_bias_collev_night += biases_collev_n   
                            rmse = metrics.rmse(yto_lay, ypo_lay)
                            # print("temp rmse", rmse[0:2, 0])
                            # print("q", x_lay_raw[:,0:2,-1].mean().item())

                            self.metric_R2.update(ypo_lay.reshape((-1,self.ny_pp)), yto_lay.reshape((-1,self.ny_pp)))
                   
                            ypo_lay = ypo_lay.reshape(-1,self.model.nlev,self.ny_pp).cpu().numpy()
                            yto_lay = yto_lay.reshape(-1,self.model.nlev,self.ny_pp).cpu().numpy()
                                            
                            sfc_pred = ypo_sfc.reshape(-1,self.model.ny_sfc).cpu().numpy().transpose()
                            sfc_true = yto_sfc.reshape(-1,self.model.ny_sfc).cpu().numpy().transpose()

                            # for isfc in np.arange(self.model.ny_sfc):
                            #   print("i=", isfc,"PRED mean", sfc_pred[isfc].mean(), "max", sfc_pred[isfc].max())
                            #   print("i=", isfc,"TRUE mean", sfc_true[isfc].mean(), "max", sfc_true[isfc].max())

                            epoch_R2netsw += np.corrcoef((sfc_pred[0,:],sfc_true[0,:]))[0,1]**2
                            epoch_R2flwds += np.corrcoef((sfc_pred[1,:],sfc_true[1,:]))[0,1]**2
                            
                            r2sw = np.corrcoef((sfc_pred[0,:],sfc_true[0,:]))[0,1]**2
                            r2swsfcgpt = np.corrcoef((sfc_pred[4:,:].flatten(),sfc_true[4:,:].flatten()))[0,1]**2
                            r2lw = np.corrcoef((sfc_pred[1,:],sfc_true[1,:]))[0,1]**2

                            # r2sw = ccc(sfc_pred[0,:],sfc_true[0,:])**2
                            # r2swsfcgpt = ccc(sfc_pred[4:,:].flatten(),sfc_true[4:,:].flatten())**2
                            # r2lw = ccc(sfc_pred[1,:],sfc_true[1,:])**2

                            qv_before       = x_lay_raw[:,:,-1].cpu().numpy().reshape((-1,60))  
                            qliq_before     = x_lay_raw[:,:,2].cpu().numpy().reshape((-1,60))
                            qice_before     = x_lay_raw[:,:,3].cpu().numpy().reshape((-1,60))
                            qn_before       = qliq_before + qice_before 
                            qt_before       = qv_before + qn_before
                            dqn             = yto_lay[:,:,2] + yto_lay[:,:,3]
                            dqn_pred        = ypo_lay[:,:,2] + ypo_lay[:,:,3]
                            qn_new          = qn_before + dqn*1200; qn_new_vint = qn_new.sum(axis=1)
                            qn_new_pred     = qn_before + dqn_pred*1200; qn_new_pred_vint = qn_new_pred.sum(axis=1) 
                            # inds = ((qn_new_vint < 1e-6) & (qn_new_pred_vint < 5e-6))
                            inds = (qn_new_vint < 1e-6)  
                            tcw = np.mean(qt_before.sum(axis=1))
                            x_sfc_raw = x_sfc_raw_t.cpu().numpy()
                            incflux = np.mean(x_sfc_raw[:,1])
                            swalb = np.mean(x_sfc_raw[:,9:11])
                            coszrs = x_sfc_raw[:,6]
                            inds_night_np = inds & (coszrs < 0.01)
                            # print(100* qn_new_vint[inds].size/qn_new_vint.size)
                            # print("max mean", qn_new_vint.max(), qn_new_vint.mean())
                            # r2swclearsky = np.corrcoef((sfc_pred[0,inds],sfc_true[0,inds]))[0,1]**2
                            r2swclearsky = ccc(sfc_pred[0,inds],sfc_true[0,inds])**2
                            if np.isnan(r2swclearsky): r2swclearsky = 0.0
                            epoch_R2netsw_clearsky +=r2swclearsky
                            # r2lwclearsky = np.corrcoef((sfc_pred[1,inds],sfc_true[1,inds]))[0,1]**2
                            r2lwclearsky = ccc(sfc_pred[1,inds],sfc_true[1,inds])**2
                            if np.isnan(r2lwclearsky): r2lwclearsky = 0.0
                            epoch_R2flwds_clearsky +=r2lwclearsky
                            epoch_bias_flwds += np.mean(sfc_pred[1,:]) - np.mean(sfc_true[1,:])
                            epoch_bias_flwds_clearsky += np.mean(sfc_pred[1,inds]) - np.mean(sfc_true[1,inds])
                            epoch_bias_netsw += np.mean(sfc_pred[0,:]) - np.mean(sfc_true[0,:])
                            epoch_bias_netsw_clearsky += np.mean(sfc_pred[0,inds]) - np.mean(sfc_true[0,inds])
                            # print("NETSW (bottom level net SW rad) mean in clear-sky cols: TRUE", sfc_true[0,inds].mean(), "PRED", sfc_pred[0,inds].mean() )
                            # print("dT true clear-sky cols lev 0:2 mean", yto_lay[inds,0:2,0].mean().item(), "pred", ypo_lay[inds,0:2,0].mean().item())
                            # print("dT true lev 0:2 mean", yto_lay[:,0:2,0].mean().item(), "pred", ypo_lay[:,0:2,0].mean().item())
                            r2_heating_top = np.corrcoef((yto_lay[:,1:10,0].flatten(),ypo_lay[:,1:10,0].flatten()))[0,1]**2
                            # r2_heating_top_clearsky = np.corrcoef((yto_lay[inds,1:10,0].flatten(),ypo_lay[inds,1:10,0].flatten()))[0,1]**2
                            # r2_heating_top_clearsky = ccc(yto_lay[inds,1:10,0].flatten(),ypo_lay[inds,1:10,0].flatten())**2
                            bias_heating_top =  np.mean(ypo_lay[inds,1:10,0]) - np.mean(yto_lay[inds,1:10,0])
                            epoch_bias_heating_top +=bias_heating_top
                            bias_heating_nighttime_top = np.nanmean(ypo_lay[inds_night_np,1:10,0] - yto_lay[inds_night_np,1:10,0])
                            if not np.isnan(bias_heating_nighttime_top):
                                epoch_bias_heating_night_top += bias_heating_nighttime_top
                                k_n += 1
                            epoch_bias_heating_night_top += bias_heating_nighttime_top
                            prec_pred = sfc_pred[3,:]
                            prec_true = sfc_true[3,:]
                            epoch_R2precc += np.corrcoef((prec_pred,prec_true))[0,1]**2
                            epoch_prec_std_frac += prec_pred.std()/prec_true.std()
                            
                            pp = np.percentile(prec_true,99.9)
                            epoch_prec_99p_ratio += prec_pred[prec_pred>pp].size / prec_true[prec_true>pp].size
                            prec_pred_daily.append(prec_pred); prec_true_daily.append(prec_true) 
                            prec_pred_hourly.append(prec_pred); prec_true_hourly.append(prec_true) 

                            percentile_ratios = np.zeros(self.ny_pp)
                            std_ratios = np.zeros(self.ny_pp)
                            for ip in range(self.ny_pp):
                                tend_true = yto_lay[:,:,ip]
                                tend_pred = ypo_lay[:,:,ip]
                                pp = np.percentile(tend_true,99.9)
                                percentile_ratios[ip] = tend_pred[tend_pred>pp].size / tend_true[tend_true>pp].size
                                std_ratios[ip] = np.std(tend_pred) / np.std(tend_true)
                            epoch_hum_std_ratio += np.mean(std_ratios[1:-2])
                            epoch_tend_99p_ratio += np.mean(percentile_ratios)
                                
                            r2_lev = metrics.corrcoeff_pairs_batchfirst(ypo_lay, yto_lay)**2
                            epoch_r2_lev += r2_lev

                            targets_lay = targets_lay.reshape(-1,self.model.nlev,self.model.ny).cpu().numpy()
                            preds_lay = preds_lay.reshape(-1,self.model.nlev,self.model.ny).cpu().numpy()

                            # print("target qliq mean {} std {}".format(targets_lay[:,:,2].mean(), targets_lay[:,:,2].std()))
                            # print("pred qliq mean {} std {}".format(preds_lay[:,:,2].mean(), preds_lay[:,:,2].std()))

                            r2_lev_raw = metrics.corrcoeff_pairs_batchfirst(preds_lay, targets_lay)**2

                            epoch_mae_lev_clw +=  np.nanmean(np.abs(ypo_lay[:,:,2] - yto_lay[:,:,2]),axis=0)
                            epoch_mae_lev_cli +=  np.nanmean(np.abs(ypo_lay[:,:,3] - yto_lay[:,:,3]),axis=0)

                            k += 1
                            
                    if self.cfg.autoregressive:
                        preds_lay = []; preds_sfc = []
                        targets_lay = []; targets_sfc = [] 
                        x_lay_raw = []; yto_lay = []; yto_sfc = []
                        x_sfc = []
                        rnn_mem = rnn_mem.detach()
                        # now pick random indices comprising 50% of total indices, where we will use past predictions instead of past truth
                        inds_all = list(np.arange(self.batch_size))
                        if self.cfg.gradual_mixing_end_epoch != 0: # enable gradual mixing
                            # e.g. if end_epoch is 50, 
                            # ep=10 --> 20% of convective memory should be previous predictions, 80% should be previous true tendencies
                            # ep=50 --> 100% should be previous predictions
                            mixing_ratio = min(epoch/self.cfg.gradual_mixing_end_epoch,1.0)
                            nrandom = int(mixing_ratio * self.batch_size)
                        else:
                            nrandom = self.batch_size//2
                        inds_rnd = np.sort(random.sample(inds_all, nrandom))

                t_comp += time.time() - tcomp0
                # print statistics 
                if j % report_freq == (report_freq-1): # print every 200 minibatches
                    elaps = time.time() - t0_it
                    fac = report_freq/timesteps
                    running_loss = running_loss / fac
                    running_energy = running_energy / fac
                    running_water = running_water / fac
                    running_cldpath = running_cldpath / fac
                    if True: # self.cfg.predict_fluxes:
                        running_qv_pos = running_qv_pos / fac
                        running_qn_pos = running_qn_pos / fac
                    running_bias = running_bias / fac
                    running_precip = running_precip / fac
                    # if self.cfg.use_rh_loss:
                    running_rh_mse = running_rh_mse / fac
                    running_wcon = running_wcon/fac
                    running_wcon_true = running_wcon_true/fac

                    r2raw = self.metric_R2.compute()

                    print("NETSW (bottom level net SW rad) mean in clear-sky cols: TRUE", sfc_true[0,inds].mean(), "PRED", sfc_pred[0,inds].mean() )
                    print("NETSW (bottom level net SW rad) mean in cloudy cols: TRUE", sfc_true[0,~inds].mean(), "PRED", sfc_pred[0,~inds].mean() )

                    # print("sw_solar_weights", self.model.gas_optics_model_sw1.get_solar_weights())

                    if self.model_is_stochastic:
                        running_var = running_var / fac
                        running_det = running_det / fac
                        print("[{:d}, {:d}] Loss: {:.2e} var: {:.2e} det: {:.2e} h: {:.2e}  w: {:.2e}  precip: {:.2e}  bias: {:.2e}  R2: {:.2f}, took {:.1f}s (comp. {:.1f})" .format(epoch + 1, 
                                                        j+1, running_loss,running_var, running_det, running_energy,running_water, running_precip, running_bias, r2raw, elaps, t_comp), flush=True)
                        running_var = 0.0; running_det = 0.0
                        # print("[{:d}, {:d}] Loss: {:.2e}  h: {:.2e}  w: {:.2e}  precip: {:.2e}  bias: {:.2e}  R2: {:.2f} rh-MSE: {:.2e}, took {:.1f}s (compute {:.1f})" .format(epoch + 1, 
                        #                                                         j+1, running_loss,running_energy,running_water,running_precip, running_bias, r2raw, running_rh_mse, elaps, t_comp), flush=True)
                    else:
                        print("[{:d}, {:d}] Loss: {:.2e}  h: {:.2e}  w: {:.2e}  precip: {:.2e}  bias: {:.2e}  R2: {:.2f} rh-MSE: {:.2e}, took {:.1f}s (compute {:.1f})" .format(epoch + 1, 
                                                        j+1, running_loss,running_energy,running_water,running_precip, running_bias, r2raw, running_rh_mse, elaps, t_comp), flush=True)
                    
                    print("RAD:   R2 SW {:.2f}  SWsfcgpt {:.2f}  LW {:.2f}  dTtop {:.2f} | Clearsky SW {:.2f} LW {:.2f} bias-dTtop {:.2e} | bias-dTtop-night {:.2e}".format(r2sw, 
                                r2swsfcgpt, r2lw, r2_heating_top, r2swclearsky, r2lwclearsky, bias_heating_top, bias_heating_nighttime_top))
                           
                    # print("R2 q {:.2f} liq {:.2f} ice {:.2f}".format(np.nanmean(r2_lev[:,1]),np.nanmean(r2_lev[:,2]),np.nanmean(r2_lev[:,3])))
                    if self.cfg.mp_mode==0:
                      print("MOIST: R2 qv {:.2f} qliq {:.2f} qice {:.2f} wcon-p {:.2e} wcon-t {:.2e} cldpath {:.2e} qvpos {:.2e} qnpos {:.2e}".format(np.nanmean(r2_lev_raw[:,1]),
                            np.nanmean(r2_lev_raw[:,2]),np.nanmean(r2_lev_raw[:,3]),running_wcon, running_wcon_true, running_cldpath, running_qv_pos, running_qn_pos))

                    if self.cfg.mp_mode==1:
                      print("MOIST: R2 qv {:.2f} qn {:.2f} wcon-p {:.2e} wcon-t {:.2e} cldpath {:.2e} qvpos {:.2e} qnpos {:.2e}".format(np.nanmean(r2_lev_raw[:,1]),
                            np.nanmean(r2_lev_raw[:,2]),running_wcon, running_wcon_true, running_cldpath, running_qv_pos, running_qn_pos))

                    if self.cfg.mp_mode==-1:
                      print("MOIST: R2 qv {:.2f} qn {:.2f} liqfrac {:.2f} wcon-p {:.2e} wcon-t {:.2e} cldpath {:.2e} qvpos {:.2e} qnpos {:.2e}".format(np.nanmean(r2_lev_raw[:,1]),
                            np.nanmean(r2_lev_raw[:,2]),np.nanmean(r2_lev_raw[:,3]),running_wcon, running_wcon_true, running_cldpath, running_qv_pos, running_qn_pos))

                    elif self.cfg.mp_mode==-2:
                      print("MOIST: R2 qtot {:.2f} cldfrac {:.2f} liqfrac {:.2f} wcon-p {:.2e}  wcon-t {:.2e}  cldpath {:.2e} qvpos {:.2e} qnpos {:.2e}".format(np.nanmean(r2_lev_raw[:,1]),
                            np.nanmean(r2_lev_raw[:,2]),np.nanmean(r2_lev_raw[:,3]),running_wcon, running_wcon_true, running_cldpath, running_qv_pos, running_qn_pos))
                                                                             
                    if self.cfg.predict_fluxes:
                        if self.model.return_neg_precip:
                            running_precip_neg  = running_precip_neg / fac
                            if self.model.store_precip: 
                                # prec = rnn_mem[:,-1,-1].detach()
                                prec = rnn_mem[-1,:,-1].detach()
                                print("Negative precip. mse {:.2f} | Stored precip. mean {:.2f}  max {:.2f}".format(running_precip_neg,torch.mean(prec).item(), torch.max(prec).item()))
                            else:
                                print("Negative precipitation mse {:.2f}".format(running_precip_neg))
                        else:
                            if self.model.store_precip:
                                # prec = rnn_mem[:,-1,-1].detach()
                                prec = rnn_mem[-1,:,-1].detach()
                                print("Stored precipitation mean {:.2f}  max {:.2f} min {:.2f}".format(torch.mean(prec).item(), torch.max(prec).item(), torch.min(prec).item()))
                        # print("Weight lwcldliq value:", self.model.lw1, "ice", self.model.lw2)
                    print("--------------------------------------------------------------------------")
                    running_loss = 0.0; running_energy = 0.0; running_water=0.0; running_cldpath=0.0; running_precip=0.0; running_precip_neg=0.0
                    running_bias = 0.0; running_wcon = 0.0; running_wcon_true = 0.0; running_rh_mse=0.0; running_qv_pos=0.0; running_qn_pos=0.0
                    t0_it = time.time()
                    t_comp = 0
                if len(prec_pred_daily) ==72:
                    # daily precipitation accumulation 99.9th percentile, ratio of predicted occurrences to true
                    prec_pred_daily = np.nansum(np.reshape(np.concat(prec_pred_daily),(72,-1)),axis=0)
                    prec_true_daily = np.nansum(np.reshape(np.concat(prec_true_daily),(72,-1)),axis=0)
                    pp = np.percentile(prec_true_daily,99.9)
                    epoch_prec_99p_day += prec_pred_daily[prec_pred_daily>pp].size / prec_true_daily[prec_true_daily>pp].size
                    # prec_pred_daily = []; prec_true_daily = []
                    
                    pp = np.percentile(prec_true_daily,50.0)
                    epoch_prec_50p_day += prec_pred_daily[prec_pred_daily<pp].size / prec_true_daily[prec_true_daily<pp].size
                    prec_pred_daily = []; prec_true_daily = [] 
                    k2 += 1    
                if len(prec_pred_hourly) ==3:
                    # hourly precipitation accumulation 99.9th percentile, ratio of predicted occurrences to true
                    prec_pred_hourly = np.nansum(np.reshape(np.concat(prec_pred_hourly),(3,-1)),axis=0)
                    prec_true_hourly = np.nansum(np.reshape(np.concat(prec_true_hourly),(3,-1)),axis=0)
                    pp = np.percentile(prec_true_hourly,99.9)
                    epoch_prec_99p_hour += prec_pred_hourly[prec_pred_hourly>pp].size / prec_true_hourly[prec_true_hourly>pp].size
                    prec_pred_hourly = []; prec_true_hourly = []   
                    k3 += 1
                j += 1

            # if i>0:
            #     s = torch.cuda.memory._snapshot()
            #     with open(f"snapshot.pickle", "wb") as f:
            #         dump(s, f)

            #     # tell CUDA to stop recording memory allocations now
            #     torch.cuda.memory._record_memory_history(enabled=None)
            #     print("SNAPSHOT SAVED")
            #     print(torch.cuda.memory_allocated() / 1e9, "GB allocated (live tensors)")
            #     print(torch.cuda.memory_reserved() / 1e9, "GB reserved (held by allocator pool)")
            #     print(torch.cuda.max_memory_reserved() / 1e9, "GB peak reserved")
            #     print(torch.cuda.memory_summary())
            #     ff
                
            del x_lay_chk, x_sfc_chk, targets_lay_chk, targets_sfc_chk, x_lay_raw_chk

        self.metrics['loss'] =  epoch_loss / k
        self.metrics['mean_squared_error'] = epoch_mse / k
        self.metrics['huber'] = epoch_huber / k

        if self.model_is_stochastic:
            self.metrics['ens_var'] =  epoch_ens_var / k
            self.metrics['det_skill'] =  epoch_det_skill / k
            self.metrics['spread_skill_ratio'] =  epoch_spreadskill / k
            self.metrics['dt_ens_std']  = epoch_dt_std / k
            self.metrics['dq_ens_std']  = epoch_dq_std / k
            self.metrics['q_err_corr'] = epoch_q_err_corr  / k

        self.metrics["h_conservation"] =  epoch_hcon / k
        self.metrics["water_conservation"] =  epoch_wcon / k
        self.metrics["water_con_long"] =  epoch_wcon_long / k
        # if self.cfg.use_rh_loss:
        self.metrics["rh_mse"] =  epoch_rh_mse / k
        self.metrics["precip_accum_mse"] = epoch_accumprec / k
        self.metrics["qv_pos"] = epoch_qv_pos / k
        if self.cfg.mp_mode != -2:
            self.metrics["qn_pos"] = epoch_qn_pos / k

        self.metrics["bias_lev"] = epoch_bias_lev / k 
        self.metrics["bias_lev_noabs"] = epoch_bias_lev_tot / k 

        self.metrics["bias_sfc"] = epoch_bias_sfc / k 
        self.metrics["bias_heating"] = epoch_bias_heating / k 
        if k_n > 0:
            self.metrics["bias_heating_night_top"] = epoch_bias_heating_night_top / k 
        self.metrics["bias_cldliq"] = epoch_bias_clw / k 
        self.metrics["bias_cldice"] = epoch_bias_cli / k 
        if self.batch_size==384:
            self.epoch_bias_collev = self.epoch_bias_collev / k
            self.epoch_bias_collev_night = self.epoch_bias_collev_night / k

        self.metrics["bias_perlev"] = epoch_bias_perlev / k 
        self.metrics["bias_heating_top"] = epoch_bias_heating_top / k 
        self.metrics["rmse_perlev"] = epoch_rmse_perlev / k 

        self.metrics['mean_absolute_error'] = epoch_mae / k
        
        self.metrics['R2'] = self.metric_R2.compute()        
        self.metrics['R2_lev'] = epoch_r2_lev / k
        self.metrics['R2_heating'] = epoch_r2_lev[:,0].mean() / k
        R2_moistening = epoch_r2_lev[:,1].mean() / k
        R2 = epoch_r2_lev[:,2] / k
        R2[np.isnan(R2)] = 0.0; R2[np.isinf(R2)] = 0.0
        # self.metrics['R2_lev_clw'] = R2
        self.metrics['R2_clw'] = np.mean(R2)
        R2 = epoch_r2_lev[:,3] / k
        R2[np.isnan(R2)] = 0.0; R2[np.isinf(R2)] = 0.0
        # self.metrics['R2_lev_cli'] = R2
        self.metrics['R2_cli'] = np.mean(R2)

        #self.metrics['R2_precc'] = self.metric_R2_precc.compute()
        self.metrics['R2_precc'] = epoch_R2precc / k
        self.metrics['R2_FLWDS'] = epoch_R2flwds / k
        self.metrics['R2_FLWDS_clearsky'] = epoch_R2flwds_clearsky / k
        self.metrics['bias_FLWDS'] = epoch_bias_flwds / k
        self.metrics['bias_FLWDS_clearsky'] = epoch_bias_flwds_clearsky / k
        self.metrics['bias_NETSW'] = epoch_bias_netsw / k
        self.metrics['bias_NETSW_clearsky'] = epoch_bias_netsw_clearsky / k
        self.metrics['R2_NETSW'] = epoch_R2netsw / k
        self.metrics['R2_NETSW_clearsky'] = epoch_R2netsw_clearsky/ k
        self.metrics['prec_std_frac'] = epoch_prec_std_frac / k 
        self.metrics['99p_ratio_prec'] = epoch_prec_99p_ratio / k 
        self.metrics['99p_ratio_precday'] = epoch_prec_99p_day / k2
        self.metrics['50p_ratio_precday'] = epoch_prec_50p_day / k2
        self.metrics['99p_ratio_tend'] = epoch_tend_99p_ratio / k 
        # self.metrics['99p_ratio_prechour'] = epoch_prec_99p_hour / k3
        # self.metrics['gel_precsum'] = epoch_prec_gel / k 
        self.metrics['moisture_std_ratio'] = epoch_hum_std_ratio / k

        self.metrics['mae_clw'] = np.nanmean(epoch_mae_lev_clw / k)
        self.metrics['mae_cli'] = np.nanmean(epoch_mae_lev_cli / k)
        
        self.metric_R2.reset() 

        datatype = "TRAIN" if self.train else "VAL"
        print('Epoch {} {} loss: {:.2e}  MSE: {:.2e}  h-con:  {:.2e}   R2: {:.2f}  R2-dT/dt: {:.2f}   R2-dq/dt: {:.2f}   R2-precc: {:.3f}'.format(epoch+1, datatype, 
                                                            self.metrics['loss'], 
                                                            self.metrics['mean_squared_error'], 
                                                            self.metrics['h_conservation'],
                                                            self.metrics['R2'],
                                                            self.metrics['R2_heating'],
                                                            R2_moistening, # self.metrics['R2_moistening'],                                                              
                                                            self.metrics['R2_precc'] ))
        if (self.replay == "mixed") and (self.cfg.gradual_mixing_end_epoch != 0):
            print("Gradual mixing was on, {}% of previous tendencies used as convective memory came from predictions".format(100*mixing_ratio))
        
        del loss, h_con, wcon
        if self.cfg.autoregressive:
            del rnn_mem,preds_lay,preds_sfc,targets_lay ,targets_sfc,x_sfc
            del x_lay_raw, yto_lay, yto_sfc, x_true_prev, y_true_prev, y_pred_prev, prev_outputs
        if self.cfg.do_semi_online_training:
            del x_pred 
        # if self.cfg.predict_fluxes: 
        #     print("Weight w1 value:", self.model.w1)
        # if self.cfg.use_surface_memory:
        #     del sfc_mem
        gc.collect()

        if device.type=="cuda": 
            torch.cuda.empty_cache()
        gc.collect()
    
@njit(fastmath=True)    
def v4_to_v5_inputs_numba(x_lev_b, liq_frac, lbd_qn):
    (ns,nlev,nx) = x_lev_b.shape
    for ii in range(ns):
        for jj in range(nlev):
            qn = x_lev_b[ii,jj,2] + x_lev_b[ii,jj,3] 
            qn = 1 - np.exp(-qn * lbd_qn[jj])
            x_lev_b[ii,jj,2] = qn
            x_lev_b[ii,jj,3] = liq_frac[ii,jj]
            
@njit(fastmath=True)    
def cloud_exp_norm_numba(x_lev_b, lbd_qc, lbd_qi):
    (ns,nlev,nx) = x_lev_b.shape
    for ii in range(ns):
        for jj in range(nlev):
            x_lev_b[ii,jj,2] = 1 - np.exp(-x_lev_b[ii,jj,2] * lbd_qc[jj])
            x_lev_b[ii,jj,3] = 1 - np.exp(-x_lev_b[ii,jj,3] * lbd_qi[jj])
                    
@njit(fastmath=True)    
def cloud_sqrt_norm_numba(x_lev_b):
    (ns,nlev,nx) = x_lev_b.shape
    for ii in range(ns):
        for jj in range(nlev):
            x_lev_b[ii,jj,2] = np.sqrt(np.sqrt(x_lev_b[ii,jj,2]))
            x_lev_b[ii,jj,3] = np.sqrt(np.sqrt(x_lev_b[ii,jj,3]))

@njit()    
# def reverse_input_norm_numba(x, xcoeff_mean, xcoeff_min, xcoeff_max):
def reverse_input_norm_numba(x, xcoeff_mean, xcoeff_div):
    (ns,nlev,nx) = x.shape
    for ii in range(ns):
        for jj in range(nlev):
            for kk in range(nx):
                # x[ii,jj,kk] = x[ii,jj,kk] * (xcoeff_max[jj,kk] - xcoeff_min[jj,kk]) + xcoeff_mean[jj,kk]
                x[ii,jj,kk] = x[ii,jj,kk] * (xcoeff_div[jj,kk]) + xcoeff_mean[jj,kk]

@njit(error_model="numpy")    
# def apply_input_norm_numba(x, xcoeff_mean, xcoeff_min, xcoeff_max):
def apply_input_norm_numba(x, xcoeff_mean, xcoeff_div):

    (ns,nlev,nx) = x.shape
    for ii in range(ns):
        for jj in range(nlev):
            for kk in range(nx):           #  mean                  max                       min 
                # x[ii,jj,kk] = (x[ii,jj,kk] - xcoeff_mean[jj,kk] ) / (xcoeff_max[jj,kk] - xcoeff_min[jj,kk])     
                x[ii,jj,kk] = (x[ii,jj,kk] - xcoeff_mean[jj,kk] ) / (xcoeff_div[jj,kk])     

@njit(error_model="numpy")    
# def apply_input_norm_numba(x, xcoeff_mean, xcoeff_min, xcoeff_max):
def apply_output_norm_numba(y, ycoeff):
    (ns,nlev,ny) = y.shape
    for ii in range(ns):
        for jj in range(nlev):
            for kk in range(ny): 
                y[ii,jj,kk] = y[ii,jj,kk] * ycoeff[jj,kk]
    
@njit(error_model="numpy")    
# def apply_input_norm_numba(x, xcoeff_mean, xcoeff_min, xcoeff_max):
def apply_output_norm_numba_sqrt(y, ycoeff):
    signs = np.sign(y)
    (ns,nlev,ny) = y.shape
    for ii in range(ns):
        for jj in range(nlev):
            for kk in range(ny): 
                # y[ii,jj,kk] = np.sqrt(np.sqrt(np.sqrt(np.abs(y[ii,jj,kk]))))
                y[ii,jj,kk] = np.sqrt(np.sqrt(np.abs(y[ii,jj,kk])))
                # y[ii,jj,kk] = np.sqrt(np.abs(y[ii,jj,kk]))
                y[ii,jj,kk] = signs[ii,jj,kk] * (y[ii,jj,kk] * ycoeff[jj,kk])
    

class generator_xy(torch.utils.data.Dataset):
    def __init__(self, filepath, nloc=384, cache=False,
                 ycoeffs=None, xcoeffs=None, 
                 xcoeffs_ref=None,
                 ycoeffs_ref=None,
                 lbd_qc=None,lbd_qi=None,lbd_qn=None,
                 v4_to_v5_inputs=False,
                 cld_inp_transformation="exp", 
                 remove_past_sfc_inputs=False,
                 qinput_prune=False,
                 rh_input_to_q=False, # convert rh to q
                 include_q_input=False, # also include q in addition to rh
                 rh_prune=False,
                 output_prune=False,
                 mp_mode=0,
                 hybm=None,
                 hyam=None,
                 include_prev_inputs=False, # include inputs 9,10,11 of the previous time step
                 include_prev_outputs=False, # include previous TRUE tendencies in inputs as in Hu et al.
                 no_multiprocessing=False,
                 snowhice_fix=True): # 0 = regular outputs, 1 = mp constraint, 2 = pred liq ratio
                 # use_mp_constraint=False):
        self.filepath = filepath
        # The file list will be divided into chunks (a list of lists) e.g. [[12,4,32],[1,9,3]..]
        # where the length of each item is the chunk size; i.e. how many files are loaded at once (in this example 3 files)
        # self.chunk_size = chunk_size # how many batches are loaded at once in getitem
        self.cache = cache
        self.use_numba = True
        self.nloc = nloc
        self.cld_inp_transformation = cld_inp_transformation
        if self.cld_inp_transformation not in ["exp","sqrt","none"]:
            raise NotImplementedError()
        self.remove_past_sfc_inputs = remove_past_sfc_inputs
        self.mp_mode = mp_mode
        self.no_multiprocessing=no_multiprocessing
        self.snowhice_fix = snowhice_fix
        self.qinput_prune = qinput_prune
        self.rh_input_to_q=rh_input_to_q
        self.include_q_input = include_q_input
        self.rh_prune = rh_prune 
        self.output_prune=output_prune
        self.include_prev_inputs = include_prev_inputs
        self.include_prev_outputs = include_prev_outputs
        if self.mp_mode==0: # predict qliq, qice
            self.hu_mp_constraint = False 
            self.pred_liq_frac = False
        elif self.mp_mode>0: # predict qn, DIAGNOSE liquid fraction
            self.hu_mp_constraint = True 
            self.pred_liq_frac = False
        else: # < 0  predict qn and liquid fraction
            self.hu_mp_constraint = False       
            self.pred_liq_frac = True 
        if self.mp_mode==-2:
            self.pred_cld_water_frac=True 
        else:
            self.pred_cld_water_frac=False

        self.v4_to_v5_inputs    = v4_to_v5_inputs

        self.lbd_qc = lbd_qc
        self.lbd_qi = lbd_qi
        self.lbd_qn = lbd_qn
        # if hyam is not None:
        #     hyam = hyam.cpu().numpy(); hybm = hybm.cpu().numpy()
        if hyam is not None:
          self.hyam=hyam
          self.hybm=hybm
        else:
          if self.rh_input_to_q:
            raise NotImplementedError("Please provide hyam,hybm")
        if xcoeffs_ref is None:
            # self.v4_to_v5_inputs    = False
            self.reverse_input_norm = False
        else:
            # self.v4_to_v5_inputs    = True
            self.reverse_input_norm = True 
            self.xcoeff_lev_ref, self.xcoeff_sca_ref  = xcoeffs_ref
        if ycoeffs_ref is None:
            # self.v4_to_v5_inputs    = False
            self.reverse_output_norm = False
        else:
            # self.v4_to_v5_inputs    = True
            self.reverse_output_norm = True 
            self.yscale_lev_ref, self.yscale_sca_ref  = ycoeffs_ref   
            
        # if ref coefficients are provided, undo scaling
        # if new coefficients are provided, apply new scaling, assume v4_to_V5 inputs=True
        # could be that reference but not new coefficients are provided,
        # in this case the preprocessing is done inside the model,
        # and the old scaling should be reversed (only)
        
        if xcoeffs is not None:
            # self.reverse_input_norm = True 
      
            # self.v4_to_v5_inputs    = True
            self.xcoeff_lev, self.xcoeff_sca = xcoeffs
            self.apply_new_input_scaling = True
        else:
            self.apply_new_input_scaling = False
            
        if ycoeffs is not None:
            self.yscale_lev, self.yscale_sca = ycoeffs
          
        # if type(self.filepath)==list:
        #     # In this case, each time a chunk is fetched, all the files are opened and the
        #     # data is concatenated along the column dimension
        #     self.num_files = len(self.filepath)
        #     print("Number of files: {}".format(self.num_files))
        #     hdf = h5py.File(self.filepath[0], 'r')
        # else:
        self.num_files = 1
        hdf = h5py.File(self.filepath, 'r')
            
        dims = hdf['input_lev'].shape
        if len(dims)==4:
            self.ntimesteps, self.nloc, self.nlev, self.nx = dims
            self.separate_timedim=True
        else:
            _, self.nlev, self.nx = dims
            self.separate_timedim=False 
            self.ntimesteps = hdf['input_lev'].shape[0]//self.nloc

        if self.include_prev_inputs:
            self.nx = self.nx + 6

        if self.include_prev_outputs:
            self.nx = self.nx + 5 

        if self.include_prev_inputs or self.include_prev_outputs:
            self.ntimesteps = self.ntimesteps - 1
            if not self.separate_timedim: 
                raise NotImplementedError()


        print("Data shape: {} for data in {}".format(dims, filepath))
        self.nx_sfc = hdf['input_sca'].shape[-1]
        self.ny = hdf['output_lev'].shape[-1]
        self.ny_sfc = hdf['output_sca'].shape[-1]
        
        # if type(self.filepath)==list:
        #     self.ncol = self.num_files * nloc
        # else:
        self.ncol = nloc

        self.cache_loaded = False
        if self.cache:

            if not self.separate_timedim:
                raise NotImplementedError()
            ns, nloc, nlev, nx = dims
            
            if self.no_multiprocessing:
                print("Using only one worker, loading all data to RAM", flush=True)

                self.input_lev = np.empty((ns,nloc,nlev,nx),dtype=np.float32)
                print("input_lev initialized", flush=True)
                print('RAM Used (GB):', psutil.virtual_memory()[3]/1000000000, flush=True)
                os.system("df -h /dev/shm/")
                
                self.input_sca = np.empty((ns,nloc,self.nx_sfc),dtype=np.float32)
                self.output_lev = np.empty((ns,nloc,nlev,self.ny),dtype=np.float32)
                print("output_lev initialized", flush=True)
    
                self.output_sca = np.empty((ns,nloc,self.ny_sfc),dtype=np.float32)
                print("output_sca initialized", flush=True)
            else:
                print("Using Shared memory between workers, loading all data to RAM", flush=True)
                os.system("df -h /dev/shm/")

                input_lev_base = mp.Array(ctypes.c_float, ns*nloc*nlev*nx)
                input_lev = np.ctypeslib.as_array(input_lev_base.get_obj())
                self.input_lev = input_lev.reshape(ns,nloc,nlev,nx)
                # self.input_lev[:,:,:,:] = hdf['input_lev'][:]
                print("input_lev initialized", flush=True)
                print('RAM Used (GB):', psutil.virtual_memory()[3]/1000000000, flush=True)
                os.system("df -h /dev/shm/")

                input_sca_base = mp.Array(ctypes.c_float, ns*nloc*self.nx_sfc)
                input_sca = np.ctypeslib.as_array(input_sca_base.get_obj())
                self.input_sca = input_sca.reshape(ns,nloc,self.nx_sfc)
                # self.input_sca[:,:,:] = hdf['input_sca'][:]
    
                # self.shared_array = torch.from_numpy(shared_array)
                output_lev_base = mp.Array(ctypes.c_float, ns*nloc*nlev*self.ny)
                output_lev = np.ctypeslib.as_array(output_lev_base.get_obj())
                self.output_lev = output_lev.reshape(ns,nloc,nlev,self.ny)
                # self.output_lev[:,:,:,:] = hdf['output_lev'][:]
                print("output_lev initialized", flush=True)
    
                output_sca_base = mp.Array(ctypes.c_float, ns*nloc*self.ny_sfc)
                output_sca = np.ctypeslib.as_array(output_sca_base.get_obj())
                self.output_sca = output_sca.reshape(ns,nloc,self.ny_sfc)
                # self.output_sca[:,:,:] = hdf['output_sca'][:]
                print("output_sca initialized", flush=True)
            
            # Getting usage of virtual_memory in GB ( 4th field)
            print('RAM Used (GB):', psutil.virtual_memory()[3]/1000000000, flush=True)
            os.system("df -h /dev/shm/")

        hdf.close()

        print("Number of locations {}; colums {}, time steps {}".format(self.nloc,self.ncol, self.ntimesteps), flush=True)
        # indices_all = list(np.arange(self.ntimesteps*self.nloc))
        # chunksize_tot = self.nloc*self.chunk_size
        # indices_chunked = self.chunkize(indices_all,chunksize_tot,False) 
        # self.hdf = h5py.File(self.filepath, 'r')

    # def set_cache_status(self, cache_loaded):
    #     self.cache_loaded = cache_loaded
        


    def compute_liq_frac(self, T):
        liquid_frac = (T - 253.16) * 0.05 
        liquid_frac = np.clip(liquid_frac, 0.0, 1.0)
        return liquid_frac 
    
    def __len__(self):
        # return self.ntimesteps*self.nloc
        return self.ntimesteps*self.ncol

        
                
    def __getitem__(self, indices):
        # t0_it = time.time()
        # print("inds ", indices[0:3], "...", indices[-1])

        if self.include_prev_inputs or self.include_prev_outputs:
            if indices[0]>0:
                inds_prev = indices[0:-1]
                inds_prev.insert(0,inds_prev[0]-1)
            else:
                raise NotImplementedError("First time index cannot be zero as it's used for memory")
                # inds_prev = indices[0:-1]
                # inds_prev.insert(0,inds_prev[0])
        # print(indices, "|||||||||", inds_prev)
          
        if self.cache and self.cache_loaded: 
            x_lev_b = self.input_lev[indices,:]
            x_sfc_b = self.input_sca[indices,:] 
            y_lev_b = self.output_lev[indices,:]  
            y_sfc_b = self.output_sca[indices,:] 

            if self.include_prev_outputs:
                prev_outputs = self.output_lev[inds_prev,:,:,:]
                prev_outputs = prev_outputs[:,:,:,[0,1,2,3,4]]

            if self.include_prev_inputs:
                prev_inputs = self.input_lev[inds_prev,:,:,:]
                prev_inputs = prev_inputs[:,:,:,[0,1,2,3,4,5]]
        else:
            hdf = h5py.File(self.filepath, 'r')
            # hdf = self.hdf

            x_lev_b = hdf['input_lev'][indices,:]
            x_sfc_b = hdf['input_sca'][indices,:]
            y_lev_b = hdf['output_lev'][indices,:]
            y_sfc_b = hdf['output_sca'][indices,:]
            if self.include_prev_outputs:
                prev_outputs = hdf['output_lev'][inds_prev,:,:,:]
                prev_outputs = prev_outputs[:,:,:,[0,1,2,3,4]]

            if self.include_prev_inputs:
                prev_inputs = hdf['input_lev'][inds_prev]
                prev_inputs = prev_inputs[:,:,:,[0,1,2,3,4,5]]

            if self.cache and (not self.cache_loaded):
                self.input_lev[indices,:] = x_lev_b
                self.input_sca[indices,:] = x_sfc_b
                self.output_lev[indices,:] = y_lev_b
                self.output_sca[indices,:] = y_sfc_b

            hdf.close() 

        if self.include_prev_outputs:
            x_lev_b = np.concatenate((x_lev_b, prev_outputs),axis=-1)

        if self.include_prev_inputs:
            # if indices[0]==0:
            #     prev_inputs = np.concatenate((np.zeros_like(prev_inputs[0:1]),prev_inputs),axis=0)
            x_lev_b = np.concatenate((x_lev_b, prev_inputs),axis=-1)

        if self.separate_timedim:
            x_lev_b.shape = (-1,self.nlev, self.nx)
            x_sfc_b.shape = (-1,self.nx_sfc)
            y_lev_b.shape = (-1,self.nlev, self.ny)
            y_sfc_b.shape = (-1,self.ny_sfc)
                
        #hdf.close()
  
        if self.reverse_input_norm:
            if self.use_numba:
                reverse_input_norm_numba(x_lev_b, self.xcoeff_lev_ref[0], self.xcoeff_lev_ref[1])
            else:
                x_lev_b = x_lev_b * (self.xcoeff_lev_ref[1]) + self.xcoeff_lev_ref[0] 

            x_sfc_b = x_sfc_b * (self.xcoeff_sca_ref[1]) + self.xcoeff_sca_ref[0] 
            
        if self.remove_past_sfc_inputs:
            x_sfc_b = np.delete(x_sfc_b,(17, 18, 19, 20, 21),axis=1)
          
        if self.snowhice_fix:
            x_sfc_b[x_sfc_b>1.0e10] = -1.0
        # elaps = time.time() - t0_it
        # print("Runtime load {:.2f}s".format(elaps))
        # t0_it = time.time()
        
        if self.rh_prune:
            x_lev_b[:,:,1] = np.clip(x_lev_b[:,:,1], 0.0, 1.2)
            
        if self.rh_input_to_q:
            rh = x_lev_b[:,:,1]
            temp = x_lev_b[:,:,0]
            sp = x_sfc_b[:,0:1]
            pressure = (sp * (self.hybm.reshape(1,-1)) + 100000.0 * (self.hyam.reshape(1,-1)))
            qwv = np.float32(relative_to_specific_humidity_climsim(rh, temp, pressure))
            # print("min max qwv raw", qwv.min(), qwv.max())
            if self.include_q_input:
                x_lev_b = np.concatenate((x_lev_b, qwv.reshape(-1,60,1)),axis=2)
            else:
                x_lev_b[:,:,1] = qwv
            
        # if self.add_refpres:
        #     dim0,dim1,dim2 = x_lev_b.shape
        #     # if self.norm=="minmax":
        #     refpres_norm = self.refpres_norm.reshape((1,-1,1))
        #     refpres_norm = np.repeat(refpres_norm, dim0,axis=0)
        #     #self.x[:,:,nx-1] = refpres_norm
        #     x_lev_b = np.concatenate((x_lev_b, refpres_norm),axis=2)
        #     # self.x  = torch.cat((self.x,refpres_norm),dim=3)
        #     del refpres_norm 

        # x_lev_b_denorm = np.copy(x_lev_b[:,:,0:8])
        x_lev_b_denorm = np.copy(x_lev_b)
            
        # elaps = time.time() - t0_it
        # print("Runtime refp {:.2f}s".format(elaps))
        # t0_it = time.time()

        if self.v4_to_v5_inputs:
            # qn and liq_frac instead of cloud water and ice mixing ratios
            #  old array has  T, rh, qliq, qice, X..,.
            ##  new array has  T, rh, qn,   qice, liqratio, X ...
            #  new array has  T, rh, qn,   liqratio, X ...
            # print("doing v4 to v5")
            liq_frac_constrained = self.compute_liq_frac(x_lev_b[:,:,0])
            # numba optimized
            if self.cld_inp_transformation=="exp" and self.use_numba:
                v4_to_v5_inputs_numba(x_lev_b, liq_frac_constrained) 
                if self.qinput_prune:
                    x_lev_b[:,0:15,2] = 0.0
            else:
                qn   = x_lev_b[:,:,2]  + x_lev_b[:,:,3]
                if self.qinput_prune:
                    qn[:,0:15] = 0.0
                x_lev_b[:,:,2] = qn
                x_lev_b[:,:,3] = liq_frac_constrained
                if self.cld_inp_transformation=="exp":
                    x_lev_b[:,:,2] = 1 - np.exp(-x_lev_b[:,:,2] * self.lbd_qn)
                elif self.cld_inp_transformation=="sqrt":   
                    x_lev_b[:,:,2] = np.sqrt(np.sqrt(x_lev_b[:,:,2]))
        else:
            if self.cld_inp_transformation=="exp":
                if self.use_numba:
                    cloud_exp_norm_numba(x_lev_b, self.lbd_qc, self.lbd_qi)
                else:
                    x_lev_b[:,:,2] = 1 - np.exp(-x_lev_b[:,:,2] * self.lbd_qc)
                    x_lev_b[:,:,3] = 1 - np.exp(-x_lev_b[:,:,3] * self.lbd_qi)
                    # print("min max liq", x_lev_b[:,:,2].min(), x_lev_b[:,:,2].max() )
                    # print("min max ice", x_lev_b[:,:,3].min(), x_lev_b[:,:,3].max() )
            elif self.cld_inp_transformation=="sqrt":
                if self.use_numba:
                    cloud_sqrt_norm_numba(x_lev_b)
                else:
                    x_lev_b[:,:,2] = np.sqrt(np.sqrt(x_lev_b[:,:,2]))
                    x_lev_b[:,:,3] = np.sqrt(np.sqrt(x_lev_b[:,:,3]))     
            if self.qinput_prune:
                x_lev_b[:,0:15,2:3] = 0.0
                

        # elaps = time.time() - t0_it
        # print("Runtime cloudnorm {:.2f}s".format(elaps))         
        # t0_it = time.time()

        if self.apply_new_input_scaling:
        
            if self.use_numba:
                apply_input_norm_numba(x_lev_b, self.xcoeff_lev[0], self.xcoeff_lev[1])  
            else:
                x_lev_b = (x_lev_b - self.xcoeff_lev[0] ) / (self.xcoeff_lev[1])

            # but note, for some variables  mean and min is set to 0, and the scaling is actually x/std!! confusing..
            # x_sfc_b = (x_sfc_b - self.xcoeff_sca[0] ) / (self.xcoeff_sca[2] - self.xcoeff_sca[1])
            x_sfc_b = (x_sfc_b - self.xcoeff_sca[0] ) / (self.xcoeff_sca[1])
            # print("min max q scaled", x_lev_b[:,:,-1].min(), x_lev_b[:,:,-1].max())
            if self.rh_input_to_q:
                if self.include_q_input:
                    q = x_lev_b[:,:,-1] 
                    q[q<0.0] = 0.0
                    x_lev_b[:,:,-1] = q
                else:     
                    q = x_lev_b[:,:,1] 
                    q[q<0.0] = 0.0
                    x_lev_b[:,:,1] = q
                
        # elaps = time.time() - t0_it
        # print("Runtime in norm {:.2f}s".format(elaps))
        
        # x_lev_b[np.isinf(x_lev_b)] = 0 
        x_lev_b[np.isnan(x_lev_b)] = 0
        
        # for i in range(x_lev_b.shape[-1]):
        #     print("after new scaling", i, "minmax x", x_lev_b[:,:,i].min(), x_lev_b[:,:,i].max())
        #     # for j in range(60):
        #     #     print("liq rat",  x_lev_b[0,j,3])
        # for i in range(x_sfc_b.shape[-1]):
        #     print("after new scaling", i, "minmax xsfc", x_sfc_b[:,i].min(), x_sfc_b[:,i].max())
                    
        if self.reverse_output_norm:
            y_lev_b = y_lev_b / self.yscale_lev_ref
            y_sfc_b = y_sfc_b / self.yscale_sca_ref
        
        y_lev_b_denorm = np.copy(y_lev_b)
        y_sfc_b_denorm = np.copy(y_sfc_b)
        
        # t0_it = time.time()

        if self.hu_mp_constraint:
            y_lev_b[:,:,2] = y_lev_b[:,:,2] + y_lev_b[:,:,3] 
            y_lev_b = np.delete(y_lev_b, 3, axis=2) 
        elif self.pred_liq_frac:
            T_before        = x_lev_b_denorm[:,:,0]
            qliq_before     = x_lev_b_denorm[:,:,2]

            qice_before     = x_lev_b_denorm[:,:,3]   
            qn_before       = qliq_before + qice_before 
            
            dqliq = y_lev_b[:,:,2]
            dqice = y_lev_b[:,:,3]  
            dqn =  dqliq + dqice
            
            qn_new          = qn_before + dqn*1200  
            qn_new[qn_new<0.0] = 0.0
            qliq_new        = qliq_before + dqliq*1200
            # qice_new        = qice_before + dqice*1200
            T_new           = T_before  +  y_lev_b[:,:,0]*1200

            # inds = np.nonzero(qn_new)
            inds = (qn_new>1e-20)  & (dqn>1e-20)
            # liq_frac = np.zeros_like(qn_new)

            liq_frac = (T_new - 253.16) / 20.0 
            liq_frac[liq_frac<0.0] = 0.0
            liq_frac[liq_frac>1.0] = 1.0

            liq_frac[inds] = qliq_new[inds] / qn_new[inds]

            liq_frac[liq_frac<0.0] = 0.0
            liq_frac[liq_frac>1.0] = 1.0

            if self.pred_cld_water_frac:
                qv_before   = x_lev_b_denorm[:,:,-1]
                dqv         = y_lev_b[:,:,1]  
                dqtot       = dqv + dqn

                qv_new      = qv_before + dqv*1200
                qv_new[qv_new<0.0] = 0.0
                qtot_new    = qv_new + qn_new 
                inds_pos    = qtot_new > 0

                tot_cld_frac = np.zeros(dqn.shape,dtype=np.float32)
                # print("min max mean qv old", qv_before.min(), qv_before.max(), qv_before.mean())
                # print("min max mean qv new", qv_new.min(), qv_new.max(), qv_new.mean())
                # print("min max mean qn new", qn_new.min(), qn_new.max(), qn_new.mean())
                # print("min max mean qtot new", qtot_new.min(), qtot_new.max(), qtot_new.mean())
                tot_cld_frac[inds_pos] = qn_new[inds_pos] / qtot_new[inds_pos]
                tot_cld_frac = np.sqrt(np.sqrt(tot_cld_frac))
                y_lev_b[:,:,1] = dqtot
                y_lev_b[:,:,2] = tot_cld_frac
                # print("min max mean tot_cld_frac", tot_cld_frac.min(), tot_cld_frac.max(), tot_cld_frac.mean())
            else:
                y_lev_b[:,:,2] = dqn
            y_lev_b[:,:,3] = liq_frac 

        # for i in range(5):
        #     print("OOO", i, "minmax y ", y_lev_b[:,50,i].min(), y_lev_b[:,50,i].max())
        if self.use_numba:
            apply_output_norm_numba(y_lev_b, self.yscale_lev)
        else:
            y_lev_b  = y_lev_b * self.yscale_lev
        # print("after min max mean liq frac", y_lev_b[100,:,3].min(), y_lev_b[100,:,3].max(),y_lev_b[100,:,3])

        # for ivar in range(6):
        #     print(ivar, y_lev_b[:,:,ivar].min(), y_lev_b[:,:,ivar].max(), y_lev_b[:,:,ivar].std())

        if self.output_prune:
            y_lev_b[:,0:12,1:] = 0.0
            
        y_sfc_b  = y_sfc_b * self.yscale_sca    

        x_lev_b = torch.from_numpy(x_lev_b)
        x_sfc_b = torch.from_numpy(x_sfc_b)
        
        y_lev_b = torch.from_numpy(y_lev_b)
        y_sfc_b = torch.from_numpy(y_sfc_b)
        y_lev_b_denorm = torch.from_numpy(y_lev_b_denorm)
        y_sfc_b_denorm = torch.from_numpy(y_sfc_b_denorm)

        # print("gen x_lev shape", x_lev_b.shape)
        gc.collect()

        return x_lev_b, x_sfc_b, y_lev_b, y_sfc_b, x_lev_b_denorm, y_lev_b_denorm, y_sfc_b_denorm
        # return x_lev_b, x_sfc_b, y_lev_b, y_sfc_b, x_lev_b_denorm
         

def chunkize(filelist, chunk_size, shuffle_before_chunking=False, shuffle_after_chunking=True):
    import random
    # Takes a list, shuffles it (optional), and divides into chunks of length n
    # (no concept of batches within this function, chunk size is given in number of samples)
    def divide(filelist,chunk_size):
        # looping till length l
        for i in range(0, len(filelist), chunk_size): 
            yield filelist[i:i + chunk_size]  
    if shuffle_before_chunking:
        random.shuffle(filelist)
        # # we need the indices to be sorted within a chunk because these indices
        # # are used to index into the first dimension of a H5 file
        # for i in range(filelist):
        #     filelist[i] = sorted(filelist[i])
            
    mylist = list(divide(filelist,chunk_size))
    if shuffle_after_chunking:
        random.shuffle(mylist)  
        
    if shuffle_before_chunking:
        # random.shuffle(filelist)
        # # we need the indices to be sorted within a chunk because these indices
        # # are used to index into the first dimension of a H5 file
        for i in range(len(mylist)):
            mylist[i] = sorted(mylist[i])
    return mylist


class BatchSampler(torch.utils.data.Sampler):
    def __init__(self, num_samples_per_chunk, num_samples, shuffle=False, skip_first=False):
        self.num_samples_per_chunk = num_samples_per_chunk
        self.num_samples = num_samples
        self.skip_first = skip_first 
        if self.skip_first:
            indices_all = list(range(1,self.num_samples))
        else:
            indices_all = list(range(self.num_samples))
        print("Shuffling the indices: {}".format(shuffle))
        self.indices_chunked = chunkize(indices_all,self.num_samples_per_chunk,
                                        shuffle_before_chunking=False,
                                        shuffle_after_chunking=shuffle)
        # print("indices chunked [-1]", self.indices_chunked[-1])
        # one item is one chunk, consisting of chunk_factor*batch_size samples
        
    # def __len__(self):
    #     return self.num_samples // self.batch_size

    def __iter__(self):
        return iter(self.indices_chunked)
        # for batch in self.indices_chunked:
        #     yield batch

        
def zonal_mean_area_weighted(data, grid_area, lat):
    # Define latitude bins ranging from -90 to 90, each bin spans 10 degrees
    bins = np.arange(-90, 91, 10)  # Create edges for 10 degree bins

    # Get indices for each lat value indicating which bin it belongs to
    bin_indices = np.digitize(lat.values, bins) - 1

    # Initialize a list to store the zonal mean for each latitude bin
    data_zonal_mean = []

    # Iterate through each bin to calculate the weighted average
    for i in range(len(bins)-1):
        # Filter data and grid_area for current bin
        mask = (bin_indices == i)
        data_filtered = data[mask]
        grid_area_filtered = grid_area[mask]

        # Check if there's any data in this bin
        if data_filtered.size > 0:
            # Compute area-weighted average for the current bin
            weighted_mean = np.average(data_filtered, axis=0, weights=grid_area_filtered)
        else:
            # If no data in bin, append NaN or suitable value
            weighted_mean = np.nan

        # Append the result to the list
        data_zonal_mean.append(weighted_mean)

    # Convert list to numpy array
    data_zonal_mean = np.array(data_zonal_mean)

    # The mid points of the bins are used as the representative latitudes
    lats_mid = bins[:-1] + 5

    return data_zonal_mean, lats_mid

def plot_bias(vars_stacked, grid_area, lat, level, logy=False):
    import xarray as xr
    
    # labels=["Heating","U","V","Cloud water", "cloud ice"]
    # scalings = [1,1,1,1e6,1e6]
    
    labels=["Heating","Moistening","V","Cloud water", "cloud ice"]
    scalings = [1,1000,1,1e6,1e6]
    
    # max_diffs = [40,5]
    
    latitude_ticks = [-60, -30, 0, 30, 60]
    latitude_labels = ['60S', '30S', '0', '30N', '60N']
    
    fig, axs = plt.subplots(len(vars_stacked), 3, figsize=(14, 12.5)) 
    
    for idx in range(len(vars_stacked)):
        var_t, var_p = vars_stacked[idx]
        
        sp_zm, lats_sorted = zonal_mean_area_weighted(var_t, grid_area, lat)
        nn_zm, lats_sorted = zonal_mean_area_weighted(var_p, grid_area, lat)
        
        # data_sp, data_nn = 1e6*sp_zm.T, 1e6*nn_zm.T
        
        scaling = scalings[idx]
        data_sp = scaling * xr.DataArray(sp_zm[:, :].T, dims=["hybrid pressure (hPa)", "latitude"],
                                         coords={"hybrid pressure (hPa)": level, "latitude": lats_sorted})
        data_nn = scaling * xr.DataArray(nn_zm[:, :].T, dims=["hybrid pressure (hPa)", "latitude"],
                                         coords={"hybrid pressure (hPa)": level, "latitude": lats_sorted})
        data_diff = data_nn - data_sp
            
        # Determine color scales
        # vmax = max(abs(data_sp).max(), abs(data_nn).max())
        # vmin = min(abs(data_sp).min(), abs(data_nn).min())
        vmax = max(data_sp.max(), data_nn.max())
        vmin = min(data_sp.min(), data_nn.min())
        vmax = max(vmax, -vmin)
        
        # if var_info['diff_scale']:
        #     vmax_diff = abs(data_diff).max() * diff_scale
        #     vmin_diff = -vmax_diff
        # vmax_diff =  max_diffs[idx]
        # vmin_diff = -vmax_diff
        vmax_diff = max(data_diff.max(), -data_diff.min())
        # Plot each variable in its row
        
        
        data_sp.plot(ax=axs[idx, 0], add_colorbar=True, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        # axs[idx, 0].set_title(f'{labels[idx * 3]} {var_title} ({unit}): MMF')
        axs[idx, 0].set_title("{} , {} ".format(labels[idx],'MMF'))
        axs[idx, 0].invert_yaxis()
        
        data_nn.plot(ax=axs[idx, 1], add_colorbar=True, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        axs[idx, 1].set_title("{} , {} ".format(labels[idx],'RNN'))
        axs[idx, 1].invert_yaxis()
        axs[idx, 1].set_ylabel('')  # Clear the y-label to clean up plot
        
        data_diff.plot(ax=axs[idx, 2], add_colorbar=True, cmap='RdBu_r', vmin=-vmax_diff, vmax=vmax_diff)
        axs[idx, 2].set_title("{} , {} ".format(labels[idx],'diff'))
        axs[idx, 2].invert_yaxis()
        axs[idx, 2].set_ylabel('')  # Clear the y-label to clean up plot
        
        # axs[idx, 0].set_xlabel('')
        # axs[idx, 1].set_xlabel('')
        # axs[idx, 2].set_xlabel('')
        if logy and idx==0:
            axs[idx, idy].set_yscale('log')
            axs[idx, idy].set_ylim([1000,1])
    
    # Set these ticks and labels for each subplot
    for ax_row in axs:
        for ax in ax_row:
            ax.set_xticks(latitude_ticks)  # Set the positions for the ticks
            ax.set_xticklabels(latitude_labels)  # Set the custom text labels
    plt.tight_layout()
    plt.show() 

def plot_bias_diff(vars_stacked, grid_area, lat, level):
    import xarray as xr
    
    labels=["Heating","Moistening","V","Cloud water", "cloud ice"]
    scalings = [1,1000,1,1e6,1e6]
        
    latitude_ticks = [-60, -30, 0, 30, 60]
    latitude_labels = ['60S', '30S', '0', '30N', '60N']
    
    fig, axs = plt.subplots(len(vars_stacked), 1, figsize=(8, 12)) 
    
    for idx in range(len(vars_stacked)):
        var_diff = vars_stacked[idx]
        
        zm, lats_sorted = zonal_mean_area_weighted(var_diff, grid_area, lat)
                
        scaling = scalings[idx]
        data_diff = scaling * xr.DataArray(zm[:, :].T, dims=["hybrid pressure (hPa)", "latitude"],
                                         coords={"hybrid pressure (hPa)": level, "latitude": lats_sorted})
            
        # Determine color scales
        vmax_diff = max(data_diff.max(), -data_diff.min())

        # Plot each variable in its row
    
        data_diff.plot(ax=axs[idx], add_colorbar=True, cmap='RdBu_r', vmin=-vmax_diff, vmax=vmax_diff)
        axs[idx].set_title("{} , {} ".format(labels[idx],'NN - MMF'))
        axs[idx].invert_yaxis()
        axs[idx].set_ylabel('')  # Clear the y-label to clean up plot
        axs[idx].set_yscale('log')
        axs[idx].set_ylim([1000,0.1])
    for ax in axs:
        ax.set_xticks(latitude_ticks)  # Set the positions for the ticks
        ax.set_xticklabels(latitude_labels)  # Set the custom text labels
    plt.tight_layout()
    # plt.show() 
    return fig