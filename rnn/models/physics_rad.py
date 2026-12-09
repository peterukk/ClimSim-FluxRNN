#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pytorch physics functions
"""
import torch
import torch.nn as nn
import torch.nn.parameter as Parameter
import torch.nn.functional as F
from torch import Tensor
from typing import List, Tuple, Final, Optional, Union
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

# from settings import disable_compile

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
        
        

# -------------------------------------------- LONGWAVE FUNCTIONS --------------------------------------------

def interpolate_tlev_batchfirst(tlay, play, plev):
    ncol, nlay = tlay.shape
    device = tlay.device
    dtype = tlay.dtype
    # Initialize output arrays
    tlev = torch.zeros(ncol, nlay + 1, dtype=dtype, device=device)
    
    tlev[:,0] = tlay[:,0] + (plev[:,0]-play[:,0])*(tlay[:,1]-tlay[:,0]) / (play[:,1]-play[:,0])
    for ilay in range(1, nlay):
      tlev[:,ilay] = (play[:,ilay-1]*tlay[:,ilay-1]*(plev[:,ilay]-play[:,ilay]) \
            + play[:,ilay]*tlay[:,ilay]*(play[:,ilay-1]-plev[:,ilay])) /  (plev[:,ilay]*(play[:,ilay-1] - play[:,ilay]))
                              
    tlev[:,nlay] = tlay[:,nlay-1] + (plev[:,nlay]-play[:,nlay-1])*(tlay[:,nlay-1]-tlay[:,nlay-2])  \
            / (play[:,nlay-1]-play[:,nlay-2])
                              
    return tlev

def interpolate_tlev_batchlast(tlay, play, plev):
    nlay, ncol = tlay.shape
    device = tlay.device
    dtype = tlay.dtype
    # Initialize output arrays
    tlev = torch.zeros(nlay + 1, ncol, dtype=dtype, device=device)
    
    tlev[0] = tlay[0] + (plev[0]-play[0])*(tlay[1]-tlay[0]) / (play[1]-play[0])
    for ilay in range(1, nlay):
      tlev[ilay] = (play[ilay-1]*tlay[ilay-1]*(plev[ilay]-play[ilay]) \
            + play[ilay]*tlay[ilay]*(play[ilay-1]-plev[ilay])) /  (plev[ilay]*(play[ilay-1] - play[ilay]))
                              
    tlev[nlay] = tlay[nlay-1] + (plev[nlay]-play[nlay-1])*(tlay[nlay-1]-tlay[nlay-2])  \
            / (play[nlay-1]-play[nlay-2])
                              
    return tlev

def outgoing_lw(temp):
    # Stefan-Boltzmann constant (W/m²/K⁴)
    # sigma = 5.670374419e-8
    
    # Assuming emissivity = 1 (blackbody approximation)
    olr_exact = 5.670374419e-8 * torch.pow(temp,4)
    return olr_exact

@torch.compile(dynamic=False)
def reftrans_lw(
    planck_top: torch.Tensor,
    planck_bot: torch.Tensor,
    od: torch.Tensor,
    lw_diffusivity: float = 1.66,
    planck_fl: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Branch-free Minimax [3/3] Padé approximation to RTE-RRTMGP lw_source_noscat
    (Clough et al. 1992, Eq. 13), supporting independent layer-center planck_fl.
    """
    tau = lw_diffusivity * od
    trans_lw = torch.exp(-tau)
    one_minus_trans = 1.0 - trans_lw

    if planck_fl is None:
        planck_fl = 0.5 * (planck_top + planck_bot)

    # g(tau) = (a1*tau + a2*tau^2 + a3*tau^3) / (1 + b1*tau + b2*tau^2 + 2*a3*tau^3)
    num = tau * (
        0.08333333333333333
        + tau * (0.015844278333333333 + 0.002070497777777778 * tau)
    )
    g = num / (1.0 + tau * (0.19013134 + tau * (0.04151264 + 0.004140995555555556 * tau)))

    two_g = 2.0 * g
    source_up = one_minus_trans * (planck_fl - two_g * (planck_fl - planck_top))
    source_dn = one_minus_trans * (planck_fl - two_g * (planck_fl - planck_bot))
    return source_up, source_dn, trans_lw

# def reftrans_lw(
#     planck_top: torch.Tensor,                    # lev_source(:, ilay)    (top of layer)
#     planck_bot: torch.Tensor,                    # lev_source(:, ilay+1)  (bottom of layer)
#     od: torch.Tensor,                            # absorption optical depth (before diffusivity)
#     lw_diffusivity: float = 1.66,                # secant D
#     planck_fl: Optional[torch.Tensor] = None,    # planck_lay; default = mean of level sources
# ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     """
#     PyTorch port of RTE-RRTMGP lw_source_noscat (Clough et al. 1992, Eq. 13).
#     Returns (source_up, source_dn, transmittance).
#     """
#     if planck_fl is None:
#         planck_fl = 0.5 * (planck_top + planck_bot)

#     tau = lw_diffusivity * od                    # tau_loc = tau * D
#     trans = torch.exp(-tau)
#     one_minus_trans = 1.0 - trans

#     # tau_thresh = sqrt(epsilon(tau)) in the working precision
#     tau_thresh = torch.finfo(tau.dtype).eps ** 0.5
#     is_thick = tau > tau_thresh

#     # Safe denominator so the unselected branch gives no inf/NaN, including in the gradients
#     tau_safe = torch.where(is_thick, tau, torch.ones_like(tau))
#     fact = torch.where(
#         is_thick,
#         one_minus_trans / tau_safe - trans,
#         tau * (0.5 - tau / 3.0),                 # 2nd-order series, as in Fortran
#     )

#     two_fact = 2.0 * fact
#     source_dn = one_minus_trans * planck_bot + two_fact * (planck_fl - planck_bot)
#     source_up = one_minus_trans * planck_top + two_fact * (planck_fl - planck_top)

#     return source_up, source_dn, trans

# @torch.compile(dynamic=False)
# def reftrans_lw(
#     planck_top: torch.Tensor,
#     planck_bot: torch.Tensor,
#     od: torch.Tensor,
#     lw_diffusivity: float = 1.66,
# ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     """
#     Autodiff-safe PyTorch port of ecRad's calc_no_scattering_transmittance_lw,
#     matching the original (planck_top, planck_bot, od) argument order.

#     Returns:
#         tuple: (source_up, source_dn, transmittance)
#     """
#     tau = lw_diffusivity * od
#     transmittance = torch.exp(-tau)
#     one_minus_trans = -torch.expm1(-tau)

#     # Guard denominator in the unselected branch when od <= 1e-3 (especially od == 0.0)
#     is_thick = od > 1.0e-3
#     tau_safe = torch.where(is_thick, tau, lw_diffusivity * 1.0e-3)

#     # Branch 1: Exact linear-in-tau solution (od > 1e-3)
#     delta_planck = planck_bot - planck_top
#     coeff = delta_planck / tau_safe

#     src_up_thick = one_minus_trans * (coeff + planck_top) - transmittance * delta_planck
#     src_dn_thick = one_minus_trans * (-coeff + planck_bot) + transmittance * delta_planck

#     # Branch 2: Linear limit at low optical depth (od <= 1e-3)
#     src_thin = tau * 0.5 * (planck_top + planck_bot)

#     source_up = torch.where(is_thick, src_up_thick, src_thin)
#     source_dn = torch.where(is_thick, src_dn_thick, src_thin)

#     return source_up, source_dn, transmittance

@torch.compile(dynamic=False)
def lw_solver_noscat_batchlast(trans_lw, source_dn, source_up, source_sfc, emissivity_surf):
    
    nlev = trans_lw.shape[0]
    
    # At top-of-atmosphere there is no diffuse downwelling radiation
    flux_lw_dn0 = torch.zeros_like(emissivity_surf)
    flux_lw_dn = torch.jit.annotate(List[Tensor], [])
    flux_lw_dn += [flux_lw_dn0]

    # Work down through the atmosphere computing the downward fluxes
    # at each half-level (vectorized over columns)
    for jlev in range(nlev):
        # flux_lw_dn[jlev + 1] = (trans_lw[jlev] * flux_lw_dn[jlev].clone()  + 
        #                        source_dn[jlev])
        flux_lw_dn0 = (trans_lw[jlev] * flux_lw_dn0 + source_dn[jlev])
        flux_lw_dn += [flux_lw_dn0]

    # flux_lw_up[nlev] = source_sfc + albedo_surf * flux_lw_dn[nlev]
    #                                              albedo
    flux_lw_up0   = emissivity_surf*source_sfc +  (1-emissivity_surf) * flux_lw_dn[nlev]
    flux_lw_up    = torch.jit.annotate(List[Tensor], [])
    flux_lw_up    += [flux_lw_up0]

    flux_lw_dn = torch.stack(flux_lw_dn)

    # Work back up through the atmosphere computing the upward fluxes
    # at each half-level (vectorized over columns)
    for jlev in range(nlev - 1, -1, -1):
        # flux_lw_up[jlev] = (trans_lw[jlev] * flux_lw_up[jlev + 1].clone()  + 
        #                    source_up[jlev])
        flux_lw_up0 = (trans_lw[jlev] * flux_lw_up0  + source_up[jlev])    
        flux_lw_up += [flux_lw_up0]

    flux_lw_up.reverse()
    flux_lw_up  = torch.stack(flux_lw_up)
    return flux_lw_dn, flux_lw_up

# -------------------------------------------- LONGWAVE FUNCTIONS --------------------------------------------


# -------------------------------------------- SHORTWAVE FUNCTIONS --------------------------------------------

@torch.compile(dynamic=False)
def calc_ref_trans_sw(mu0, od, ssa, asymmetry):
    """
    Two-stream shortwave reflectance and transmittance calculation.
    Implements Meador & Weaver (1980) equations.

    Args:   (variable dimensions don't matter because all operations are element wise)
        mu0:       Cosine of solar zenith angle (nlev,ncol,ng) (expanded view)
        od:        Optical depth, shape (nlev,ncol,ng) 
        ssa:       Single scattering albedo, shape (nlev,ncol,ng) 
        asymmetry: Asymmetry factor, shape (nlev,ncol,ng) 

    Returns:
        ref_diff:       Diffuse reflectance.
        trans_diff:     Diffuse transmittance.
        ref_dir:        Direct reflectance.
        trans_dir_diff: Direct-to-diffuse transmittance.
        trans_dir_dir:  Direct unscattered transmittance.
    """
    # eps = torch.finfo(od.dtype).eps
    eps = 1.0e-7

    # ------------------------------------------------------------------ #
    # Unscattered direct transmittance
    # ------------------------------------------------------------------ #
    trans_dir_dir = torch.exp(-od / mu0)

    # ------------------------------------------------------------------ #
    # Two-stream gamma coefficients
    # ------------------------------------------------------------------ #
    gamma1 = (8 - ssa*(5 + 3*asymmetry)) * 0.25
    gamma2 = 3*(ssa*(1 - asymmetry)) * 0.25
    gamma3 = (2 - 3*mu0*asymmetry) * 0.25
    gamma4  = 1.0  - gamma3

    # alpha1 / alpha2  (Eqs. 16-17)
    alpha1 = gamma1 * gamma4 + gamma2 * gamma3
    alpha2 = gamma1 * gamma3 + gamma2 * gamma4

    # ------------------------------------------------------------------ #
    # Diffuse reflectance / transmittance  (Eqs. 25-26)
    # ------------------------------------------------------------------ #
    # k_exponent  (Eq. 18) — clamped for numerical safety
    k = torch.sqrt(torch.clamp((gamma1 - gamma2) * (gamma1 + gamma2), min=1.0e-4)) # 1e-4 TUNED FOR SINGLE PRECISION!

    exponential   = torch.exp(-k * od)
    exponential2  = exponential ** 2
    k_2_exp       = 2.0 * k * exponential

    reftrans_factor = 1.0 / (k + gamma1 + (k - gamma1) * exponential2)

    ref_diff   = gamma2 * (1.0 - exponential2) * reftrans_factor

    zeros=torch.zeros_like(ref_diff)
    trans_diff = torch.clamp(
        k_2_exp * reftrans_factor,
        min=zeros,
        max=1.0 - ref_diff,          # never exceeds 1 − ref_diff
    )
    trans_diff = torch.clamp(trans_diff, min=0.0)

    # ------------------------------------------------------------------ #
    # Direct reflectance / transmittance  (Eqs. 14-15)
    # ------------------------------------------------------------------ #
    k_mu0              = k * mu0
    one_minus_kmu0_sqr = 1.0 - k_mu0 ** 2
    k_gamma3           = k * gamma3
    k_gamma4           = k * gamma4

    # Guard against one_minus_kmu0_sqr ≈ 0 (mirrors Fortran's merge/epsilon)
    
    # Safely bound away from zero while STRICTLY preserving the sign.
    # Equivalent to Fortran's: merge(val, sign(eps, val), abs(val) > eps)
    safe_denom = torch.where(
        one_minus_kmu0_sqr >= 0,
        torch.clamp(one_minus_kmu0_sqr, min=eps),
        torch.clamp(one_minus_kmu0_sqr, max=-eps)
    )

    # safe_denom = one_minus_kmu0_sqr.abs().clamp(min=eps) * one_minus_kmu0_sqr.sign()

    # reftrans_factor = mu0 * ssa * reftrans_factor / safe_denom
    reftrans_factor = ssa * reftrans_factor / safe_denom

    # Eq. 14
    ref_dir = reftrans_factor * (
            (1.0 - k_mu0) * (alpha2 + k_gamma3)
        - (1.0 + k_mu0) * (alpha2 - k_gamma3) * exponential2
        - k_2_exp * (gamma3 - alpha2 * mu0) * trans_dir_dir
    )

    # Eq. 15 (minus the direct unscattered term)
    trans_dir_diff = reftrans_factor * (
            k_2_exp * (gamma4 + alpha1 * mu0)
        - trans_dir_dir * (
                (1.0 + k_mu0) * (alpha1 + k_gamma4)
            - (1.0 - k_mu0) * (alpha1 - k_gamma4) * exponential2
            )
    )

    # ------------------------------------------------------------------ #
    # Final clipping so that ref_dir + trans_dir_diff ≤ mu0*(1−T_dir_dir)
    # ------------------------------------------------------------------ #
    # max_direct = mu0 * (1.0 - trans_dir_dir)
    max_direct = (1.0 - trans_dir_dir)

    ref_dir        = torch.clamp(ref_dir,        min=zeros, max=max_direct)
    trans_dir_diff = torch.clamp(trans_dir_diff, min=zeros, max=max_direct - ref_dir)

    return ref_diff, trans_diff, ref_dir, trans_dir_diff, trans_dir_dir


# @torch.jit.script
# @torch.compile(dynamic=False, backend="inductor")
# @torch.compile(dynamic=False,mode="max-autotune-no-cudagraphs")
@torch.compile(dynamic=False)
def adding_ica_sw_batchlast_opt(incoming_toa, albedo_surf_diffuse, albedo_surf_direct,
                R, T, ref_dir, T_dir_diff, T_dir_dir):
        """
        Adding method for shortwave radiation. 
        Adapted from ecRad-TripleClouds to use just two vertical loops instead of three as in RTE. 
        Args are torch.Tensors:
          incoming_toa[nbatch], albedo_surf_diffuse[nbatch], albedo_surf_direct[nbatch],
          reflectance[nlev,nbatch], transmittance[nlev,nbatch], ref_dir[nlev,nbatch], trans_dir_diff[nlev,nbatch],
          trans_dir_dir[nlev,nbatch]
        Here nlev is the contiguous dimension in memory and nbatch (=ng*ncol) is a batch dimension without loop dependencies, 
            where spectral (ng) and column (ncol) dimensions should have been collapsed before calling this function. 
        This should be optimal for GPU; for CPU it *may* be better to have (ng,nlev,ncol) (in Python row major notation)
            where SIMD vectorization is used for the innermost ng and multithreading is used for outermost ncol. 
        Returns:
            tuple: (flux_up, flux_dn_diffuse, flux_dn_direct) each of shape [nbatch, nlev+1]
        """
        
        nlev, nbatch = R.shape
        device = R.device
        
        # Set surface albedo
        albedo = torch.jit.annotate(List[Tensor], [])
        albedo0 = albedo_surf_diffuse
        albedo += [albedo0]

        albedodir = torch.jit.annotate(List[Tensor], [])
        albedodir0 = albedo_surf_direct
        albedodir += [albedodir0]

        # Work up through the atmosphere and compute the albedo of the entire earth/atmosphere system below that half-level
        for jlev in range(nlev-1, -1, -1):  # nlev down to 1 in Fortran indexing

            # comparing ecRad Tripleclouds code to the McICA code, "source" variable  is like fluxdndir*albedodir
            # If we use albedodir instead (like in TripleClouds), we dont need to precompute fluxdndir in a separate loop, so just two vertical loops
            # Adapted from https://github.com/ecmwf-ifs/ecrad/blob/master/radiation/radiation_tripleclouds_sw.F90
            inv_denom = 1.0/(1.0 - albedo0 * R[jlev])
            albedodir0 = ref_dir[jlev] + (T_dir_dir[jlev]*albedodir0 + T_dir_diff[jlev]*albedo0) *T[jlev]* inv_denom
            albedodir  += [albedodir0]  
            
            albedo0 = R[jlev] + torch.square(T[jlev]) * albedo0  * inv_denom #/ (1.0 - albedo0 * R[jlev])
            albedo  += [albedo0]

        # Reverse arrays because next loop will go from top-of-atmosphere to surface
        albedo.reverse(); albedodir.reverse()
        
        # At top-of-atmosphere, all upwelling radiation is due to scattering by the direct beam below that level
        fluxup = incoming_toa*albedodir[0]
        flux_up = torch.jit.annotate(List[Tensor], [])
        flux_up += [fluxup]

        fluxdndir = incoming_toa
        flux_dn_direct = torch.jit.annotate(List[Tensor], [])
        flux_dn_direct += [fluxdndir]

        # At top-of-atmosphere there is no diffuse downwelling radiation
        fluxdndiff = torch.zeros_like(incoming_toa)
        flux_dn_diffuse = torch.jit.annotate(List[Tensor], [])
        flux_dn_diffuse += [fluxdndiff]

        # Work back down through the atmosphere computing the fluxes at each half-level
        for jlev in range(nlev):  # 1 to nlev in Fortran indexing

            fluxdndiff = (T[jlev]*fluxdndiff 
                + fluxdndir * (T[jlev]*albedodir[jlev+1]*R[jlev] + T_dir_diff[jlev])) / (1.0 - R[jlev]*albedo[jlev+1])

            fluxdndir =  fluxdndir * T_dir_dir[jlev,:]
            # Apply cosine correction to direct flux..NOT HERE, already done to TOA incoming flux
            # flux_dn_direct = fluxdndir * cos_sza
            flux_dn_direct  += [fluxdndir]
            flux_dn_diffuse += [fluxdndiff]

            fluxup = fluxdndir*albedodir[jlev+1] + fluxdndiff* albedo[jlev + 1]
            flux_up += [fluxup]       
        
        flux_dn_direct  = torch.stack(flux_dn_direct)
        flux_dn_diffuse = torch.stack(flux_dn_diffuse)
        flux_up = torch.stack(flux_up)

        return flux_up, flux_dn_diffuse, flux_dn_direct

# @torch.jit.script
@torch.compile(dynamic=False)
def adding_ica_sw_inference(
    incoming_toa: Tensor,
    albedo_surf_diffuse: Tensor,
    albedo_surf_direct: Tensor,
    reflectance: Tensor,
    transmittance: Tensor,
    ref_dir: Tensor,
    trans_dir_diff: Tensor,
    trans_dir_dir: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:

    nlev, nbatch = reflectance.shape

    # --- Upward sweep ---
    # Only keep current-level scalars; no list accumulation needed.
    # BUT: the downward sweep still needs albedo[jlev+1] at every level,
    # so we cannot avoid storing the full arrays.
    # We CAN avoid the Python list + reverse + stack overhead by writing
    # directly into pre-allocated tensors — safe here because autograd
    # is not running, so no version counter issues.
    albedo    = torch.empty(nlev + 1, nbatch, dtype=reflectance.dtype,
                             device=reflectance.device)
    albedodir = torch.empty(nlev + 1, nbatch, dtype=reflectance.dtype,
                             device=reflectance.device)

    albedo[0]    = albedo_surf_diffuse
    albedodir[0] = albedo_surf_direct

    alb0  = albedo_surf_diffuse
    adir0 = albedo_surf_direct

    for k in range(nlev):
        jlev = nlev - 1 - k
        R  = reflectance[jlev]
        T  = transmittance[jlev]
        inv_denom = 1.0 / (1.0 - alb0 * R)
        adir0 = ref_dir[jlev] + (trans_dir_dir[jlev] * adir0 + trans_dir_diff[jlev] * alb0) * T * inv_denom
        alb0  = R + T * T * alb0 * inv_denom
        albedo   [k + 1] = alb0
        albedodir[k + 1] = adir0

    # --- Downward sweep ---
    flux_up         = torch.empty(nlev + 1, nbatch, dtype=reflectance.dtype,
                                   device=reflectance.device)
    flux_dn_diffuse = torch.empty(nlev + 1, nbatch, dtype=reflectance.dtype,
                                   device=reflectance.device)
    flux_dn_direct  = torch.empty(nlev + 1, nbatch, dtype=reflectance.dtype,
                                   device=reflectance.device)

    fluxdndir  = incoming_toa
    fluxdndiff = torch.zeros(nbatch, dtype=reflectance.dtype,
                              device=reflectance.device)

    flux_up        [0] = incoming_toa * albedodir[nlev]   # TOA = slot nlev
    flux_dn_direct [0] = fluxdndir
    flux_dn_diffuse[0] = fluxdndiff

    for jlev in range(nlev):
        R     = reflectance[jlev]
        T     = transmittance[jlev]
        below = nlev - (jlev + 1)
        alb1  = albedo   [below]
        adir1 = albedodir[below]
        fluxdndiff = ((T * fluxdndiff  + fluxdndir * (T * adir1 * R + trans_dir_diff[jlev])) / (1.0 - R * alb1))
        fluxdndir  = fluxdndir * trans_dir_dir[jlev]
        flux_dn_direct [jlev + 1] = fluxdndir
        flux_dn_diffuse[jlev + 1] = fluxdndiff
        flux_up        [jlev + 1] = fluxdndir * adir1 + fluxdndiff * alb1

    return flux_up, flux_dn_diffuse, flux_dn_direct

def adding_ica_sw(
    incoming_toa, albedo_surf_diffuse, albedo_surf_direct,
    reflectance, transmittance, ref_dir, trans_dir_diff, trans_dir_dir
):
    if torch.is_grad_enabled():
        # print("calling normal adding!")
        return adding_ica_sw_batchlast_opt(
            incoming_toa, albedo_surf_diffuse, albedo_surf_direct,
            reflectance, transmittance, ref_dir, trans_dir_diff, trans_dir_dir
        )
    else:
        # print("calling inference adding!")
        return adding_ica_sw_inference(
            incoming_toa, albedo_surf_diffuse, albedo_surf_direct,
            reflectance, transmittance, ref_dir, trans_dir_diff, trans_dir_dir
        )

@torch.compile(dynamic=False)
def adding_tc_sw_batchlast_opt(
        incoming_toa: Tensor,
        albedo_surf_diffuse: Tensor,
        albedo_surf_direct: Tensor,
        R: Tensor,
        T: Tensor,
        ref_dir: Tensor,
        T_dir_diff: Tensor,
        T_dir_dir: Tensor,
        V: Tensor, 
        nreg: int) -> Tuple[Tensor, Tensor, Tensor]:

        """
        Adding method for shortwave radiation, experimental TripleClouds version
        Requires overlap matrix V

        Args are torch.Tensors:
          incoming_toa[nbatch], albedo_surf_diffuse[nbatch], albedo_surf_diffuse[nbatch],
          R[nlev,nbatch], T[nlev,nbatch], ref_dir[nlev,nbatch], T_dir_diff[nlev,nbatch],
          T_dir_dir[nlev,nbatch], V[nlev,nbatch]

        Returns:
            tuple: (flux_up, flux_dn_diffuse, flux_dn_direct) each of shape [nbatch, nlev+1]
        """

        nlev, nbatch = R.shape
        device = R.device
        
        # Set surface albedo
        albedo = torch.jit.annotate(List[Tensor], [])
        albedo0 = albedo_surf_diffuse
        albedo += [albedo0]

        albedodir = torch.jit.annotate(List[Tensor], [])
        albedodir0 = albedo_surf_direct
        albedodir += [albedodir0]

        # Work up through the atmosphere and compute the albedo of the entire earth/atmosphere system below that half-level
        for jlev in range(nlev-1, -1, -1):  # nlev down to 1 in Fortran indexing
            albedodir0 = (ref_dir[jlev] +
                                    (T_dir_dir[jlev]*albedodir0 + T_dir_diff[jlev]*albedo0) *
                                    T[jlev] / (1.0 - albedo0 * R[jlev]))  
            
            albedodir0 = albedodir0.view(-1,1,nreg)
            Vmat = V[jlev].view(-1,nreg,nreg)
            # Account for cloud overlap when computing albedo, using direction overlap matrix V for nreg=3 this is:
            # A[:,1] =  A[:,1]*V[:,1,1] + A[:,2]*V[:,2,1] + A[:,3]*V[:,3,1]
            # A[:,2] =  A[:,1]*V[:,1,2] + A[:,2]*V[:,2,2] + A[:,3]*V[:,3,2]
            # A[:,3] =  A[:,1]*V[:,1,3] + A[:,2]*V[:,2,3] + A[:,3]*V[:,3,3]
            albedodir0 = torch.bmm(albedodir0, Vmat)
            albedodir0 = albedodir0.view(-1)
            albedodir  += [albedodir0]  
            
            albedo0 = R[jlev] + torch.square(T[jlev]) * albedo0  / (1.0 - albedo0 * R[jlev]) 
            albedo0 = albedo0.view(-1,1,nreg)
            albedo0 = torch.bmm(albedo0, Vmat)
            albedo0 = albedo0.view(-1)


            albedo  += [albedo0]


        # Reverse arrays because next loop will go from top-of-atmosphere to surface
        albedo.reverse(); albedodir.reverse()
        
        # At top-of-atmosphere, all upwelling radiation is due to scattering by the direct beam below that level
        fluxup = incoming_toa*albedodir[0]
        flux_up = torch.jit.annotate(List[Tensor], [])
        flux_up += [fluxup]

        fluxdndir = incoming_toa
        flux_dn_direct = torch.jit.annotate(List[Tensor], [])
        flux_dn_direct += [fluxdndir]

        # At top-of-atmosphere there is no diffuse downwelling radiation
        fluxdndiff = torch.zeros_like(incoming_toa)
        flux_dn_diffuse = torch.jit.annotate(List[Tensor], [])
        flux_dn_diffuse += [fluxdndiff]

        # Work back down through the atmosphere computing the fluxes at each half-level
        for jlev in range(nlev):  # 1 to nlev in Fortran indexing

            fluxdndiff = (T[jlev]*fluxdndiff 
                + fluxdndir * (T[jlev]*albedodir[jlev+1]*R[jlev] + T_dir_diff[jlev])) / (1.0 - R[jlev]*albedo[jlev+1])

            fluxdndir =  fluxdndir * T_dir_dir[jlev,:]
            # Apply cosine correction to direct flux..NOT HERE, already done to TOA incoming flux
            # flux_dn_direct = fluxdndir * cos_sza
            Vmat = V[jlev].view(-1,nreg,nreg)
            fluxdndir   = fluxdndir.view(-1,nreg,1)
            fluxdndiff  = fluxdndiff.view(-1,nreg,1)
            fluxdndir   = torch.bmm(Vmat, fluxdndir)
            fluxdndiff  = torch.bmm(Vmat, fluxdndiff)
            fluxdndir   = fluxdndir.view(-1)
            fluxdndiff  = fluxdndiff.view(-1)

            flux_dn_direct  += [fluxdndir]
            flux_dn_diffuse += [fluxdndiff]

            fluxup = fluxdndir*albedodir[jlev+1] + fluxdndiff* albedo[jlev + 1]
            flux_up += [fluxup]       
        
        flux_dn_direct  = torch.stack(flux_dn_direct)
        flux_dn_diffuse = torch.stack(flux_dn_diffuse)
        flux_up = torch.stack(flux_up)
        
        return flux_up, flux_dn_diffuse, flux_dn_direct
    


# -------------------------------------------- SHORTWAVE FUNCTIONS --------------------------------------------

def stratified_sample(p: torch.Tensor, G: int, shuffle: bool =False) -> torch.Tensor:
    """
    Stratified sampling: assign G spectral points among N sub-grid states proportional to p

    Args:
        p:       (B, N) - area fractions, summing to 1 along last dim
        G:       int          - number of spectral points
        shuffle: bool         - shuffle assignment within batch elements

    Returns:
        state_indices: (B, G) - (shuffled) index array which can be used to gather from x(B,N) into x(B,G) 
    """
    B, N = p.shape
    device = p.device

    # --- Step 1: Compute counts via largest remainder method ---
    # This ensures counts sum exactly to G
    exact = p * G                                        # (B, N)
    floors = exact.floor().long()                        # (B, N)
    remainders = exact - floors.float()                  # (B, N)
    deficit = G - floors.sum(dim=-1, keepdim=True)       # (B, 1) — how many left to assign

    # Assign remaining counts to states with largest remainders
    _, remainder_ranks = remainders.sort(dim=-1, descending=True)  # (B, N)
    rank_threshold = remainder_ranks.argsort(dim=-1)               # (B, N)
    bonus = (rank_threshold < deficit).long()                      # (B, N)
    counts = floors + bonus                                        # (B, N), sums to G

    # --- Step 2: Build index array for each batch element ---
    # Vectorised index construction (no Python loop)
    # Place a 1 at the start of each state's block, then cumsum to fill
    counts_clamped = counts.clamp(min=0)
    starts = torch.zeros(B, G + 1, dtype=torch.long, device=device)
    offsets = counts.cumsum(dim=-1)                 # (B, N) — end positions

    # Scatter state transitions into (B, G+1), then cumsum gives state index
    src = torch.ones(B, N, dtype=torch.long, device=device)
    starts.scatter_add_(dim=-1, index=offsets, src=src)
    state_indices = starts[:, :G].cumsum(dim=-1)  # (B, G)  
    # print("p 100, 40 inds", state_indices[100*40,:], "p", p[100*40,:])

    # --- Step 3: Shuffle spectral dimension ---
    if shuffle:
        idx = torch.randperm(G)
    #     state_indices = state_indices[:, idx]
    # --- Step 4: Gather x values ---
    # x_sampled = torch.gather(x_flat, dim=-1, state_indices)             # (B, G)

    return state_indices

"""
PyTorch port of calc_beta_overlap_matrix and calc_overlap_matrices_nocol
from Shonk et al. (2010) / Hogan & Illingworth (2000).
 
Conventions
-----------
* nreg = 3 (hard-coded; all region loops are fully unrolled).
* Tensor layout: (nreg, nlev, nbatch)  —  nreg is the innermost logical
  axis but outermost memory axis so that slices like t[0], t[1], t[2]
  are contiguous, enabling fast batched arithmetic on GPU.
* Level index 0 = top-of-atmosphere, index nlev-1 = lowest model level,
  matching the Fortran convention (1-based there, 0-based here).
* The output v_matrix has shape (nreg, nreg, nlev+1, nbatch):
    v_matrix[jlower, jupper, jlev, :] = overlap_matrix[jupper, jlower]
                                         / frac_upper[jupper]
  i.e. the same definition as the Fortran.
"""
 
# ---------------------------------------------------------------------------
# Internal helper: batched beta overlap matrix
# ---------------------------------------------------------------------------
@torch.compile(dynamic=False)
def _calc_beta_overlap_matrix(
    op: Tensor,           # (3, nbatch)
    frac_upper: Tensor,   # (3, nbatch)
    frac_lower: Tensor,   # (3, nbatch)
    frac_threshold: float,
) -> Tensor:
    """
    Compute the (3, 3, nbatch) overlap matrix for one interface.
 
    Implements Eq. (A1)-(A2) of Shonk et al. (2010):
 
        overlap_matrix[i, j] =
            op_x_frac_min[i] * delta(i,j)          (maximum part)
          + factor * (frac_lower[j] - op_x_frac_min[j])
                   * (frac_upper[i] - op_x_frac_min[i])  (random part)
 
    where  op_x_frac_min[i] = op[i] * min(frac_upper[i], frac_lower[i])
    and    factor = 1 / (1 - sum_i op_x_frac_min[i]).
 
    Parameters
    ----------
    op, frac_upper, frac_lower : (3, nbatch) tensors
    frac_threshold : scalar float
 
    Returns
    -------
    overlap_matrix : (3, 3, nbatch)  —  first index = jupper, second = jlower
    """
    # --- op_x_frac_min[i] = op[i] * min(frac_upper[i], frac_lower[i]) ---
    # Unrolled for nreg = 3
    oxm0 = op[0] * torch.minimum(frac_upper[0], frac_lower[0])  # (nbatch,)
    oxm1 = op[1] * torch.minimum(frac_upper[1], frac_lower[1])
    oxm2 = op[2] * torch.minimum(frac_upper[2], frac_lower[2])
 
    # --- denominator = 1 - sum(op_x_frac_min) ---
    denominator = 1.0 - (oxm0 + oxm1 + oxm2)                    # (nbatch,)
 
    # --- random part: factor * outer((frac_upper - oxm), (frac_lower - oxm)) ---
    valid = denominator >= frac_threshold                         # (nbatch,) bool
    factor = torch.where(valid, 1.0 / denominator.clamp(min=frac_threshold),
                         torch.zeros_like(denominator))           # (nbatch,)
 
    # residual fracs for upper and lower (3, nbatch)
    ru0 = frac_upper[0] - oxm0
    ru1 = frac_upper[1] - oxm1
    ru2 = frac_upper[2] - oxm2
 
    rl0 = frac_lower[0] - oxm0
    rl1 = frac_lower[1] - oxm1
    rl2 = frac_lower[2] - oxm2
 
    # Random part (9 elements, fully unrolled):
    # m[jupper, jlower] = factor * ru[jupper] * rl[jlower]
    # but only where denominator >= frac_threshold (factor is already zeroed)
    m00 = factor * ru0 * rl0
    m01 = factor * ru0 * rl1
    m02 = factor * ru0 * rl2
    m10 = factor * ru1 * rl0
    m11 = factor * ru1 * rl1
    m12 = factor * ru1 * rl2
    m20 = factor * ru2 * rl0
    m21 = factor * ru2 * rl1
    m22 = factor * ru2 * rl2
 
    # Add maximum part on diagonal:
    # overlap_matrix[jreg, jreg] += op_x_frac_min[jreg]
    m00 = m00 + oxm0
    m11 = m11 + oxm1
    m22 = m22 + oxm2
 
    # Stack into (3, 3, nbatch): first dim = jupper, second = jlower
    row0 = torch.stack([m00, m01, m02], dim=0)   # (3, nbatch)
    row1 = torch.stack([m10, m11, m12], dim=0)
    row2 = torch.stack([m20, m21, m22], dim=0)
    overlap_matrix = torch.stack([row0, row1, row2], dim=0)      # (3, 3, nbatch)
 
    return overlap_matrix
 
 
# ---------------------------------------------------------------------------
# Public function: batched directional overlap matrices
# ---------------------------------------------------------------------------
@torch.compile(dynamic=False)
def calc_overlap_matrices(
    region_fracs: Tensor,
    overlap_param: Tensor,
    cloud_fraction_threshold: float = 1.0e-20,
) -> Tensor:
    """
    Compute the downward (v) and upward (u) directional overlap matrices
    for all interfaces in a batched column set.
 
    This is a PyTorch port of ``calc_overlap_matrices_nocol`` (nreg=3,
    all region loops unrolled).
 
    Parameters
    ----------
    region_fracs : Tensor, shape (nlev, 3, nbatch)
        Area fraction of each region at each model level.
        Region 0 is clear sky; regions 1 and 2 are cloudy.
        Level 0 = top-of-atmosphere.
 
    overlap_param : Tensor, shape (nlev-1, nbatch)
        beta (Shonk et al. 2010) overlap parameter for each interior interface.
 
    cloud_fraction_threshold : float, optional
        Regions smaller than this fraction are ignored (default 1e-20).
 
    Returns
    -------
    v_matrix : Tensor, shape (3, 3, nlev+1, nbatch)
        Downward directional overlap matrix.
        ``v_matrix[jlower, jupper, jlev, :]`` gives the fraction of
        upwelling flux from region ``jupper`` above interface ``jlev``
        that enters region ``jlower`` below that interface.
 
    Notes
    -----
    * Interface ``jlev=0``       is top-of-atmosphere (TOA).
    * Interface ``jlev=nlev``    is the surface.
    * The op scaling for cloudy regions (op[1:] = op[0]**2 when op[0]>=0,
      else op[1:] = op[0]) matches the Fortran exactly.
    """
    frac_th = cloud_fraction_threshold
    nlev, nreg, nbatch = region_fracs.shape
    assert nreg == 3, "This implementation is hard-coded for nreg=3"
    assert overlap_param.shape == (nlev - 1, nbatch), (
        f"overlap_param must be (nlev-1={nlev-1}, nbatch={nbatch}), "
        f"got {overlap_param.shape}"
    )
 
    device = region_fracs.device
    dtype  = region_fracs.dtype
    nlev_p1 = nlev + 1
 
    v_matrix = torch.zeros(3, 3, nlev_p1, nbatch, device=device, dtype=dtype)
    zeros_b = torch.zeros(nbatch, device=device, dtype=dtype)
    zeros_rb = torch.zeros(3, nbatch, device=device, dtype=dtype)
    # TOA: upper layer = single clear-sky region
    frac_upper = torch.zeros(3, nbatch, device=device, dtype=dtype)
    frac_upper[0] = 1.0   # clear-sky region fraction = 1
 
    # op is irrelevant when only one region is present in the upper layer;
    # setting it to 1 reproduces the Fortran initialisation.
    op = torch.ones(3, nbatch, device=device, dtype=dtype)
 
    for jlev in range(nlev_p1):
 
        # ---- frac_lower: fraction of each region just below interface ----
        if jlev < nlev:
            frac_lower = region_fracs[jlev, :, :]      # (3, nbatch)
        else:
            # Surface: single clear-sky region
            frac_lower = zeros_rb
            frac_lower[0] = 1.0
 
        # ---- overlap parameter for this interface ----
        if jlev == 0 or jlev >= nlev:
            # TOA or surface: op irrelevant → set to 1
            op = torch.ones(3, nbatch, device=device, dtype=dtype)
        else:
            # Interior interface: index into overlap_param (0-based: jlev-1)
            op0 = overlap_param[jlev - 1]              # (nbatch,)
            op = torch.empty(3, nbatch, device=device, dtype=dtype)
            op[0] = op0
            # Cloudy regions: square when non-negative, same when negative
            op[1] = torch.where(op0 >= 0.0, op0 * op0, op0)
            op[2] = op[1]
 
        # ---- (3, 3, nbatch) non-directional overlap matrix ----
        # overlap_matrix = _calc_beta_overlap_matrix(
        #     op, frac_upper, frac_lower, frac_th
        # )
 
        oxm0 = op[0] * torch.minimum(frac_upper[0], frac_lower[0])  # (nbatch,)
        oxm1 = op[1] * torch.minimum(frac_upper[1], frac_lower[1])
        oxm2 = op[2] * torch.minimum(frac_upper[2], frac_lower[2])
    
        # --- denominator = 1 - sum(op_x_frac_min) ---
        denominator = 1.0 - (oxm0 + oxm1 + oxm2)                    # (nbatch,)
    
        # --- random part: factor * outer((frac_upper - oxm), (frac_lower - oxm)) ---
        valid = denominator >= frac_th                         # (nbatch,) bool
        factor = torch.where(valid, 1.0 / denominator.clamp(min=frac_th),
                            torch.zeros_like(denominator))           # (nbatch,)
    
        # residual fracs for upper and lower (3, nbatch)
        ru0 = frac_upper[0] - oxm0
        ru1 = frac_upper[1] - oxm1
        ru2 = frac_upper[2] - oxm2
    
        rl0 = frac_lower[0] - oxm0
        rl1 = frac_lower[1] - oxm1
        rl2 = frac_lower[2] - oxm2
    
        # Random part (9 elements, fully unrolled):
        # m[jupper, jlower] = factor * ru[jupper] * rl[jlower]
        # but only where denominator >= frac_th (factor is already zeroed)
        m00 = factor * ru0 * rl0
        m01 = factor * ru0 * rl1
        m02 = factor * ru0 * rl2
        m10 = factor * ru1 * rl0
        m11 = factor * ru1 * rl1
        m12 = factor * ru1 * rl2
        m20 = factor * ru2 * rl0
        m21 = factor * ru2 * rl1
        m22 = factor * ru2 * rl2
    
        # Add maximum part on diagonal:
        # overlap_matrix[jreg, jreg] += op_x_frac_min[jreg]
        m00 = m00 + oxm0
        m11 = m11 + oxm1
        m22 = m22 + oxm2
    
        # Stack into (3, 3, nbatch): first dim = jupper, second = jlower
        row0 = torch.stack([m00, m01, m02], dim=0)   # (3, nbatch)
        row1 = torch.stack([m10, m11, m12], dim=0)
        row2 = torch.stack([m20, m21, m22], dim=0)
        overlap_matrix = torch.stack([row0, row1, row2], dim=0)      # (3, 3, nbatch)
    

        # ---- convert to directional v_matrix and u_matrix ----
        # v_matrix[jlower, jupper, jlev] = overlap_matrix[jupper, jlower]
        #                                  / frac_upper[jupper]
        # u_matrix[jupper, jlower, jlev] = overlap_matrix[jupper, jlower]
        #                                  / frac_lower[jlower]
        #
        # Fully unrolled (jupper in 0..2, jlower in 0..2):
 
        # for jupper in range(3):
        #     fu = frac_upper[jupper]                    # (nbatch,) 
        #     valid_upper = fu >= frac_th                # (nbatch,) bool
        #     inv_fu = torch.where(valid_upper, 1.0 / fu.clamp(min=frac_th),
        #                          torch.zeros_like(fu))
 
        #     om_val = overlap_matrix[jupper, 0]  # (nbatch,)
        #     v_matrix[0, jupper, jlev] = torch.where(valid_upper, om_val * inv_fu, zeros_b)
        #     om_val = overlap_matrix[jupper, 1]  # (nbatch,)
        #     v_matrix[1, jupper, jlev] = torch.where(valid_upper, om_val * inv_fu, zeros_b)
        #     om_val = overlap_matrix[jupper, 2]  # (nbatch,)
        #     v_matrix[2, jupper, jlev] = torch.where(valid_upper, om_val * inv_fu, zeros_b)          
        # 
        jupper=0
        fu = frac_upper[jupper]                    # (nbatch,) 
        inv_fu = 1.0 / fu.clamp(min=frac_th)
        v_matrix[0, jupper, jlev] = overlap_matrix[jupper, 0] * inv_fu
        v_matrix[1, jupper, jlev] = overlap_matrix[jupper, 1] * inv_fu
        v_matrix[2, jupper, jlev] = overlap_matrix[jupper, 2] * inv_fu           
        jupper=1
        fu = frac_upper[jupper]                    # (nbatch,) 
        inv_fu = 1.0 / fu.clamp(min=frac_th)
        v_matrix[0, jupper, jlev] = overlap_matrix[jupper, 0] * inv_fu
        v_matrix[1, jupper, jlev] = overlap_matrix[jupper, 1] * inv_fu
        v_matrix[2, jupper, jlev] = overlap_matrix[jupper, 2] * inv_fu     
        jupper=2
        fu = frac_upper[jupper]                    # (nbatch,) 
        inv_fu = 1.0 / fu.clamp(min=frac_th)
        v_matrix[0, jupper, jlev] = overlap_matrix[jupper, 0] * inv_fu
        v_matrix[1, jupper, jlev] = overlap_matrix[jupper, 1] * inv_fu
        v_matrix[2, jupper, jlev] = overlap_matrix[jupper, 2] * inv_fu     
        # Slide the window down
        frac_upper = frac_lower
 
    return v_matrix



@torch.compile(dynamic=False)
def adding_ica_sw_reduced_train(
    incoming_toa: Tensor,
    albedo_surf_diffuse: Tensor,
    albedo_surf_direct: Tensor,
    reflectance: Tensor,
    transmittance: Tensor,
    ref_dir: Tensor,
    trans_dir_diff: Tensor,
    trans_dir_dir: Tensor,
    surface_weights: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Shortwave adding solver with spectral reduction inside the solver.

    Args:
        incoming_toa:
            Flattened [ncol * ng].

        albedo_surf_diffuse:
            Flattened [ncol * ng].

        albedo_surf_direct:
            Flattened [ncol * ng].

        reflectance, transmittance, ref_dir,
        trans_dir_diff, trans_dir_dir:
            [nlev, ncol * ng].

        surface_weights:
            [2, ng].

            Row 0 contains the NIR contribution of each g-point.
            Row 1 contains the visible contribution of each g-point.

            For example, a transition g-point might have weights
            [1 - vis_frac, vis_frac].

    Returns:
        flux_net_broadband:
            [nlev + 1, ncol].

        surface_direct:
            [ncol, 2], ordered as [NIR, visible].

        surface_diffuse:
            [ncol, 2], ordered as [NIR, visible].
    """
    nlev, nbatch = reflectance.shape
    ng = surface_weights.shape[1]
    ncol = nbatch // ng

    torch._assert(
        nbatch == ncol * ng,
        "Flattened spectral batch must be ncol * ng",
    )

    # ------------------------------------------------------------------
    # Upward sweep: effective diffuse and direct albedo beneath each level
    # ------------------------------------------------------------------

    albedo = torch.jit.annotate(List[Tensor], [])
    albedodir = torch.jit.annotate(List[Tensor], [])

    albedo0 = albedo_surf_diffuse
    albedodir0 = albedo_surf_direct

    albedo.append(albedo0)
    albedodir.append(albedodir0)

    for jlev in range(nlev - 1, -1, -1):
        R = reflectance[jlev]
        T = transmittance[jlev]

        inv_denom = 1.0 / (1.0 - albedo0 * R)

        albedodir0 = (
            ref_dir[jlev]
            + (
                trans_dir_dir[jlev] * albedodir0
                + trans_dir_diff[jlev] * albedo0
            )
            * T
            * inv_denom
        )

        albedo0 = R + T.square() * albedo0 * inv_denom

        albedodir.append(albedodir0)
        albedo.append(albedo0)

    # Convert from surface-to-TOA storage to TOA-to-surface storage.
    albedo.reverse()
    albedodir.reverse()

    # ------------------------------------------------------------------
    # Downward sweep
    # ------------------------------------------------------------------

    fluxdndir = incoming_toa
    fluxdndiff = torch.zeros_like(incoming_toa)

    flux_net_broadband = torch.jit.annotate(List[Tensor], [])

    # TOA values.
    incoming_2d = incoming_toa.reshape(ncol, ng)
    toa_albedodir_2d = albedodir[0].reshape(ncol, ng)

    # No diffuse downwelling flux at TOA.
    direct_bb = incoming_2d.sum(dim=1)
    up_bb = (incoming_2d * toa_albedodir_2d).sum(dim=1)

    flux_net_broadband.append(direct_bb - up_bb)

    for jlev in range(nlev):
        R = reflectance[jlev]
        T = transmittance[jlev]

        alb_below = albedo[jlev + 1]
        albedodir_below = albedodir[jlev + 1]

        fluxdndiff = (
            T * fluxdndiff
            + fluxdndir
            * (
                trans_dir_dir[jlev] * albedodir_below * R
                + trans_dir_diff[jlev]
            )
        ) / (1.0 - R * alb_below)

        fluxdndir = fluxdndir * trans_dir_dir[jlev]

        # Reduce this level immediately.
        direct_2d = fluxdndir.reshape(ncol, ng)
        diffuse_2d = fluxdndiff.reshape(ncol, ng)
        alb_2d = alb_below.reshape(ncol, ng)
        albedodir_2d = albedodir_below.reshape(ncol, ng)

        direct_bb = direct_2d.sum(dim=1)
        diffuse_bb = diffuse_2d.sum(dim=1)

        # Avoid creating/storing a full spectral flux_up output.
        up_bb = (
            direct_2d * albedodir_2d
            + diffuse_2d * alb_2d
        ).sum(dim=1)

        flux_net_broadband.append(
            direct_bb + diffuse_bb - up_bb
        )

    flux_net_broadband_tensor = torch.stack(
        flux_net_broadband,
        dim=0,
    )

    # fluxdndir and fluxdndiff now contain surface spectral fluxes.
    surface_direct_spectral = fluxdndir.reshape(ncol, ng)
    surface_diffuse_spectral = fluxdndiff.reshape(ncol, ng)

    # [ncol, ng] @ [ng, 2] -> [ncol, 2]
    weights_t = surface_weights.transpose(0, 1)

    surface_direct = surface_direct_spectral @ weights_t
    surface_diffuse = surface_diffuse_spectral @ weights_t

    return (
        flux_net_broadband_tensor,
        surface_direct,
        surface_diffuse,
    )

@torch.compile(dynamic=False)
def adding_ica_sw_reduced_inference(
    incoming_toa: Tensor,
    albedo_surf_diffuse: Tensor,
    albedo_surf_direct: Tensor,
    reflectance: Tensor,
    transmittance: Tensor,
    ref_dir: Tensor,
    trans_dir_diff: Tensor,
    trans_dir_dir: Tensor,
    surface_weights: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    nlev, nbatch = reflectance.shape
    ng = surface_weights.shape[1]
    ncol = nbatch // ng

    torch._assert(
        nbatch == ncol * ng,
        "Flattened spectral batch must be ncol * ng",
    )

    dtype = reflectance.dtype
    device = reflectance.device

    # These still need full spectral storage because the downward sweep
    # accesses the effective albedo beneath every level.
    albedo = torch.empty(
        nlev + 1,
        nbatch,
        dtype=dtype,
        device=device,
    )
    albedodir = torch.empty(
        nlev + 1,
        nbatch,
        dtype=dtype,
        device=device,
    )

    albedo[0] = albedo_surf_diffuse
    albedodir[0] = albedo_surf_direct

    alb0 = albedo_surf_diffuse
    adir0 = albedo_surf_direct

    # Stored in surface-to-TOA order.
    for k in range(nlev):
        jlev = nlev - 1 - k

        R = reflectance[jlev]
        T = transmittance[jlev]

        inv_denom = 1.0 / (1.0 - alb0 * R)

        adir0 = (
            ref_dir[jlev]
            + (
                trans_dir_dir[jlev] * adir0
                + trans_dir_diff[jlev] * alb0
            )
            * T
            * inv_denom
        )

        alb0 = R + T.square() * alb0 * inv_denom

        albedo[k + 1] = alb0
        albedodir[k + 1] = adir0

    flux_net_broadband = torch.empty(
        nlev + 1,
        ncol,
        dtype=dtype,
        device=device,
    )

    fluxdndir = incoming_toa
    fluxdndiff = torch.zeros_like(incoming_toa)

    incoming_2d = incoming_toa.reshape(ncol, ng)
    toa_albedodir_2d = albedodir[nlev].reshape(ncol, ng)

    direct_bb = incoming_2d.sum(dim=1)
    up_bb = (incoming_2d * toa_albedodir_2d).sum(dim=1)

    flux_net_broadband[0] = direct_bb - up_bb

    for jlev in range(nlev):
        R = reflectance[jlev]
        T = transmittance[jlev]

        below = nlev - (jlev + 1)

        alb_below = albedo[below]
        albedodir_below = albedodir[below]

        fluxdndiff = (
            T * fluxdndiff
            + fluxdndir
            * (
                trans_dir_dir[jlev] * albedodir_below * R
                + trans_dir_diff[jlev]
            )
        ) / (1.0 - R * alb_below)

        fluxdndir = fluxdndir * trans_dir_dir[jlev]

        direct_2d = fluxdndir.reshape(ncol, ng)
        diffuse_2d = fluxdndiff.reshape(ncol, ng)
        alb_2d = alb_below.reshape(ncol, ng)
        albedodir_2d = albedodir_below.reshape(ncol, ng)

        direct_bb = direct_2d.sum(dim=1)
        diffuse_bb = diffuse_2d.sum(dim=1)

        up_bb = (
            direct_2d * albedodir_2d
            + diffuse_2d * alb_2d
        ).sum(dim=1)

        flux_net_broadband[jlev + 1] = (
            direct_bb + diffuse_bb - up_bb
        )

    surface_direct_spectral = fluxdndir.reshape(ncol, ng)
    surface_diffuse_spectral = fluxdndiff.reshape(ncol, ng)

    weights_t = surface_weights.transpose(0, 1)

    surface_direct = surface_direct_spectral @ weights_t
    surface_diffuse = surface_diffuse_spectral @ weights_t

    return (
        flux_net_broadband,
        surface_direct,
        surface_diffuse,
    )

def adding_ica_sw_reduced(
    incoming_toa: Tensor,
    albedo_surf_diffuse: Tensor,
    albedo_surf_direct: Tensor,
    reflectance: Tensor,
    transmittance: Tensor,
    ref_dir: Tensor,
    trans_dir_diff: Tensor,
    trans_dir_dir: Tensor,
    surface_weights: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:

    if torch.is_grad_enabled():
        return adding_ica_sw_reduced_train(
            incoming_toa,
            albedo_surf_diffuse,
            albedo_surf_direct,
            reflectance,
            transmittance,
            ref_dir,
            trans_dir_diff,
            trans_dir_dir,
            surface_weights,
        )
    else:
        return adding_ica_sw_reduced_inference(
            incoming_toa,
            albedo_surf_diffuse,
            albedo_surf_direct,
            reflectance,
            transmittance,
            ref_dir,
            trans_dir_diff,
            trans_dir_dir,
            surface_weights,
        )
def _calc_ref_trans_sw_level(
    mu0: Tensor,
    inv_mu0: Tensor,
    od: Tensor,
    ssa: Tensor,
    asymmetry: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    Single-level Meador & Weaver (1980) two-stream reflectance/transmittance.
    All inputs have shape [ncol * ng].
    """
    eps = 1.0e-7

    trans_dir_dir = torch.exp(-od * inv_mu0)

    gamma1 = (8.0 - ssa * (5.0 + 3.0 * asymmetry)) * 0.25
    gamma2 = 0.75 * ssa * (1.0 - asymmetry)
    gamma3 = (2.0 - 3.0 * mu0 * asymmetry) * 0.25
    gamma4 = 1.0 - gamma3

    alpha1 = gamma1 * gamma4 + gamma2 * gamma3
    alpha2 = gamma1 * gamma3 + gamma2 * gamma4

    k = torch.sqrt(torch.clamp((gamma1 - gamma2) * (gamma1 + gamma2), min=1.0e-4))
    exponential = torch.exp(-k * od)
    exponential2 = exponential * exponential
    k_2_exp = 2.0 * k * exponential

    reftrans_factor = 1.0 / (k + gamma1 + (k - gamma1) * exponential2)
    ref_diff = gamma2 * (1.0 - exponential2) * reftrans_factor
    trans_diff = torch.minimum(k_2_exp * reftrans_factor, 1.0 - ref_diff).clamp_min(0.0)

    k_mu0 = k * mu0
    one_minus_kmu0_sqr = 1.0 - k_mu0 * k_mu0
    k_gamma3 = k * gamma3
    k_gamma4 = k * gamma4

    safe_denom = torch.where(
        one_minus_kmu0_sqr >= 0.0,
        torch.clamp(one_minus_kmu0_sqr, min=eps),
        torch.clamp(one_minus_kmu0_sqr, max=-eps),
    )

    reftrans_factor = ssa * reftrans_factor / safe_denom

    ref_dir = reftrans_factor * (
        (1.0 - k_mu0) * (alpha2 + k_gamma3)
        - (1.0 + k_mu0) * (alpha2 - k_gamma3) * exponential2
        - k_2_exp * (gamma3 - alpha2 * mu0) * trans_dir_dir
    )

    trans_dir_diff = reftrans_factor * (
        k_2_exp * (gamma4 + alpha1 * mu0)
        - trans_dir_dir * (
            (1.0 + k_mu0) * (alpha1 + k_gamma4)
            - (1.0 - k_mu0) * (alpha1 - k_gamma4) * exponential2
        )
    )

    max_direct = 1.0 - trans_dir_dir
    ref_dir = torch.minimum(ref_dir, max_direct).clamp_min(0.0)
    trans_dir_diff = torch.minimum(trans_dir_diff, max_direct - ref_dir).clamp_min(0.0)

    return ref_diff, trans_diff, ref_dir, trans_dir_diff, trans_dir_dir


def _adding_ica_sw_fused_train_impl(
    incoming_toa: Tensor,
    albedo_surf_diffuse: Tensor,
    albedo_surf_direct: Tensor,
    mu0: Tensor,
    od: Tensor,
    ssa: Tensor,
    asymmetry: Tensor,
    surface_weights: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    nlev, nbatch = od.shape
    ng = surface_weights.shape[1]
    ncol = nbatch // ng

    assert nbatch == ncol * ng, "Flattened spectral batch must be ncol * ng"

    inv_mu0 = 1.0 / mu0

    albedo = torch.jit.annotate(List[Tensor], [])
    albedodir = torch.jit.annotate(List[Tensor], [])
    t_eff_list = torch.jit.annotate(List[Tensor], [])
    dir_to_diff_list = torch.jit.annotate(List[Tensor], [])
    t_dir_dir_list = torch.jit.annotate(List[Tensor], [])

    alb0 = albedo_surf_diffuse
    adir0 = albedo_surf_direct

    albedo.append(alb0)
    albedodir.append(adir0)

    for jlev in range(nlev - 1, -1, -1):
        R, T, ref_dir, trans_dir_diff, trans_dir_dir = _calc_ref_trans_sw_level(
            mu0, inv_mu0, od[jlev], ssa[jlev], asymmetry[jlev]
        )

        inv_denom = 1.0 / (1.0 - alb0 * R)
        t_eff = T * inv_denom
        dir_to_diff = (trans_dir_dir * adir0 * R + trans_dir_diff) * inv_denom

        adir0 = ref_dir + (trans_dir_dir * adir0 + trans_dir_diff * alb0) * t_eff
        alb0 = R + T * alb0 * t_eff

        t_eff_list.append(t_eff)
        dir_to_diff_list.append(dir_to_diff)
        t_dir_dir_list.append(trans_dir_dir)
        albedo.append(alb0)
        albedodir.append(adir0)

    albedo.reverse()
    albedodir.reverse()
    t_eff_list.reverse()
    dir_to_diff_list.reverse()
    t_dir_dir_list.reverse()

    fluxdndir = incoming_toa
    fluxdndiff = torch.zeros_like(incoming_toa)
    flux_net_broadband = torch.jit.annotate(List[Tensor], [])

    incoming_2d = incoming_toa.reshape(ncol, ng)
    toa_albedodir_2d = albedodir[0].reshape(ncol, ng)
    flux_net_broadband.append((incoming_2d * (1.0 - toa_albedodir_2d)).sum(dim=1))

    for jlev in range(nlev):
        fluxdndiff = t_eff_list[jlev] * fluxdndiff + dir_to_diff_list[jlev] * fluxdndir
        fluxdndir = fluxdndir * t_dir_dir_list[jlev]

        direct_2d = fluxdndir.reshape(ncol, ng)
        diffuse_2d = fluxdndiff.reshape(ncol, ng)
        alb_2d = albedo[jlev + 1].reshape(ncol, ng)
        albedodir_2d = albedodir[jlev + 1].reshape(ncol, ng)

        flux_net_broadband.append(
            (direct_2d * (1.0 - albedodir_2d) + diffuse_2d * (1.0 - alb_2d)).sum(dim=1)
        )

    flux_net_broadband_tensor = torch.stack(flux_net_broadband, dim=0)

    weights_t = surface_weights.transpose(0, 1)
    surface_direct = fluxdndir.reshape(ncol, ng) @ weights_t
    surface_diffuse = fluxdndiff.reshape(ncol, ng) @ weights_t

    return flux_net_broadband_tensor, surface_direct, surface_diffuse


def _adding_ica_sw_fused_inference_impl(
    incoming_toa: Tensor,
    albedo_surf_diffuse: Tensor,
    albedo_surf_direct: Tensor,
    mu0: Tensor,
    od: Tensor,
    ssa: Tensor,
    asymmetry: Tensor,
    surface_weights: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    nlev, nbatch = od.shape
    ng = surface_weights.shape[1]
    ncol = nbatch // ng

    assert nbatch == ncol * ng, "Flattened spectral batch must be ncol * ng"

    dtype = od.dtype
    device = od.device
    inv_mu0 = 1.0 / mu0

    albedo = torch.empty((nlev + 1, nbatch), dtype=dtype, device=device)
    albedodir = torch.empty((nlev + 1, nbatch), dtype=dtype, device=device)
    t_eff_buf = torch.empty((nlev, nbatch), dtype=dtype, device=device)
    dir_to_diff_buf = torch.empty((nlev, nbatch), dtype=dtype, device=device)
    t_dir_dir_buf = torch.empty((nlev, nbatch), dtype=dtype, device=device)

    albedo[0] = albedo_surf_diffuse
    albedodir[0] = albedo_surf_direct

    alb0 = albedo_surf_diffuse
    adir0 = albedo_surf_direct

    for k in range(nlev):
        jlev = nlev - 1 - k

        R, T, ref_dir, trans_dir_diff, trans_dir_dir = _calc_ref_trans_sw_level(
            mu0, inv_mu0, od[jlev], ssa[jlev], asymmetry[jlev]
        )

        inv_denom = 1.0 / (1.0 - alb0 * R)
        t_eff = T * inv_denom
        dir_to_diff = (trans_dir_dir * adir0 * R + trans_dir_diff) * inv_denom

        adir0 = ref_dir + (trans_dir_dir * adir0 + trans_dir_diff * alb0) * t_eff
        alb0 = R + T * alb0 * t_eff

        t_eff_buf[jlev] = t_eff
        dir_to_diff_buf[jlev] = dir_to_diff
        t_dir_dir_buf[jlev] = trans_dir_dir
        albedo[k + 1] = alb0
        albedodir[k + 1] = adir0

    flux_net_broadband = torch.empty((nlev + 1, ncol), dtype=dtype, device=device)

    fluxdndir = incoming_toa
    fluxdndiff = torch.zeros_like(incoming_toa)

    incoming_2d = incoming_toa.reshape(ncol, ng)
    toa_albedodir_2d = albedodir[nlev].reshape(ncol, ng)
    flux_net_broadband[0] = (incoming_2d * (1.0 - toa_albedodir_2d)).sum(dim=1)

    for jlev in range(nlev):
        fluxdndiff = t_eff_buf[jlev] * fluxdndiff + dir_to_diff_buf[jlev] * fluxdndir
        fluxdndir = fluxdndir * t_dir_dir_buf[jlev]

        below = nlev - (jlev + 1)
        direct_2d = fluxdndir.reshape(ncol, ng)
        diffuse_2d = fluxdndiff.reshape(ncol, ng)
        alb_2d = albedo[below].reshape(ncol, ng)
        albedodir_2d = albedodir[below].reshape(ncol, ng)

        flux_net_broadband[jlev + 1] = (
            direct_2d * (1.0 - albedodir_2d) + diffuse_2d * (1.0 - alb_2d)
        ).sum(dim=1)

    weights_t = surface_weights.transpose(0, 1)
    surface_direct = fluxdndir.reshape(ncol, ng) @ weights_t
    surface_diffuse = fluxdndiff.reshape(ncol, ng) @ weights_t

    return flux_net_broadband, surface_direct, surface_diffuse


# Compiled versions for eager / PyTorch 2.x execution (ignored during torch.jit.script)
adding_ica_sw_fused_train = torch.compile(_adding_ica_sw_fused_train_impl, dynamic=False)
adding_ica_sw_fused_inference = torch.compile(_adding_ica_sw_fused_inference_impl, dynamic=False)


def adding_ica_sw_fused(
    incoming_toa: Tensor,
    albedo_surf_diffuse: Tensor,
    albedo_surf_direct: Tensor,
    mu0: Tensor,
    od: Tensor,
    ssa: Tensor,
    asymmetry: Tensor,
    surface_weights: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    if torch.jit.is_scripting():
        if torch.is_grad_enabled():
            return _adding_ica_sw_fused_train_impl(
                incoming_toa,
                albedo_surf_diffuse,
                albedo_surf_direct,
                mu0,
                od,
                ssa,
                asymmetry,
                surface_weights,
            )
        else:
            return _adding_ica_sw_fused_inference_impl(
                incoming_toa,
                albedo_surf_diffuse,
                albedo_surf_direct,
                mu0,
                od,
                ssa,
                asymmetry,
                surface_weights,
            )

    if torch.is_grad_enabled():
        return adding_ica_sw_fused_train(
            incoming_toa,
            albedo_surf_diffuse,
            albedo_surf_direct,
            mu0,
            od,
            ssa,
            asymmetry,
            surface_weights,
        )
    else:
        return adding_ica_sw_fused_inference(
            incoming_toa,
            albedo_surf_diffuse,
            albedo_surf_direct,
            mu0,
            od,
            ssa,
            asymmetry,
            surface_weights,
        )

# @torch.compile(dynamic=False)
# def lw_solver_noscat_fused(
#     planck_top: Tensor,
#     planck_bot: Tensor,
#     planck_lay: Tensor,
#     od: Tensor,
#     source_sfc: Tensor,
#     emissivity_surf: Tensor,
#     lw_diffusivity: Tensor,
#     ng: int,
# ) -> Tuple[Tensor, Tensor]:
#     nlev, nbatch = od.shape
#     ncol = nbatch // ng

#     torch._assert(
#         nbatch == ncol * ng,
#         "Flattened spectral batch must be ncol * ng",
#     )

#     trans_list = torch.jit.annotate(List[Tensor], [])
#     src_up_list = torch.jit.annotate(List[Tensor], [])
#     flux_dn_bb = torch.jit.annotate(List[Tensor], [])

#     # TOA downwelling flux is zero
#     flux_dn0 = torch.zeros_like(emissivity_surf)
#     flux_dn_bb.append(torch.zeros(ncol, dtype=od.dtype, device=od.device))

#     # Downward sweep: compute level optical props + downward flux + broadband sum
#     for jlev in range(nlev):
#         src_up, src_dn, trans = _reftrans_lw_level(
#             planck_top[jlev],
#             planck_bot[jlev],
#             planck_lay[jlev],
#             od[jlev],
#             lw_diffusivity,
#         )
#         flux_dn0 = trans * flux_dn0 + src_dn
#         trans_list.append(trans)
#         src_up_list.append(src_up)
#         flux_dn_bb.append(flux_dn0.reshape(ncol, ng).sum(dim=1))

#     # Surface boundary condition
#     flux_up0 = emissivity_surf * source_sfc + (1.0 - emissivity_surf) * flux_dn0
#     flux_up_bb = torch.jit.annotate(List[Tensor], [])
#     flux_up_bb.append(flux_up0.reshape(ncol, ng).sum(dim=1))

#     # Upward sweep: upward flux + broadband sum
#     for jlev in range(nlev - 1, -1, -1):
#         flux_up0 = trans_list[jlev] * flux_up0 + src_up_list[jlev]
#         flux_up_bb.append(flux_up0.reshape(ncol, ng).sum(dim=1))

#     flux_up_bb.reverse()

#     return (
#         torch.stack(flux_dn_bb, dim=0),
#         torch.stack(flux_up_bb, dim=0),
#     )

# ---------------------------------------------------------------------------
# Device helpers: Minimax [3/3] Padé g(tau) and derivative g'(tau)
# ---------------------------------------------------------------------------
@triton.jit
def _pade_g(tau):
    num = tau * (
        0.08333333333333333
        + tau * (0.015844278333333333 + 0.002070497777777778 * tau)
    )
    den = 1.0 + tau * (
        0.19013134 + tau * (0.04151264 + 0.004140995555555556 * tau)
    )
    return num / den


@triton.jit
def _pade_g_and_deriv(tau):
    a1: tl.constexpr = 0.08333333333333333
    a2: tl.constexpr = 0.015844278333333333
    a3: tl.constexpr = 0.002070497777777778
    b1: tl.constexpr = 0.19013134
    b2: tl.constexpr = 0.04151264
    b3: tl.constexpr = 0.004140995555555556

    num = tau * (a1 + tau * (a2 + a3 * tau))
    den = 1.0 + tau * (b1 + tau * (b2 + b3 * tau))
    g = num / den

    dnum = a1 + tau * ((2.0 * a2) + (3.0 * a3) * tau)
    dden = b1 + tau * ((2.0 * b2) + (3.0 * b3) * tau)
    dg = (dnum - g * dden) / den
    return g, dg


# ---------------------------------------------------------------------------
# Forward Kernel: Fused Padé reftrans_lw + No-Scattering Down/Up Sweeps
# ---------------------------------------------------------------------------
@triton.jit
def _lw_noscat_pade_fwd_kernel(
    ptop_ptr, pbot_ptr, pfl_ptr, od_ptr,
    sfc_ptr, emis_ptr, D_ptr,
    flux_dn_ptr, flux_up_ptr,
    nlev, N,
    BLOCK_N: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    offs_n64 = offs_n.to(tl.int64)
    stride64 = tl.full((), N, tl.int64)

    D = tl.load(D_ptr).to(acc_dtype)

    # TOA boundary: flux_dn[0] = 0
    F_dn = tl.zeros((BLOCK_N,), dtype=acc_dtype)
    tl.store(flux_dn_ptr + offs_n64, F_dn, mask=mask)

    # Sweep 1: Downward (TOA -> surface)
    for j in range(nlev):
        row_j = j * stride64 + offs_n64
        row_next = (j + 1) * stride64 + offs_n64

        od = tl.load(od_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        B_bot = tl.load(pbot_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        B_fl = tl.load(pfl_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)

        tau = D * od
        T = tl.exp(-tau)
        g = _pade_g(tau)
        S_dn = (1.0 - T) * (B_fl - (2.0 * g) * (B_fl - B_bot))

        F_dn = T * F_dn + S_dn
        tl.store(flux_dn_ptr + row_next, F_dn, mask=mask)

    # Surface boundary: flux_up[nlev] = emis * source_sfc + (1 - emis) * flux_dn[nlev]
    emis = tl.load(emis_ptr + offs_n64, mask=mask, other=0.0).to(acc_dtype)
    src_sfc = tl.load(sfc_ptr + offs_n64, mask=mask, other=0.0).to(acc_dtype)
    F_up = emis * src_sfc + (1.0 - emis) * F_dn
    tl.store(flux_up_ptr + nlev * stride64 + offs_n64, F_up, mask=mask)

    # Sweep 2: Upward (surface -> TOA), recomputing T and S_up in registers
    for step in range(nlev):
        j = nlev - 1 - step
        row_j = j * stride64 + offs_n64

        od = tl.load(od_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        B_top = tl.load(ptop_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        B_fl = tl.load(pfl_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)

        tau = D * od
        T = tl.exp(-tau)
        g = _pade_g(tau)
        S_up = (1.0 - T) * (B_fl - (2.0 * g) * (B_fl - B_top))

        F_up = T * F_up + S_up
        tl.store(flux_up_ptr + row_j, F_up, mask=mask)


# ---------------------------------------------------------------------------
# Backward Kernel: Exact Analytic Adjoint (1 scratch buffer, 1 launch)
# ---------------------------------------------------------------------------
@triton.jit
def _lw_noscat_pade_bwd_kernel(
    ptop_ptr, pbot_ptr, pfl_ptr, od_ptr,
    sfc_ptr, emis_ptr, D_ptr,
    flux_dn_ptr, flux_up_ptr,
    grad_flux_dn_ptr, grad_flux_up_ptr,
    lam_up_buf_ptr,
    grad_ptop_ptr, grad_pbot_ptr, grad_pfl_ptr, grad_od_ptr,
    grad_sfc_ptr, grad_emis_ptr,
    nlev, N,
    BLOCK_N: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    offs_n64 = offs_n.to(tl.int64)
    stride64 = tl.full((), N, tl.int64)

    D = tl.load(D_ptr).to(acc_dtype)

    # Pass 1: Adjoint of upward sweep (TOA -> surface), only needs T = exp(-D * od)
    lam_up = tl.load(grad_flux_up_ptr + offs_n64, mask=mask, other=0.0).to(acc_dtype)
    for j in range(nlev):
        row_j = j * stride64 + offs_n64
        row_next = (j + 1) * stride64 + offs_n64

        tl.store(lam_up_buf_ptr + row_j, lam_up, mask=mask)
        od = tl.load(od_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        T = tl.exp(-D * od)
        gFup_next = tl.load(grad_flux_up_ptr + row_next, mask=mask, other=0.0).to(acc_dtype)
        lam_up = gFup_next + T * lam_up

    # Adjoint of surface boundary condition
    row_L = nlev * stride64 + offs_n64
    emis = tl.load(emis_ptr + offs_n64, mask=mask, other=0.0).to(acc_dtype)
    src_sfc = tl.load(sfc_ptr + offs_n64, mask=mask, other=0.0).to(acc_dtype)
    F_dn_L = tl.load(flux_dn_ptr + row_L, mask=mask, other=0.0).to(acc_dtype)

    tl.store(grad_sfc_ptr + offs_n64, lam_up * emis, mask=mask)
    tl.store(grad_emis_ptr + offs_n64, lam_up * (src_sfc - F_dn_L), mask=mask)

    gFdn_L = tl.load(grad_flux_dn_ptr + row_L, mask=mask, other=0.0).to(acc_dtype)
    lam_dn = gFdn_L + (1.0 - emis) * lam_up

    # Pass 2: Adjoint of downward sweep + fused Padé reftrans backward (surface -> TOA)
    for step in range(nlev):
        j = nlev - 1 - step
        row_j = j * stride64 + offs_n64
        row_next = (j + 1) * stride64 + offs_n64

        od = tl.load(od_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        B_top = tl.load(ptop_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        B_bot = tl.load(pbot_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        B_fl = tl.load(pfl_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        F_dn_j = tl.load(flux_dn_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        F_up_next = tl.load(flux_up_ptr + row_next, mask=mask, other=0.0).to(acc_dtype)
        lam_up_j = tl.load(lam_up_buf_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)

        tau = D * od
        T = tl.exp(-tau)
        one_minus_T = 1.0 - T
        g, dg = _pade_g_and_deriv(tau)
        two_g = 2.0 * g

        diff_top = B_fl - B_top
        diff_bot = B_fl - B_bot
        m_up = B_fl - two_g * diff_top
        m_dn = B_fl - two_g * diff_bot

        gT_rec = lam_up_j * F_up_next + lam_dn * F_dn_j
        gu = lam_up_j * m_up + lam_dn * m_dn
        gm_up = lam_up_j * one_minus_T
        gm_dn = lam_dn * one_minus_T

        g_Btop = two_g * gm_up
        g_Bbot = two_g * gm_dn
        g_Bfl = (1.0 - two_g) * (gm_up + gm_dn)
        g_g = -2.0 * (gm_up * diff_top + gm_dn * diff_bot)
        g_tau = (gu - gT_rec) * T + g_g * dg
        g_od = D * g_tau

        tl.store(grad_ptop_ptr + row_j, g_Btop, mask=mask)
        tl.store(grad_pbot_ptr + row_j, g_Bbot, mask=mask)
        tl.store(grad_pfl_ptr + row_j, g_Bfl, mask=mask)
        tl.store(grad_od_ptr + row_j, g_od, mask=mask)

        gFdn_j = tl.load(grad_flux_dn_ptr + row_j, mask=mask, other=0.0).to(acc_dtype)
        lam_dn = gFdn_j + T * lam_dn


# ---------------------------------------------------------------------------
# PyTorch torch.library.triton_op + Autograd (torch.compile compatible)
# ---------------------------------------------------------------------------
@triton_op("rad::lw_noscat_pade_fwd", mutates_args={})
def _lw_noscat_pade_fwd_op(
    planck_top: torch.Tensor,
    planck_bot: torch.Tensor,
    planck_fl: torch.Tensor,
    od: torch.Tensor,
    source_sfc: torch.Tensor,
    emissivity_surf: torch.Tensor,
    lw_diffusivity: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    nlev, N = od.shape
    out_dtype = torch.result_type(planck_top, od)
    flux_dn = torch.empty((nlev + 1, N), device=od.device, dtype=out_dtype)
    flux_up = torch.empty((nlev + 1, N), device=od.device, dtype=out_dtype)

    BLOCK_N = 128
    grid = (triton.cdiv(N, BLOCK_N),)
    wrap_triton(_lw_noscat_pade_fwd_kernel)[grid](
        planck_top, planck_bot, planck_fl, od,
        source_sfc, emissivity_surf, lw_diffusivity,
        flux_dn, flux_up,
        nlev, N,
        BLOCK_N=BLOCK_N,
        IS_FP64=(out_dtype == torch.float64),
    )
    return flux_dn, flux_up


@triton_op("rad::lw_noscat_pade_bwd", mutates_args={})
def _lw_noscat_pade_bwd_op(
    planck_top: torch.Tensor,
    planck_bot: torch.Tensor,
    planck_fl: torch.Tensor,
    od: torch.Tensor,
    source_sfc: torch.Tensor,
    emissivity_surf: torch.Tensor,
    lw_diffusivity: torch.Tensor,
    flux_dn: torch.Tensor,
    flux_up: torch.Tensor,
    grad_flux_dn: torch.Tensor,
    grad_flux_up: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nlev, N = od.shape
    is_fp64 = flux_dn.dtype == torch.float64
    acc_dtype = torch.float64 if is_fp64 else torch.float32
    lam_up_buf = torch.empty((nlev, N), device=od.device, dtype=acc_dtype)

    grad_ptop = torch.empty_like(planck_top)
    grad_pbot = torch.empty_like(planck_bot)
    grad_pfl = torch.empty_like(planck_fl)
    grad_od = torch.empty_like(od)
    grad_sfc = torch.empty_like(source_sfc)
    grad_emis = torch.empty_like(emissivity_surf)

    BLOCK_N = 128
    grid = (triton.cdiv(N, BLOCK_N),)
    wrap_triton(_lw_noscat_pade_bwd_kernel)[grid](
        planck_top, planck_bot, planck_fl, od,
        source_sfc, emissivity_surf, lw_diffusivity,
        flux_dn, flux_up,
        grad_flux_dn, grad_flux_up,
        lam_up_buf,
        grad_ptop, grad_pbot, grad_pfl, grad_od,
        grad_sfc, grad_emis,
        nlev, N,
        BLOCK_N=BLOCK_N,
        IS_FP64=is_fp64,
    )
    return grad_ptop, grad_pbot, grad_pfl, grad_od, grad_sfc, grad_emis


def _setup_context(ctx, inputs, output):
    planck_top, planck_bot, planck_fl, od, source_sfc, emissivity_surf, lw_diffusivity = inputs
    flux_dn, flux_up = output
    ctx.save_for_backward(
        planck_top, planck_bot, planck_fl, od,
        source_sfc, emissivity_surf, lw_diffusivity,
        flux_dn, flux_up,
    )


def _backward(ctx, grad_flux_dn, grad_flux_up):
    (
        planck_top, planck_bot, planck_fl, od,
        source_sfc, emissivity_surf, lw_diffusivity,
        flux_dn, flux_up,
    ) = ctx.saved_tensors
    g_dn = torch.zeros_like(flux_dn) if grad_flux_dn is None else grad_flux_dn.contiguous()
    g_up = torch.zeros_like(flux_up) if grad_flux_up is None else grad_flux_up.contiguous()
    g_ptop, g_pbot, g_pfl, g_od, g_sfc, g_emis = _lw_noscat_pade_bwd_op(
        planck_top, planck_bot, planck_fl, od,
        source_sfc, emissivity_surf, lw_diffusivity,
        flux_dn, flux_up, g_dn, g_up,
    )
    return g_ptop, g_pbot, g_pfl, g_od, g_sfc, g_emis, None


_lw_noscat_pade_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def lw_noscat_pade_triton(
    planck_top: torch.Tensor,
    planck_bot: torch.Tensor,
    od: torch.Tensor,
    source_sfc: torch.Tensor,
    emissivity_surf: torch.Tensor,
    lw_diffusivity: Union[float, torch.Tensor] = 1.66,
    planck_fl: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    nlev-first fused [3/3] Padé reftrans_lw + no-scattering LW solver (training-ready).

    Inputs:
      planck_top, planck_bot, od, (optional) planck_fl: [nlev, ...]
      source_sfc, emissivity_surf: [...]
      lw_diffusivity: scalar float or 0-d Tensor (e.g., self.gauss_ds[i])
    Returns:
      flux_dn, flux_up: [nlev + 1, ...]
    """
    if planck_fl is None:
        planck_fl = 0.5 * (planck_top + planck_bot)

    nlev = od.shape[0]
    trailing_shape = od.shape[1:]
    N = od[0].numel()
    acc_dtype = torch.float64 if torch.result_type(planck_top, od) == torch.float64 else torch.float32

    if isinstance(lw_diffusivity, torch.Tensor):
        D_tensor = lw_diffusivity.to(device=od.device, dtype=acc_dtype)
    else:
        D_tensor = torch.tensor(lw_diffusivity, device=od.device, dtype=acc_dtype)

    flux_dn, flux_up = _lw_noscat_pade_fwd_op(
        planck_top.reshape(nlev, N).contiguous(),
        planck_bot.reshape(nlev, N).contiguous(),
        planck_fl.reshape(nlev, N).contiguous(),
        od.reshape(nlev, N).contiguous(),
        source_sfc.reshape(N).contiguous(),
        emissivity_surf.reshape(N).contiguous(),
        D_tensor,
    )
    return (
        flux_dn.reshape(nlev + 1, *trailing_shape),
        flux_up.reshape(nlev + 1, *trailing_shape),
    )