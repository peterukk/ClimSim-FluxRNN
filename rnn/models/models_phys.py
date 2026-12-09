import os 
import gc
import sys
import torch
import torch.nn as nn
import torch.nn.parameter as Parameter
from torch.utils.checkpoint import checkpoint
from layers import PositiveLinear, LayerPressure, LevelPressure, PressureThickness
import torch.nn.functional as F
from typing import List, Tuple, Final, Optional
from torch import Tensor
from .models import Base_RNN_autoreg
from .models_torch_kernels import MyStochasticLSTMLayer4, MyStochasticGRULayer5
from .physics_rad import outgoing_lw, reftrans_lw, lw_solver_noscat_batchlast, lw_noscat_pade_triton, calc_overlap_matrices
from .physics_rad import calc_ref_trans_sw, adding_ica_sw_batchlast_opt, adding_tc_sw_batchlast_opt, adding_ica_sw_reduced, adding_ica_sw_fused
from .physics_rad import stratified_sample, interpolate_tlev_batchfirst, interpolate_tlev_batchlast
from .physics_rad_e3sm import reitab, reltab# , slingo_liq_cloud_optics_sw, ec_ice_optics_sw, e3sm_cloud_optics_sw
from metrics import specific_to_relative_humidity_torch_cc
import numpy as np 
from typing import Final 
import time
from omegaconf import DictConfig
from utils import build_e3sm_sw_band_weights, build_e3sm_sw_visible_weights
import math 

# GAUSS_DS = {
#     1: [1.66],
#     2: [1.18350343, 2.81649655],
#     3: [1.09719858, 1.69338507, 4.70941630],
#     4: [1.06056257, 1.38282560, 2.40148179, 7.15513024],
# }
# GAUSS_WTS = {
#     1: [0.5],
#     2: [0.3180413817, 0.1819586183],
#     3: [0.2009319137, 0.2292411064, 0.0698269799],
#     4: [0.1355069134, 0.2034645680, 0.1298475476, 0.0311809710],
# }

# Gauss-Laguerre, taken from https://centaur.reading.ac.uk/113759/1/113759%20AAM.pdf

GAUSS_DS = {
    1: [0.6065306597],
    2: [0.1813898346, 0.7461018061],
    3: [0.0430681066, 0.3175435896, 0.8122985952],
}
GAUSS_DS = {k: [1/x for x in v] for k, v in GAUSS_DS.items()}

GAUSS_WTS = {
    1: [1.00],
    2: [0.1464466094, 0.8535533906],
    3: [0.0103892565, 0.2785177336, 0.7110930099],
}
GAUSS_WTS = {k: [x * 0.5 for x in v] for k, v in GAUSS_WTS.items()}


class physical_RNN_autoreg(Base_RNN_autoreg):
    """
    Physics-informed version of the BiRNN
    Predicts vertical fluxes and microphysical process rates (conserving moisture) for "sub-grid regions" (nreg)
    Precipitation that hasn't yet fallen to the surface can be stored as a scalar to the next time step
    Optionally, can be combined with physical equations for radiative transfer (use_physrad)
    """
    use_initial_mlp: Final[bool]
    use_intermediate_mlp: Final[bool]
    add_pres: Final[bool]
    add_stochastic_layer: Final[bool]
    use_ensemble: Final[bool]
    use_lstm: Final[bool]
    output_prune: Final[bool]
    predict_liq_frac: Final[bool] # Predict fraction of cloud that is liquid 
    predict_total_water: Final[bool] # Predict total water tendency, fraction of total water that is cloud, and liq_frac 
    use_mp_constraint: Final[bool] # see train_rnn_rollout_torchscript_hydra.py
    mp_mode: Final[int]
    # --- Options for physics-based moist physics based on predicting fluxes and microphysics process rates ---
    return_neg_precip: Final[bool] # Here precip is (semi-)diagnosed and can have negative values - we can penalize this with a loss 
    store_precip: Final[bool] # In the semi-prognostic method, precip that hasn't yet reached the surface can be stored to the next t-step
    ice_sedimentation: Final[bool] 
    allow_extra_heating: Final[bool] # Allow extra (predicted) dT besides latent heating from microphysics and radiative heating/cooling?
    condense_supersaturated_water: Final[bool] # Remove supersatured water and put it into cloud water
    use_clear_sky_region: Final[bool] # Force one of the "regions" (latent/sub-grid dim) to be clear-sky, as in the TripleClouds radiation scheme
    separate_radiation: Final[bool] # If physrad is False, we can still try to separate radiation (use separate BiGRU and vertical grid)
    pred_subgrid_liq_frac: Final[bool] 
    pred_subgrid_temp: Final[bool]
    # --- Options for physical radiation ---
    use_physrad: Final[bool] # Turn on physical radiation
    experimental_rad: Final[bool] # Use the TripleClouds method (Shonk&Hogan 2010) for sub-grid clouds in radiation - experimental and perhaps buggy!
    use_mcica: Final[bool] # Alternative should be McICA...but here both can be turned off, which weirdly conflates the spectral and sub-grid region dimensions
    include_qv_variability: Final[bool] # Account for sub-grid variability of water vapor for SW by doing two passes with the SW gas optics
    include_qv_variability_det: Final[bool] 
    include_qv_variability_det_lw: Final[bool]
    update_states_for_rad: Final[bool] # 
    use_e3sm_cloud_optics: Final[bool] 
    map_e3sm_cloud_optics: Final[bool]
    general_band_mapping: Final[bool]
    use_ksca_kscag: Final[bool]
    use_existing_gas_optics_lw: Final[bool] # Use existing RRTMGP-NN-LW
    use_existing_gas_optics_sw: Final[bool] # Use existing RRTMGP-NN-SW
    reduce_lw_gas_optics: Final[bool] # ...which may be combined with another MLP to shrink the spectral dim to e.g. 16 (otherwise expensive)
    reduce_sw_gas_optics: Final[bool]
    use_new_sw_gas_optics: Final[bool]
    use_fused_mlp: Final[bool]
    lw_num_angles_is_one: Final[bool] 
    printdebug: Final[bool]
    using_three_regions: Final[bool]
    def __init__(self, 
                cfg: DictConfig, 
                coeffs: dict, 
                device: torch.device,
                gas_optics_model_lw=None,
                gas_optics_model_sw1=None,gas_optics_model_sw2=None,
                ):
        super().__init__(cfg, coeffs, device)
        if self.mp_mode==0:
            raise NotImplementedError("Cfg=0 not supported by model")
        self.use_physrad = cfg.use_physrad
        self.separate_radiation = cfg.separate_radiation
        self.nlev_crm = 50
        self.ilev_crm = self.nlev-self.nlev_crm
        self.nlev_mem = self.nlev_crm
        if self.use_physrad or self.separate_radiation:
          self.nx_sfc_rad = 5
          self.nx = self.nx - 3 # remove 'pbuf_ozone', 'pbuf_CH4', 'pbuf_N2O' from main inputs
        else:
          self.nx_sfc_rad = 0
          self.nx = self.nx
        self.nx_sfc = self.nx_sfc  - self.nx_sfc_rad
        self.ny_rad = 1
        self.ny_sfc_rad = self.ny_sfc0 - 2
        self.ny_sfc0 = 2    
        print("Building RNN model that feeds its hidden memory at t0,z0 to its inputs at t1,z0")
        print("Initial mlp: {}, intermediate mlp: {}".format(self.use_initial_mlp, self.use_intermediate_mlp))
        print("nx rnn1", self.nx_rnn1, "nh rnn1", self.nh_rnn1)
        print("nx rnn2", self.nx_rnn2, "nh rnn2", self.nh_rnn2)  
        print("nx sfc", self.nx_sfc)
        self.presdelta = PressureThickness(self.hyai,self.hybi)
        self.reitab = reitab 
        self.reltab = reltab
        self.stratified_sample = stratified_sample
        self.interpolate_tlev_batchlast = interpolate_tlev_batchlast
        self.outgoing_lw = outgoing_lw
        # self.e3sm_cloud_optics_sw = e3sm_cloud_optics_sw
        self.specific_to_relative_humidity_torch_cc = specific_to_relative_humidity_torch_cc
        self.softplus = nn.Softplus()
        self.printdebug = False
        # --------- Moist physics options configured in cfg ---------
        # 
        # Number of sub-grid regions
        self.nreg = cfg.nreg
        self.using_three_regions = self.nreg==3 
        # -----------------------------------------------------------
        # 
        # --------- Moist physics options configured here ---------
        # 
        # Allow falling precip to be stored to the next time step and predict a fraction of total
        # (diagnosed + stored) that is released, or simply diagnose?
        self.store_precip         = True
        # The diagnosed precipitation can be negative, which is unphysical. Penalize this with a loss term,
        # which requires the negative precipitation to be outputted (should be set to True)
        if self.store_precip:
          self.return_neg_precip  = True
          # ^Currently always true with this model, if a method to guarantee positive precipitation is 
          # devised then any associated lines can be removed
          self.mlp_precip_release = nn.Linear(self.nh_rnn2, 1)
          self.nh_mem0 = self.nh_mem - 1 
          self.nx_rnn1 = self.nx_rnn1 - 1
        else:
          self.nh_mem0 = self.nh_mem 
          self.return_neg_precip  = False
        # Include sedimentation of ice which contributes to the precip. falling to the surface?
        self.ice_sedimentation    = cfg.ice_sedimentation # True
        # Allow extra heating/cooling besides that from microphysics, vertical fluxes and radiation (if physrad=true)?
        self.allow_extra_heating  = False
        if not self.use_physrad:
          self.allow_extra_heating = True
        self.pred_subgrid_temp = cfg.pred_subgrid_temp #False
        self.use_clear_sky_region = cfg.use_clear_sky_region #True
        self.condense_supersaturated_water = False
        print("ice_sedimentation: {}, allow_extra_heating {}, pred_subgrid_temp: {}, use_clearskyreg: {}, condense_supersat: {}".format(self.ice_sedimentation, 
                        self.allow_extra_heating, self.pred_subgrid_temp, self.use_clear_sky_region, self.condense_supersaturated_water))
        if self.use_clear_sky_region:
          num_reg_cld  = self.nreg -1 
        else:
          num_reg_cld = self.nreg    
        self.pred_subgrid_liq_frac = cfg.pred_subgrid_liq_frac #True
        # 
        # -------------------------------------------------------------------------------------------------
        # ---- Linear layers predicting variables needed in moist physics module from RNN hidden state ----
        # --- Flux terms ---
        do_fused=False
        if ((self.pred_subgrid_temp) and (self.ice_sedimentation) and (not self.pred_subgrid_liq_frac) and (do_fused)):
          print("Using FUSED MLP for microphysics / convection terms!")
          self.nheads = 11
          self.use_fused_mlp = True
          self.mlp_heads = nn.Linear(
              self.nh_rnn2,
              self.nheads * self.nreg
          )
        else:
          self.use_fused_mlp = False
          self.mlp_massflux   = nn.Linear(self.nh_rnn2, self.nreg)

          if self.pred_subgrid_temp:
            self.mlp_eddy_diff  = nn.Linear(self.nh_rnn2, self.nreg)
            self.mlp_t_crm      = nn.Linear(self.nh_rnn2, self.nreg) # nx_decoder
          else:
            self.mlp_eddy_diff  = nn.Linear(self.nh_rnn2, 1)

          # --- Microphysical process rates ---
          self.mlp_evap_cond_vapor_crm  = nn.Linear(self.nh_rnn2, num_reg_cld)
          self.mlp_evap_prec_crm        = nn.Linear(self.nh_rnn2, self.nreg)
          self.mlp_mp_aa_crm            = nn.Linear(self.nh_rnn2, self.nreg)
          if self.ice_sedimentation:
            self.mlp_sed_qn_crm         = nn.Linear(self.nh_rnn2, self.nreg)     

          self.mlp_subgrid_area_frac = nn.Linear(self.nh_rnn2, self.nreg)
          # --- Other decoders for "downscaling" grid mean values to sub-grid values ---
          # nx_decoder = self.nh_mem0 
          # nx_decoder = self.nh_rnn2
          self.mlp_qv_crm     = nn.Linear(self.nh_rnn2, self.nreg)
          self.mlp_qn_crm     = nn.Linear(self.nh_rnn2, num_reg_cld)
          self.mlp_qice_crm = nn.Linear(self.nh_rnn2, self.nreg)
          if self.pred_subgrid_liq_frac:
            self.mlp_liq_frac_crm = nn.Linear(self.nh_rnn2, self.nreg)

        if not self.use_mp_constraint:
          # self.mlp_qliq_crm = nn.Linear(nx_decoder, self.nreg)
          raise NotImplementedError("use_mp_constraint must be True")
            
        if self.predict_liq_frac:
          # self.mlp_predfrac = nn.Linear(self.nh_mem, 1)
          raise NotImplementedError("use_mp_constraint must be True, predict liq frac must be False")

        # Physical coefficients
        self.g = 9.806650000
        self.one_over_g = 0.1019716213
        self.cp =  1004.64
        self.Ls = 2.8440e6
        self.Lv = 2.5104e6

        # --------- Physical radiation options configured from inputs or cfg ---------
        # 
        if self.use_physrad:
          yscale_sca_rad = self.yscale_sca[[0,1,4,5,6,7]]
          self.register_buffer('yscale_sca_rad', yscale_sca_rad)
        if gas_optics_model_sw1 is not None:
          self.gas_optics_model_sw1 = gas_optics_model_sw1
          self.gas_optics_model_sw2 = gas_optics_model_sw2
          self.use_existing_gas_optics_sw = True 
          print("Existing shortwave gas optics (absorption) model LOADED! Number of g-points: {}".format(self.gas_optics_model_sw1.ng))
          print("Existing shortwave gas optics (Rayleigh) model LOADED! Number of g-points: {}".format(self.gas_optics_model_sw2.ng))
        else:
          self.use_existing_gas_optics_sw = False 
        self.num_angles = 1
        if self.num_angles==1:
          self.lw_num_angles_is_one = True 
        else:
          self.lw_num_angles_is_one = False
        self.register_buffer("gauss_ds",  torch.tensor(GAUSS_DS[self.num_angles]))
        self.register_buffer("gauss_wts", torch.tensor(GAUSS_WTS[self.num_angles]))

        if gas_optics_model_lw is not None:
          self.gas_optics_model_lw = gas_optics_model_lw
          self.use_existing_gas_optics_lw = True 
          print("Existing longwave gas optics model LOADED! Number of g-points: {}".format(self.gas_optics_model_lw.ng))

          gopt = self.gas_optics_model_lw
          if gopt.needs_planck_table:
              if gopt.is_rrtmgp:
                  tbl = gopt.totplnk[gopt.gpt_to_band].t().contiguous()
              else:
                  tbl = gopt.totplnk_model_bands[gopt.model_gpt_to_band].t().contiguous()
          else:
              tbl = torch.empty((0, self.ng_lw), dtype=torch.float32)

          self.register_buffer("totplnk_ntemp_ng", tbl)

        else:
          self.use_existing_gas_optics_lw = False 
        # Define number of spectral intervals (g-points) used in radiation computations
        # If using pre-trained gas optics models and
        #   If ng_lw != self.gas_optics_model_lw.ng, needs a decoder to shrink the spectral space after LW gas optics
        #   If ng_sw != self.gas_optics_model_sw.ng, needs a decoder to shrink the spectral space after SW gas optics
        self.ng_lw              = cfg.ng_lw #16
        self.ng_sw              = cfg.ng_sw #16
        # -----------------------------------------------------------
        # 
        # --------- Physical radiation options configured here ---------
        # 
        self.update_states_for_rad  = True  
        if self.use_physrad:
          # Update (latent/"sub-grid") variables for radiation after moist physics module ?
          self.update_states_for_rad  = True
          self.use_e3sm_cloud_optics  = cfg.use_e3sm_cloud_optics
          self.map_e3sm_cloud_optics  = cfg.map_e3sm_cloud_optics
          self.general_band_mapping  = True
          # When using separate gas optics module, include water vapor variability by sampling from sub-grid states and doing two passes? 
          self.include_qv_variability = True
          self.include_qv_variability_det = True
          self.include_qv_variability_det_lw=True
          # Option for using TripleClouds-style solver where fluxes are computed in each sub-grid region (nreg) and g-point,
          # then summed over the regions
          # The vertical overlap between regions is handled by a matrix (v_matrix) which is here predicted with a convolutional layer
          self.experimental_rad       = cfg.experimental_rad  # True   
          # McICA-style sampling of sub-grid cloud states for each g-point
          self.use_mcica              = cfg.use_mcica # False 

          self.use_ksca_kscag = self.map_e3sm_cloud_optics or self.experimental_rad
          if self.experimental_rad:
            self.use_mcica=False
            if not (self.use_existing_gas_optics_sw and self.use_existing_gas_optics_lw):
              raise NotImplementedError("existing SW and LW gas optics models must be provided for experimental_rad=True")
          else:
            if self.use_e3sm_cloud_optics:
              if (self.ng_lw != self.nreg) or (self.ng_sw != self.nreg):
                print("Warning: use_e3sm_cloud_optics was true, and number of g-points did not equal number of sub-grid regions. For this to work, McICA needs to be ON")
                self.use_mcica = True
              if not self.use_mcica:
                print("Warning: McICA was off, so the radiation treats cloud sub-grid variability deterministically by each g-point being associated with a specific sub-grid region")
                print("This is a bit weird conceptually but has the advantage of keeping all gradients alive, has low computational cost, and seems to work!")

          if not (self.use_existing_gas_optics_lw or self.use_existing_gas_optics_sw):
            self.use_e3sm_cloud_optics = False

          print("use_e3sm_cld: {}, exp_rad {}, mcica: {}, include_qv_var: {}, updstates4rad {} liqfracmlp: {}, generalband: {}".format(self.use_e3sm_cloud_optics, 
                          self.experimental_rad, self.use_mcica, self.include_qv_variability, self.update_states_for_rad, self.pred_subgrid_liq_frac, self.general_band_mapping))
          
          self.ny_sw_optprops     = 3  # tau_abs, tau_sca, g
          self.ny_lw_optprops     = 2  # tau_abs, planck_fraction (Fraction of Planck source associated with each g-point)
          # ^In the longwave, the radiative processes consist of absorption (gas + cloud) and emission (gas)
          # (cloud LW scattering ignored like in most climate models)
          self.nx_sw_optprops     = 4 + 3 + self.nh_mem0  + 2 
          self.nx_lw_optprops     = self.nx_sw_optprops
          self.reduce_sw_gas_optics = False
          self.reduce_lw_gas_optics = False
          self.use_new_sw_gas_optics = False
          if self.use_existing_gas_optics_lw or self.use_existing_gas_optics_sw:
            if self.use_existing_gas_optics_lw:
              # We already have a pre-trained NN for gas optics (RRTMGP-NN)
              # But to reduce cost we likely want to reduce the spectral dimension..
              if self.gas_optics_model_lw.ng != self.ng_lw:
                print("Number of spectral points in existing LW gas optics model ({}) doesn't match configured ({})," \
                          "using another MLP to map between".format(self.gas_optics_model_lw.ng, self.ng_lw))
                self.reduce_lw_gas_optics = True 
                self.gas_optics_lw_reduce1 = nn.Linear(self.gas_optics_model_lw.ng, self.ng_lw)
                self.gas_optics_lw_reduce2 = nn.Linear(self.gas_optics_model_lw.ng, self.ng_lw)
              # and we still need MLPs for cloud optical properties (only abs. optical depth)
              if not self.use_e3sm_cloud_optics:
                self.cloud_optics_lw = nn.Linear(3 + self.nh_mem, self.ng_lw)

          if self.use_existing_gas_optics_sw:
              if self.gas_optics_model_sw1.ng == 112:  # RRTMGP-NN
                  from utils import rrtmgp_sw_solar_source

                  rrtmgp_sw_solar_norm = rrtmgp_sw_solar_source / np.sum(rrtmgp_sw_solar_source)
                  rrtmgp_sw_solar_weights = torch.tensor(
                      rrtmgp_sw_solar_norm, dtype=torch.float32, device=device
                  ).unsqueeze(0)
                  self.register_buffer("rrtmgp_sw_solar_weights", rrtmgp_sw_solar_weights)
                  self.use_new_sw_gas_optics = False
                  print("Using RRTMGP-NN!")
              else:
                  self.use_new_sw_gas_optics = True
                  print("Using NEW gas optics model trained from scratch on RRTMGP fluxes, not optical properties!")

              if self.gas_optics_model_sw1.ng != self.ng_sw:
                  print(
                      "Number of spectral points in existing SW gas optics model ({}) doesn't match configured ({}), "
                      "using another MLP to map between".format(self.gas_optics_model_sw1.ng, self.ng_sw)
                  )
                  self.gas_optics_sw_reduce1 = nn.Linear(self.gas_optics_model_sw1.ng, self.ng_sw)
                  self.gas_optics_sw_reduce2 = nn.Linear(self.gas_optics_model_sw2.ng, self.ng_sw)
                  self.reduce_sw_gas_optics = True
              else:
                  self.reduce_sw_gas_optics = False

          if not (self.use_existing_gas_optics_sw and (not self.reduce_sw_gas_optics)):
              self.sw_solar_weights = nn.Parameter(torch.zeros(1, self.ng_sw, device=device))

          if self.use_e3sm_cloud_optics:
            print("For cloud optics, using the simple E3SM cloud optics scheme")

            self.register_buffer("slingo_liq_coeffs", torch.tensor([
                [2.817e-02, 2.682e-02, 2.264e-02, 1.281e-02],  # A: extinction
                [1.305,     1.346,     1.454,     1.641    ],  # B: extinction
                [-5.62e-08, -6.94e-06, 4.64e-04,  0.201    ],  # C: co-albedo
                [1.63e-07,  2.35e-05,  1.24e-03,  7.56e-03 ],  # D: co-albedo
                [0.829,     0.794,     0.754,     0.826    ],  # E: asymmetry
                [2.482e-03, 4.226e-03, 6.560e-03, 4.353e-03],  # F: asymmetry
            ], dtype=torch.float32, device=device))

            self.register_buffer("ec_ice_coeffs", torch.tensor([
                [3.448e-03, 3.448e-03, 3.448e-03, 3.448e-03],  # a: extinction
                [2.431,     2.431,     2.431,     2.431    ],  # b: extinction
                [1.00e-05,  1.10e-04,  1.861e-02, 0.46658  ],  # c: co-albedo
                [0.0,       1.405e-05, 8.328e-04, 2.05e-05 ],  # d: co-albedo
                [0.7661,    0.7730,    0.794,     0.9595   ],  # e: asymmetry
                [5.851e-04, 5.665e-04, 7.267e-04, 1.076e-04],  # f: asymmetry
            ], dtype=torch.float32, device=device))

            if self.map_e3sm_cloud_optics and self.use_existing_gas_optics_sw:
              print("..in the SW, we use a learned spectral mapping from E3SM cloud bands")
              self.cloud_optics_sw_expand = PositiveLinear(4, self.ng_sw)
              self.register_buffer("sw_cld_W_gpt", torch.empty(0, dtype=torch.float32, device=device))
            else:
              self.cloud_optics_sw_expand = nn.Identity()
              if self.use_new_sw_gas_optics and (not self.reduce_sw_gas_optics):
                W_gpt = build_e3sm_sw_band_weights(
                    band_bounds=self.gas_optics_model_sw1.band_bounds,
                    rrtmgp_bounds=self.gas_optics_model_sw1.rrtmgp_bounds,
                    dtype=torch.float32,
                    device=device,
                )
              elif self.ng_sw == 112:
                from utils import RRTMGP_GPT_BOUNDS_SW
                W_gpt = build_e3sm_sw_band_weights(
                    band_bounds=RRTMGP_GPT_BOUNDS_SW,
                    rrtmgp_bounds=None,
                    dtype=torch.float32,
                    device=device,
                )
              else:
                from utils import RRTMGP_GPT_BOUNDS_SW
                scaled_bounds = [int(round(b * self.ng_sw / 112)) for b in RRTMGP_GPT_BOUNDS_SW]
                W_gpt = build_e3sm_sw_band_weights(
                    band_bounds=scaled_bounds,
                    rrtmgp_bounds=RRTMGP_GPT_BOUNDS_SW,
                    dtype=torch.float32,
                    device=device,
                )
              self.register_buffer("sw_cld_W_gpt", W_gpt)
          else:
              self.cloud_optics_sw = nn.Linear(3 + self.nh_mem, 2 * self.ng_sw)
              self.cloud_optics_sw2 = nn.Linear(2 * self.ng_sw, 3 * self.ng_sw)

          print("Reduce LW: {} SW: {}".format(self.reduce_lw_gas_optics, self.reduce_sw_gas_optics))
                      
          # if self.use_new_sw_gas_optics:
          #   self.vis_frac = nn.Parameter(torch.zeros(1)) 

          if self.use_new_sw_gas_optics and (not self.reduce_sw_gas_optics):
            w_base, w_trans, init_frac = build_e3sm_sw_visible_weights(
                ng_sw=self.ng_sw,
                band_bounds=self.gas_optics_model_sw1.band_bounds,
                rrtmgp_bounds=self.gas_optics_model_sw1.rrtmgp_bounds,
                dtype=torch.float32,
                device=device,
            )
          else:
            w_base, w_trans, init_frac = build_e3sm_sw_visible_weights(
                ng_sw=self.ng_sw,
                band_bounds=None,
                rrtmgp_bounds=None,
                dtype=torch.float32,
                device=device,
            )

          self.register_buffer("w_vis_base", w_base)
          self.register_buffer("w_vis_trans_mask", w_trans)

          # Only create a trainable parameter if a super-band actually merges across 80 or 89
          self.learn_vis_frac = bool(w_trans.sum().item() > 0)
          if self.learn_vis_frac:
            init_logit = math.log(init_frac / (1.0 - init_frac))
            self.vis_frac = nn.Parameter(torch.tensor([init_logit], dtype=torch.float32, device=device))
            print("Learning the visible SW fraction since the gas optics bands merges across RRTMGP-SW bands")
          else:
            self.register_buffer("vis_frac", torch.zeros(1, dtype=torch.float32, device=device))
            print("Using a fixed visible SW fraction:", self.vis_frac)

          if not self.use_existing_gas_optics_sw:
            # self.mlp_sw_optprops    = nn.Linear(self.nx_sw_optprops, self.ny_sw_optprops*self.ng_sw)
            self.mlp_sw_optprops1    = nn.Linear(self.nx_sw_optprops, 2*self.ng_sw)
            self.mlp_sw_optprops2    = nn.Linear(2*self.ng_sw, self.ny_sw_optprops*self.ng_sw)   
            print("Using physical radiation, but not existing SW gas optics, instead a combined MLP for cloud+gas")

          if not self.use_existing_gas_optics_lw:
            self.mlp_lw_optprops    = nn.Linear(self.nx_lw_optprops, self.ny_lw_optprops*self.ng_lw)
            print("Using physical radiation, but not existing LW gas optics, instead a combined MLP for cloud+gas")

          # if self.experimental_rad:
          #   # self.conv_vmat = nn.Conv1d(self.nreg, self.nreg*self.nreg, 2, stride=1)
          #   self.conv_vmat    = nn.Conv1d(self.nh_mem, self.nreg*self.nreg, 2, stride=1)
          #   self.mlp_overlap  = nn.Linear(self.nh_mem, 1)
          #   self.mlp_vmat     = nn.Linear(self.nreg + 1,  self.nreg*self.nreg)
        else:
          if self.separate_radiation:
              # Rad inputs would in reality be the state variables (except winds) updated by the CRM, plus the gases:
            self.nx_rad_gas = 3 # 'pbuf_ozone', 'pbuf_CH4', 'pbuf_N2O'
            self.nx_rad_crm = self.nh_mem0
            self.nx_rad_tot = self.nx_rad_gas + self.nx_rad_crm 
            # if not self.do_fluxrad: 
            #   self.ny_rad = 1
            self.nh_rnn1_rad = 96 
            self.nh_rnn2_rad = 96
            self.rnn1_rad   = nn.GRU(self.nx_rad_tot, self.nh_rnn1_rad,  batch_first=False) 
            self.rnn2_rad   = nn.GRU(self.nh_rnn1_rad, self.nh_rnn2_rad,  batch_first=False)  
            self.mlp_surface_init_rad = nn.Linear(5, self.nh_rnn1_rad)
            self.mlp_toa_rad  = nn.Linear(2, self.nh_rnn2_rad)
            self.nx_mlp_sfc_out_rad = self.nh_rnn2_rad
            self.nx_mlp_lev_out_rad = self.nh_rnn2_rad
          else:
            self.nx_mlp_sfc_out_rad = self.nh_rnn2
            self.nx_mlp_lev_out_rad = self.nh_rnn2

          self.mlp_surface_output_rad = nn.Linear(self.nx_mlp_sfc_out_rad, 6)
          # ['cam_out_NETSW', 'cam_out_FLWDS', 'cam_out_SOLS', 'cam_out_SOLL', 'cam_out_SOLSD', 'cam_out_SOLLD']
          self.mlp_output_rad = nn.Linear(self.nx_mlp_lev_out_rad, 1)

        if self.use_initial_mlp:
            self.mlp_initial = nn.Linear(self.nx, self.nneur[0])

        self.mlp_surface1  = nn.Linear(self.nx_sfc, self.nh_rnn1)

        if self.use_lstm:
            rnn_layer = nn.LSTM 
            self.mlp_surface2  = nn.Linear(self.nx_sfc, self.nh_rnn1)
        else:
            rnn_layer = nn.GRU

        self.rnn1   = rnn_layer(self.nx_rnn1, self.nh_rnn1,  batch_first=False)  # (input_size, hidden_size)
        self.rnn2   = rnn_layer(self.nx_rnn2, self.nh_rnn2,  batch_first=False)
        self.rnn1.flatten_parameters()
        self.rnn2.flatten_parameters()
        if self.add_stochastic_layer:
            use_bias=False
            # nx_srnn = self.nh_rnn2 + self.nx_rnn1
            nx_srnn = self.nh_rnn2
            if self.use_lstm:
              self.rnn2 = MyStochasticLSTMLayer4(nx_srnn, self.nh_rnn2, use_bias=use_bias)  
            else:
              self.rnn3 = MyStochasticGRULayer5(nx_srnn, self.nh_rnn2, use_bias=use_bias)   
            # self.rnn3.flatten_parameters()
        if self.separate_radiation:
          if self.use_physrad:
            raise NotImplementedError("separate_radiation=true incompatible with use_physrad=true")
              
        if self.use_intermediate_mlp: 
          self.mlp_latent = nn.Linear(self.nh_rnn2, self.nh_mem0)
          self.mlp_output = nn.Linear(self.nh_mem0, self.ny)
        else:
          self.mlp_output = nn.Linear(self.nh_rnn2, self.ny)

    @torch.compile(dynamic=False)
    def microphysics_decode(self, inputs_denorm, delta_plev, play, P_old, out, rnn_mem, rnn2out, last_h):
        nlev, batch_size, nx  = inputs_denorm.shape 
        device                = inputs_denorm.device
        
        scaling_factor        = -self.g # tendency equation in pressure coordinates has -g in front
        pres_diff             = delta_plev[self.ilev_crm:]
        one_over_pres_diff    = 1/pres_diff

        #  mp_mode ==-1  ['ptend_t', 'dqv', 'dqn', 'liq_frac', 'ptend_u', 'ptend_v']
        #  mp_mode ==0  ['ptend_t', 'dqv', 'dqliq', "dqice", 'ptend_u', 'ptend_v']
        #  mp_mode ==1  ['ptend_t', 'dqv', 'dqn',            'ptend_u', 'ptend_v']

        qv_gcm      = inputs_denorm[self.ilev_crm:,:,-1:]
        T_gcm       = inputs_denorm[self.ilev_crm:,:,0:1]
        qliq_gcm    = inputs_denorm[self.ilev_crm:,:,2:3] 
        qice_gcm    = inputs_denorm[self.ilev_crm:,:,3:4] 
        qn_gcm      = qliq_gcm + qice_gcm
        # tlev        = interpolate_tlev_batchfirst(inputs_denorm[:,:,0], play.squeeze(), plev.squeeze()) # (nb, nlev+1)

        # --------------- 1. Expand current state-variables into "sub-grid" values, preserving mean -------------------
        #   1.1 Predict with local MLPs
        latent_state = rnn2out 
        if self.use_fused_mlp:
          x = self.mlp_heads(latent_state)
          x = x.view(self.nlev_crm, batch_size, self.nheads, self.nreg)

          qv_crm      = x[:,:, 0, :].contiguous()
          qn_crm      = x[:,:, 1, :].contiguous()
          area_frac   = x[:,:, 2, :].contiguous()
          deltaT      = x[:,:, 3, :].contiguous()
          flux1       = x[:,:, 4, :].contiguous()
          eddy_diff   = x[:,:, 5, :].contiguous()
          qice_crm    = x[:,:, 6, :].contiguous()
          sed         = x[:,:, 7, :].contiguous()
          dqv_evap_prec = x[:,:, 8, :].contiguous()
          dq_cond_evap_vapor = x[:,:, 9, :].contiguous()
          alpha       = x[:,:, 10, :].contiguous()

        # latent_state =  rnn_mem # rnn_mem_prev
        if not self.use_fused_mlp:
          qv_crm    = self.mlp_qv_crm(latent_state) 
          qn_crm    = self.mlp_qn_crm(latent_state) 

        qv_crm    = self.softplus(qv_crm) 
        qn_crm    = self.softplus(qn_crm)
        if self.use_clear_sky_region:
          zeroes_lev = torch.zeros(self.nlev_crm, batch_size, 1, device=inputs_denorm.device)
          qn_crm = torch.cat((zeroes_lev, qn_crm),dim=-1)

        #   1.2 Scale with GCM values 
        if not self.use_fused_mlp: area_frac = self.mlp_subgrid_area_frac(rnn2out)
        area_frac = torch.softmax(area_frac,dim=2)

        qv_mean_old = (qv_crm * area_frac).sum(dim=-1, keepdim=True)
        scale = torch.where(qv_mean_old == 0, torch.ones_like(qv_mean_old), qv_gcm / qv_mean_old)
        qv_crm = qv_crm * scale

        # deltaqv = self.mlp_qv_crm(latent_state)
        # deltaqv = deltaqv - (deltaqv * area_frac).sum(dim=-1, keepdim=True) # enforce zero mean
        # qvmax = 1.5*qv_gcm 
        # qvmin = 0.5*qv_gcm
        # s_pos = (qvmax - qv_gcm) / deltaqv.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        # s_neg = (qv_gcm- qvmin) / (-deltaqv).max(dim=-1, keepdim=True).values.clamp(min=1e-8)  # distance to 0
        # scale = torch.minimum(s_pos, s_neg).clamp(max=1.0)
        # qv_crm = qv_gcm + scale * deltaqv   
        # weighted_mean = (qv_crm[-1, 1000, :] * area_frac[-1, 1000, :]).sum()
        # print("qv gcm", qv_gcm[-1,1000], "crm", qv_crm[-1,1000,:], "mean", torch.mean(qv_crm[-1,1000,:]), "weighted", weighted_mean)

        qn_mean_old = (qn_crm * area_frac).sum(dim=-1, keepdim=True)
        scale = torch.where(qn_mean_old == 0, torch.ones_like(qn_mean_old), qn_gcm / qn_mean_old)
        qn_crm = qn_crm * scale

        if self.pred_subgrid_temp:
          # shift, don't scale?
          if not self.use_fused_mlp: deltaT = self.mlp_t_crm(latent_state)
          deltaT = deltaT - (deltaT * area_frac).sum(dim=-1, keepdim=True) # enforce zero mean

          # Compute maximum allowable scalar scale factor to keep values in (Tmin, Tmax)
          Tmax = T_gcm + 8 
          Tmin = T_gcm - 8
          s_pos = (Tmax - T_gcm) / deltaT.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
          s_neg = (T_gcm-Tmin) / (-deltaT).max(dim=-1, keepdim=True).values.clamp(min=1e-8)  # distance to 0
          scale = torch.minimum(s_pos, s_neg).clamp(max=1.0)

          T_crm = T_gcm + scale*deltaT                             # add back grid mean
          # print("min max T crm", T_crm.min().item(), T_crm.max().item(), "mean", T_crm.mean().item())
          # print("min max T crm -1", T_crm[100,-1,:].min().item(), T_crm[100,-1,:].max().item())
          # print("min max T gcm", T_gcm.min().item(), T_gcm.max().item(), " ean", T_gcm.mean().item())
        else:
          T_crm = T_gcm 

        # if not self.use_mp_constraint:
        #   qliq_crm = self.softplus(self.mlp_qliq_crm(latent_state)) 
        #   qice_crm = self.softplus(self.mlp_qice_crm(latent_state)) 

        #   qliq_mean_old = (qliq_crm * area_frac).sum(dim=-1, keepdim=True)
        #   scale = torch.where(qliq_mean_old == 0, torch.ones_like(qliq_mean_old), qliq_gcm / qliq_mean_old)
        #   qliq_crm = qliq_crm * scale

        #   qice_mean_old = (qice_crm * area_frac).sum(dim=-1, keepdim=True)
        #   scale = torch.where(qice_mean_old == 0, torch.ones_like(qice_mean_old), qice_gcm / qice_mean_old)
        #   qice_crm = qice_crm * scale

        # --------------- 2. Compute vertical fluxes -------------------
        # 2.1. Sub-grid luxes and resulting temperature change
        if not self.use_fused_mlp:
          flux1     = self.mlp_massflux(rnn2out)
          eddy_diff = self.mlp_eddy_diff(rnn2out)

        zeroes_single_level = torch.zeros(1, batch_size, self.nreg, device=inputs_denorm.device)

        preslay_diff0 = play[self.ilev_crm:] - play[self.ilev_crm-1:-1]
        flux_net_H = eddy_diff*(self.cp/self.g)*T_crm*preslay_diff0 #  cp/g · T · Δp 

        if self.pred_subgrid_temp:
          zer = zeroes_single_level
        else:
          zer = torch.zeros(1, batch_size, 1, device=inputs_denorm.device)
        flux_net_H = torch.cat((zer,flux_net_H[0:-1], zer),dim=0)
        flux_t_dp = (scaling_factor/self.cp)*( (flux_net_H[1:] - flux_net_H[0:-1]) * one_over_pres_diff) 
        del flux_net_H, eddy_diff

        flux_mult_coeff = 3.0e5 # just some scaling to help learning
        flux_net_qv = flux_mult_coeff*flux1*qv_crm         
        flux_net_qn = flux_mult_coeff*flux1*qn_crm
        if self.ice_sedimentation:
          if self.use_mp_constraint:
            if not self.use_fused_mlp:
              qice_crm = self.mlp_qice_crm(latent_state)
            qice_crm  = self.softplus(qice_crm)
            qi_mean_old = (qice_crm * area_frac).sum(dim=-1, keepdim=True)
            scale = torch.where( #  rescale to enforce constraint exactly
                qi_mean_old == 0, torch.ones_like(qi_mean_old), qice_gcm / qi_mean_old)
            qice_crm = qice_crm * scale       

          if not self.use_fused_mlp:
            sed = self.mlp_sed_qn_crm(rnn2out)
          sed = torch.relu(sed)
          sed = sed*self.g*qice_crm*torch.reshape(self.yscale_lev[self.ilev_crm:,2],(-1,1,1))
          sedimentation = torch.sum( area_frac[-1]*sed[-1], -1)
          sed = torch.cat((zeroes_single_level,sed),dim=0)
          sed_qn_dp = scaling_factor*( (sed[1:] - sed[0:-1]) * one_over_pres_diff) 
          # del qice_crm
        else:
          sedimentation = 0

        # Enforce zero transport out of the column: flux is zero at surface and top-of-atmosphere
        flux_net_qv = torch.cat((zeroes_single_level,flux_net_qv[0:-1], zeroes_single_level),dim=0)
        flux_qv_dp = scaling_factor*( (flux_net_qv[1:] - flux_net_qv[0:-1]) * one_over_pres_diff) 

        flux_net_qn = torch.cat((zeroes_single_level,flux_net_qn[0:-1], zeroes_single_level),dim=0)
        flux_qn_dp = scaling_factor*( (flux_net_qn[1:] - flux_net_qn[0:-1]) * one_over_pres_diff) 

        del flux1, flux_net_qv, flux_net_qn

        # --------------- 3. Compute MP rates -------------------
        #   3.1: Predict rates with nonlocal MLPs
        if not self.use_fused_mlp: dqv_evap_prec = self.mlp_evap_prec_crm(rnn2out)
        dqv_evap_prec       = torch.relu(dqv_evap_prec) + 1.0e-6 # force positive
        if not self.use_fused_mlp: dq_cond_evap_vapor  = self.mlp_evap_cond_vapor_crm(rnn2out)
        if self.use_clear_sky_region:
          dq_cond_evap_vapor = torch.cat((zeroes_lev, dq_cond_evap_vapor),dim=-1)

        if self.store_precip: # Relate evaporated precipitation to stored precipitation here?
          # P_old_vertical = rnn_mem[:,self.ilev_crm:,0] 
          P_old_vertical = out[:,:,2] # self.mlp_prec_vertical(rnn2out)
          P_old_vertical = torch.softmax(P_old_vertical, dim=0) * P_old.unsqueeze(0) # sums to P_old
          dqv_evap_prec = dqv_evap_prec*P_old_vertical.unsqueeze(2) # P_old.unsqueeze(1)

        # Accretion + autoconversion. 
        # To enforce dependence on existing cloud water (more water --> more conversion), 
        # we predict "alpha" (usually a tunable parameter in MP schemes) and multiply with existing cloud water
        if not self.use_fused_mlp:
          alpha = self.mlp_mp_aa_crm(rnn2out) 
        alpha = torch.relu(alpha) #+ 1.0e-6 # force positive

        dqn_aa = alpha*qn_crm*torch.reshape(self.yscale_lev[self.ilev_crm:,2],(-1,1,1)) 
        # If simulations have too much cloud water, might help to enforce nonlinear dependence on qn
        # dqn_aa = alpha*torch.pow(qn_crm, 1.5)*torch.reshape(self.yscale_lev[self.ilev_crm:,2],(-1,1,1)) 

        #   3.2: Clamp values to enforce positivity of state variables 
        # first ensure positive qn by clamping dq_cond_evap_vapor
        if self.ice_sedimentation:
            ice_sed_term = sed_qn_dp
        else:
            ice_sed_term = 0 
            
        minval = -(self.yscale_lev[self.ilev_crm:,2:3].unsqueeze(2)*qn_crm/1200) - flux_qn_dp + dqn_aa - ice_sed_term
        dq_cond_evap_vapor = torch.clamp(dq_cond_evap_vapor, min=minval)

        # then ensure positive qv by clamping dqv_evap_prec
        minval = -(self.yscale_lev[self.ilev_crm:,1:2].unsqueeze(2)*qv_crm/1200) - flux_qv_dp + dq_cond_evap_vapor
        dqv_evap_prec = torch.clamp(dqv_evap_prec, min=minval)

        # maximum cloud water limit, make sure qn_new doesn't exceed qn_max
        # dqn_normed < yscale*(qnmax - qnold)/1200
        # flux_qn_dp + dq_cond_evap_vapor   - dqn_aa < yscale*(qnmax - qnold)/1200
        # flux_qn_dp + dq_cond_evap_vapor < yscale*(qnmax - qnold)/1200 + dqn_aa
        #  dqn_aa > flux_qn_dp + dq_cond_evap_vapor -yscale*(qnmax - qnold)/1200 
        qn_max = 0.0006
        if self.ice_sedimentation:
            minval = flux_qn_dp + dq_cond_evap_vapor + sed_qn_dp -(self.yscale_lev[self.ilev_crm:,2:3].unsqueeze(2)*(qn_max - qn_crm)/1200) 
        else:
            minval = flux_qn_dp + dq_cond_evap_vapor -(self.yscale_lev[self.ilev_crm:,2:3].unsqueeze(2)*(qn_max - qn_crm)/1200) 
        dqn_aa = torch.clamp(dqn_aa, min=minval)    

        # --------------- 4. Conservation equations -------------------
        # First the sub-grid tendencies are computed, and then the GCM tendencies are computed using area fractions

        #                 (cond-evap)<0 from vapor,      evap. from prec. both add water vapor  
        dqv_crm =  flux_qv_dp - dq_cond_evap_vapor     + dqv_evap_prec
        dqn_crm =  flux_qn_dp + dq_cond_evap_vapor     - dqn_aa # Autoconversion removes cloud water

        if self.ice_sedimentation: 
          dqn_crm =  dqn_crm + sed_qn_dp 

        # Temperature tendency: moist physics contribution is due to flux...
        dT_crm  =  flux_t_dp
        # ...and condensation - evaporation:
        if self.pred_subgrid_liq_frac or self.pred_subgrid_temp:
          # How should we compute latent heat release?  
          # The sub-grid liquid fraction will matter for radiation (due to very different optical properties for ice vs liquid cloud),
          # to which we pass this variable if available, and it also matters slightly for the latent heating computed here
          # it may be difficult to diagnose it via T_crm which is poorly constrained - instead, predict liq_frac_crm directly with a NN?
          if self.pred_subgrid_liq_frac:
            liq_frac_crm = F.sigmoid(self.mlp_liq_frac_crm(rnn2out))
          elif self.pred_subgrid_temp:
            # temp = T_gcm.squeeze() + (torch.sum(area_frac*dT_crm, 2)/self.yscale_lev[self.ilev_crm:,0:1]) * 1200
            # liq_frac    = torch.unsqueeze(self.temperature_scaling(temp),2); ice_frac = 1 - liq_frac
            temp = T_crm + dT_crm/self.yscale_lev[self.ilev_crm:,0:1].unsqueeze(2) * 1200
            liq_frac_crm    = self.temperature_scaling(temp)
          ice_frac_crm = 1 - liq_frac_crm
          net_condensation_crm = (1/self.cp)*((liq_frac_crm*self.Lv + ice_frac_crm*self.Ls)*dq_cond_evap_vapor - self.Lv*dqv_evap_prec)  
        else:
          # Here we use the grid-mean liquid fraction when computing latent heat. This is an approximation because it ignores sub-grid variability in liquid 
          # cloud fraction, but should not matter too much for the purposes of latent heat from phase changes as Ls and Lv are quite similar
          temp_updated = T_gcm.squeeze() + dT_crm.squeeze()/self.yscale_lev[self.ilev_crm:,0:1] * 1200
          liq_frac    = torch.unsqueeze(self.temperature_scaling(temp_updated),2); ice_frac = 1 - liq_frac # Liquid cloud fraction is a simple linear function of temperature following Hu et al. 2025
          dq_cond_evap_vapor_s = torch.sum(area_frac*dq_cond_evap_vapor, 2, keepdim=True)
          dqv_evap_prec_s      = torch.sum(area_frac*dqv_evap_prec, 2, keepdim=True)
          net_condensation_crm = (1/self.cp)*((liq_frac*self.Lv + ice_frac*self.Ls)*dq_cond_evap_vapor_s - self.Lv*dqv_evap_prec_s)
          liq_frac_crm = liq_frac

        # undo humidity-scaling (terms like dq_cond_evap have this) and apply temperature-scaling to get heating
        net_condensation_crm = (net_condensation_crm/self.yscale_lev[self.ilev_crm:,1:2].unsqueeze(2)) * self.yscale_lev[self.ilev_crm:,0:1].unsqueeze(2)
        # print("mean max cond crm", net_condensation_crm.abs().mean().item(), net_condensation_crm.abs().max().item())
        # print("mean max dT crm 1", dT_crm.abs().mean().item(), dT_crm.abs().max().item())
        dT_crm = dT_crm + net_condensation_crm 

        dT = torch.sum(area_frac*dT_crm, 2, keepdim=True)
          
        # Water vapor
        dqv = torch.sum(area_frac*dqv_crm, 2, keepdim=True)
        # Cloud tendencies
        dqn = torch.sum(area_frac*dqn_crm, 2, keepdim=True) 

        #                              precipitation  source,       sink    (signs already reversed w.r.t. above)
        d_precip_sourcesink    = torch.sum(area_frac*(dqn_aa      - dqv_evap_prec),2)
        # This *should* be positive to avoid negative precipitation!

        if self.condense_supersaturated_water and self.use_mp_constraint:
            qv_new = torch.relu(qv_gcm + 1200*dqv/self.yscale_lev[self.ilev_crm:,1:2].unsqueeze(2))
            temp = torch.relu(T_gcm + 1200*dT/self.yscale_lev[self.ilev_crm:,0:1].unsqueeze(2))
            qv_excess = (1/1200) * self.specific_to_relative_humidity_torch_cc(qv_new, temp, play[self.ilev_crm:], return_excess=True)
            # print("mean max qv ex", qv_excess.mean().item(), qv_excess.max().item())
            dqv = dqv -  qv_excess*self.yscale_lev[self.ilev_crm:,1:2].unsqueeze(2)
            dqn = dqn +  qv_excess*self.yscale_lev[self.ilev_crm:,2:3].unsqueeze(2)
            if self.pred_subgrid_liq_frac or self.pred_subgrid_temp:
              liq_frac    = self.temperature_scaling(temp); ice_frac = 1 - liq_frac
            net_condensation =  (1/self.cp)*((liq_frac*self.Lv + ice_frac*self.Ls)*qv_excess)* self.yscale_lev[self.ilev_crm:,0:1].unsqueeze(2)
            # print("mean max dT", ouTlay_new[:,self.ilev_crm:,0:1].mean().item(), ouTlay_new[:,self.ilev_crm:,0:1].max().item())
            # print("mean max cond", net_condensation.mean().item(), net_condensation.max().item())
            dT  = dT  + net_condensation

        # --------------- 5. Precipitation -------------------
        water_new = torch.sum((self.one_over_g*pres_diff.squeeze()*d_precip_sourcesink),0)  

        if self.store_precip:
          water_new = P_old + water_new
          prec_negative = torch.relu(-water_new) # punish model for diagnosing negative precip from column water changes?
          water_new = torch.relu(water_new)
          precc_release_fraction = torch.sigmoid(self.mlp_precip_release(last_h)).squeeze()
          water_released = precc_release_fraction*water_new
          water_stored  = water_new*(1-precc_release_fraction)
          # Just clipping the stored water here is incorrect, because we break the mass conservation! 
          # Instead compute the excess and add it to precipitation?
          # We need some physical limit on the amount of falling precipitation in the column
          Tsfc = inputs_denorm[-1,:,0]
          Pmax = 1000 *  self.yscale_sca[3] * 5.58e-18*torch.exp(0.077*Tsfc) # approximate fit from data
          water_excess = torch.relu(water_stored - Pmax)
          water_stored = water_stored - water_excess
          water_stored_lev = torch.unsqueeze(water_stored,dim=0)
          water_stored_lev = torch.unsqueeze(torch.repeat_interleave(water_stored_lev,self.nlev_mem,dim=0),dim=2)
          rnn_mem = torch.cat((rnn_mem[:,:,0:self.nh_mem], water_stored_lev),dim=2)
          precip = sedimentation + water_released + water_excess # - prec_negative
        else:
          prec_negative = torch.relu(-water_new) # punish model for diagnosing negative precip from column water changes?
          water_new = torch.relu(water_new)
          precip =  sedimentation + water_new  # <-- we already reversed signs in d_precip_sourcesink

        precc = (precip/1000).unsqueeze(1) # Total precip (rain+snow)
        temp_sfc = inputs_denorm[-1,:,0:1]
        snowfrac = self.temperature_scaling_precip(temp_sfc)
        precsc = snowfrac*precc # Snow

        # Finally, update subgrid values for radiation
        if self.use_physrad:
          if self.update_states_for_rad:
            qv_crm = torch.relu(qv_crm + 1200*dqv_crm/self.yscale_lev[self.ilev_crm:,1:2].unsqueeze(2))
            qn_crm = torch.relu(qn_crm + 1200*dqn_crm/self.yscale_lev[self.ilev_crm:,2:3].unsqueeze(2))
            # T_crm  = torch.relu(T_crm  + 1200*dT_crm/self.yscale_lev[self.ilev_crm:,0:1].unsqueeze(2))

        ouTlay_new               = torch.zeros(self.nlev, batch_size, self.ny, device=device)
        #  mp_mode ==-1  ['ptend_t', 'dqv', 'dqn', 'liq_frac', 'ptend_u', 'ptend_v']
        #  mp_mode ==0   ['ptend_t', 'dqv', 'dqliq', "dqice", 'ptend_u', 'ptend_v']
        #  mp_mode ==1   ['ptend_t', 'dqv', 'dqn',            'ptend_u', 'ptend_v']
        ouTlay_new[self.ilev_crm+2:,:,-2:] = out[2:,:,-2:] # winds are predicted with pure ML

        # if self.allow_extra_heating:
        #   ouTlay_new[self.ilev_crm+2:,:,0] = out[2:,:,0]
        # ignore top two layers of the CRM here? These are ignored when adding CRM tendencies to GCM in original simulations?
        if self.allow_extra_heating:
          ouTlay_new[self.ilev_crm:,:,0:1] = out[:,:,0:1] + dT
        else:
          ouTlay_new[self.ilev_crm:,:,0:1] = dT
        ouTlay_new[self.ilev_crm:,:,1:2] = dqv
        if self.use_mp_constraint: 
          ouTlay_new[self.ilev_crm:,:,2:3] = dqn
        else:
          ouTlay_new[self.ilev_crm:,:,2] = dqliq
          ouTlay_new[self.ilev_crm:,:,3] = dqice

        return ouTlay_new, precc, precsc, rnn_mem, liq_frac_crm, qv_crm, qn_crm, area_frac, prec_negative

    @torch.jit.unused
    def _run_gas_optics(self, model, x_gas, col_dry):
        return checkpoint(model, x_gas, col_dry, use_reentrant=False)

    def get_col_dry(self, delta_plev, vmr_h2o):
      # Compute path number of dry air molecules in a column N (mol m−2)
      m_dry, m_h2o = 0.028964, 0.018016
      N_A, g = 6.02214076e23, 9.80665
      col_dry = delta_plev * N_A * 1e-4 / (g * (m_dry + m_h2o * vmr_h2o))
      return col_dry

    def e3sm_cloud_optics_sw(
        self,
        re: torch.Tensor,
        kind: str,
        return_4band: bool = False,
        sqrt_coalb_blend: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      if kind == "liquid":
        c = self.slingo_liq_coeffs
        re_um = re.clamp(4.2, 16.0)
      elif kind == "ice":
        c = self.ec_ice_coeffs
        re_um = re.clamp(13.0, 130.0)
      else:
        raise ValueError(f"Invalid cloud kind: {kind}")

      # Native 4 Slingo/Ebert-Curry bands: (..., 4)
      k4 = c[0] + c[1] / re_um
      coalb4 = (c[2] + re_um * c[3]).clamp(min=1e-6)
      g4 = c[4] + re_um * c[5]

      if return_4band:
        return k4, 1.0 - coalb4, g4

      W = self.sw_cld_W_gpt
      k = k4 @ W
      g = g4 @ W
      if sqrt_coalb_blend:
        ssa = 1.0 - (torch.sqrt(coalb4) @ W).square()
      else:
        ssa = 1.0 - (coalb4 @ W)

      return k, ssa, g

    def _sw_phase_moments(
        self,
        re: torch.Tensor,
        kind: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      k, ssa, g = self.e3sm_cloud_optics_sw(re, kind=kind, return_4band=self.map_e3sm_cloud_optics)
      ksca = k * ssa
      kscag = ksca * g
      if self.map_e3sm_cloud_optics:
        k = self.cloud_optics_sw_expand(k)
        ksca = self.cloud_optics_sw_expand(ksca)
        kscag = self.cloud_optics_sw_expand(kscag)
      return k, ksca, kscag

    def _sw_cloud_optics_e3sm(
        self,
        cldpath_liq_sw: torch.Tensor,
        cldpath_ice_sw: torch.Tensor,
        liq_eff_rad: torch.Tensor,
        ice_eff_rad: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
      k_liq, ksca_liq, kscag_liq = self._sw_phase_moments(liq_eff_rad, "liquid")
      k_ice, ksca_ice, kscag_ice = self._sw_phase_moments(ice_eff_rad, "ice")

      if self.experimental_rad:  # TripleClouds style with explicit (..., ng, nregion)
        cldpath_liq_sw = cldpath_liq_sw.unsqueeze(2)
        cldpath_ice_sw = cldpath_ice_sw.unsqueeze(2)
        k_liq, ksca_liq, kscag_liq = k_liq.unsqueeze(3), ksca_liq.unsqueeze(3), kscag_liq.unsqueeze(3)
        k_ice, ksca_ice, kscag_ice = k_ice.unsqueeze(3), ksca_ice.unsqueeze(3), kscag_ice.unsqueeze(3)

      tau_sw_cld = cldpath_liq_sw * k_liq + cldpath_ice_sw * k_ice
      tau_sw_scat_cld = cldpath_liq_sw * ksca_liq + cldpath_ice_sw * ksca_ice
      g_tau_scat_sw_cld = cldpath_liq_sw * kscag_liq + cldpath_ice_sw * kscag_ice
      return tau_sw_cld, tau_sw_scat_cld, g_tau_scat_sw_cld
          
    def _compute_cloud_eff_rad(
        self, Tlay_new: torch.Tensor, inputs_aux: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
      batch_size = Tlay_new.shape[1]
      Tlay_crm_flat = Tlay_new[self.ilev_crm:].reshape(-1)
      ice_eff_rad = self.reitab(Tlay_crm_flat).view(self.nlev_crm, batch_size, 1)

      icefrac  = inputs_aux[:, 12].unsqueeze(0).expand(self.nlev_crm, batch_size).reshape(-1)
      landfrac = inputs_aux[:, 13].unsqueeze(0).expand(self.nlev_crm, batch_size).reshape(-1)
      snowh    = inputs_aux[:, 15].unsqueeze(0).expand(self.nlev_crm, batch_size).reshape(-1)
      liq_eff_rad = self.reltab(Tlay_crm_flat, landfrac, icefrac, snowh).view(
          self.nlev_crm, batch_size, 1
      )
      return ice_eff_rad, liq_eff_rad

    def _sample_cloud_paths(
        self,
        qn_crm: torch.Tensor,
        liq_frac_crm: torch.Tensor,
        area_frac: torch.Tensor,
        delta_plev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
      batch_size = qn_crm.shape[1]
      has_subgrid_liq = self.pred_subgrid_liq_frac or self.pred_subgrid_temp

      if self.use_mcica:
        if self.use_clear_sky_region:
          nreg = self.nreg - 1
          p = area_frac[:, :, 1:]
          p_sum = p.sum(dim=-1, keepdim=True)
          # Guard against 100% clear-sky levels (p_sum == 0) which cause NaNs in multinomial
          p = torch.where(
              p_sum > 0.0,
              p / p_sum.clamp(min=1e-8),
              torch.full_like(p, 1.0 / float(nreg)),
          )
          qn_src = qn_crm[:, :, 1:]
          liq_src = liq_frac_crm[:, :, 1:] if has_subgrid_liq else liq_frac_crm
        else:
          nreg = self.nreg
          p = area_frac
          qn_src = qn_crm
          liq_src = liq_frac_crm

        p_flat = p.reshape(-1, nreg)
        qn_flat = qn_src.reshape(-1, nreg)

        do_stratified_sampling = False
        if not do_stratified_sampling:
          indices_lw = torch.multinomial(p_flat, num_samples=self.ng_lw, replacement=True)
          if self.ng_lw != self.ng_sw:
            indices_sw = torch.multinomial(p_flat, num_samples=self.ng_sw, replacement=True)
          else:
            indices_sw = indices_lw
        else:
          indices_lw = self.stratified_sample(p_flat, self.ng_lw, shuffle=True)
          if self.ng_lw != self.ng_sw:
            indices_sw = self.stratified_sample(p_flat, self.ng_sw, shuffle=True)
          else:
            indices_sw = indices_lw

        qn_lw = torch.gather(qn_flat, dim=-1, index=indices_lw).view(self.nlev_crm, batch_size, self.ng_lw)
        if self.ng_lw != self.ng_sw:
          qn_sw = torch.gather(qn_flat, dim=-1, index=indices_sw).view(self.nlev_crm, batch_size, self.ng_sw)
        else:
          qn_sw = qn_lw

        if has_subgrid_liq:
          liq_flat = liq_src.reshape(-1, nreg)
          liq_lw = torch.gather(liq_flat, dim=-1, index=indices_lw).view(self.nlev_crm, batch_size, self.ng_lw)
          if self.ng_lw != self.ng_sw:
            liq_sw = torch.gather(liq_flat, dim=-1, index=indices_sw).view(self.nlev_crm, batch_size, self.ng_sw)
          else:
            liq_sw = liq_lw
        else:
          liq_lw = liq_src
          liq_sw = liq_src
      else:
        qn_lw, qn_sw = qn_crm, qn_crm
        liq_lw, liq_sw = liq_frac_crm, liq_frac_crm

      mass_factor = 1000.0 * (delta_plev[self.ilev_crm:] / self.g)
      cldpath_tot_lw = mass_factor * qn_lw
      cldpath_liq_lw = liq_lw * cldpath_tot_lw
      cldpath_ice_lw = (1.0 - liq_lw) * cldpath_tot_lw

      if self.use_mcica and self.ng_lw != self.ng_sw:
        cldpath_tot_sw = mass_factor * qn_sw
        cldpath_liq_sw = liq_sw * cldpath_tot_sw
        cldpath_ice_sw = (1.0 - liq_sw) * cldpath_tot_sw
      else:
        cldpath_liq_sw = cldpath_liq_lw
        cldpath_ice_sw = cldpath_ice_lw

      return cldpath_liq_lw, cldpath_ice_lw, cldpath_liq_sw, cldpath_ice_sw

    def _prepare_qv_subgrid_sample_two(
        self,
        vmr_h2o_raw: torch.Tensor,
        qv_crm: torch.Tensor,
        area_frac: torch.Tensor,
        delta_plev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # return_p1= False,
    # ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
      nlev = vmr_h2o_raw.shape[0]
      batch_size = vmr_h2o_raw.shape[1]
      vmr_h2o_top = vmr_h2o_raw[:self.ilev_crm]

      qv_crm_clamped = torch.clamp(qv_crm, max=0.05)
      vmr_h2o_crm = (qv_crm_clamped / (1.0 - qv_crm_clamped)) * 1.608079364

      idx = torch.topk(area_frac, 2, dim=-1).indices
      vmr_sorted = torch.gather(vmr_h2o_crm, dim=-1, index=idx)

      vmr_1_raw = torch.cat((vmr_h2o_top, vmr_sorted[:, :, 0:1]), dim=0).contiguous()
      vmr_2_raw = torch.cat((vmr_h2o_top, vmr_sorted[:, :, 1:2]), dim=0).contiguous()

      # Compute col_dry using physical (untransformed) vmr_h2o
      col_dry_1 = self.get_col_dry(delta_plev, vmr_1_raw).reshape(nlev, batch_size, 1)
      col_dry_2 = self.get_col_dry(delta_plev, vmr_2_raw).reshape(nlev, batch_size, 1)

      vmr_h2o_1 = torch.sqrt(torch.sqrt(vmr_1_raw))
      vmr_h2o_2 = torch.sqrt(torch.sqrt(vmr_2_raw))
      return vmr_h2o_1, vmr_h2o_2, col_dry_1, col_dry_2
    
      # # if return_p1:
      # af_sorted = torch.gather(area_frac, dim=-1, index=idx)  
      # a1 = af_sorted[..., 0:1]
      # a2 = af_sorted[..., 1:2]
      # p1 = a1 / (a1 + a2).clamp(min=1e-12)
      # p1 = torch.cat((torch.ones_like(vmr_h2o_top),p1),dim=0)
      # return vmr_h2o_1, vmr_h2o_2, col_dry_1, col_dry_2, p1


    def _prepare_qv_subgrid(
        self,
        vmr_h2o_raw: torch.Tensor,
        qv_crm: torch.Tensor,
        delta_plev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
      nlev = vmr_h2o_raw.shape[0]
      batch_size = vmr_h2o_raw.shape[1]
      vmr_h2o_top = vmr_h2o_raw[:self.ilev_crm]

      qv_crm_clamped = torch.clamp(qv_crm, max=0.05)
      vmr_h2o_crm = (qv_crm_clamped / (1.0 - qv_crm_clamped)) * 1.608079364

      vmr_h2o_top_rep = torch.repeat_interleave(vmr_h2o_top, self.nreg, dim=-1)
      vmr_h2o_subgrid = torch.cat((vmr_h2o_top_rep, vmr_h2o_crm), dim=0).contiguous()

      col_dry_subgrid = self.get_col_dry(delta_plev, vmr_h2o_subgrid).reshape(nlev, batch_size, self.nreg)
      col_dry_1,col_dry_2,col_dry_3 = col_dry_subgrid.chunk(3,dim=-1)
      vmr_h2o_subgrid = torch.sqrt(torch.sqrt(vmr_h2o_subgrid))
      vmr_h2o_1, vmr_h2o_2,vmr_h2o_3 = vmr_h2o_subgrid.chunk(3,dim=-1)
      return vmr_h2o_1, vmr_h2o_2, vmr_h2o_3,  col_dry_1,col_dry_2,col_dry_3
    
    def _compute_lw_planck_sources(
        self,
        pfrac: torch.Tensor,     # [nlay, ncol, ng] or [nlay, ncol, ng, nreg]
        tlev: torch.Tensor,      # [nlev, ncol] or [nlev, ncol, 1]
        tlay: torch.Tensor,      # [nlay, ncol] or [nlay, ncol, 1]
        lwup_sfc: torch.Tensor,  # [ncol] or [ncol, 1]
        area_frac: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gopt = self.gas_optics_model_lw
        t_lev = tlev.squeeze(-1) if tlev.ndim == 3 else tlev
        t_lay = tlay.squeeze(-1) if tlay.ndim == 3 else tlay
        up_sfc = lwup_sfc.squeeze(-1) if lwup_sfc.ndim == 2 else lwup_sfc

        use_table = self.use_existing_gas_optics_lw and (gopt.is_rrtmgp or gopt.needs_planck_table)
        pfrac_pi = torch.pi * pfrac

        nlev, ncol = t_lev.shape
        nlay = nlev-1
        if use_table:
            table = self.totplnk_ntemp_ng  # [ntemp, ng]
            ntemp, ng = table.shape
            total_z = nlev + nlay + 1

            # up_sfc is broadband flux in W/m^2 (sigma * T_sfc^4), invert for T_sfc
            t_sfc = torch.pow(torch.clamp(up_sfc / 5.670374419e-8, min=1.0), 0.25)
            temps = torch.cat([t_lev, t_lay, t_sfc.unsqueeze(0)], dim=0)  # [nlev + nlay + 1, ncol]

            scaled = (temps - gopt.temp_ref_min_planck) / gopt.totplnk_delta
            idx0 = torch.clamp(scaled.to(torch.int64), 0, ntemp - 2)
            frac = torch.clamp(scaled - idx0.to(temps.dtype), 0.0, 1.0).unsqueeze(-1)
            idx1 = idx0 + 1

            p0 = torch.index_select(table, 0, idx0.reshape(-1)).view(total_z, ncol, ng)
            p1 = torch.index_select(table, 0, idx1.reshape(-1)).view(total_z, ncol, ng)
            planck_all = p0 + frac * (p1 - p0)

            planck_gpt_lev = planck_all[:nlev]               # zero-copy view
            planck_gpt_lay = planck_all[nlev : nlev + nlay]  # zero-copy view
            planck_gpt_sfc = planck_all[nlev + nlay]
        else:
            planck_gpt_lev = self.outgoing_lw(t_lev).unsqueeze(2)
            planck_gpt_lay = self.outgoing_lw(t_lay).unsqueeze(2)
            planck_gpt_sfc = up_sfc.unsqueeze(1)

        if area_frac is not None:
          # if pfrac.ndim == 4:
          planck_gpt_lev = planck_gpt_lev.unsqueeze(-1)
          planck_gpt_lay = planck_gpt_lay.unsqueeze(-1)
          planck_gpt_sfc = planck_gpt_sfc.unsqueeze(-1)
          area_frac_toa  = torch.zeros(self.ilev_crm, ncol, self.nreg, device=pfrac.device)
          area_frac_toa[:,:,0] = 1.0
          af = torch.cat((area_frac_toa,area_frac),dim=0).unsqueeze(2)
          # [nlay, ncol, ng, nreg] = pfrac[nlay,ncol,ng,nreg] * area_frac[nlay,ncol,1,nreg] source_gpt_lev[nlay, ncol, 1, 1]
          planck_top = pfrac_pi * af * planck_gpt_lev[:-1]
          planck_bot = pfrac_pi * af * planck_gpt_lev[1:]
          planck_lay = pfrac_pi * af * planck_gpt_lay
          source_sfc = pfrac_pi[-1] * af[-1]  * planck_gpt_sfc
        else:
          planck_top = pfrac_pi * planck_gpt_lev[:-1]
          planck_bot = pfrac_pi * planck_gpt_lev[1:]
          planck_lay = pfrac_pi * planck_gpt_lay
          source_sfc = pfrac_pi[-1] * planck_gpt_sfc

        return planck_top, planck_bot, planck_lay, source_sfc

    @torch.compile(dynamic=False)
    def rad_optical_props(
        self,
        inputs_main,
        inputs_aux0,
        inputs_denorm,
        play,
        plev,
        delta_plev,
        rnn_mem,
        liq_frac_crm,
        qv_crm,
        qn_crm,
        Tlay_new,
        qv_new,
        qn_new,
        area_frac,
    ):
      """
      Prediction of atmospheric (gas + cloud) optical properties for SW and LW.
      Fully parallelizable (no vertical loops).
      """
      nlev, batch_size, _ = inputs_main.shape
      device = inputs_main.device
      inputs_aux = (inputs_aux0 * self.xdiv_sca) + self.xmean_sca

      # # Shared atmospheric state
      # vmr_h2o_raw = (qv_new / (1.0 - qv_new)) * 1.608079364  # mol_weight_air / mol_weight_h2o

      # Shared atmospheric state
      inv_dry_air = 1.0 / (1.0 - qv_new)
      vmr_h2o_raw = (qv_new * inv_dry_air) * 1.608079364  # M_dry / M_h2o
      col_dry = self.get_col_dry(delta_plev, vmr_h2o_raw).reshape(nlev, batch_size, 1)
      log_play = torch.log(play)
      ice_eff_rad, liq_eff_rad = self._compute_cloud_eff_rad(Tlay_new, inputs_aux)

      # CLIMSIM DOC INCORRECT: pbuf_ozone, pbuf_CH4, and pbuf_N2O are moist mass mixing ratios (kg/kg).
      # Convert to dry-air volume mixing ratios (mol/mol) via (mmr / (1 - qv)) * (M_dry / M_gas).
      vmr_o3_raw  = inputs_denorm[:, :, 12:13] * inv_dry_air * (28.964 / 48.000)
      vmr_ch4_raw = inputs_denorm[:, :, 13:14] * inv_dry_air * (28.964 / 16.043)
      vmr_n2o_raw = inputs_denorm[:, :, 14:15] * inv_dry_air * (28.964 / 44.013)

      use_any_existing = self.use_existing_gas_optics_lw or self.use_existing_gas_optics_sw
      use_any_new_optics = not (self.use_existing_gas_optics_lw and self.use_existing_gas_optics_sw)

      # Precompute inputs needed by pre-existing gas optics + cloud optics
      if use_any_existing:
        vmr_h2o = torch.sqrt(torch.sqrt(vmr_h2o_raw))
        o3  = torch.sqrt(torch.sqrt(vmr_o3_raw))
        ch4 = vmr_ch4_raw
        n2o = vmr_n2o_raw
        co2 = torch.full((nlev, batch_size, 1), 388.7e-6, device=device)


        if self.include_qv_variability or self.include_qv_variability_det:
          if self.using_three_regions and self.include_qv_variability_det_lw:
            vmr_h2o_1, vmr_h2o_2, vmr_h2o_3, col_dry_1, col_dry_2, col_dry_3  = self._prepare_qv_subgrid(
                            vmr_h2o_raw, qv_crm, delta_plev)
          else:
            # vmr_h2o_1, vmr_h2o_2, col_dry_1, col_dry_2, p1 = self._prepare_qv_subgrid_sample_two(
            #     vmr_h2o_raw, qv_crm, area_frac, delta_plev)
            vmr_h2o_1, vmr_h2o_2, col_dry_1, col_dry_2 = self._prepare_qv_subgrid_sample_two(
                vmr_h2o_raw, qv_crm, area_frac, delta_plev)

          # Should we do something else here if experimental_rad=True?
          # Instead of sampling different subgrid qv values using two passes with the gas optics,
          # and sampling randmoly from the two gas optics arrays, we could call gas optics for each
          # nreg and assign to (ng,nreg)  arrays

          # print("shape vmr raw", vmr_h2o_raw.shape, "1", vmr_h2o_1.shape, "area", area_frac.shape)

        if self.use_e3sm_cloud_optics:
          cldpath_liq_lw, cldpath_ice_lw, cldpath_liq_sw, cldpath_ice_sw = self._sample_cloud_paths(
              qn_crm, liq_frac_crm, area_frac, delta_plev
          )
          x_cld = torch.empty(0, device=device)
          cldpath_nn = torch.empty(0, device=device)
        else:
          empty = torch.empty(0, device=device)
          cldpath_liq_lw, cldpath_ice_lw, cldpath_liq_sw, cldpath_ice_sw = empty,empty,empty,empty
          Tlay_new_crm = (Tlay_new[self.ilev_crm:] - 160.0) / 180.0
          x_cld = torch.cat((Tlay_new_crm, ice_eff_rad / 125.0, liq_eff_rad / 13.5, rnn_mem), dim=2)
          cldpath_nn = 1000.0 * (delta_plev[self.ilev_crm:] / self.g) * qn_crm
      else:
        empty = torch.empty(0, device=device)
        vmr_h2o, o3, ch4, n2o, co2 = empty, empty, empty, empty, empty
        vmr_h2o_1, vmr_h2o_2, vmr_h2o_3, col_dry_1, col_dry_2, col_dry_3 = empty, empty, empty, empty, empty, empty
        cldpath_liq_lw, cldpath_ice_lw, cldpath_liq_sw, cldpath_ice_sw = empty, empty, empty, empty
        x_cld, cldpath_nn,p1 = empty, empty,empty

      # Precompute inputs needed by standalone MLP gas+cloud optics (if LW and/or SW uses it)
      if use_any_new_optics:
        qv_scaled = torch.sqrt(torch.sqrt(qv_new * 1.608079364)) / 0.497653
        temp_scaled = (Tlay_new - 160.0) / 180.0
        pres_scaled = (log_play - 0.00515) / 11.59485
        zer_1 = torch.zeros(self.ilev_crm, batch_size, 1, device=device)
        liq_rad_full = torch.cat((zer_1, liq_eff_rad / 13.5), dim=0)
        ice_rad_full = torch.cat((zer_1, ice_eff_rad / 250.0), dim=0)
        mem = torch.zeros(nlev, batch_size, self.nh_mem0, device=device)
        mem[self.ilev_crm:] = rnn_mem[:, :, 0:self.nh_mem0]
        qn_scaled = 1.0 - torch.exp(-qn_new * self.lbd_qn.reshape(-1, 1, 1))
        inputs_rad = torch.cat(
            (pres_scaled, temp_scaled, qv_scaled, qn_scaled, inputs_main[:, :, 12:15], liq_rad_full, ice_rad_full, mem),
            dim=2,
        )
      else:
        inputs_rad = torch.empty(0, device=device)

      # ==================== LONGWAVE GAS OPTICAL PROPERTIES ====================
      if self.use_existing_gas_optics_lw:
        zero_gases = torch.zeros(nlev, batch_size, 11, device=device)
        # prepare gas optics inputs [nlev, batch_size, nx] - first two dimensions should be collapsed in MLP computations 
        if self.include_qv_variability or self.include_qv_variability_det_lw:
          x_gas_1 = torch.cat((Tlay_new, log_play, vmr_h2o_1, o3, co2, ch4, n2o, zero_gases), dim=2)
          x_gas_1 = torch.relu((x_gas_1 - self.gas_optics_model_lw.xmin) / self.gas_optics_model_lw.xdiv)
          x_gas_2 = x_gas_1.clone()
          x_gas_2[:, :, 2:3] = torch.relu(
              (vmr_h2o_2 - self.gas_optics_model_lw.xmin[2:3]) / self.gas_optics_model_lw.xdiv[2:3]
          )
          if self.using_three_regions and self.include_qv_variability_det_lw:
              x_gas_3 = x_gas_2.clone()
              x_gas_3[:, :, 2:3] = torch.relu(
              (vmr_h2o_3 - self.gas_optics_model_lw.xmin[2:3]) / self.gas_optics_model_lw.xdiv[2:3]
          )       

          if not torch.jit.is_scripting() and self.training and torch.is_grad_enabled() and self.add_stochastic_layer:
            tau_lw1, pfrac1 = checkpoint(self.gas_optics_model_lw, x_gas_1, col_dry_1, use_reentrant=False)
            tau_lw2, pfrac2 = checkpoint(self.gas_optics_model_lw, x_gas_2, col_dry_2, use_reentrant=False)
            if self.using_three_regions and self.include_qv_variability_det_lw: 
              tau_lw3, pfrac3 = checkpoint(self.gas_optics_model_lw, x_gas_3, col_dry_3, use_reentrant=False)
          else:
            tau_lw1, pfrac1 = self.gas_optics_model_lw(x_gas_1, col_dry_1)
            tau_lw2, pfrac2 = self.gas_optics_model_lw(x_gas_2, col_dry_2)
            if self.using_three_regions and self.include_qv_variability_det_lw: 
              tau_lw3, pfrac3 = self.gas_optics_model_lw(x_gas_3, col_dry_3)

          tau_lw1 = torch.clamp(tau_lw1, min=1e-8)
          tau_lw2 = torch.clamp(tau_lw2, min=1e-8)
          if self.using_three_regions and self.include_qv_variability_det_lw: tau_lw3 = torch.clamp(tau_lw3, min=1e-8)

          if self.reduce_lw_gas_optics:
            pfrac1  = torch.softmax(self.gas_optics_lw_reduce2(pfrac1),dim=2)
            pfrac2  = torch.softmax(self.gas_optics_lw_reduce2(pfrac2),dim=2)
            tau_lw1 = 0.01 * self.softplus(self.gas_optics_lw_reduce1(tau_lw1))
            tau_lw2 = 0.01 * self.softplus(self.gas_optics_lw_reduce1(tau_lw2))

          if self.using_three_regions and self.include_qv_variability_det_lw: 
            # prepare tau_lw[nlev, batch_size, self.ng_sw, self.nreg]
            tau_lw = torch.stack((tau_lw1,tau_lw2,tau_lw3),dim=3)
            pfrac = torch.stack((pfrac1,pfrac2,pfrac3),dim=3)
          else:
            # prepare tau_lw[nlev, batch_size, self.ng_sw] by sampling from the two arrays [nlev, batch_size, self.ng_sw]
            mask = torch.rand_like(tau_lw1) < 0.5
            # mask = torch.rand_like(tau_lw1) < p1    
            tau_lw = torch.where(mask, tau_lw1, tau_lw2)
            pfrac  = torch.where(mask, pfrac1, pfrac2)
        else:
          x_gas = torch.cat((Tlay_new, log_play, vmr_h2o, o3, co2, ch4, n2o, zero_gases), dim=2)
          x_gas = torch.relu((x_gas - self.gas_optics_model_lw.xmin) / self.gas_optics_model_lw.xdiv)

          if not torch.jit.is_scripting() and self.training and torch.is_grad_enabled() and self.add_stochastic_layer:
            tau_lw, pfrac = checkpoint(self.gas_optics_model_lw, x_gas, col_dry, use_reentrant=False)
          else:
            tau_lw, pfrac = self.gas_optics_model_lw(x_gas, col_dry)

          tau_lw = torch.clamp(tau_lw, min=1e-9)
          if self.reduce_lw_gas_optics:
            pfrac  = torch.softmax(self.gas_optics_lw_reduce2(pfrac),dim=2)
            tau_lw = 0.01 * self.softplus(self.gas_optics_lw_reduce1(tau_lw))
          mask=None

        if self.printdebug:
          print("tau_lw min max mean", tau_lw.min().item(), tau_lw.max().item(), tau_lw.mean().item())
          print("pfrac min max mean", pfrac.min().item(), pfrac.max().item(), pfrac.mean().item())

        if self.use_e3sm_cloud_optics:
          # Slingo LW liquid (0.090361 m2/g) + Ebert-Curry LW ice
          # This scheme is GRAY - no spectral variation - probably a poor approximation but not our problem!
          # (Should be changed if this code is applied to another emulation target than E3SM-MMF)
          tau_lw_cld = (
              cldpath_liq_lw * 0.090361
              + cldpath_ice_lw * (0.005 + 1.0 / ice_eff_rad.clamp(13.0, 130.0))
          )
        else:
          tau_lw_cld = cldpath_nn * torch.relu(self.cloud_optics_lw(x_cld))

        # if self.include_qv_variability_det_lw: 
        #   tau_lw_cld = torch.repeat_interleave(tau_lw_cld.unsqueeze(2), self.ng_lw, dim=2) # (nlev, nb, self.ng_lw, nreg) 
        #   zeroes_lw   = torch.zeros(self.ilev_crm, batch_size, self.ng_lw, self.nreg, device=device)
        #   tau_lw = tau_lw + torch.cat((zeroes_lw, tau_lw_cld), dim=0)
        # else:
        #   if not self.use_mcica and (self.nreg != self.ng_lw): 
        #     tau_lw_cld = torch.repeat_interleave(tau_lw_cld, self.ng_lw // self.nreg, dim=2)

        #   zeroes_lw = torch.zeros(self.ilev_crm, batch_size, self.ng_lw, device=device)
        #   tau_lw = tau_lw + torch.cat((zeroes_lw, tau_lw_cld), dim=0)

        if self.include_qv_variability_det_lw:
          cld_add = tau_lw_cld.unsqueeze(2)  # [nlev_crm, batch_size, 1, nreg] -> broadcasts over ng_lw
          if not torch.is_grad_enabled():
            tau_lw[self.ilev_crm:].add_(cld_add)
          else:
            tau_lw = torch.cat((tau_lw[:self.ilev_crm], tau_lw[self.ilev_crm:] + cld_add), dim=0)
        else:
          if not self.use_mcica and (self.nreg != self.ng_lw):
            rep = self.ng_lw // self.nreg
            if not torch.is_grad_enabled():
              tau_lw[self.ilev_crm:].view(-1, batch_size, self.nreg, rep).add_(tau_lw_cld.unsqueeze(3))
            else:
              bot = (tau_lw[self.ilev_crm:].view(-1, batch_size, self.nreg, rep) + tau_lw_cld.unsqueeze(3)
              ).reshape(-1, batch_size, self.ng_lw)
              tau_lw = torch.cat((tau_lw[:self.ilev_crm], bot), dim=0)
          else:
            if not torch.is_grad_enabled():
              tau_lw[self.ilev_crm:].add_(tau_lw_cld)
            else:
              tau_lw = torch.cat((tau_lw[:self.ilev_crm], tau_lw[self.ilev_crm:] + tau_lw_cld), dim=0)
                
      else:
        lw_optprops = self.mlp_lw_optprops(inputs_rad).reshape(
            nlev, batch_size, self.ny_lw_optprops, self.ng_lw
        )
        tau_lw, pfrac = lw_optprops.chunk(2, dim=2)
        tau_lw = torch.clamp(torch.pow(tau_lw.squeeze(2), 8) * (1e-24 * col_dry), min=1e-6, max=400.0)
        pfrac = torch.softmax(pfrac.squeeze(2),dim=2)

      # ==================== SHORTWAVE OPTICAL PROPERTIES ====================
      if self.use_existing_gas_optics_sw:
        # SW gas optics input order: ['tlay', 'play', 'h2o', 'o3', 'co2', 'n2o', 'ch4']
        if self.include_qv_variability:
          if (self.experimental_rad and 
              self.using_three_regions and 
              self.include_qv_variability_det) and not (self.include_qv_variability_det_lw):
            vmr_h2o_1, vmr_h2o_2, vmr_h2o_3, col_dry_1, col_dry_2, col_dry_3  = self._prepare_qv_subgrid(
                              vmr_h2o_raw, qv_crm, delta_plev)

          x_gas_1 = torch.cat((Tlay_new, log_play, vmr_h2o_1, o3, co2, n2o, ch4), dim=2)
          x_gas_1 = (x_gas_1 - self.gas_optics_model_sw1.xmin) / self.gas_optics_model_sw1.xdiv
          x_gas_2 = x_gas_1.clone()
          x_gas_2[:, :, 2:3] = (vmr_h2o_2 - self.gas_optics_model_sw1.xmin[2:3]) / self.gas_optics_model_sw1.xdiv[2:3]
          if self.experimental_rad and self.using_three_regions and self.include_qv_variability_det:
            x_gas_3 = x_gas_2.clone()
            x_gas_3[:, :, 2:3] = torch.relu(
            (vmr_h2o_3 - self.gas_optics_model_sw1.xmin[2:3]) / self.gas_optics_model_sw1.xdiv[2:3])       
          # else:
          #   x_gas_3 = torch.empty(0, device=device)
             
          if not torch.jit.is_scripting() and self.training and torch.is_grad_enabled() and self.add_stochastic_layer:
            tau_sw1      = self._run_gas_optics(self.gas_optics_model_sw1, x_gas_1, col_dry_1)
            tau_sw_scat1 = self._run_gas_optics(self.gas_optics_model_sw2, x_gas_1, col_dry_1)
            tau_sw2      = self._run_gas_optics(self.gas_optics_model_sw1, x_gas_2, col_dry_2)
            tau_sw_scat2 = self._run_gas_optics(self.gas_optics_model_sw2, x_gas_2, col_dry_2)
            if self.experimental_rad and self.using_three_regions and self.include_qv_variability_det:
              tau_sw3      = self._run_gas_optics(self.gas_optics_model_sw1, x_gas_3, col_dry_3)
              tau_sw_scat3 = self._run_gas_optics(self.gas_optics_model_sw2, x_gas_3, col_dry_3)            
          else:
            tau_sw1      = self.gas_optics_model_sw1(x_gas_1, col_dry_1)
            tau_sw_scat1 = self.gas_optics_model_sw2(x_gas_1, col_dry_1)
            tau_sw2      = self.gas_optics_model_sw1(x_gas_2, col_dry_2)
            tau_sw_scat2 = self.gas_optics_model_sw2(x_gas_2, col_dry_2)
            if self.experimental_rad and self.using_three_regions and self.include_qv_variability_det:
              tau_sw3      = self.gas_optics_model_sw1(x_gas_3, col_dry_3)
              tau_sw_scat3 = self.gas_optics_model_sw2(x_gas_3, col_dry_3)   
          if self.experimental_rad and self.using_three_regions and self.include_qv_variability_det :
            tau_sw        = torch.stack((tau_sw1,tau_sw2,tau_sw3),dim=3)
            tau_sw_scat   = torch.stack((tau_sw_scat1,tau_sw_scat2,tau_sw_scat3),dim=3)
          else:      
            mask = torch.rand_like(tau_sw1) < 0.5
            tau_sw      = torch.where(mask, tau_sw1, tau_sw2)
            tau_sw_scat = torch.where(mask, tau_sw_scat1, tau_sw_scat2)
        else:
          x_gas = torch.cat((Tlay_new, log_play, vmr_h2o, o3, co2, n2o, ch4), dim=2)
          x_gas = (x_gas - self.gas_optics_model_sw1.xmin) / self.gas_optics_model_sw1.xdiv

          if not torch.jit.is_scripting() and self.training and torch.is_grad_enabled() and self.add_stochastic_layer:
            tau_sw      = self._run_gas_optics(self.gas_optics_model_sw1, x_gas, col_dry)
            tau_sw_scat = self._run_gas_optics(self.gas_optics_model_sw2, x_gas, col_dry)
          else:
            tau_sw      = self.gas_optics_model_sw1(x_gas, col_dry)
            tau_sw_scat = self.gas_optics_model_sw2(x_gas, col_dry)

        if self.use_new_sw_gas_optics:
          tau_sw = torch.clamp(tau_sw, min=1e-9)

        if self.reduce_sw_gas_optics:
          tau_sw      = 0.01 * self.softplus(self.gas_optics_sw_reduce1(tau_sw)) + 1.0e-9
          tau_sw_scat = 0.01 * self.softplus(self.gas_optics_sw_reduce2(tau_sw_scat))

        tau_sw = tau_sw + tau_sw_scat  # total gas optical depth

        if self.use_e3sm_cloud_optics:
          tau_sw_cld, tau_sw_scat_cld, g_tau_scat_sw_cld = self._sw_cloud_optics_e3sm(
              cldpath_liq_sw, cldpath_ice_sw, liq_eff_rad, ice_eff_rad
          )
        else:
          sw_optprops = self.cloud_optics_sw2(self.cloud_optics_sw(x_cld))
          tau_sw_cld, ssa_sw_cld, g_sw_cld = sw_optprops.chunk(3, dim=2)
          tau_sw_cld        = cldpath_nn * torch.relu(tau_sw_cld)
          ssa_sw_cld        = F.sigmoid(ssa_sw_cld)
          g_sw_cld          = F.sigmoid(g_sw_cld)
          tau_sw_scat_cld   = ssa_sw_cld * tau_sw_cld
          g_tau_scat_sw_cld = g_sw_cld * tau_sw_scat_cld

        if self.printdebug:
          print("min max mean tau_sw", tau_sw.min().item(), tau_sw.max().item(), tau_sw.mean().item())
          print("min max mean tau_sw_cld", tau_sw_cld.min().item(), tau_sw_cld.max().item(), tau_sw_cld.mean().item())
          print("max min mean tau_sw_cld*ssa", tau_sw_scat_cld.max().item(), tau_sw_scat_cld.min().item(), tau_sw_scat_cld.mean().item())
          print("max min mean tau_sw_cld*ssa*g", g_tau_scat_sw_cld.max().item(), g_tau_scat_sw_cld.min().item(), g_tau_scat_sw_cld.mean().item())

        # if self.experimental_rad:
        #   if not (self.using_three_regions and self.include_qv_variability_det):
        #     tau_sw      = tau_sw.unsqueeze(3)
        #     tau_sw_scat = tau_sw_scat.unsqueeze(3)
        #   zeroes_sw   = torch.zeros(self.ilev_crm, batch_size, self.ng_sw, self.nreg, device=device)
        # else:
        #   zeroes_sw   = torch.zeros(self.ilev_crm, batch_size, self.ng_sw, device=device)

        # # Combine SW gas and cloud optical properties (gas asymmetry factor g_gas = 0)
        # tau_sw_tot        = tau_sw + torch.cat((zeroes_sw, tau_sw_cld), dim=0)
        # tau_sw_scat_tot   = torch.clamp(tau_sw_scat + torch.cat((zeroes_sw, tau_sw_scat_cld), dim=0), min=1e-9)
        # g_sw              = torch.cat((zeroes_sw, g_tau_scat_sw_cld), dim=0) / tau_sw_scat_tot
        # ssa_sw            = tau_sw_scat_tot / tau_sw_tot
        # tau_sw            = tau_sw_tot
        ilev = self.ilev_crm

        if self.experimental_rad:
            if not (self.using_three_regions and self.include_qv_variability_det):
                tau_sw = tau_sw.unsqueeze(3).expand(-1, -1, -1, self.nreg)
                tau_sw_scat = tau_sw_scat.unsqueeze(3).expand(-1, -1, -1, self.nreg)
            zeroes_sw = torch.zeros(ilev, batch_size, self.ng_sw, self.nreg, device=device, dtype=tau_sw.dtype)
        else:
            zeroes_sw = torch.zeros(ilev, batch_size, self.ng_sw, device=device, dtype=tau_sw.dtype)

        tau_top = tau_sw[:ilev]
        tau_bot = tau_sw[ilev:] + tau_sw_cld
        scat_top = torch.clamp(tau_sw_scat[:ilev], min=1e-9)
        scat_bot = torch.clamp(tau_sw_scat[ilev:] + tau_sw_scat_cld, min=1e-9)

        tau_sw = torch.cat((tau_top, tau_bot), dim=0)
        g_sw = torch.cat((zeroes_sw, g_tau_scat_sw_cld / scat_bot), dim=0)
        ssa_sw = torch.cat((scat_top / tau_top, scat_bot / tau_bot), dim=0)
      else:
        sw_optprops = self.mlp_sw_optprops2(torch.softsign(self.mlp_sw_optprops1(inputs_rad)))
        sw_optprops = sw_optprops.reshape(nlev, batch_size, self.ny_sw_optprops, self.ng_sw)
        tau_sw, ssa_sw, g_sw = sw_optprops.chunk(3, dim=2)
        g_sw   = F.sigmoid(g_sw.squeeze(2))
        ssa_sw = F.sigmoid(ssa_sw.squeeze(2))
        tau_sw = torch.clamp(torch.pow(tau_sw.squeeze(2), 8) * (1e-23 * col_dry), min=1e-6, max=40.0)

      # ==================== LONGWAVE PLANCK SOURCES ====================
      tlev = self.interpolate_tlev_batchlast(Tlay_new.squeeze(-1), play.squeeze(-1), plev.squeeze(-1))
      lwup_sfc = inputs_aux[:, 11]
      af=area_frac if self.include_qv_variability_det_lw else None
      planck_top, planck_bot, planck_lay, source_sfc = self._compute_lw_planck_sources(pfrac, tlev, Tlay_new, lwup_sfc, af)

      if self.printdebug:
        print("lup sfc min max mean", lwup_sfc.min().item(), lwup_sfc.max().item(), lwup_sfc.mean().item())
        print("source_sfc min max mean", source_sfc.min().item(), source_sfc.max().item(), source_sfc.mean().item())
        print("planck_top min max mean", planck_top.min().item(), planck_top.max().item(), planck_top.mean().item())

      return tau_lw, planck_top, planck_bot, planck_lay, source_sfc, tau_sw, ssa_sw, g_sw

    def radiative_transfer(self, inputs_aux0, delta_plev, area_frac, rnn_mem, 
                                  tau_lw, planck_top, planck_bot, planck_lay, source_sfc, 
                                  tau_sw, ssa_sw, g_sw):
      """
      Two-stream longwave and shortwave radiative transfer with correlated-k (or other spectral discretization)
      Arrays are structured (level, column, spectral) where we can collapse the column (batch) and spectral dims
      """
      nlev, batch_size, one = delta_plev.shape
      device = delta_plev.device
      inputs_aux =  (inputs_aux0*self.xdiv_sca) + self.xmean_sca # undo norm

      # -------------------------- LONGWAVE -----------------------------
      # 
      emissivity_surf = torch.ones_like(source_sfc)
      # Computation of layer-wise LW transmittances and source terms 

      flux_lw_dn: Optional[torch.Tensor] = None
      flux_lw_up: Optional[torch.Tensor] = None
      
      if not torch.jit.is_scripting():
        planck_top_2d = planck_top.view(nlev, -1)
        planck_bot_2d = planck_bot.view(nlev, -1)
        planck_lay_2d = planck_lay.view(nlev, -1)
        tau_lw_2d = tau_lw.view(nlev, -1)
        source_sfc_1d = source_sfc.view(-1)
        emis_sfc_1d = emissivity_surf.view(-1)
        
      for i in range(self.gauss_ds.shape[0]):
          D = self.gauss_ds[i]
          w = self.gauss_wts[i]
          if torch.jit.is_scripting():
            source_up, source_dn, trans_lw = reftrans_lw(
                planck_top.view(-1), planck_bot.view(-1), tau_lw.view(-1),
                lw_diffusivity=D, planck_fl=planck_lay.view(-1))
    
            # LW scattering is ignored here
            dn, up = lw_solver_noscat_batchlast(
                trans_lw.view(nlev, -1),
                source_dn.view(nlev, -1), source_up.view(nlev, -1),
                source_sfc.view(-1), emissivity_surf.view(-1))
          else:
            dn, up = lw_noscat_pade_triton(
                  planck_top_2d,
                  planck_bot_2d,
                  tau_lw_2d,
                  source_sfc_1d,
                  emis_sfc_1d,
                  lw_diffusivity=D,
                  planck_fl=planck_lay_2d,
              )
          if self.lw_num_angles_is_one:
            # weight 0.5 -> scale 1: nothing to multiply or accumulate
            flux_lw_dn, flux_lw_up = dn, up
          else:
            scale = w / 0.5  # = 2*w
            if flux_lw_dn is None or flux_lw_up is None:
                flux_lw_dn, flux_lw_up = scale * dn, scale * up
            else:
                flux_lw_dn = flux_lw_dn + scale * dn
                flux_lw_up = flux_lw_up + scale * up

      assert flux_lw_dn is not None
      assert flux_lw_up is not None
      # flux_lw_up = flux_lw_up.view(nlev+1,batch_size, self.ng_lw)
      # flux_lw_dn = flux_lw_dn.view(nlev+1,batch_size, self.ng_lw)
      # last dimension can be either self.ng_lw or self.ng_lw*self.nreg, either way we sum this for broadband
      flux_lw_up = flux_lw_up.view(nlev+1,batch_size, -1)
      flux_lw_dn = flux_lw_dn.view(nlev+1,batch_size, -1)   
      # finally spectral reduction to get broadband flux
      flux_lw_up = torch.sum(flux_lw_up,dim=2) 
      flux_lw_dn = torch.sum(flux_lw_dn,dim=2)
      # print("flux lw up", flux_lw_up.mean(dim=1), "dn", flux_lw_dn.mean(dim=1))

      if self.printdebug:
        print("source_up min max mean", source_up.min().item(), source_up.max().item(), source_up.mean().item())
        print("source_dn min max mean", source_dn.min().item(), source_dn.max().item(), source_dn.mean().item())
        print("trans_lw min max mean", trans_lw.min().item(), trans_lw.max().item(), trans_lw.mean().item())
        print("source_up min max", torch.min(source_up).item(), torch.max(source_up).item())   
        print("emissivity_surf min max mean", emissivity_surf.min().item(), emissivity_surf.max().item(), emissivity_surf.mean().item())
        print("flux lw gpt up  min max mean", flux_lw_up.min().item(), flux_lw_up.max().item(),flux_lw_up.mean().item())
        # print("flux lw up ", flux_lw_up[:,100])
        print("flux lw up  min max mean", flux_lw_up.min().item(), flux_lw_up.max().item(),flux_lw_up.mean().item())
      # del trans_lw, source_dn, source_up, source_sfc, emissivity_surf

      # -------------------------- END LONGWAVE -----------------------------

      # -------------------------- SHORTWAVE -----------------------------
      # 
      # mu0 = torch.reshape(inputs_aux[:,6:7],(-1,1,1))
      # min_mu = 1e-6 #1e-3
      # mu0 = torch.clamp(mu0, min=min_mu) 

      # Only clamp non-daytime (masked-out) columns to prevent division by zero in calc_ref_trans_sw
      mu0 = torch.where(inputs_aux[:, 6:7] > 0.0, inputs_aux[:, 6:7], torch.ones_like(inputs_aux[:, 6:7]))

      # expand mu0 (cosine of solar zenith angle) from (ncol) -> (nlev,ncol,ng_sw)
      mu0_rep = mu0.reshape((1,-1,1)).expand(self.nlev, -1, self.ng_sw)
      if self.experimental_rad:
        mu0_rep = mu0_rep.unsqueeze(3).expand(-1, -1, -1, self.nreg)

      # SW REFLECTANCE-TRANSMITTANCE COMPUTATIONS
      if self.printdebug:
        print("min max mean tau", tau_sw.min().item(), tau_sw.max().item(),  tau_sw.mean().item())
        print("min max ssa_sw", ssa_sw.min().item(), ssa_sw.max().item(), ssa_sw.mean().item())
        print("min max g_sw", g_sw.min().item(), g_sw.max().item(), g_sw.mean().item())

      # ref_diff, trans_diff, ref_dir, trans_dir_diff, trans_dir_dir = calc_ref_trans_sw(mu0_rep, tau_sw, ssa_sw, g_sw)
      # ref_diff            = ref_diff.view(nlev, -1)
      # trans_diff          = trans_diff.view(nlev, -1)
      # ref_dir             = ref_dir.view(nlev, -1)
      # trans_dir_diff      = trans_dir_diff.view(nlev, -1)
      # trans_dir_dir       = trans_dir_dir.view(nlev, -1)
      # del tau_sw, ssa_sw, g_sw, mu0_rep

      incoming_toa    = inputs_aux[:,1:2]

      if (self.use_existing_gas_optics_sw and (not self.reduce_sw_gas_optics)):
        if self.use_new_sw_gas_optics: # new spectrally reduced (ng=12..32) gas optics models
          toa_spectral =  self.gas_optics_model_sw1.get_solar_weights()
        else:
          toa_spectral = self.rrtmgp_sw_solar_weights # RRTMGP-SW's solar weights
      else:
        # Here we apply softmax to ensure the solar weights sum to 1 (and are positive)
        toa_spectral = torch.softmax(self.sw_solar_weights, dim=1)

      incoming_toa = incoming_toa*toa_spectral
      if self.experimental_rad:
         incoming_toa = torch.repeat_interleave(incoming_toa.unsqueeze(2),self.nreg,dim=2)
         area_frac_toa = torch.repeat_interleave(area_frac[0].unsqueeze(1),self.ng_sw,dim=1)
        #  area_frac_toa  = torch.zeros(batch_size, self.nreg, device=device)
        #  area_frac_toa[:,0] = 1.0
        #  area_frac_toa = torch.repeat_interleave(area_frac_toa.unsqueeze(1),self.ng_sw,dim=1)
         incoming_toa = incoming_toa*area_frac_toa
      # print("inc toa max sum 1", incoming_toa.sum(dim=-1).max())
      incoming_toa = incoming_toa.view(-1)

      # ------- COMPUTE SURFACE SPECTRAL ALBEDO TO DIRECT AND DIFFUSE RADIATION --
      w_vis = self.make_sw_visible_weights(
          device=device,
          dtype=flux_lw_dn.dtype,
      )

      w_nir = 1.0 - w_vis

      # [2, ng], ordered as NIR then visible.
      surface_weights = torch.stack(
          (w_nir, w_vis),
          dim=0,
      )

      # Keep these as [batch, 1].
      aldif = inputs_aux[:, 7:8]
      aldir = inputs_aux[:, 8:9]
      asdif = inputs_aux[:, 9:10]
      asdir = inputs_aux[:, 10:11]

      w_vis_2d = w_vis.unsqueeze(0)  # [1, ng]

      albedo_surf_dir_sw = (
          aldir + (asdir - aldir) * w_vis_2d
      )

      albedo_surf_diff_sw = (
          aldif + (asdif - aldif) * w_vis_2d
      )
      if self.experimental_rad:
         albedo_surf_diff_sw = torch.repeat_interleave(albedo_surf_diff_sw.unsqueeze(2),self.nreg,dim=2)
         albedo_surf_dir_sw = torch.repeat_interleave(albedo_surf_dir_sw.unsqueeze(2),self.nreg,dim=2)
         # surface_weights [2, ng]
         surface_weights = torch.repeat_interleave(surface_weights, self.nreg, dim=1)

      albedo_surf_dir_sw = albedo_surf_dir_sw.reshape(-1)
      albedo_surf_diff_sw = albedo_surf_diff_sw.reshape(-1)

      # --------- SW RADIATIVE TRANSFER USING ADDING METHOD -----------
      # if self.experimental_rad: # Preliminary attempt at "TripleClouds" solver generalized to nreg regions
      #   if True:
      #     # xx = torch.permute(qn_crm,(1,2,0)) # qn_crm(nlev,nb,nreg) --> (nb,nreg,nlev)
      #     xx = torch.permute(rnn_mem,(1,2,0)) # qn_crm(nlev,nb,nreg) --> (nb,nreg,nlev)
    
      #     # v_mat = torch.softmax(self.conv_vmat(xx),dim=1) # (nb, nreg*nreg, nlev)
      #     # v_mat = torch.permute(v_mat,(2,0,1)).contiguous()
      #     # v_mat = v_mat.view(self.nlev_crm-1, batch_size, self.nreg, self.nreg)

      #     frac_th = 1e-14
      #     conv_vmat = self.conv_vmat(xx) # (nb, nreg*nreg, nlev)
      #     conv_vmat = torch.permute(conv_vmat,(2,0,1)).contiguous()
      #     conv_vmat = conv_vmat.view(self.nlev_crm-1, batch_size, self.nreg, self.nreg)
      #     # Predict "conditional" overlap matrices (will sum to 1 across nreg*nreg after multiplying with area_frac)
      #     conv_vmat = torch.softmax(conv_vmat,dim=-1)
      #     empty = area_frac[0:-1].unsqueeze(-1) < frac_th  # (nlev, nbatch, nreg, 1)
      #     v_mat = conv_vmat.masked_fill(empty, 0.0)      # (nlev, nbatch, jupper, jlower)
      #     v_mat = v_mat.transpose(-1, -2).contiguous()
      #     v_mat = torch.repeat_interleave(v_mat.unsqueeze(2), self.ng_sw, dim=2)

      #     ones  = torch.zeros(1, batch_size, self.ng_sw,self.nreg,self.nreg, device=device)
      #     oness  = torch.zeros(11, batch_size, self.ng_sw,self.nreg,self.nreg, device=device)
      #     ones[:,:,:,0,0] = 1.0; oness[:,:,:,0,0] = 1.0
      #     ones = ones.view(1, batch_size, self.ng_sw*self.nreg*self.nreg)
      #     oness = oness.view(11, batch_size, self.ng_sw*self.nreg*self.nreg)
      #     v_mat = torch.cat((oness, v_mat.view(self.nlev_crm-1, batch_size, self.ng_sw*self.nreg*self.nreg), ones), dim=0)

      #     del ones, oness
      #   else:
      #     overlap_param = F.sigmoid(self.mlp_overlap(rnn_mem[0:-1])).squeeze()
      #     region_fracs = area_frac.transpose(1,2).contiguous()
      #     # print("shape regfrac", region_fracs.shape, "op", overlap_param.shape)
      #     v_mat = calc_overlap_matrices(region_fracs, overlap_param)
      #     # print("shape v mat", v_mat.shape) # (3,3,nlev,nb) -> (nlev,nb,3,3)
      #     v_mat = torch.permute(v_mat,(2,3,0,1)).contiguous()
      #     oness  = torch.zeros(10, batch_size, self.nreg, self.nreg, device=device)
      #     oness[:,:,0,0] = 1.0
      #     v_mat = torch.cat((oness, v_mat), dim=0)
      #     v_mat = v_mat.unsqueeze(2).expand(self.nlev+1, batch_size, self.ng_sw, 3, 3).contiguous()
      #     # print("shape v mat 2", v_mat.shape) 
                
      #   flux_sw_up, flux_sw_dn_diffuse, flux_sw_dn_direct = adding_tc_sw_batchlast_opt(incoming_toa, 
      #               albedo_surf_diff_sw, albedo_surf_dir_sw, ref_diff, 
      #               trans_diff, ref_dir, trans_dir_diff, trans_dir_dir, v_mat, self.nreg)
      # else:
      # print("shape inc toa", incoming_toa.shape, "alb", albedo_surf_diff_sw.shape, "ref", ref_diff.shape, "weigh", surface_weights.shape)
      
      # flux_sw_net, surface_direct, surface_diffuse = (
      #     adding_ica_sw_reduced(
      #         incoming_toa,
      #         albedo_surf_diff_sw,
      #         albedo_surf_dir_sw,
      #         ref_diff,
      #         trans_diff,
      #         ref_dir,
      #         trans_dir_diff,
      #         trans_dir_dir,
      #         surface_weights,
      #     )
      # )
      flux_sw_net, surface_direct, surface_diffuse = adding_ica_sw_fused(
          incoming_toa,
          albedo_surf_diff_sw,
          albedo_surf_dir_sw,
          mu0_rep[0].reshape(-1),
          tau_sw.view(nlev, -1),
          ssa_sw.view(nlev, -1),
          g_sw.view(nlev, -1),
          surface_weights,
      )
      # Rows of surface_weights were [NIR, visible].
      SOLL = surface_direct[:, 0:1]
      SOLS = surface_direct[:, 1:2]

      SOLLD = surface_diffuse[:, 0:1]
      SOLSD = surface_diffuse[:, 1:2]

      NETSW = flux_sw_net[-1].unsqueeze(1)

      # day_mask = (
      #     inputs_aux[:, 6] >= min_mu
      # ).to(dtype=flux_sw_net.dtype)
      day_mask = ((inputs_aux[:, 6] > 0.0) & (inputs_aux[:, 1] > 0.0)).to(dtype=flux_sw_net.dtype)

      flux_sw_net = flux_sw_net * day_mask.unsqueeze(0)

      surface_mask = day_mask.unsqueeze(1)

      SOLL = SOLL * surface_mask
      SOLS = SOLS * surface_mask
      SOLLD = SOLLD * surface_mask
      SOLSD = SOLSD * surface_mask

      NETSW = flux_sw_net[-1].unsqueeze(1)

      FLWDS           = flux_lw_dn[-1,:].unsqueeze(1)   # downwelling longwave radiation at surface 
      flux_lw_net     = flux_lw_dn - flux_lw_up
      flux_net        = flux_lw_net + flux_sw_net
      flux_diff       = flux_net[1:,:] - flux_net[0:-1,:]
      dT_rad          = -(flux_diff / delta_plev.squeeze()) * 0.009761357302 # * g/cp = 9.80665 / 1004.64
      dT_rad          = dT_rad * self.yscale_lev[:,0:1] # scaling (physical computations gave us unscaled tendency, but target outputs are scaled)

      flux_diff_sw      = flux_sw_net[1:,:] - flux_sw_net[0:-1,:]
      dT_rad_sw          = -(flux_diff_sw / delta_plev.squeeze()) * 0.009761357302 # * g/cp = 9.80665 / 1004.64
      flux_diff_lw      = flux_lw_net[1:,:] - flux_lw_net[0:-1,:]
      dT_rad_lw          = -(flux_diff_lw / delta_plev.squeeze()) * 0.009761357302 # * g/cp = 9.80665 / 1004.64
      # print("dT_rad_sw lev 0:2 mean", dT_rad_sw[0:2].mean().item() )
      # print("dT_rad_lw lev 0:2 mean", dT_rad_lw[0:2].mean().item() )
      # with RRTMGP-SW:
      # dT_rad_sw lev 0:2 mean 3.193203156115487e-05
      # dT_sw clear-sky cols lev 0:2 mean 1.4766809727007058e-05 d
      # dT true clear-sky cols lev 0:2 mean -1.4072418707655743e-05 
      # so dT_lw clear-sky should be -2.88e-5 ??

      out_sfc_rad = torch.cat((NETSW, FLWDS,  SOLS, SOLL, SOLSD, SOLLD ), dim=1)
      out_sfc_rad = out_sfc_rad * self.yscale_sca_rad

      return dT_rad, out_sfc_rad, dT_rad_sw, dT_rad_lw

    def make_sw_visible_weights(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
      w_vis = self.w_vis_base.to(device=device, dtype=dtype)
      if self.learn_vis_frac:
        vis_frac = torch.sigmoid(self.vis_frac).to(device=device, dtype=dtype)
        w_vis = w_vis + self.w_vis_trans_mask.to(device=device, dtype=dtype) * vis_frac
      return w_vis
      
    # def make_sw_visible_weights(
    #     self,
    #     *,
    #     device: torch.device,
    #     dtype: torch.dtype,
    # ) -> Tensor:
    #     gpoint = torch.arange(
    #         self.ng_sw,
    #         device=device,
    #     )

    #     if self.use_new_sw_gas_optics:
    #         gas = self.gas_optics_model_sw1

    #         if self.general_band_mapping:
    #             i_nir_end = gas.i_gpt_nir_end
    #             i_vis_start = gas.i_gpt_vis_start

    #             vis_frac = torch.sigmoid(self.vis_frac).to(dtype=dtype)

    #             fully_visible = (
    #                 gpoint >= i_vis_start
    #             ).to(dtype=dtype)

    #             transition = (
    #                 (gpoint >= i_nir_end)
    #                 & (gpoint < i_vis_start)
    #             ).to(dtype=dtype)

    #             w_vis = fully_visible + transition * vis_frac

    #         else:
    #             gas = self.gas_optics_model_sw1
    #             bb = gas.band_bounds
    #             num_bands = gas.num_bands

    #             gpoint = torch.arange(
    #                 self.ng_sw,
    #                 device=device,
    #             )

    #             if num_bands == 6:
    #                 # Bands 1–3: NIR
    #                 # Bands 4–6: visible/UV
    #                 #
    #                 # w_vis:
    #                 #   0.0 on [bb[0], bb[3])
    #                 #   1.0 on [bb[3], bb[6])
    #                 is_visible = (
    #                     (gpoint >= bb[3])
    #                     & (gpoint < bb[6]))

    #                 w_vis = is_visible.to(dtype=dtype)

    #             elif num_bands == 5:
    #                 # Bands 1–2: NIR
    #                 # Band 3: 50/50 transition
    #                 # Bands 4–5: visible/UV
    #                 #
    #                 # w_vis:
    #                 #   0.0 on [bb[0], bb[2])
    #                 #   0.5 on [bb[2], bb[3])
    #                 #   1.0 on [bb[3], bb[5])
    #                 is_transition = (
    #                     (gpoint >= bb[2]) & (gpoint < bb[3]))

    #                 is_visible = (
    #                     (gpoint >= bb[3]) & (gpoint < bb[5]))

    #                 w_vis = (
    #                     0.5 * is_transition.to(dtype=dtype)
    #                     + is_visible.to(dtype=dtype)
    #                 )
    #             else:
    #                 raise NotImplementedError("Only 5-band and 6-band ML gas optics are supported")

    #     else:
    #         iend_ir = int(round((80 / 112) * self.ng_sw))
    #         iend_mix = int(round((89 / 112) * self.ng_sw))

    #         fully_visible = (
    #             gpoint >= iend_mix
    #         ).to(dtype=dtype)

    #         mixed = (
    #             (gpoint >= iend_ir)
    #             & (gpoint < iend_mix)
    #         ).to(dtype=dtype)

    #         w_vis = fully_visible + 0.5 * mixed

    #     return w_vis

    @torch.compile(dynamic=False)
    def base_model(self, inputs_main_crm, inputs_aux, rnn_mem):
        batch_size  = inputs_main_crm.shape[1]
        nlev        = inputs_main_crm.shape[0]
        device      = inputs_main_crm.device

        if self.use_initial_mlp:
            inputs_main_crm = self.mlp_initial(inputs_main_crm)
            inputs_main_crm = torch.tanh(inputs_main_crm)  
            
        # The input (a vertical sequence) is concatenated with the (latent) convective memory
        if self.store_precip:
          rnn_mem = rnn_mem[:,:,0:self.nh_mem0] # remove stored precip from array

        if self.use_physrad or self.separate_radiation:
          rnn_mem0 = rnn_mem 
        else:
          zer = torch.zeros(self.ilev_crm, batch_size, self.nh_mem0, device=device)
          rnn_mem0 = torch.cat((zer, rnn_mem), dim=0)

        inputs_main_crm = torch.cat((inputs_main_crm,rnn_mem0), dim=2)

        # TOA is first in memory, so to start at the surface we need to go backwards
        rnn1_input = torch.flip(inputs_main_crm, [0])
        
        if self.use_physrad or self.separate_radiation:
          inputs_sfc = torch.cat((inputs_aux[:,0:6],inputs_aux[:,11:]),dim=1)
        else:
          inputs_sfc = inputs_aux

        hx = self.mlp_surface1(inputs_sfc)
        hx = torch.tanh(hx)
        if self.use_lstm: 
            cx = self.mlp_surface2(inputs_sfc)
            # cx = torch.tanh(cx)
            hidden = (torch.unsqueeze(hx,0), torch.unsqueeze(cx,0))  
        else:
            hidden = torch.unsqueeze(hx,0)
        rnn1out, states = self.rnn1(rnn1_input, hidden)

        rnn1out = torch.flip(rnn1out, [0])

        hx2 = torch.randn((batch_size, self.nh_rnn2),device=device)  # (batch, hidden_size)
        if self.use_lstm: 
          cx2 = torch.randn((batch_size, self.nh_rnn2),device=device)
          hidden2 = (torch.unsqueeze(hx2,0), torch.unsqueeze(cx2,0))
        else:
          hidden2 = torch.unsqueeze(hx2,0)

        rnn2out, last_h = self.rnn2(rnn1out, hidden2)
        if self.use_lstm: 
          (last_h, last_c) = last_h

        return rnn2out, last_h

    def forward(self, inp_list : List[Tensor]):
        inputs_main     = inp_list[0]
        inputs_aux      = inp_list[1]
        rnn_mem         = inp_list[2]
        inputs_denorm   = inp_list[3]
        if self.training:
          ouTlay_new_true = inp_list[4]
        else:
          ouTlay_new_true = rnn_mem # dummy

        # if self.store_precip: 
        P_old = rnn_mem[-1,:,-1] # if self.store_precip is False, this is a dummy variable not used for anything 

        batch_size  = inputs_main.shape[0]
        nlev        = inputs_main.shape[1]
        device      = inputs_main.device

        # t0 = time.time()
        inputs_main = torch.transpose(inputs_main,0,1).contiguous()
        inputs_denorm = torch.transpose(inputs_denorm,0,1).contiguous()

        if self.add_pres:
            sp = torch.unsqueeze(inputs_aux[:,0:1],0)
            # undo scaling
            sp = sp*self.xdiv_sca[0:1] + self.xmean_sca[0:1]
            pres  = self.preslay(sp)
            inputs_main = torch.cat((inputs_main,pres),dim=2)
            play = self.preslay_nonorm(sp)
            delta_plev = self.presdelta(sp)
            plev = self.preslev_nonorm(sp)

        if self.use_physrad or self.separate_radiation:
          # Do not use inputs -2,-3,-4 (O3, CH4, N2O) or first 10 levels
          inputs_main_crm = torch.cat((inputs_main[self.ilev_crm:,:,0:-4], inputs_main[self.ilev_crm:,:,-1:]),dim=2)
        else:
          inputs_main_crm = inputs_main 

        rnn2out, last_h = self.base_model(inputs_main_crm, inputs_aux, rnn_mem)

        if self.add_stochastic_layer:
          input_srnn = rnn2out
          # input_srnn = torch.flip(rnn2out, [0]) 
          # input_srnn = torch.cat((input_srnn, rnn1_input),dim=2)

          hx = torch.randn((batch_size, self.nh_rnn2),device=inputs_main.device) 
          if self.use_lstm:
            cx = torch.randn((batch_size, self.nh_rnn2),device=inputs_main.device) 
            hx = (hx, cx)
            srnn_out, last_state = self.rnn3(input_srnn, hx)
          else:
            srnn_out = self.rnn3(input_srnn, hx)

          # srnn_out = torch.flip(srnn_out, [0]) 

          h_sfc_perturb = srnn_out[-1,:,:]

          h_final_perturb = srnn_out

          # h_final = h_final + 0.01*h_final_perturb
          # h_sfc   = h_sfc + 0.01*h_sfc_perturb
          rnn2out = rnn2out*h_final_perturb

          # The last hidden state is not actually used in the hybrid scheme! 
          # surface outputs consist of radiation, for which we use RTEs, and precip, which is also predicted elsewhere
          #last_h   = last_h*h_sfc_perturb
          last_h   = h_sfc_perturb
  
        if self.use_intermediate_mlp: 
            rnn_mem = self.mlp_latent(rnn2out)
        else:
            rnn_mem = rnn2out 

        if not self.use_physrad: # Need to predict surface radiation variables with an MLP
            if self.separate_radiation:
              hidden = self.mlp_surface_init_rad(inputs_aux[:,6:11])
              hidden = (torch.unsqueeze(hidden,0))

              inputs_gas_rad =  inputs_main[:,:,12:15] # gases
              zer = torch.zeros(self.ilev_crm,batch_size,  self.nh_mem0, device=device)
              rnn_mem0 = torch.cat((zer, rnn_mem), dim=0)
              inputs_rad = torch.cat((inputs_gas_rad, rnn_mem0),dim=2)
              rnn_out, states = self.rnn1_rad(inputs_rad, hidden)
              rnn_out = torch.flip(rnn_out, [0])
              del inputs_rad, states

              inputs_toa = torch.cat((inputs_aux[:,1:2], inputs_aux[:,6:7]),dim=1) 
              hidden = self.mlp_toa_rad(inputs_toa)
              hidden = (torch.unsqueeze(hidden,0))

              last_rnn, last_h_rad = self.rnn2_rad(rnn_out, hidden)                   
            else:
              last_rnn = rnn2out 
              last_h_rad = last_h
              rnn_mem = rnn_mem[self.ilev_crm:]
              rnn2out = rnn2out[self.ilev_crm:]

            out_sfc_rad = self.mlp_surface_output_rad(last_h_rad.squeeze())
            out_sfc_rad = torch.relu(out_sfc_rad)
            dT_rad = self.mlp_output_rad(last_rnn)

        out = self.mlp_output(rnn_mem)

        # print("elapsed RNNs {}".format(time.time() - t0))

        # ------ MOIST PHYSICS MODULE ------
        #
        # t0 = time.time()
        # if torch.is_autocast_enabled() and self.training:
        #   # print("autocast ON!!")
        #   with torch.autocast(device_type=rnn2out.device.type, enabled=False):
        #     rnn2out = rnn2out.float()
        #     last_h = last_h.float()
        #     # rnn_mem = rnn_mem.float()
        #     ouTlay_new, precc, precsc, rnn_mem, T_crm, qv_crm, qn_crm, area_frac, prec_negative = self.microphysics_decode(inputs_denorm, 
        #                                         delta_plev, play, P_old, out, rnn_mem, rnn2out, last_h)
        # else:
        ouTlay_new, precc, precsc, rnn_mem, liq_frac_crm, qv_crm, qn_crm, area_frac, prec_negative = self.microphysics_decode(inputs_denorm, 
                                              delta_plev, play, P_old, out, rnn_mem, rnn2out, last_h)
        # area_frac = area_frac.detach()
        # print("elapsed microphysics_decode {}".format(time.time() - t0))

        # ------ RADIATION MODULE ------
        if self.use_physrad:
          
          T     = inputs_denorm[:,:,0:1]
          qliq  = inputs_denorm[:,:,2:3]
          qice  = inputs_denorm[:,:,3:4] 
          qn    = qliq+qice
          qv    = inputs_denorm[:,:,-1:]

          if self.update_states_for_rad:
            if self.training: 
              out_denorm    = torch.transpose(ouTlay_new_true,0,1) / self.yscale_lev.unsqueeze(1)
            else:
              out_denorm    = ouTlay_new / self.yscale_lev.unsqueeze(1)
            dT = 1200*out_denorm[:,:,0:1]
            if self.use_ensemble:
              nens = int(T.shape[1] // dT.shape[1])
              dT = torch.repeat_interleave(dT,repeats=nens,dim=1)
            T   = torch.relu(T + dT)
            # if not (self.use_existing_gas_optics_sw and self.use_existing_gas_optics_lw): 
            dqv = 1200*out_denorm[:,:,1:2]
            if self.use_ensemble:
                dqv = torch.repeat_interleave(dqv,repeats=nens,dim=1)   
            qv  = torch.relu(qv + dqv)
            if self.use_mp_constraint:
              dqn = 1200*out_denorm[:,:,2:3]
              if self.use_ensemble:
                dqn = torch.repeat_interleave(dqn,repeats=nens,dim=1)
              qn = torch.relu(qn + dqn)
          # t0 = time.time()
          
          tau_lw, planck_top, planck_bot, planck_lay, source_sfc, tau_sw, ssa_sw, g_sw = self.rad_optical_props(inputs_main, inputs_aux, inputs_denorm, play, plev, delta_plev, 
                                      rnn_mem, liq_frac_crm, qv_crm, qn_crm, T, qv, qn, area_frac)
          # print("elapsed rad_optical_props {}".format(time.time() - t0))

          # t0 = time.time()
          dT_rad, out_sfc_rad, dT_rad_sw, dT_rad_lw = self.radiative_transfer(inputs_aux, delta_plev, area_frac, rnn_mem, tau_lw, planck_top, planck_bot, planck_lay, source_sfc, 
                                      tau_sw, ssa_sw, g_sw)
          dT_rad = dT_rad.unsqueeze(2)

          # qn_new_vint = qn.sum(axis=0)
          # inds = (qn_new_vint < 1e-6).squeeze()
          # print("dT_sw clear-sky cols lev 0:2 mean", dT_rad_sw[0:2,inds].mean().item(), "dT_lw", dT_rad_lw[0:2,inds].mean().item())

          # print("elapsed radiative_transfer {}".format(time.time() - t0))

        ouTlay_new[:,:,0:1] = ouTlay_new[:,:,0:1] + dT_rad

        # # rad predicts everything except PRECSC, PRECC
        out_sfc =  torch.cat((out_sfc_rad[:,0:2], precsc, precc, out_sfc_rad[:,2:]),dim=1)

        if self.predict_liq_frac: # not currently implemented
          # T = T + ouTlay_new[:,:,0:1] / self.yscale_lev[0:1]
          liq_frac_diagnosed0    = self.temperature_scaling(T.squeeze())
          liq_frac = liq_frac_diagnosed0
    
          ouTlay_new[:,:,3]     = liq_frac

        ouTlay_new = torch.transpose(ouTlay_new,0,1).contiguous()
  
        if self.return_neg_precip:
          return ouTlay_new, out_sfc, rnn_mem, prec_negative
        else:
          return ouTlay_new, out_sfc, rnn_mem
