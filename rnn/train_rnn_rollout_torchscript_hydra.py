#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch code for training ClimSim emulators, utilizing Hydra for easy configuration and WandB for tracking results.
Messy but flexible (LOTS of options!) 
Here we train autoregressively on a continuous time series, which enables learning a latent convective memory

Other stuff
- Several options for 
    -- models (RNN and SSM-based, found in models.py)
    -- loss functions (hybrid loss, optionally adding terms for e.g. energy conservation), see metrics.py
    -- optimizers (I recommend SOAP)
    -- schedulers
- Fast data loader based on chunking and prefetching data, with on-the-fly preprocessing (generator_xy in utils.py )
- Convective memory using previous tendencies: option to mix with predictions (cfg.train_replay, cfg.val_replay, cfg.gradual_mixing_end_epoch)
- Save models when new minimum in validation loss found, also same some validation plots while at it
    -- models are saved as both H5 and JIT-scripted model. These include normalization coefficients, but
       a wrapper is still needed for implementation in E3SM (see notebook save_wrapper_mem_prevtend_ftorch_test)
       should perhaps move everything to the main model classes so a wrapper is not needed

Actual per-epoch training code is in train_or_eval_one_epoch in utils.py

@author: Peter Ukkonen

"""
import matplotlib
import matplotlib.pyplot as plt
# matplotlib.use('TkAgg')
matplotlib.use('Agg')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "graph_capture_record_stream_reuse:True"
import sys
import inspect
import gc
import time 
import psutil
from omegaconf import OmegaConf
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 
# from numba import config, njit, threading_layer, set_num_threads
# set_num_threads(1)
# config.THREADING_LAYER = 'threadsafe'
from climsim_utils.data_utils import data_utils
import numpy as np
import xarray as xr
import h5py
import torch
import torch.nn as nn
cuda = torch.cuda.is_available() 
device = torch.device("cuda" if cuda else "cpu")
print(device)
import torch._functorch.config as functorch_config
# functorch_config.activation_memory_budget = 0.5
from torch.utils.data import DataLoader
from torchinfo import summary
from utils import train_or_eval_one_epoch, generator_xy, BatchSampler, plot_bias_diff,  load_gas_optics_model,load_reduced_gas_optics_model, model_wrapper
import metrics as metrics
from torchmetrics.regression import R2Score
import wandb
from omegaconf import DictConfig
import hydra
from random import randrange

@hydra.main(version_base="1.2", config_path="conf", config_name="autoreg_LSTM")
def main(cfg: DictConfig):
        
    grid_path = '../grid_info/ClimSim_low-res_grid-info.nc'
    norm_path = '../preprocessing/normalizations/'
    tr_data_path = cfg.tr_data_dir + cfg.tr_data_fname
    val_data_path = cfg.val_data_dir + cfg.val_data_fname

    torch.set_float32_matmul_precision("medium")
    #torch.backends.cuda.matmul.allow_tf32 = True    
    # torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print("Allow TF32:", torch.backends.cuda.matmul.allow_tf32)
    
    print('RAM memory % used:', psutil.virtual_memory()[2], flush=True)
    # Getting usage of virtual_memory in GB ( 4th field)
    print('RAM Used (GB):', psutil.virtual_memory()[3]/1000000000, flush=True)

    if cfg.save_loaded_model_and_quit:
    #   import settings 
    #   disable_compile=True
    #   settings.change_compile_setting(disable_compile)
      cfg.use_wandb=False

    # torch.autograd.set_detect_anomaly(True)
    # print("backends:", torch._dynamo.list_backends())
    # cfg = OmegaConf.load("conf/autoreg_LSTM.yaml")

    # torch.cuda.memory._record_memory_history(enabled='all')
    
    # SELECT OUTPUTS / MICROPHYSICS CONSTRAINT
    #          ['ptend_t', 'ptend_q0001', 'ptend_q0002', 'ptend_q0003', 'ptend_u', 'ptend_v']
    # Temperature tendency, q-wv tendency, cloud liquid tendency, cloud ice tendency, wind tendencies
    # Temperature and wind tendencies are predicted in each case, but humidity/water outputs differ
    # mp_mode = 0   # regular 6 outputs: tendencies of (T), qv, qliq, qice, (u), (v)
    # mp_mode = 1   # 5 outputs: qv and qn; liq_frac DIAGNOSED from temperature (Hu et al.)
    # mp_mode = -1  # 6 outputs: qv, qn and liq_frac 
    # mp_mode = -2  # 6 outputs: (qtot=qv+qn), liq_frac (fraction of cloud that is liquid) and cld_water_frac (fraction of total water that is cloud)
    
    # predict_fluxes: attempt to incorporate mass conservation via predicting fluxes and microphysical tendencies, diagnose precipitation  (see models.py)
    # if cfg.model_type != "RNN_autoreg_torchscript_physprec2":
    #   if cfg.predict_fluxes and cfg.mp_mode==0:
    #     raise NotImplementedError("predict_fluxes=true not compatible with mp_mode=0 as it requires qn")

    if cfg.memory=="None":
        cfg.autoregressive=False
        cfg.use_intermediate_mlp = False
    else:
        cfg.shuffle_data = False 
        
    if cfg.mp_autocast:
        print(torch.cuda.get_device_name(0))
        dtype=torch.float16
        cfg.use_scaler = True 
    else:
        dtype=torch.float32
        cfg.use_scaler = False
        
    # --------------------------------------
    
    grid_info = xr.open_dataset(grid_path)
    level = grid_info.lev.values
    input_mean = xr.open_dataset(norm_path + 'inputs/input_mean_v4_pervar.nc').astype(np.float32)
    input_max = xr.open_dataset(norm_path + 'inputs/input_max_v4_pervar.nc').astype(np.float32)
    input_min = xr.open_dataset(norm_path + 'inputs/input_min_v4_pervar.nc').astype(np.float32)
    
    if cfg.v4_to_v5_inputs:
        input_mean = xr.open_dataset(norm_path + 'inputs/input_mean_v5_pervar.nc').astype(np.float32)
        input_max = xr.open_dataset(norm_path + 'inputs/input_max_v5_pervar.nc').astype(np.float32)
        input_min = xr.open_dataset(norm_path + 'inputs/input_min_v5_pervar.nc').astype(np.float32)
    
    output_scale = xr.open_dataset(norm_path + 'outputs//output_scale_std_lowerthred_v5.nc').astype(np.float32)
    # output_scale = xr.open_dataset(norm_path + 'outputs/output_scale_std_nopenalty.nc').astype(np.float32)
    
    ml_backend = 'pytorch'
    input_abbrev = 'mlexpand'
    output_abbrev = 'mlo'
    data = data_utils(grid_info = grid_info, 
                      input_mean = input_mean, 
                      input_max = input_max, 
                      input_min = input_min, 
                      output_scale = output_scale,
                      ml_backend = ml_backend,
                      normalize = True,
                      input_abbrev = input_abbrev,
                      output_abbrev = output_abbrev,
                      save_h5=True,
                      save_npy=False,
                      )
    
    print("data utils initialized", flush=True)
    data.set_to_v4_rnn_vars()
    
    # hyam = torch.from_numpy(data.grid_info['hyam'].values).to(device, torch.float32)
    # hybm = torch.from_numpy(data.grid_info['hybm'].values).to(device, torch.float32)
    # hyai = torch.from_numpy(data.grid_info['hyai'].values).to(device, torch.float32)
    # hybi = torch.from_numpy(data.grid_info['hybi'].values).to(device, torch.float32)
    hyam = np.float32(data.grid_info['hyam'].values)
    hybm = np.float32(data.grid_info['hybm'].values)
    hyai = np.float32(data.grid_info['hyai'].values)
    hybi = np.float32(data.grid_info['hybi'].values)

    hf = h5py.File(tr_data_path, 'r')
    print(hf.keys()) # <KeysViewHDF5 ['input_lev', 'input_sca', 'output_lev', 'output_sca']>
    print(hf['input_lev'].attrs.keys())
    dims = hf['input_lev'].shape
    if len(dims)==4:
        ns, nloc, nlev, nx = dims 
    else:
        ns, nlev, nx = dims

    # ------------------------------------------------------------------------------------------------
    # -------------------------------  INPUTS/OUTPUTS AND NORMALIZATON -------------------------------
    
    vars_2D_inp = hf['input_lev'].attrs.get('varnames').tolist()
    # ['state_t', 'state_rh', 'state_q0002', 'state_q0003', 'state_u',
    #  'state_v', 'state_t_dyn', 'state_q0_dyn', 'state_u_dyn', 'tm_state_t_dyn',
    #  'tm_state_q0_dyn', 'tm_state_u_dyn', 'pbuf_ozone', 'pbuf_CH4', 'pbuf_N2O']
    
    dims = hf['input_sca'].shape; nx_sfc = dims[-1]
    vars_1D_inp = hf['input_sca'].attrs.get('varnames').tolist()
    #1D (scalar) Input variables:
    #   'ps' 'pbuf_SOLIN' 'pbuf_LHFLX' 'pbuf_SHFLX' 'pbuf_TAUX' 'pbuf_TAUY'
    #  'pbuf_COSZRS' 'cam_in_ALDIF' 'cam_in_ALDIR' 'cam_in_ASDIF' 'cam_in_ASDIR'
    #  'cam_in_LWUP' 'cam_in_ICEFRAC' 'cam_in_LANDFRAC' 'cam_in_OCNFRAC'
    #  'cam_in_SNOWHICE' 'cam_in_SNOWHLAND'  (removed:)'tm_state_ps'  'tm_pbuf_SOLIN'
    #  'tm_pbuf_LHFLX' 'tm_pbuf_SHFLX' 'tm_pbuf_COSZRS'(<-removed)  'clat' 'slat']
    
    dims = hf['output_lev'].shape; ny = dims[-1]
    vars_2D_outp = hf['output_lev'].attrs.get('varnames').tolist()
    #     ['ptend_t', 'ptend_q0001', 'ptend_q0002', 'ptend_q0003', 'ptend_u', 'ptend_v']
    # Temperature tendency, q-wv tendency, cloud liquid tendency, cloud ice tendency, wind tendencies
    # Internally, the CRM has only 50 levels, but radiation is computed using the full 60 levels
    # MP constraint means --> ['ptend_t', 'ptend_q0001', 'ptend_qn', 'ptend_u', 'ptend_v']
    print(vars_2D_outp)
    
    dims = hf['output_sca'].shape; ny_sfc = dims[-1]
    vars_1D_outp = hf['output_sca'].attrs.get('varnames').tolist()
    #1D (scalar) Output variables: ['NETSW', 'FLWDS', 'PRECSC', 'PRECC', 'SOLS', 'SOLL', 'SOLSD', 'SOLLD']
    
    hf.close()
    
    if cfg.v4_to_v5_inputs:
        vars_2D_inp.remove('state_q0002') # liq
        vars_2D_inp.remove('state_q0003')
        vars_2D_inp.insert(2,"state_qn")
        vars_2D_inp.insert(3,"liq_partition")
    
    if abs(cfg.mp_mode)>0:
        vars_2D_outp.remove('ptend_q0002')
        vars_2D_outp.remove('ptend_q0003')
        vars_2D_outp.insert(2,"ptend_qn")

    if cfg.include_prev_outputs:
        vars_2D_inp.append('state_t_prvphy')
        vars_2D_inp.append('state_q0001_prvphy')
        vars_2D_inp.append('state_q0002_prvphy')
        vars_2D_inp.append('state_q0003_prvphy')
        vars_2D_inp.append('state_u_prvphy')
        nx = nx + 5

    print("Inputs variables:", vars_2D_inp)
    
    if cfg.include_prev_inputs:
        nx = nx + 6 

    if cfg.include_q_input:
        nx = nx + 1 
        cfg.rh_input_to_q = True 

    if cfg.include_prev_inputs or cfg.include_prev_outputs:
        skip_first_index=True 
    else:
        skip_first_index=False
        
    if cfg.mp_mode>0:
        ny_pp = ny # The 6 original outputs will be after postprocessing
        ny = ny - 1 # The model itself only has 5 outputs (total cloud water)
    else:
        ny_pp = ny 
        
    if cfg.mp_mode<0:
        predict_liq_frac=True
        print("mp mode was <0, we are PREDICTING liquid fraction")
    else:
        predict_liq_frac=False
        
    if cfg.use_rh_loss:
        if not (cfg.include_q_input or cfg.rh_input_to_q):
            raise NotImplementedError("use_rh_loss was on, need q input, setting include_q_input or rh_input_to_q to true")
    if cfg.model_type=="physRNN": 
      cfg.predict_fluxes = True 
    print("ns", ns, "nloc", nloc, "nlev", nlev,  "nx", nx, "nx_sfc", nx_sfc, "ny", ny, "ny_sfc", ny, flush=True)

    yscale_sca = output_scale[vars_1D_outp].to_dataarray(dim='features', name='outputs_sca').transpose().values
    print("yscale sca", yscale_sca)
    
    loss_weights, loss_weights_sfc = None, None 

    if cfg.output_norm_per_level:
        yscale_lev = output_scale[vars_2D_outp].to_dataarray(dim='features', name='outputs_lev').transpose().values

        if cfg.mp_mode<0:
            ones = np.ones((nlev),dtype=np.float32).reshape(nlev,1)
            yscale_lev = np.concatenate((yscale_lev[:,0:3], ones, yscale_lev[:,3:]), axis=1)
            print("Padded y norm coefficients with ones, new shape: {}".format(yscale_lev.shape))

    else:
        if cfg.mp_mode==1:  #  ['ptend_t', 'ptend_q0001', 'ptend_qn', 'ptend_u', 'ptend_v']
            yscale_lev = np.repeat(np.array([1.87819239e+04, 3.25021485e+07, 1.58085550e+08, 5.00182069e+04,
                    6.21923225e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
        elif cfg.mp_mode==0 : #  ['ptend_t', 'ptend_q0001', 'ptend_q0002', 'ptend_q0003', 'ptend_u', 'ptend_v']
            yscale_lev = np.repeat(np.array([1.87819239e+04, 3.25021485e+07, 1.91623978e+08, 3.23919949e+08, 
                5.00182069e+04, 6.21923225e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
        elif cfg.mp_mode==-1: #                ['dt',     'dqv',       'dqn',         'liqratio', 'du',         'dv']
            # yscale_lev = np.repeat(np.array([1.87819e+04, 3.25021e+07, 1.58085e+08,  2.3,      5.00182e+04,   6.21923e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
            yscale_lev = np.repeat(np.array([1.87819e+04, 3.25021e+07, 1.58085e+08,    1.0,      5.00182e+04,   6.21923e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
        elif cfg.mp_mode==-2: #                ['dt',     'dqtot',       'cloud_frac',      'liqratio', 'du',         'dv']
            yscale_lev = np.repeat(np.array([1.87819e+04, 3.25021e+07,    5.914,              1.0,       5.00182e+04, 6.21923e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
        else:
            raise NotImplementedError()


        if cfg.input_norm_per_level:
            raise NotImplementedError()
            
        if cfg.predict_fluxes:
            scaleval = 1.58e8
            if cfg.mp_mode==-1:
                yscale_lev_new = np.repeat(np.array([1.87819e+04, scaleval, scaleval, 1.0,  5.00182e+04, 6.21923e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
            elif cfg.mp_mode==-2: #                                         cld_water_frac
                yscale_lev_new = np.repeat(np.array([1.87819e+04, scaleval,  5.914,   1.0,  5.00182e+04, 6.21923e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
            elif cfg.mp_mode==0:
                # if cfg.model_type != "RNN_autoreg_torchscript_physprec2":
                #     raise NotImplementedError()
                yscale_lev_new = np.repeat(np.array([1.87819e+04, scaleval, scaleval, scaleval,  5.00182e+04, 6.21923e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
            elif cfg.mp_mode==1:
                yscale_lev_new = np.repeat(np.array([1.87819e+04, scaleval, scaleval,  5.00182e+04, 6.21923e+04], dtype=np.float32).reshape((1,-1)),nlev,axis=0)
                print("GOT HERE")
                print("yscale lev 1", yscale_lev_new[55:,1], "2",yscale_lev_new[55:,2])

            else:
                raise NotImplementedError()
            loss_weights =  yscale_lev / yscale_lev_new
            print("Mean loss weights: ", loss_weights.mean())
            if cfg.strat_temp_weight_factor != 1.0:
                loss_weights[0:10,0] = loss_weights[0:10,0]*cfg.strat_temp_weight_factor
                print("HEY! Weighting heating tendencies in top 10 levels by a factor of {} in the loss".format(cfg.strat_temp_weight_factor))
            if cfg.scalar_weight_factor != 1.0:
                loss_weights_sfc = np.zeros_like(yscale_sca)
                loss_weights_sfc[:] = cfg.scalar_weight_factor
                loss_weights_sfc = torch.from_numpy(loss_weights_sfc).to(device, torch.float32)
                print("HEY! Weighting scalars by a factor of {} in the loss".format(cfg.scalar_weight_factor))
            yscale_lev = yscale_lev_new
            yscale_sca[2:4] = scaleval
            # print("scale lev 3", yscale_lev[:,3])
        
            # print("yscale lev 3", yscale_lev[:,3])


    if cfg.input_norm_per_level:
        xmax_lev = input_max[vars_2D_inp].to_dataarray(dim='features', name='inputs_lev').transpose().values
        xmin_lev = input_min[vars_2D_inp].to_dataarray(dim='features', name='inputs_lev').transpose().values
        xmean_lev = input_mean[vars_2D_inp].to_dataarray(dim='features', name='inputs_lev').transpose().values
        from norm_coefficients import lbd_qc_lev, lbd_qi_lev, lbd_qn_lev
        lbd_qc = lbd_qc_lev
        lbd_qi = lbd_qi_lev
        lbd_qn = lbd_qn_lev
        if cfg.cld_inp_transformation=="sqrt":
            # raise NotImplementedError("cloud square-root-scaling not compatible with level-wise normalization")
            from norm_coefficients import cldliq_sqrt_max_lev, cldice_sqrt_max_lev
            xmax_lev[:,2] = cldliq_sqrt_max_lev 
            xmax_lev[:,3] = cldice_sqrt_max_lev 
        if cfg.rh_input_to_q:
            from norm_coefficients import q_min_lev, q_max_lev, q_mean_lev
            if cfg.include_q_input:
                xmax_lev = np.concatenate((xmax_lev, q_max_lev.reshape((-1,1))),axis=1)
                xmin_lev = np.concatenate((xmin_lev, q_min_lev.reshape((-1,1))),axis=1)
                xmean_lev = np.concatenate((xmean_lev,  np.zeros((60,1), dtype=np.float32)),axis=1)
            else:
                xmin_lev[:,1] = q_min_lev 
                xmax_lev[:,1] = q_max_lev 
                # xmean_lev[:,1] = q_mean_lev 
                xmean_lev[:,1] = np.zeros((60), dtype=np.float32)

    else:
        from norm_coefficients import lbd_qc_mean, lbd_qi_mean, lbd_qn_mean
        lbd_qc = lbd_qc_mean
        lbd_qi = lbd_qi_mean
        lbd_qn = lbd_qn_mean
        xmin_lev = np.array([ 1.56582825e+02,  0.0000000e+00,  0.0000000e+00,  0.0000000e+00,
                -1.46704926e+02, -2.35915283e+02, -4.92735580e-03, -1.11688621e-06,
                -4.69117053e-02, -4.92735580e-03, -1.11688621e-06, -4.69117053e-02,
                9.70113589e-09,  1.78764156e-10,  3.65223324e-10], dtype=np.float32).reshape((1,-1))
        
        xmax_lev = np.array([3.21864136e+02, 1.0000000e+00, 1.0000000e+00, 1.0000000e+00,
                2.13669708e+02, 1.41469925e+02, 6.18724059e-03, 8.70866188e-07,
                4.59552743e-02, 6.18724059e-03, 8.70866188e-07, 4.59552743e-02,
                1.80104525e-05, 9.98605856e-07, 4.90858383e-07], dtype=np.float32).reshape((1,-1))
        
        # xmean_lev = np.zeros((15), dtype=np.float32).reshape((1,-1))
        xmean_lev = np.array([ 2.4652231e+02,  5.0792712e-01,  7.3151014e-06,  3.7296347e-06,
                    7.8239331e+00,  4.0367767e-02,  1.8644631e-06,  2.8351113e-09,
                    -6.8700395e-08,  1.8643551e-06,  2.8350911e-09, -6.9796215e-08,
                    1.9556560e-06,  8.2271487e-07,  3.8844493e-07], dtype=np.float32).reshape((1,-1))

        if cfg.cld_inp_transformation=="sqrt": 
            xmax_lev[0,2:4] = np.array([0.0007122298, 0.000688873])
            xmin_lev[0,2:4] = np.array([0.0,0.0])
            xmean_lev[0,2:4] = np.array([0.020437788,0.017036619])

        if cfg.include_prev_outputs:
            xmax_prevout = np.array([1.6314061e-03, 8.9240649e-07, 2.0485280e-07, 4.7505119e-07,
                   1.1354494e-03], dtype=np.float32).reshape((1,-1))
            
            xmin_prevout = np.array([-1.3457362e-03, -9.0609535e-07, -1.1949140e-07, -2.0962088e-07,
                   -1.3081296e-03], dtype=np.float32).reshape((1,-1))
            # xmean_lev_prevout = np.zeros((5), dtype=np.float32).reshape((1,-1))
            xmean_prevout = np.array([-1.7993794e-06, -2.8229272e-09,  7.1136300e-12, -9.3221915e-13, 3.6559445e-07], dtype=np.float32).reshape((1,-1))

            xmax_lev = np.concatenate((xmax_lev, xmax_prevout),axis=1)
            xmin_lev = np.concatenate((xmin_lev, xmin_prevout),axis=1)
            xmean_lev = np.concatenate((xmean_lev, xmean_prevout),axis=1)

        if cfg.rh_input_to_q:
            q_max = np.array([0.025], dtype=np.float32).reshape((1,-1)) 
            q_min = np.array([3.0e-8], dtype=np.float32).reshape((1,-1)) 
            # q_mean = 0.0  np.array([0.0], dtype=np.float32).reshape((1,-1)) 
            q_mean = np.array([0.0025], dtype=np.float32).reshape((1,-1)) 
            if cfg.include_q_input:
                xmax_lev = np.concatenate((xmax_lev, q_max),axis=1)
                xmin_lev = np.concatenate((xmin_lev, q_min),axis=1)
                xmean_lev = np.concatenate((xmean_lev, q_mean),axis=1)
            else:
                xmax_lev[0,1] = q_max; xmin_lev[0,1] = q_min
                # xmean_lev[0,1] = 0.0
                xmean_lev[0,1] = q_mean

        xmin_lev = np.repeat(xmin_lev,nlev,axis=0)
        xmax_lev = np.repeat(xmax_lev,nlev,axis=0)
        xmean_lev = np.repeat(xmean_lev, nlev,axis=0)

    
    ycoeffs = (yscale_lev, yscale_sca)
    print("Y coeff shapes:", yscale_lev.shape, yscale_sca.shape)
    print("yscale lev 1", yscale_lev[55:,1], "2",yscale_lev[55:,2])
    print("yscale sca", yscale_sca)

    xdiv_lev = xmax_lev - xmin_lev
    if xdiv_lev[-1,-1] == 0.0:
        # the division coefficients for N2O, CH4 are zero in lower atmosphere, fix:
        xdiv1 = xdiv_lev[:,-1]
        xdiv1_min = np.min(xdiv1[xdiv1>0.0])
        xdiv1[xdiv1==0.0] = xdiv1_min
        xdiv_lev[:,-1] = xdiv1 
        
        xdiv1 = xdiv_lev[:,-2]
        xdiv1_min = np.min(xdiv1[xdiv1>0.0])
        xdiv1[xdiv1==0.0] = xdiv1_min
        xdiv_lev[:,-2] = xdiv1 
        
    if cfg.include_prev_inputs:
        xmean_lev = np.concatenate((xmean_lev, xmean_lev[:,0:6]), axis=1)
        xdiv_lev =  np.concatenate((xdiv_lev, xdiv_lev[:,0:6]), axis=1)
                   
    xmean_sca = input_mean[vars_1D_inp].to_dataarray(dim='features', name='inputs_sca').transpose().values
    xmax_sca = input_max[vars_1D_inp].to_dataarray(dim='features', name='inputs_sca').transpose().values
    xmin_sca = input_min[vars_1D_inp].to_dataarray(dim='features', name='inputs_sca').transpose().values
    xdiv_sca = xmax_sca - xmin_sca
    # print("xmean_sca", xmean_sca, "xdiv_sca", xdiv_sca)

    if cfg.remove_past_sfc_inputs:
        nx_sfc = nx_sfc - 5
        sfc_vars_remove = (17, 18, 19, 20, 21)
        xdiv_sca =  np.delete(xdiv_sca,sfc_vars_remove)
        xmean_sca =  np.delete(xmean_sca,sfc_vars_remove)

    if cfg.model_type=="radflux":
        xdiv_sca[1] = 1.0 
        xdiv_sca[6] = 1.0 
        xmean_sca[1] = 0.0
        xmean_sca[6] = 0.0
    elif cfg.model_type=="physrad":
        xdiv_sca[1] = 1.0; xmean_sca[1] = 0.0
        xdiv_sca[6] = 1.0; xmean_sca[6] = 0.0
        xdiv_sca[9] = 1.0; xmean_sca[9] = 0.0
        xdiv_sca[10] = 1.0; xmean_sca[10] = 0.0

    if cfg.snowhice_fix:
        xmean_sca[15] = 0.0 
        xdiv_sca[15] = 1.0 
        
    xcoeff_sca = np.stack((xmean_sca, xdiv_sca))
    xcoeff_lev = np.stack((xmean_lev, xdiv_lev))
    xcoeffs = np.float32(xcoeff_lev), np.float32(xcoeff_sca)
    if loss_weights is not None:
        loss_weights = torch.from_numpy(loss_weights).to(device, torch.float32)
    # ------------------------------------------------------------------------------------------------

    
    if cfg.ensemble_size>1:
        use_ensemble = True 
        is_stochastic = True
        if cfg.loss_fn_type not in ["CRPS","variogram_score","energy_score","ds_score"]:
            raise NotImplementedError("To train stochastic RNN, use CRPS or variogram loss")
    else:
        use_ensemble = False
        is_stochastic = False 

    # ---------------------------------------- SELECT MODEL  -----------------------------------------

    conf = OmegaConf.to_container(cfg)
    dtypestr = "{}".format(dtype)
    cwd = os.getcwd()
    conf["dtypestr"] = dtypestr
    conf["cwd"] = cwd
    conf["model_num"] = randrange(10,99999)
    
    if cfg.use_wandb:
        os.environ["WANDB__SERVICE_WAIT"]="400"
        run = wandb.init(
            project="climsim",
            config=conf
        )       
    
    coeffs = {
        'yscale_lev': yscale_lev, 'yscale_sca': yscale_sca,
        'xmean_lev': xmean_lev, 'xmean_sca': xmean_sca,       
        'xdiv_lev': xdiv_lev, 'xdiv_sca': xdiv_sca,  
        'hyam': hyam, 'hybm': hybm,       
        'hyai': hyai, 'hybi': hybi,
        'lbd_qc':lbd_qc, 'lbd_qi':lbd_qi, 'lbd_qn':lbd_qn
    }
    cfg.nx = nx
    cfg.nx_sfc = nx_sfc
    cfg.ny = ny
    cfg.ny_sfc = ny_sfc
    cfg.nlev = nlev
    if cfg.model_type=="LSTM":
        cfg.use_lstm=True 
    else:
        cfg.use_lstm=False 
    print("Setting up RNN model using nx={}, nx_sfc={}, ny={}, ny_sfc={}".format(nx,nx_sfc,ny,ny_sfc))

    if cfg.autoregressive:

      if cfg.model_type in ["LSTM","GRU"]:
        print("training regular RNN_autoreg")
        from models.models import RNN_autoreg
        model = RNN_autoreg(cfg, coeffs, device)
  
      # elif cfg.model_type=="physrad":
      elif cfg.model_type=="physRNN": 
        
        # if cfg.use_physrad:
        # torch._functorch.config.donated_buffer=False

        # Option 1: use full pretrained model + another MLP to reduce the number of g-points to desired
        # ng_lw = 128
        # ng_sw = 112 
        mlp_gasopt_model_lw, mlp_gasopt_model_sw, mlp_gasopt_model_sw2  = None,None,None
        if cfg.existing_gasopt_file_lw != "None" and cfg.use_physrad:
          print("Loading pre-existing longwave gas optics model from {}".format(cfg.existing_gasopt_file_lw))

          if "rrtmgp" in cfg.existing_gasopt_file_lw:
            # from norm_coefficients import gasopt_lw_inp_max, gasopt_lw_inp_min, gasopt_lw_outp_mean, gasopt_lw_outp_std
            # ng = 16
            ng_lw = 128
            mlp_gasopt_model_lw = load_gas_optics_model(cfg.existing_gasopt_file_lw, device, num_outputs_desired=ng_lw)#, lock_weights=True)
            # infostr = summary(mlp_gasopt_model_lw)
            # print(infostr)
          else:
             # Load newer, spectrally reduced (ng = 16) gas optics models with custom bands from a statedict
            mlp_gasopt_model_lw  = load_reduced_gas_optics_model(
                cfg.existing_gasopt_file_lw, device, is_longwave=True)#, model_key="gas_optics_model_sw_abs")

        if cfg.existing_gasopt_file_sw != "None" and cfg.use_physrad:
          print("Loading pre-existing shortwave !ABSORPTION! gas optics model from {}".format(cfg.existing_gasopt_file_sw))
          if "rrtmgp" in cfg.existing_gasopt_file_sw:
            # Load older (Ukkonen & Hogan 2023) RRTMGP emulators from netCDF file
            ng_sw = 112 
            mlp_gasopt_model_sw = load_gas_optics_model(cfg.existing_gasopt_file_sw, device, num_outputs_desired=ng_sw)
            existing_gasopt_file_sw2 = cfg.existing_gasopt_file_sw.replace('absorption', 'rayleigh')
            print("Loading pre-existing shortwave !RAYLEIGH! gas optics model from {}".format(existing_gasopt_file_sw2))
            mlp_gasopt_model_sw2 = load_gas_optics_model(existing_gasopt_file_sw2, device, num_outputs_desired=ng_sw)

          else:
            # Load newer, spectrally reduced (ng = 16) gas optics models with custom bands from a statedict
            mlp_gasopt_model_sw  = load_reduced_gas_optics_model(
                cfg.existing_gasopt_file_sw, device, is_longwave=False)#, model_key="gas_optics_model_sw_abs")
            mlp_gasopt_model_sw2 = load_reduced_gas_optics_model(
                cfg.existing_gasopt_file_sw2, device, is_longwave=False)#, model_key="gas_optics_model_sw_ray")
            ng_sw = mlp_gasopt_model_sw.ng

        from models.models_phys import physical_RNN_autoreg
        model = physical_RNN_autoreg(cfg, coeffs, device,
                    gas_optics_model_lw = mlp_gasopt_model_lw,
                    gas_optics_model_sw1 = mlp_gasopt_model_sw,
                    gas_optics_model_sw2 = mlp_gasopt_model_sw2)
      else:
        raise NotImplementedError("Model type {} not implemented".format(cfg.model_type))

    else:

      raise NotImplementedError("Non-autoregressive model not implemented")

    model = model.to(device)
    # model = torch.compile(model) # huge slowdown! better with kernel-level @torch.compiles

    infostr = summary(model)
    num_params = infostr.total_params
    if cfg.use_wandb:
        conf["num_params"] = num_params 
        wandb.config.update(conf)

    # ------------------------------------------------------------------------------------------------
    # --------------------------------------- DATA I/O -----------------------------------------------

    if cfg.autoregressive:
        batch_size_tr = nloc
    else:
        batch_size_tr = cfg.batch_size_tr

    pin = False
    persistent=False
    
    if cfg.num_workers==0:
        no_multiprocessing=True
        prefetch_factor = None
    else:
        no_multiprocessing=False
        prefetch_factor = 1


    # To improve IO, which is a bottleneck, increase the batch size by a factor of chunk_factor and load this many
    # batches at once. These chk then need to be manually split into batches within the data iteration loop  
    train_data = generator_xy(tr_data_path, cache = cfg.cache, nloc = nloc,
                    remove_past_sfc_inputs = cfg.remove_past_sfc_inputs, mp_mode = cfg.mp_mode,
                    v4_to_v5_inputs = cfg.v4_to_v5_inputs, rh_prune = cfg.rh_prune,  
                    rh_input_to_q=cfg.rh_input_to_q,  include_q_input=cfg.include_q_input,
                    hyam=hyam,hybm=hybm,
                    lbd_qc=lbd_qc, lbd_qi=lbd_qi, lbd_qn=lbd_qn,
                    cld_inp_transformation=cfg.cld_inp_transformation,
                    qinput_prune = cfg.qinput_prune, output_prune = cfg.output_prune, 
                    include_prev_inputs=cfg.include_prev_inputs, include_prev_outputs=cfg.include_prev_outputs,
                    ycoeffs=ycoeffs, xcoeffs=xcoeffs, no_multiprocessing=no_multiprocessing)
    
    train_batch_sampler = BatchSampler(cfg.chunksize_train, # samples per chunk 
                                       # num_samples=train_data.ntimesteps*nloc, shuffle=shuffle_data)
                                       num_samples = train_data.ntimesteps, shuffle = cfg.shuffle_data, 
                                       skip_first=skip_first_index)
    
    train_loader = DataLoader(dataset = train_data, num_workers = cfg.num_workers, 
                              sampler = train_batch_sampler, 
                              batch_size=None, batch_sampler=None, 
                              prefetch_factor = prefetch_factor, 
                              pin_memory=pin, persistent_workers=persistent)
    

    val_data = generator_xy(val_data_path, cache=cfg.val_cache, 
                    remove_past_sfc_inputs = cfg.remove_past_sfc_inputs, mp_mode = cfg.mp_mode,
                    v4_to_v5_inputs = cfg.v4_to_v5_inputs, rh_prune = cfg.rh_prune, 
                    rh_input_to_q=cfg.rh_input_to_q, include_q_input=cfg.include_q_input,
                    hyam=hyam,hybm=hybm,
                    lbd_qc=lbd_qc, lbd_qi=lbd_qi, lbd_qn=lbd_qn,
                    cld_inp_transformation=cfg.cld_inp_transformation,
                    qinput_prune = cfg.qinput_prune, output_prune = cfg.output_prune, 
                    include_prev_inputs=cfg.include_prev_inputs, include_prev_outputs=cfg.include_prev_outputs,
                    ycoeffs=ycoeffs, xcoeffs=xcoeffs, no_multiprocessing=no_multiprocessing)
    
    val_batch_sampler = BatchSampler(cfg.chunksize_val, 
                                       # num_samples=val_data.ntimesteps*nloc_val, shuffle=shuffle_data)
                                       num_samples=val_data.ntimesteps, shuffle = cfg.shuffle_data,
                                       skip_first=skip_first_index)
    
    val_loader = DataLoader(dataset=val_data, num_workers = cfg.num_workers, 
                              sampler = val_batch_sampler, 
                              batch_size=None, batch_sampler=None, 
                              prefetch_factor = prefetch_factor, 
                              pin_memory=pin, persistent_workers=persistent)
    if cfg.autoregressive:
        nloc_val = batch_size_val = val_data.nloc
    else:
        nloc_val = val_data.nloc
        batch_size_val = cfg.batch_size_val 

    print("batch_size_tr: {}, batch_size_val: {}".format(batch_size_tr, batch_size_val))


    # -------------------------------------------------------------------------------------------------------
    # ----------------------------------- METRICS AND LOSS FUNCTIONS  ---------------------------------------

    metric_h_con = metrics.get_energy_metric(hyai, hybi, device)
    metric_water_con = metrics.get_water_conservation(hyai, hybi, device)

    metric_rh = metrics.get_rh_loss(hyam,hybm, device)
    
    # mse = metrics.get_mse_flatten(weights)
    metrics_det = metrics.get_metrics_flatten(loss_weights, loss_weights_sfc)
    
    if cfg.loss_fn_type == "mse":
        loss_fn = metrics_det
    elif cfg.loss_fn_type == "huber":
        loss_fn = metrics_det
    elif cfg.loss_fn_type == "CRPS":
        loss_fn = metrics.get_CRPS(cfg.crps_sumvar, loss_weights)
        print("CRPS sum variables first:", cfg.crps_sumvar)
    elif cfg.loss_fn_type == "variogram_score":
        loss_fn = metrics.variogram_score   
    elif cfg.loss_fn_type == "energy_score":
        loss_fn = metrics.get_energy_score(loss_weights)   
    elif cfg.loss_fn_type == "ds_score":
        loss_fn = metrics.ds_score   
    else:
        raise NotImplementedError("loss_fn {} not implemented".format(cfg.loss_fn_type))
        
    # -------------------------------------------------------------------------------------------------------
    # --------------------------------------------- OPTIMIZER -----------------------------------------------

    if cfg.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr = cfg.lr)
    elif cfg.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr = cfg.lr)
    elif cfg.optimizer == "adamwschedulefree":
        import schedulefree
        optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=cfg.lr)
    elif cfg.optimizer == "soap":
        from soap import SOAP
        optimizer = SOAP(model.parameters(), lr = cfg.lr, betas=(.95, .95), weight_decay=.01, precondition_frequency=10)
    elif cfg.optimizer == "muon":
        from muon import SingleDeviceMuonWithAuxAdam
        hidden_weights = [p for p in model.parameters() if p.ndim >= 2]
        hidden_gains_biases = [p for p in model.parameters() if p.ndim < 2]
        rnn_params = [*model.rnn1.parameters(), *model.rnn2.parameters()]
        param_groups = [
            dict(params=hidden_weights, use_muon=True,
                lr=cfg.lr, weight_decay=0.01),
            dict(params=hidden_gains_biases, use_muon=False,
                lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01),
        ]
        optimizer = SingleDeviceMuonWithAuxAdam(param_groups)  
    else:
        raise NotImplementedError(("optimizer {} not implemented".format(cfg.optimizer)))

    # -------------------------------------------------------------------------------------------------------
    # -------------------------------- ROLLOUT SCHEDULE AND LR SCHEDULER ------------------------------------

    timewindow_default = 1
    rollout_schedule = cfg.rollout_schedule #timestep_schedule[0:10].tolist()
    timestep_schedule = np.arange(1000)
    timestep_schedule[0:len(rollout_schedule)] = rollout_schedule
    timestep_schedule[len(rollout_schedule):] = rollout_schedule[len(rollout_schedule)-1]

    if cfg.lr_scheduler=="OneCycleLR":
        #   https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html
        max_lr = cfg.scheduler_max_lr
        min_lr = cfg.scheduler_min_lr
        final_div_factor = cfg.lr/min_lr
        scheduler_end_epoch = cfg.scheduler_end_epoch
        pct_start = cfg.scheduler_peak_epoch / scheduler_end_epoch
        annealing = cfg.scheduler_annealing # "linear" #"cos"
        print("Using OneCycleLR with max_lr={} total steps={}, min_lr={}, pct_start={}, anneal={}".format(max_lr, scheduler_end_epoch, min_lr, pct_start, annealing))
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, 
                                                            div_factor=max_lr/cfg.lr,
                                                            final_div_factor=final_div_factor,
                                                            total_steps=scheduler_end_epoch,
                                                            pct_start=pct_start, 
                                                            anneal_strategy=annealing)                                                         
    elif cfg.lr_scheduler=="StepLR":
      print("Using StepLR with gamma={}".format(cfg.lr_gamma))
      lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=cfg.lr_gamma, last_epoch=-1)
    elif cfg.lr_scheduler=="None":
      print("not using a LR scheduler")
      lr_scheduler=None
    else:
      raise NotImplementedError(("scheduler {} not supported".format(cfg.lr_scheduler)))
    
    train_runner = train_or_eval_one_epoch(train_loader, model, device, dtype, cfg, metrics_det, 
                                           metric_h_con, metric_water_con, metric_rh, batch_size_tr,  train=True, model_is_stochastic=is_stochastic)
    val_runner = train_or_eval_one_epoch(val_loader, model, device, dtype, cfg, metrics_det,
                                           metric_h_con, metric_water_con, metric_rh, batch_size_val, train=False, model_is_stochastic=is_stochastic)
    
    # Strings for saving model 
    inpstr = "v5" if cfg.v4_to_v5_inputs else "v4"
    physrad_str = "physRad-{}".format(cfg.ng_lw) if cfg.use_physrad else "MLRad"
    nx = model.xmean_lev.shape[1]
    MODEL_STR =  '{}_{}_nreg{}_lr{}.neur{}-{}_nx{}_x{}_mp{}_num{}'.format(cfg.model_type, physrad_str,
                                                                     cfg.nreg, cfg.lr, 
                                                                     cfg.nneur[0], cfg.nneur[1], 
                                                                     nx, inpstr, cfg.mp_mode,
                                                                     conf["model_num"] )
    print("MODEL_STR : {}".format(MODEL_STR))
    # SAVE_PATH       = "saved_models/" + MODEL_STR + ".pt"
    # save_file_torch = "saved_models/" + MODEL_STR + "_script.pt"
    
    best_val_loss = np.inf
    # best_val_loss = 0.0
    
    new_lr = cfg.lr
    
    start_epoch=0

    def filter_mismatched_keys(checkpoint_state_dict, model):
        model_state_dict = model.state_dict()
        filtered = {}
        skipped = []

        for k, v in checkpoint_state_dict.items():
            if k in model_state_dict:
                if v.shape == model_state_dict[k].shape:
                    filtered[k] = v
                else:
                    skipped.append((k, v.shape, model_state_dict[k].shape))
            else:
                skipped.append((k, v.shape, None))

        for k, ckpt_shape, model_shape in skipped:
            print(f"Skipping {k}: checkpoint {ckpt_shape} vs model {model_shape}")

        return filtered


    # load from checkpoint of it exists
    if len(cfg.model_file_checkpoint)>0:
        print("loading existing model from {}".format(cfg.model_file_checkpoint))
        checkpoint = torch.load("saved_models/"+cfg.model_file_checkpoint,weights_only=True)
        filtered_state_dict = filter_mismatched_keys(checkpoint['model_state_dict'], model)

        # checkpoint.preslay
        # remove_layers = ["preslay"]
        # for layer in remove_layers:
        #     del checkpoint[layer]

        if cfg.retrain_det_model:
        #   model.load_state_dict(checkpoint['model_state_dict'],strict=False)
          model.load_state_dict(filtered_state_dict,strict=False)

          # all_layers = list(model.named_children())
          all_layers = [name for name, _ in model.named_children()]
          # all_layers.remove("rnn3")
          # all_layers.remove("mlp_output")
        #   unfreeze_layers = ["rnn3","mlp_output","mlp_latent","gas_optics_lw_reduce1","gas_optics_lw_reduce2"]
          # unfreeze_layers = ["rnn3","mlp_output"]
          unfreeze_layers = ["rnn3"]

          for layer in unfreeze_layers:
            all_layers.remove(layer)
          print("Freezing weights of all layers except {}".format(unfreeze_layers))
          for name, param in model.named_parameters():
              # Get the top-level parent layer name (e.g., 'layer1' from 'layer1.0.weight')
              base_layer_name = name.split('.')[0]
              
              if base_layer_name in all_layers:
                  param.requires_grad = False
                  print("froze layer", base_layer_name)
              else:
                  print("did not freeze layer:", base_layer_name)
          infostr = summary(model)

        else:
          
          # model.load_state_dict(checkpoint['model_state_dict'])
          checkpoint = torch.load("saved_models/"+cfg.model_file_checkpoint,weights_only=True)
          filtered_state_dict = filter_mismatched_keys(checkpoint['model_state_dict'], model)
          model.load_state_dict(filtered_state_dict,strict=False)


        if not cfg.only_load_model:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']
        print("LOADED FROM MODEL CHECKPOINT SUCCESSFULLY; start_epoch:", start_epoch)
        # model.update_qv_for_rad=True
        # print("update qv", model.update_qv_for_rad)
          

        # if cfg.save_loaded_model_and_quit:
        #   MODEL_STR=cfg.model_file_checkpoint.split(".pt")[0]
        #   save_file_torch1 = "saved_models/" + MODEL_STR + "_script_cpu.pt"
        #   save_file_torch1_gpu = "saved_models/" + MODEL_STR + "_script_gpu.pt"
        #   save_file_torch2 = "saved_models/" + MODEL_STR + "_script_cpu2.pt"
        #   save_file_torch2_gpu = "saved_models/" + MODEL_STR + "_script_gpu2.pt"
        #   if is_stochastic:
        #       model.use_ensemble=False
        #   if cfg.predict_fluxes:
        #       return_neg_precip=False
        #       if model.return_neg_precip:
        #           return_neg_precip=True 
        #       model.return_neg_precip = False
        #   print("model allow xtra heating: {} ".format(model.allow_extra_heating))
        #   model.train(False)
        #   model = model.eval()
        #   model = model.to("cpu")
        #   dummy_input_lay = torch.zeros(384, 60, model.nx)
        #   dummy_input_sfc = torch.zeros(384, model.nx_sfc)
        #   dummy_mem  = torch.zeros(384,model.nlev_mem, model.nh_mem)
        #   inp_list = [dummy_input_lay, dummy_input_sfc, dummy_mem, dummy_input_lay]
        #   scripted_model = torch.jit.trace(model, example_inputs=(inp_list,))
        #   scripted_model = scripted_model.eval()
        #   # scripted_model = torch.jit.optimize_for_inference(scripted_model)
        #   scripted_model.save(save_file_torch2)
        #   print("saved model to: ", save_file_torch2)
        #   # scripted_model = torch.export.export(model, args=(inp_list,))
        #   # torch.export.save(scripted_model,save_file_torch2)
        #   # print(scripted_model)
        #   model = model.to(device)
        #   dummy_input_lay = dummy_input_lay.to(device)
        #   dummy_input_sfc = dummy_input_sfc.to(device)
        #   dummy_mem = dummy_mem.to(device)
        #   inp_list = [dummy_input_lay, dummy_input_sfc, dummy_mem, dummy_input_lay]
        #   scripted_model = torch.jit.trace(model, example_inputs=(inp_list,))
        #   scripted_model.save(save_file_torch2_gpu)
        #   print("saved model to: ", save_file_torch2_gpu)
        #   import torch_tensorrt
        #   quit()

    if cfg.save_loaded_model_and_quit: # test saving to TorchScript
      save_file_torch1 = "saved_models/" + MODEL_STR + "_script_gpu.pt"
      save_file_torch2 = "saved_models/" + MODEL_STR + "_script_cpu.pt"
      print("saving model to", save_file_torch2)
      # print("New best validation result obtained, saving model to", SAVE_PATH)
      if is_stochastic:
          model.use_ensemble=False
      if cfg.predict_fluxes:
        return_neg_precip=False
        if model.return_neg_precip:
          return_neg_precip=True 
          model.return_neg_precip = False
      model.train(False)
      # model.compile(mode="max-autotune")
    #   model = model.to(device)

      scripted_model_wrapped_gpu = model_wrapper(model, mp_mode=cfg.mp_mode,
                 qinput_prune=cfg.qinput_prune, rh_prune=cfg.rh_prune,
                 rh_to_q=cfg.rh_input_to_q, include_q_input=cfg.include_q_input, use_ar_noise=False, 
                 snowhice_fix=cfg.snowhice_fix, v5_input=cfg.v4_to_v5_inputs, is_stochastic=is_stochastic, add_stochastic_layer=model.add_stochastic_layer,
                 predict_fluxes=cfg.predict_fluxes,perturb=False, return_det=False)
      scripted_model_wrapped_gpu = scripted_model_wrapped_gpu.to(device)
      scripted_model_wrapped_gpu = torch.jit.script(scripted_model_wrapped_gpu)
      scripted_model_wrapped_gpu = scripted_model_wrapped_gpu.eval()
      scripted_model_wrapped_gpu = torch.jit.optimize_for_inference(scripted_model_wrapped_gpu)
      save_file_torch_wrap = "saved_models/" + MODEL_STR + "_script_gpu_wrapped.pt"
      scripted_model_wrapped_gpu.save(save_file_torch_wrap)

      model = model.to("cpu")
      scripted_model_wrapped_cpu = model_wrapper(model, mp_mode=cfg.mp_mode,
                 qinput_prune=cfg.qinput_prune, rh_prune=cfg.rh_prune,
                 rh_to_q=cfg.rh_input_to_q, include_q_input=cfg.include_q_input, use_ar_noise=False, 
                 snowhice_fix=cfg.snowhice_fix, v5_input=cfg.v4_to_v5_inputs,  is_stochastic=is_stochastic, add_stochastic_layer=model.add_stochastic_layer,
                 predict_fluxes=cfg.predict_fluxes,perturb=False, return_det=False)
      scripted_model_wrapped_cpu = torch.jit.script(scripted_model_wrapped_cpu)
      scripted_model_wrapped_cpu = scripted_model_wrapped_cpu.eval()
      scripted_model_wrapped_cpu = torch.jit.optimize_for_inference(scripted_model_wrapped_cpu)
      save_file_torch_wrap = "saved_models/" + MODEL_STR + "_script_cpu_wrapped.pt"
      scripted_model_wrapped_cpu.save(save_file_torch_wrap)

      quit()
      
    prev_nan = False
    # --------------------------------------------------------------------------------------------------------
    # ----------------------------------------- START TRAINING -----------------------------------------------

    for epoch in range(start_epoch, cfg.num_epochs):
        t0 = time.time()
        
        if cfg.timestep_scheduling:
            timesteps=timestep_schedule[epoch]            
        else:
            timesteps=timewindow_default
            
        print("Epoch {} Training rollout timesteps: {} ".format(epoch+1, timesteps))

        train_runner.eval_one_epoch(loss_fn, optimizer, epoch, timesteps, lr_scheduler)

        if cfg.lr_scheduler != "None":
          # lr_scheduler.step()
          # # debugging purpose
          print("last LR was", lr_scheduler.get_last_lr()) # will print last learning rate.
          
        if cfg.lr_scheduler=="StepLR":
            print("Calling scheduler .step()")
            lr_scheduler.step()
        elif cfg.lr_scheduler=="OneCycleLR" and epoch<(cfg.scheduler_end_epoch-1):
            print("Calling scheduler .step()")
            lr_scheduler.step()
        if train_runner.loader.dataset.cache:
            train_runner.loader.dataset.cache_loaded = True
        
        if cfg.use_wandb: 
            logged_metrics = train_runner.metrics.copy()
            logged_metrics.pop("rmse_perlev"); logged_metrics.pop("bias_perlev")
            nan_inds = np.isnan(logged_metrics['R2_lev']); num_nans = np.sum(nan_inds)
            nan_inds_moistening = np.isnan(logged_metrics['R2_lev'][:,1])
            # num_nans_moist = np.sum(nan_inds_moistening)
            logged_metrics['R2_lev'][nan_inds] = 0.0
            inf_inds = np.isinf(logged_metrics['R2_lev'])
            logged_metrics['R2_lev'][inf_inds] = 0.0
            # logged_metrics['R2_lev'][:,1][nan_inds_moistening] = 0.0
            logged_metrics['num_nans'] = num_nans
            # logged_metrics['num_nans_moist'] = num_nans_moist
            logged_metrics = {"train_"+k:v for k, v in logged_metrics.items()}
            logged_metrics['epoch'] = epoch
            wandb.log(logged_metrics)
            train_runner.metrics = {}

            if (np.isnan(logged_metrics['train_loss']) or (logged_metrics['train_R2'] < 0.0)):
                if prev_nan:
                    sys.exit("Loss was NaN or R-squared was below 0 two epochs in a row - something's wrong, stopping training") 
                else:
                    print("WARNING: Loss was NaN or R-squared was below 0")
                prev_nan = True 
            else:
                prev_nan = False 
            del logged_metrics

        # if (bool(epoch%2) and (epoch>=cfg.val_epoch_start)):
        if (epoch>=cfg.val_epoch_start):
            print("VALIDATION..")
            model.train(False)
            with torch.no_grad():
                val_runner.eval_one_epoch(loss_fn, optimizer, epoch, timesteps)
            model.train(True)
            if val_runner.loader.dataset.cache:
                val_runner.loader.dataset.cache_loaded = True

            if cfg.use_wandb: 
                logged_metrics = val_runner.metrics.copy()
                logged_metrics.pop("rmse_perlev"); logged_metrics.pop("bias_perlev")
                nan_inds = np.isnan(logged_metrics['R2_lev']); num_nans = np.sum(nan_inds)
                nan_inds_moistening = np.isnan(logged_metrics['R2_lev'][:,1])
                # num_nans_moist = np.sum(nan_inds_moistening)
                logged_metrics['R2_lev'][nan_inds] = 0.0
                # logged_metrics['R2_lev'][:,1][nan_inds_moistening] = 0.0
                inf_inds = np.isinf(logged_metrics['R2_lev'])
                logged_metrics['R2_lev'][inf_inds] = 0.0
                logged_metrics['num_nans'] = num_nans
                # logged_metrics['num_nans_moist'] = num_nans_moist
                logged_metrics = {"val_"+k:v for k, v in logged_metrics.items()}
                logged_metrics['epoch'] = epoch
                wandb.log(logged_metrics)
                del logged_metrics

            val_loss = val_runner.metrics["loss"]
            # val_loss = val_runner.metrics["R2"]

            # MODEL CHECKPOINT IF VALIDATION LOSS IMPROVED
            labels = ["dT/dt", "dq/dt", "dqliq/dt", "dqice/dt", "dU/dt", "dV/dt"]
            # if True:
            if cfg.save_model:
              always_save_epochs = [3,5,7,11,19,29,39,49,59,69]
              if val_loss < best_val_loss or epoch in always_save_epochs:
                if val_loss < best_val_loss:
                  SAVE_PATH       = "saved_models/" + MODEL_STR + "_BEST.pt"
                  best_val_loss = val_loss 
                else:
                  SAVE_PATH       = "saved_models/" + MODEL_STR + "_ep{}".format(epoch+1) + ".pt"

                print("saving model to", SAVE_PATH)
                # print("New best validation result obtained, saving model to", SAVE_PATH)
                if is_stochastic:
                    model.use_ensemble=False
                if cfg.predict_fluxes:
                  return_neg_precip=False
                  if model.return_neg_precip:
                    return_neg_precip=True 
                    model.return_neg_precip = False
                torch.save({
                            'epoch': epoch+1,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': lr_scheduler.state_dict(),
                            'val_loss': val_loss,
                            }, SAVE_PATH)  
                
                model.train(False)
                # model.compile(mode="max-autotune")

                scripted_model_wrapped_gpu = model_wrapper(model, mp_mode=cfg.mp_mode,
                 qinput_prune=cfg.qinput_prune, rh_prune=cfg.rh_prune,
                 rh_to_q=cfg.rh_input_to_q, include_q_input=cfg.include_q_input, use_ar_noise=False, 
                 snowhice_fix=cfg.snowhice_fix, v5_input=cfg.v4_to_v5_inputs, is_stochastic=is_stochastic, add_stochastic_layer=model.add_stochastic_layer,
                 predict_fluxes=cfg.predict_fluxes,perturb=False, return_det=False)
                scripted_model_wrapped_gpu = scripted_model_wrapped_gpu.to(device)
                scripted_model_wrapped_gpu = torch.jit.script(scripted_model_wrapped_gpu)
                scripted_model_wrapped_gpu = scripted_model_wrapped_gpu.eval()
                scripted_model_wrapped_gpu = torch.jit.optimize_for_inference(scripted_model_wrapped_gpu)
                save_file_torch_wrap = SAVE_PATH.split(".pt")[0] + "_script_gpu_wrapped.pt"
                scripted_model_wrapped_gpu.save(save_file_torch_wrap)

                model = model.to("cpu")
                scripted_model_wrapped_cpu = model_wrapper(model, mp_mode=cfg.mp_mode,
                            qinput_prune=cfg.qinput_prune, rh_prune=cfg.rh_prune,
                            rh_to_q=cfg.rh_input_to_q, include_q_input=cfg.include_q_input, use_ar_noise=False, 
                            snowhice_fix=cfg.snowhice_fix, v5_input=cfg.v4_to_v5_inputs,  is_stochastic=is_stochastic, add_stochastic_layer=model.add_stochastic_layer,
                            predict_fluxes=cfg.predict_fluxes,perturb=False, return_det=False)
                scripted_model_wrapped_cpu = torch.jit.script(scripted_model_wrapped_cpu)
                scripted_model_wrapped_cpu = scripted_model_wrapped_cpu.eval()
                scripted_model_wrapped_cpu = torch.jit.optimize_for_inference(scripted_model_wrapped_cpu)
                save_file_torch_wrap = SAVE_PATH.split(".pt")[0] + "_script_cpu_wrapped.pt"
                scripted_model_wrapped_cpu.save(save_file_torch_wrap)
    
                model = model.to(device)
                model.train(True)
                # model.compile(mode="default")
                print("model saved!")

                if is_stochastic:
                    model.use_ensemble=True
                if cfg.predict_fluxes:
                  if return_neg_precip: 
                    model.return_neg_precip = True    
                R2 = val_runner.metrics["R2_lev"]
                ncols, nrows = 3,2
                fig, axs = plt.subplots(ncols=ncols, nrows=nrows, figsize=(9.5, 4.5),
                                        layout="constrained")
                j = 0
                for irow in range(2):
                    for icol in range(3):
                        axs[irow,icol].plot(R2[:,j],level)
                        axs[irow,icol].set_ylim(0,1000)
                        axs[irow,icol].invert_yaxis()
                        axs[irow,icol].set_xlim(0,1)
                        axs[irow,icol].set_title(labels[j])
                        j = j + 1
                    
                fig.subplots_adjust(hspace=0)
                plt.savefig('val_eval/' + MODEL_STR + 'val_R2.pdf')

            plt.close()
            rmse = val_runner.metrics["rmse_perlev"]
            fig, axs = plt.subplots(ncols=1, nrows=6, figsize=(7.0, 12.0)) #layout="constrained")
            for i in range(6):
                axs[i].plot(np.arange(60), rmse[:,i]); 
                axs[i].set_title(labels[i])
                axs[i].set_xlim(0,60)
                axs[i].axvspan(0, 30, facecolor='0.2', alpha=0.2)
            fig.subplots_adjust(hspace=0.6)                                                     
            plt.savefig('val_eval/' + MODEL_STR + 'val_rmse.pdf')
            plt.close()
            bias = val_runner.metrics["bias_perlev"]
            fig, axs = plt.subplots(ncols=1, nrows=6, figsize=(7.0, 12.0)) #layout="constrained")
            for i in range(6):
                axs[i].plot(np.arange(60), bias[:,i]); 
                axs[i].set_title(labels[i])
                axs[i].set_xlim(0,60)
                axs[i].axvspan(0, 30, facecolor='0.2', alpha=0.2)
            fig.subplots_adjust(hspace=0.6)                                                     
            plt.savefig('val_eval/' + MODEL_STR + 'val_bias.pdf')
            plt.close()
            if batch_size_val==384:
                bias = val_runner.epoch_bias_collev
                #         diff  dT           dq             dv              dclw        dcli
                vars_stacked = [bias[:,:,0], bias[:,:,1], bias[:,:,5], bias[:,:,2], bias[:,:,3]]
                lat = grid_info.lat
                grid_area =  grid_info.area
                fig = plot_bias_diff(vars_stacked, grid_area, lat, level)
                fig.savefig('val_eval/' + MODEL_STR + 'val_zonalmeanbias.png')

                bias = val_runner.epoch_bias_collev_night
                #         diff  dT           dq             dv              dclw        dcli
                vars_stacked = [bias[:,:,0], bias[:,:,1], bias[:,:,5], bias[:,:,2], bias[:,:,3]]
                fig = plot_bias_diff(vars_stacked, grid_area, lat, level)
                fig.savefig('val_eval/' + MODEL_STR + 'val_zonalmeanbias_night.png')

            val_runner.metrics = {}
            plt.close()


        print('Epoch {}/{} complete, took {:.2f} seconds, autoreg window was {}'.format(epoch+1,cfg.num_epochs,time.time() - t0,timesteps))
        print('RAM Used (GB):', psutil.virtual_memory()[3]/1000000000, flush=True)

    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
