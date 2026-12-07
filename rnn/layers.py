#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pytorch layers
"""
import os 
import gc
import sys
import torch
import torch.nn as nn
import torch.nn.parameter as Parameter
# from layers_callbacks_torch import LayerPressure 
import torch.nn.functional as F
from typing import List, Tuple, Final, Optional
from torch import Tensor
# from models_torch_kernels import GLU
# from models_torch_kernels import *
import numpy as np 
from typing import Final 
import time 


class PositiveLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PositiveLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)

    # def forward(self, input):
    #     return nn.functional.linear(input, self.weight.exp())
    def forward(self, input):
        return nn.functional.linear(input, self.weight.clamp(min=0.))

 
# class LayerPressure(nn.Module):
#     def __init__(self,hyam, hybm, name='LayerPressure',
#                  norm=True,
#                  ):
#         super(LayerPressure, self).__init__()

#         self.nlev = hyam.shape[0]
        
#         hyam = torch.reshape(hyam,(1,self.nlev,1))
#         hybm = torch.reshape(hybm,(1,self.nlev,1))
#         self.register_buffer('hyam', hyam)
#         self.register_buffer('hybm', hybm)
#         self.norm = norm

#     def forward(self, sp):
#         # unnormalize
#         # sp = (sp + 1.0)*(self.sp_max - self.sp_min)/2 + self.sp_min

#         pres = self.hyam*100000.0 + sp*self.hybm
#         if self.norm:
#             pres = torch.sqrt(pres) / 314.0
#         return pres
    
# class PressureThickness(nn.Module):
#     def __init__(self,hyai, hybi, name='PressureThickness',
#                   # sp_min=62532.977,sp_max=104871.82,
#                   ):
#         super(PressureThickness, self).__init__()
#         self.nlev = hyai.shape[0] - 1
#         hyai = torch.reshape(hyai,(1,self.nlev+1,1))
#         hybi = torch.reshape(hybi,(1,self.nlev+1,1))
#         self.register_buffer('hyai', hyai)
#         self.register_buffer('hybi', hybi)

#     def forward(self, sp):
#         # sp  (batch, 1, 1)   
#         # hyai,hybi  (1, nlev+1, 1)
        
#         dp = sp*(self.hybi[:,1:self.nlev+1]-self.hybi[:,0:self.nlev]) + 100000.0*(self.hyai[:,1:self.nlev+1]-self.hyai[:,0:self.nlev])

#         return dp
    
# class LevelPressure(nn.Module):
#     def __init__(self,hyai, hybi, name='LevelPressure',
#                   # sp_min=62532.977,sp_max=104871.82,
#                   ):
#         super(LevelPressure, self).__init__()

#         self.nlev = hyai.shape[0] 
#         hyai = torch.reshape(hyai,(1,self.nlev,1))
#         hybi = torch.reshape(hybi,(1,self.nlev,1))
#         self.register_buffer('hyai', hyai)
#         self.register_buffer('hybi', hybi)

#     def forward(self, sp):
#         # sp  (batch, 1, 1)   
#         # hyai,hybi  (1, nlev+1, 1)
#         plev = sp*(self.hybi) + 100000.0*self.hyai

#         return plev

class LayerPressure(nn.Module):
    def __init__(self,hyam, hybm, name='LayerPressure',
                 norm=True, batch_first=False,
                 ):
        super(LayerPressure, self).__init__()
        self.nlev = hyam.shape[0]
        if batch_first:
          hyam = torch.reshape(hyam,(1,self.nlev,1))
          hybm = torch.reshape(hybm,(1,self.nlev,1))
        else:
          hyam = torch.reshape(hyam,(self.nlev,1,1))
          hybm = torch.reshape(hybm,(self.nlev,1,1))
        self.register_buffer('hyam', hyam)
        self.register_buffer('hybm', hybm)
        self.norm = norm

    def forward(self, sp):
        pres = self.hyam*100000.0 + sp*self.hybm
        if self.norm:
            pres = torch.sqrt(pres) / 314.0
        return pres
    
class PressureThickness(nn.Module):
    def __init__(self,hyai, hybi, name='PressureThickness',
                  ):
        super(PressureThickness, self).__init__()
        self.nlev = hyai.shape[0] - 1
        hyai = torch.reshape(hyai,(self.nlev+1,1,1))
        hybi = torch.reshape(hybi,(self.nlev+1,1,1))
        self.register_buffer('hyai', hyai)
        self.register_buffer('hybi', hybi)

    def forward(self, sp):
        dp = sp*(self.hybi[1:self.nlev+1]-self.hybi[0:self.nlev]) + 100000.0*(self.hyai[1:self.nlev+1]-self.hyai[0:self.nlev])
        return dp
    
class LevelPressure(nn.Module):
    def __init__(self,hyai, hybi, name='LevelPressure',
                  # sp_min=62532.977,sp_max=104871.82,
                  ):
        super(LevelPressure, self).__init__()
        self.nlev = hyai.shape[0] 
        hyai = torch.reshape(hyai,(self.nlev,1,1))
        hybi = torch.reshape(hybi,(self.nlev,1,1))
        self.register_buffer('hyai', hyai)
        self.register_buffer('hybi', hybi)

    def forward(self, sp):
        plev = sp*(self.hybi) + 100000.0*self.hyai
        return plev
    
def interpolate_tlev_batchfirst(tlay, play, plev):
    ncol, nlay = tlay.shape
    device = tlay.device
    dtype = tlay.dtype
    # Initialize output arrays
    tlev = torch.zeros(ncol, nlay + 1, dtype=dtype, device=device)
    
    tlev[:,0] = tlay[:,0] + (plev[:,0]-play[:,0])*(tlay[:,1]-tlay[:,0]) / (play[:,1]-play[:,0])
    for ilay in range(1, nlay-1):
        tlev[:,ilay] = (play[:,ilay-1]*tlay[:,ilay-1]*(plev[:,ilay]-play[:,ilay]) \
            + play[:,ilay]*tlay[:,ilay]*(play[:,ilay-1]-plev[:,ilay])) /  (plev[:,ilay]*(play[:,ilay-1] - play[:,ilay]))
                                
    tlev[:,nlay] = tlay[:,nlay-1] + (plev[:,nlay]-play[:,nlay-1])*(tlay[:,nlay-1]-tlay[:,nlay-2])  \
            / (play[:,nlay-1]-play[:,nlay-2])
                                
    return tlev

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
                print("ref bounds", ref_bounds, "model bounds", model_bounds)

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
