#!/usr/bin/env python3
# coding: utf-8
import pandas as pd
import numpy as np
from sklearn.neighbors import KDTree
from scipy.ndimage import gaussian_filter
from sys import argv
import os,re, heapq
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns
from scipy.ndimage import label as nd_label

def preprocess():
  vers = 2.2 #1D oma
  scri = 'cluster_conformer2.py'
  pref = {}
  # ======= Default pref defined in here =======
  #pref['run'] = 'define' ##define, cluster
  pref['run_ang'] = 1
  pref['run_dis'] = 1
  pref['run_puc'] = 1
  pref['run_sp'] = 0
  pref['cola'] = []
  pref['colp'] = []
  pref['cold'] = []
  pref["cols"] = []
  pref["dt"] = "info_dat.csv"
  pref['map_p'] = '/gpfs/home/ptsou/1_gly_water/mp_p_label.npz'
  pref['motion'] = 1
  
  
  pref['density'] = 1
  pref['R_local'] = 20
  pref['E_max'] = 6.0
  pref['barrier_min'] = 0.8
  pref['barrier_cutoff'] = 6.0
  pref['basinE'] = 6.0
  
  pref['R_local_d'] = 1.0
  pref['E_max_d'] = 6.0
  pref['barrier_min_d'] = 0.05
  pref['barrier_cutoff_d'] = 6.0
  pref['basinE_d'] = 2.0
  pref['barrier_ratio'] = 0.95
  pref['barrier_steps'] = 32
  
  pref['3D_scale'] = 2.5
  pref['stride'] = 500
  pref['interval_a'] = [60,120]
  pref['interval_p'] = [60,120]
  pref['interval_d'] = [5,10]
  pref['interval_s'] = [60,120]
  
  pref['kBT'] = 1 #2.479
  pref['sigma'] = 1.2
  
  pref['dtype'] = ''
  pref['xlim'] = []
  pref['ylim'] = []
  pref['zlim'] = []
  pref['bins'] = []
  
  pref['E'] = 'E'
  pref['min']= 'min'
  pref['Eunit'] = 1
  pref['CP_str'] = 1
  pref['frame_dt'] = 2.0
  pref['plot'] = 1
  pref['clean'] = 0

  # ======= Preprocessing ================
  pref_keys = [i for i in pref.keys()]
  for ar in argv[1:]:
    ar = ar.split('=')
    if (len(ar) > 1) & (ar[0] in pref_keys):
      if type(pref[ar[0]]) == list:
        pref[ar[0]] = eval(ar[1])
      else:
        pref[ar[0]] = type(pref[ar[0]])(ar[1])
    else:
      print ('keys= \n',pref,'\n')
      exit()

  if pref['clean']:
    fns  = 'maps_freeE.npz maps_label.npz mat_trans.npz basin_center.csv'
    fns += ' data_abs_diff.csv data_label_all.csv data_label.csv'
    fns += ' data_interval.csv data_dwell.csv data_dwell_all.csv'
    fns += ' data_stats_ex.csv data_stats_in.csv data_trans.csv'
    os.system(f"rm {fns}")
  return pref
 
####################################################
def make_periodic_coords(coords, box):
    ndim = coords.shape[1]
    shifts = [-1, 0, 1]

    all_coords = []
    map_back = []

    N = len(coords)

    for shift in np.array(np.meshgrid(*([shifts]*ndim))).T.reshape(-1, ndim):
        all_coords.append(coords + shift * box)
        map_back.append(np.arange(N, dtype=int))

    return np.vstack(all_coords), np.concatenate(map_back)

##########
def idx_to_coord(idx, centers):
  if isinstance(idx, tuple):
    return [centers[d][idx[d]] for d in range(len(idx))]
  else:
    return [centers[0][idx]]

##########
def coord_to_idx(crds, cen, data2D):
    crds = np.asarray(crds, dtype=float)
    # Normalize to (N, D)
    if crds.ndim == 1:
        crds = crds[None, :]  # (1, D)
        single_input = True
    else:
        single_input = False

    if data2D == 1:
      x_centers = np.asarray(cen[0])
      ix = np.abs(crds[:, 0:1] - x_centers[None, :]).argmin(axis=1)
      idx = np.stack([ix], axis=1)
    elif data2D == 2:
      x_centers, y_centers = np.asarray(cen[0]), np.asarray(cen[1])
      ix = np.abs(crds[:, 0:1] - x_centers[None, :]).argmin(axis=1)
      iy = np.abs(crds[:, 1:2] - y_centers[None, :]).argmin(axis=1)
      idx = np.stack([ix, iy], axis=1)
    else:
      x_centers, y_centers, z_centers = map(np.asarray, cen[:3])
      ix = np.abs(crds[:, 0:1] - x_centers[None, :]).argmin(axis=1)
      iy = np.abs(crds[:, 1:2] - y_centers[None, :]).argmin(axis=1)
      iz = np.abs(crds[:, 2:3] - z_centers[None, :]).argmin(axis=1)
      idx = np.stack([ix, iy, iz], axis=1)
    if single_input:
      return tuple(int(v) for v in idx[0])
    return idx

##########
def calc_relE(df):
  if pref["E"] not in ['E', 'rel_en','AE','E_f','E_i']:
    if pref["min"] == 'min':
      pref["min"] = df[pref['E']].min()
    else:
      pref["min"] = float(pref['min'])
    df['E'] = (df[pref['E']] - pref["min"])*pref['Eunit']
  else:
    print (f"Directly use {pref['E']} as energy")
    if pref['E'] != 'E':
      df['E'] = df[pref['E']]
  return df

##########
def calc_grid(df):
  if data2D == 1:
    xmin, xmax = pref['xlim']
    nx = pref['bins'][0] - 1
    x_edges = np.linspace(xmin, xmax, nx + 1)
    ix = np.digitize(df[col[0]].values, x_edges) - 1
    mask = (ix >= 0) & (ix < nx)
  elif data2D == 2:
    xmin, xmax = pref['xlim']
    ymin, ymax = pref['ylim']
    nx = pref['bins'][0] - 1
    ny = pref['bins'][1] - 1
    x_edges = np.linspace(xmin, xmax, nx + 1)
    y_edges = np.linspace(ymin, ymax, ny + 1)
    ix = np.digitize(df[col[0]].values, x_edges) - 1
    iy = np.digitize(df[col[1]].values, y_edges) - 1
    mask = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
  else:
    xmin, xmax = pref['xlim']
    ymin, ymax = pref['ylim']
    zmin, zmax = pref['zlim']
    nx = pref['bins'][0] - 1
    ny = pref['bins'][1] - 1
    nz= pref['bins'][2] - 1
    x_edges = np.linspace(xmin, xmax, nx + 1)
    y_edges = np.linspace(ymin, ymax, ny + 1)
    z_edges = np.linspace(zmin, zmax, nz + 1)
    ix = np.digitize(df[col[0]].values, x_edges) - 1
    iz = np.digitize(df[col[1]].values, z_edges) - 1
    mask = ((ix >= 0) & (ix < nx) &
           (iy >= 0) & (iy < ny) &
           (iz >= 0) & (iz < nz))

  E_max = df['E'].max()
  dfb = df.loc[mask].copy()
  
  if data2D == 1:
    dfb['ix'] = ix[mask]
    g = dfb.groupby(['ix'])['E'].min()
    F = np.full((nx), E_max)
    for (i), val in g.items():
      F[i] = val
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    X = np.meshgrid(x_centers, indexing='i')

    return pd.DataFrame({
        col[0]: X.ravel(),
        'E': F.ravel()})
      
  elif data2D == 2:
    dfb['ix'] = ix[mask]
    dfb['iy'] = iy[mask]
    g = dfb.groupby(['ix', 'iy'])['E'].min()
    F = np.full((nx, ny), E_max)
    for (i, j), val in g.items():
      F[i, j] = val
      
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    X, Y = np.meshgrid(x_centers, y_centers, indexing='ij')

    return pd.DataFrame({
        col[0]: X.ravel(),
        col[1]: Y.ravel(),
        'E': F.ravel()})  
  else:
    dfb['ix'] = ix[mask]
    dfb['iy'] = iy[mask]
    dfb['iz'] = iz[mask]
    g = dfb.groupby(['ix', 'iy', 'iz'])['E'].min()
    F = np.full((nx, ny, nz), E_max)
    for (i, j, k), val in g.items():
      F[i, j, k] = val
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    X, Y, Z = np.meshgrid(
        x_centers, y_centers, z_centers,
        indexing='ij')

    return pd.DataFrame({
        col[0]: X.ravel(),
        col[1]: Y.ravel(),
        col[2]: Z.ravel(),
        'E': F.ravel()})
        
############################################################
############################################################
def free_energy_map(dt, col, data2D, dtype):
  if pref['xlim']:
    xlim = pref['xlim']
    ylim = pref['ylim']
    zlim = pref['zlim']
    bins = pref['bins']
  else:
    if dtype == 'a':
      xlim = [0,360]
      ylim = [0,360]
      zlim = [0,360]
      bins = [73,73,73]
    elif dtype == 'p':
      xlim = [0,360]
      ylim = [0,180]
      bins = [73,37]
    elif dtype == 's':
      xlim = [-180,180]
      ylim = [-90,90]
      bins = [73,37]
    else:
      xlim = [2,27]
      ylim = [2,27]
      zlim = [2,27]
      bins = [26,26,26]

  if data2D == 1:
    xbin = np.linspace(xlim[0],xlim[1],bins[0])
    hist, xedges = np.histogram(dt[col[0]], bins=xbin, density=True)
    edges = [xedges]
  elif data2D == 2:
    xbin = np.linspace(xlim[0],xlim[1],bins[0])
    ybin = np.linspace(ylim[0],ylim[1],bins[1])
    hist, xedges, yedges = np.histogram2d(dt[col[0]], dt[col[1]], 
    bins=[xbin, ybin], density=True)
    edges = [xedges, yedges]
  else:
    xbin = np.linspace(xlim[0],xlim[1],bins[0])
    ybin = np.linspace(ylim[0],ylim[1],bins[1])
    zbin = np.linspace(zlim[0],zlim[1],bins[2])
    hist, edges = np.histogramdd(
    sample = np.vstack([dt[col[0]], dt[col[1]], dt[col[2]]]).T,
    bins = [xbin,ybin,zbin],
    density = True)
  
  P = hist.copy()
  P[P == 0] = 1e-12
  F = -1 * pref['kBT'] * np.log(P)
  F -= F.min()
  F = gaussian_filter(F, sigma=pref['sigma'])

  if data2D == 1:
    x_centers = np.asarray(0.5 * (edges[0][:-1] + edges[0][1:]))
    centers = [x_centers]
  elif data2D == 2:
    x_centers = np.asarray(0.5 * (edges[0][:-1] + edges[0][1:]))
    y_centers = np.asarray(0.5 * (edges[1][:-1] + edges[1][1:]))
    centers = [x_centers, y_centers]
  else:
    x_centers = np.asarray(0.5 * (edges[0][:-1] + edges[0][1:]))
    y_centers = np.asarray(0.5 * (edges[1][:-1] + edges[1][1:]))
    z_centers = np.asarray(0.5 * (edges[2][:-1] + edges[2][1:]))
    centers = [x_centers, y_centers, z_centers]
  return F, centers

##########
def find_local_minima(F, centers, col, data2D, dtype):
  ndim = F.ndim
  shape = F.shape
  
  if dtype == 'd':
    basinE = pref['basinE_d']
    R_local = pref['R_local_d']
    barrier_min = pref['barrier_min_d']
    
  else:
    basinE = pref['basinE']
    R_local= pref['R_local']
    barrier_min = pref['barrier_min']
  # --- flatten grid ---
  all_idx = np.array(list(np.ndindex(shape)))
  E = F.ravel()

  coords = np.zeros((len(all_idx), ndim))
  for d in range(ndim):
      coords[:, d] = centers[d][all_idx[:, d]]

  # --- low energy mask ---
  E_global_min = E.min()
  E_cut = E_global_min + basinE
  mask_low = E <= E_cut

  if not np.any(mask_low):
      raise ValueError("can not find global_min + basinE points")

  coords_low = coords[mask_low]
  E_low = E[mask_low]
  idx_low = all_idx[mask_low]

  # box length per dimension
  box = np.array([centers[d][-1] - centers[d][0] +
              (centers[d][1] - centers[d][0])
              for d in range(ndim)])

  coords_rep, map_back = make_periodic_coords(coords_low, box)
  
  # --- KDTree in coord space ---
  tree = KDTree(coords_rep)
  neigh_inds = tree.query_radius(coords_low, r=R_local)

  local_min_indices = []

  for i, neigh in enumerate(neigh_inds):
    real_neigh = map_back[neigh]
    real_neigh = np.unique(real_neigh)
    
    if E_low[i] == E_low[real_neigh].min():
      if data2D == 1:
        local_min_indices.append(idx_low[i][0])
      else:
        local_min_indices.append(tuple(idx_low[i]))


  # --- collect minima info ---
  minima = []
  for idx in local_min_indices:
      minima.append({
          "idx": idx,
          "E": round(F[idx], 3),
          "coord": idx_to_coord(idx, centers)
      })

  minima = sorted(minima, key=lambda x: x["E"])

  # --- basin merging via minimax barrier ---
  basin_list = []
  localc = []
  ncol = ''.join(col)

  block_j = []
  barrier_ls = [[] for i in range(len(minima))]
  for mi in range(len(minima)):
    for mj in range(len(minima)):
      if mi < mj:
        barrier = minimax_barrier(
          F, centers,
          minima[mi]["idx"],
          minima[mj]["idx"],
          data2D, ref='both',
          periodic_axes=1)
        
        mbarr = min(barrier)
        if mbarr < barrier_min:
          dist = sum(abs(a - b) for a, b in zip(minima[mi]["coord"], minima[mj]["coord"]))
          if mj in block_j:
            k = [i for i in range(len(basin_list)) if basin_list[i][1] == mj][0]
            if mbarr < basin_list[k][3]:  ## only the smallest barrier basin is grouped
              del basin_list[k]
              basin_list.append([mi, mj, dist, mbarr])
          else:
            basin_list.append([mi, mj, dist, mbarr])
            block_j.append(mj)
        if barrier[0] > barrier_min:
          barrier_ls[mi].append(round(barrier[0],3))
        if barrier[1] > barrier_min:
          barrier_ls[mj].append(round(barrier[1],3))
    
  for mi in range(len(minima)):
    # root basin
    if mi not in [b[1] for b in basin_list]:
      cent = [np.round(minima[mi]["coord"], 6).tolist()]
      if dtype == 'd':
        ccode = cent_code_d(cent[0])
      else:
        ccode = cent_code(cent[0])
      basin_set = [b for b in basin_list if b[0] == mi]
      barrier_mi = barrier_ls[mi] if barrier_ls[mi] else [99]
      
      for mj in [b[1] for b in basin_set]:
        #barrier_mi.extend(barrier_ls[mj])
        cent.append(list(np.round(minima[mj]["coord"],6)))
      localc.append([ncol, minima[mi]["E"], cent, ccode[0], ccode[1], round(min(barrier_mi) * pref['barrier_ratio'],3)])
  return localc

  
def cent_code(cent):
  output1, output2 = '', ''
  for i in cent:
    if i > 330 or i <= 30:
      output1 += 'C'
    elif i > 30 and i <= 90:
      output1 += 'G'
    elif i > 90 and i <= 150:
      output1 += 'A'
    elif i > 150 and i <= 210:
      output1 += 'T'
    elif i > 210 and i <= 270:
      output1 += 'a'
    elif i > 270 and i <= 330:
      output1 += 'g'
      
    if i <= 120:
      output2 += 'p'
    elif i > 120 and i <= 240:
      output2 += 't'
    elif i > 240 and i <= 360:
      output2 += 'm'
  return [output1, output2]
  
def cent_code_d(cent):
  output1, output2 = '', ''
  
  if pref['xlim']:
    step = (pref['xlim'][1] - pref['xlim'][0]) / 3
    x0 = pref['xlim'][0]
  else:
    print (f"xlim is needed for geneating codes")
    exit()
  for i in cent:
    if i >= x0 and i <= x0 + step * 1:
      output1 += 'A'
    elif i > x0 + step and i <= x0 + step * 2:
      output1 += 'B'
    elif i > x0 + step * 2 and i <= x0 + step * 3:
      output1 += 'C'
      
    if i >= x0 and i <= x0 + step * 0.5:
      output2 += 'A'
    elif i > x0 + step * 0.5 and i <= x0 + step * 1.0:
      output2 += 'B'
    elif i > x0 + step * 1.0 and i <= x0 + step * 1.5:
      output2 += 'C'
    elif i > x0 + step * 1.5 and i <= x0 + step * 2.0:
      output2 += 'D'
    elif i > x0 + step * 2.0 and i <= x0 + step * 2.5:
      output2 += 'E'
    elif i > x0 + step * 2.5 and i <= x0 + step * 3.0:
      output2 += 'F'
      
  return [output1, output2]
  
##########
def minimax_barrier(F, dt_cent, start_idx, end_idx, data2D, periodic_axes=None, ref=None):
  if data2D == 1:
    if periodic_axes:
      periodic_axes = [0]
    if isinstance(end_idx, tuple):
      end_idx = end_idx[0]
    nx = len(dt_cent[0])
    if not isinstance(F, np.ndarray):
        F_grid = F['E'].values.reshape((nx))
    else:
        F_grid = F
    shape = (nx)
    pq = [(F_grid[start_idx], 0, start_idx)] 
  elif data2D == 2:
    if periodic_axes:
      periodic_axes = [0,1]
    nx = len(dt_cent[1]) ###pkpkpk
    ny = len(dt_cent[0])
    if not isinstance(F, np.ndarray):
        F_grid = F['E'].values.reshape((ny, nx))
    else:
        F_grid = F
    shape = (ny, nx)
    pq = [(F_grid[tuple(start_idx)], 0, tuple(start_idx))] 
  else:
    if periodic_axes:
      periodic_axes = [0,1,2]
    nx = len(dt_cent[0])
    ny = len(dt_cent[1])
    nz = len(dt_cent[2])
    if not isinstance(F, np.ndarray):
        F_grid = F['E'].values.reshape((nz, ny, nx))
    else:
        F_grid = F
    shape = (nz, ny, nx)
    pq = [(F_grid[tuple(start_idx)], 0, tuple(start_idx))] 
  INF = np.inf

  # mask for max E
  if pref['E_max'] is None:
      mask = np.ones_like(F_grid, dtype=bool)
  else:
      mask = F_grid <= pref['E_max']

  cost = np.full(F_grid.shape, INF)
  cost[start_idx] = F_grid[start_idx]
  
  visited = np.zeros(F_grid.shape, dtype=bool)
  
  
  
  if ref == 'both':
    F_ref = [F_grid[start_idx], F_grid[end_idx]]
  else:
    F_ref = [0,0]
    
  if data2D == 1:
    neigh = [di for di in (-1,1)]
    periodic_axes = periodic_axes or []

    while pq:
      cur_cost, steps, i = heapq.heappop(pq)
      
      if visited[i]:
          continue
      if steps > pref['barrier_steps']:
          continue
      visited[i] = True

      if i == end_idx:
        return [cur_cost - F_ref[0], cur_cost - F_ref[1]]

      for di in neigh:
        ni = i + di

        if 0 in periodic_axes:
          ni = ni % nx

        # skip out-of-bound if not periodic
        if ni <0 or ni>=nx:
          continue

        if not mask[ni]:
          continue

        new_cost = max(cur_cost, F_grid[ni])
        
        if new_cost < cost[ni]:
          cost[ni] = new_cost
          heapq.heappush(pq,(new_cost, steps + 1, ni))
          
  elif data2D == 2:
    neigh = [(di, dj)
             for di in (-1, 0, 1)
             for dj in (-1, 0, 1)
             if not (di == 0 and dj == 0)]
    periodic_axes = periodic_axes or []

    while pq:
      cur_cost, steps, (i, j) = heapq.heappop(pq)
      
      if visited[i, j]:
          continue

      if steps > pref['barrier_steps']:
          continue
          
      visited[i, j] = True

      if (i, j) == tuple(end_idx):
        return [cur_cost - F_ref[0],cur_cost - F_ref[1]]

      for di, dj in neigh:
        ni = i + di
        nj = j + dj
        
        if 0 in periodic_axes:
            ni = ni % ny
        if 1 in periodic_axes:
            nj = nj % nx

        # skip out-of-bound if not periodic
        if ni < 0 or ni >= ny or nj < 0 or nj >= nx:
            continue

        if not mask[ni, nj]:
            continue

        new_cost = max(cur_cost, F_grid[ni, nj])
        if new_cost < cost[ni, nj]:
            cost[ni, nj] = new_cost
            heapq.heappush(pq, (new_cost, steps + 1, (ni, nj)))

  else:
    neigh = [(dk,di,dj)
             for dk in (-1,0,1)
             for di in (-1,0,1)
             for dj in (-1,0,1)
             if not (dk==0 and di==0 and dj==0)]
    periodic_axes = periodic_axes or []

    while pq:
      cur_cost, steps, (k,i,j) = heapq.heappop(pq)
      
      if visited[k,i,j]:
          continue
      if steps > pref['barrier_steps']:
          continue
          
      visited[k,i,j] = True

      if (k,i,j) == end_idx:
        return cur_cost - F_ref

      for dk,di,dj in neigh:
        nk = k+dk
        ni = i+di
        nj = j+dj

        if 0 in periodic_axes:
            nk = nk % nz
        if 1 in periodic_axes:
            ni = ni % ny
        if 2 in periodic_axes:
            nj = nj % nx

        # skip out-of-bound if not periodic
        if nk<0 or nk>=nz or ni<0 or ni>=ny or nj<0 or nj>=nx:
            continue

        if not mask[nk,ni,nj]:
            continue

        new_cost = max(cur_cost, F_grid[nk,ni,nj])
        if new_cost < cost[nk,ni,nj]:
            cost[nk,ni,nj] = new_cost
            heapq.heappush(pq,(new_cost, steps + 1, (nk,ni,nj)))
  return [99,99]

##########
def map_label(basin_ct, F, centers, data2D, ncol, dtype):
  if dtype == 'd':
    D_NEAR = pref['R_local_d']
    E_CUTOFF = pref['E_max_d']
    B_CUTOFF = pref['barrier_cutoff_d'] 
  else:
    D_NEAR = pref['R_local']
    E_CUTOFF = pref['E_max']
    B_CUTOFF = pref['barrier_cutoff'] 
  
  label_data = []
  if data2D == 1:
    if isinstance(centers, list):
      x_centers = centers[0]
    else:
      x_centers = centers.flatten() 
      
    ct_id = basin_ct['center'].copy()
    for ki, k in enumerate(ct_id):
      ct_id[ki] = eval(k)
      for ci, c in enumerate(eval(k)):
        ct_id[ki][ci] = coord_to_idx(c, centers, data2D)
        
    label_data = []
    
    for xi, x in enumerate(x_centers):
      found_best = 0
      Exy = F[xi]
      # ---------- high-energy region ----------
      if Exy > E_CUTOFF:
          label_data.append(-1)
          continue
      # ---------- find nearest basin center ----------
      best = {"d": 99,"idx": None,"coord": None, 'coordid_main': None, 'coordid': None}
      for ki, k in enumerate(basin_ct['center']):
        for ci, c in enumerate(eval(k)):
          d = abs(x - c[0])
          d = min(d, 360 - d)
          
          if d < D_NEAR:
              label_data.append(ki)
              found_best = 1
              break
          elif d < best["d"]:
              best = {"d": d, "idx": ki, "coord": c, "coordid_main": ct_id[ki][0], "coordid": ct_id[ki][ci]}
        if found_best:
          break
          
      # ---------- barrier calculation ----------
      if found_best:
        continue
      elif best["coord"] is None:
        label_data.append(-1)
      else:
        barrier = minimax_barrier(F, centers, (xi), best["coordid"], data2D)
        if barrier[0] > 0.2:
          label_data.append(-1)
        elif barrier[1] > B_CUTOFF:
          label_data.append(-1)
        elif barrier[1] > basin_ct.iloc[best["idx"]]['barrier_min']:
          if barrier[1] <= F[best["coordid"]]-1:
            label_data.append(best["idx"])
          else:
            label_data.append(-1)
        else:
          label_data.append(best["idx"])
    ### post-label
    Z = np.array(label_data)
    unique_labs = np.unique(Z)
    # --- 1.Enclaves ---
    for lab in unique_labs:
        if lab == -1: continue
        mask = (Z == lab).astype(int)
        padded = np.pad(mask, (1, 1), 'constant')
        diff = np.diff(padded)
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        
        for s, e in zip(starts, ends):
            length = e - s
            if length < 3:
                Z[s:e] = -1

    # --- 2.Boundary ---
    original_Z = Z.copy()
    n_points = len(original_Z)
    for i in range(n_points):
      curr_val = original_Z[i]
      if curr_val == -1: continue
      
      is_boundary = False
      for di in [-1, 1]:
        ni = (i + di) % n_points
        neighbor_val = original_Z[ni]
        
        if neighbor_val != -1 and neighbor_val != curr_val:
            is_boundary = True
            break
      
      if is_boundary:
        Z[i] = -1

    label_data = Z.tolist()
  elif data2D == 2:
    x_centers, y_centers = centers
    ct_id = basin_ct['center'].copy()
    for ki, k in enumerate(ct_id):
      ct_id[ki] = eval(k)
      for ci, c in enumerate(eval(k)):
        ct_id[ki][ci] = coord_to_idx(c, centers, data2D)
    
    for yi, y in enumerate(y_centers):
      label_data_y = []
      for xi, x in enumerate(x_centers):
        found_best = 0
        Exy = F[xi, yi]
        # ---------- high-energy region ----------
        if Exy > E_CUTOFF:
            label_data_y.append(-1)
            continue
        # ---------- find nearest basin center ----------
        best = {"d": 99,"idx": None,"coord": None, 'coordid': None, 'barrier': None}
        barrier = [99,99]
        for ki, k in enumerate(basin_ct['center']):
          for ci, c in enumerate(eval(k)):
            dx = abs(x - c[0])
            dx = min(dx, 360 - dx)
            dy = abs(y - c[1])
            dy = min(dy, 360 - dy)
            
            d = (dx**2 + dy**2) ** 0.5
            
            if d < D_NEAR:
                label_data_y.append(ki)
                found_best = 1
                break
            elif d <  D_NEAR * 6:  #128
              barrier = minimax_barrier(F, centers, (xi, yi), ct_id[ki][0], data2D, ref='both')
              if barrier[0] < 0.1:
                if d < best["d"]:
                  best = {"d": d, "idx": ki, "coord": c, "coordid": ct_id[ki], "barrier":barrier}
          if found_best:
            break
            
        # ---------- barrier calculation ----------
        if found_best:
          continue
        elif best["coord"] is None:
          label_data_y.append(-1)
        else:
          label_data_y.append(best["idx"])
      label_data.append(label_data_y)
      
    ### post-label
    Z = np.array(label_data)
    unique_labs = np.unique(Z)
    # --- 1.Enclaves ---
    for lab in unique_labs:
      if lab == -1: continue
      binary_mask = (Z == lab)
      structure = np.ones((3, 3))
      labeled_mask, num_features = nd_label(binary_mask, structure=structure)
      
      for i in range(1, num_features + 1):
        feature_indices = np.where(labeled_mask == i)
        if len(feature_indices[0]) < 10:
          Z[feature_indices] = -1

    # --- 2.Boundary ---
    original_Z = Z.copy()
    rows, cols_count = Z.shape
    for y in range(rows):
      for x in range(cols_count):
        curr_val = original_Z[y, x]
        if curr_val == -1: continue
        
        is_boundary = False
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
          ny, nx = y + dy, x + dx
          ny = ny % rows
          nx = nx % cols_count
          
          neighbor_val = original_Z[ny, nx]
          if neighbor_val != -1 and neighbor_val != curr_val:
              is_boundary = True
              break
        
        if is_boundary:
          Z[y, x] = -1
    label_data = Z.tolist()
  else:
    #D_NEAR = D_NEAR * pref['3D_scale']
    
    x_centers, y_centers, z_centers = centers
    ct_id = basin_ct['center'].copy()
    
    for ki, k in enumerate(ct_id):
        eval_k = eval(k)
        ct_id[ki] = [coord_to_idx(c, centers, data2D) for c in eval_k]
    
    label_data = []
    
    for zi, z in enumerate(z_centers):
      label_data_z = []
      for yi, y in enumerate(y_centers):
        label_data_y = []
        for xi, x in enumerate(x_centers):
          found_best = 0
          Exy = F[xi, yi, zi]
          
          # ---------- 1. high E filter ----------
          if Exy > E_CUTOFF:
              label_data_y.append(-1)
              continue
          
          # ---------- 2. fit basin center ----------
          best = {"d": 99, "idx": None, "coord": None}
          
          for ki, k_str in enumerate(basin_ct['center']):
            for ci, c in enumerate(eval(k_str)):
              dx = abs(x - c[0]); dx = min(dx, 360 - dx)
              dy = abs(y - c[1]); dy = min(dy, 360 - dy)
              dz = abs(z - c[2]); dz = min(dz, 360 - dz)
              
              d = (dx**2 + dy**2 + dz**2) ** 0.5
              
              if d < D_NEAR * pref['3D_scale']:
                  label_data_y.append(ki)
                  found_best = 1
                  break
              
              elif d < D_NEAR * 10:
                barrier = minimax_barrier(F, centers, (xi, yi, zi), ct_id[ki][0], data2D)
                if barrier[0] < 0.1:
                  if d < best["d"]:
                    best = {"d": d, "idx": ki, "coord": c}
            
            if found_best: break
            
          if found_best:
            continue
          elif best["coord"] is None:
            label_data_y.append(-1)
          else:
            label_data_y.append(best["idx"])
            
        label_data_z.append(label_data_y)
      print(f"{zi+1}/{len(z_centers)} layers processed")
      label_data.append(label_data_z)

    ### --- Post-label ---
    Z = np.array(label_data)
    unique_labs = np.unique(Z)

    # 1. remove Enclaves
    for lab in unique_labs:
      if lab == -1: continue
      binary_mask = (Z == lab)
      structure = np.ones((3, 3, 3))
      labeled_mask, num_features = nd_label(binary_mask, structure=structure)
      
      for i in range(1, num_features + 1):
        feature_indices = np.where(labeled_mask == i)
        if len(feature_indices[0]) < int(pref['bins'][0]/10):
          Z[feature_indices] = -1

    # 2. remove boundary
    original_Z = Z.copy()
    depth, rows, cols = Z.shape
    for zi in range(depth):
      for yi in range(rows):
        for xi in range(cols):
          curr_val = original_Z[zi, yi, xi]
          if curr_val == -1: continue
          
          is_boundary = False
          for dz, dy, dx in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
            nz, ny, nx = (zi+dz)%depth, (yi+dy)%rows, (xi+dx)%cols
            
            neighbor_val = original_Z[nz, ny, nx]
            if neighbor_val != -1 and neighbor_val != curr_val:
              is_boundary = True
              break
          
          if is_boundary:
            Z[zi, yi, xi] = -1     
    label_data = Z.tolist()
      
  if pref['plot']:
    Z = np.array(label_data)
    if data2D < 3:
      
      if Z.ndim == 1:
          Z = Z[np.newaxis, :]  # shape = (len, 1)
      plt.figure(figsize=(6, 5))
      im = plt.imshow(
          Z,
          origin='lower',
          aspect='auto',
          interpolation='nearest'
      )
      plt.colorbar(im, label='label')
      plt.xlabel('x index')
      plt.ylabel('y index')
      plt.title('Basin label map')
      plt.savefig(f"label_{ncol}.png",format='png')
    else:
      plot_label_3D(Z, centers, ncol)
  return label_data

def plot_label_3D(Z, centers, ncol):
  from mpl_toolkits.mplot3d import Axes3D
  cmap = plt.get_cmap('tab20')
  fig = plt.figure(figsize=(10, 8))
  ax = fig.add_subplot(111, projection='3d') # 指定為 3D 投影
  
  x_c, y_c, z_c = centers
  ZZ, YY, XX = np.meshgrid(z_c, y_c, x_c, indexing='ij')

  Z_arr = np.array(Z)
  unique_labels = [i for i in sorted(np.unique(Z)) if i != -1]
  for i, label in enumerate(unique_labels):
      mask = (Z == label)
      ax.scatter(
            XX[mask],
            YY[mask],
            ZZ[mask],
            label=f'Basin{label}',
            color=cmap(i % 20),
            s=7,
            alpha=0.6,
            linewidth=0,
            edgecolor='none'
        )
  ax.set_xlabel('PC1')
  ax.set_ylabel('PC2')
  ax.set_zlabel('PC3')
  
  #limit = 20 if pref['crd'] == 'umap' else 3
  limit = 3
  ax.set_xlim(-limit, limit)
  ax.set_ylim(-limit, limit)
  ax.set_zlim(-limit, limit)

  plt.title('KMeans Clusters on 3D PCA Space')
  leg = plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
  for handle in leg.legend_handles:
    handle.set_alpha(1.0)
    handle.set_sizes([50]) # 讓圖例的點大一點，方便辨認顏色
  
  plt.tight_layout()
  #plt.savefig('kmeans_pca_3d.png', dpi=300)
  
  ax.view_init(elev=87, azim=-87) 
  plt.savefig(f"label_{ncol}_xy.png", dpi=300, bbox_inches='tight')
  
  ax.view_init(elev=3, azim=3)
  plt.savefig(f"label_{ncol}_yz.png", dpi=300, bbox_inches='tight')
  
  ax.view_init(elev=3, azim=-87)
  plt.savefig(f"label_{ncol}_xz.png", dpi=300, bbox_inches='tight')
  
  ax.view_init(elev=20, azim=45)
  plt.savefig(f"label_{ncol}-1.png", dpi=300, bbox_inches='tight')
  
  ax.view_init(elev=20, azim=135)
  plt.savefig(f"label_{ncol}-2.png", dpi=300, bbox_inches='tight')
  
  ax.view_init(elev=20, azim=225)
  plt.savefig(f"label_{ncol}-3.png", dpi=300, bbox_inches='tight')

##########
def write_basincenter(dt, fn_bas):
  fw = open(fn_bas,'w')
  fw.writelines('col,E,center,code1,code2,barrier_min\n')

  for i in range(len(dt)):
    op = ""
    dt[i][2] = str(dt[i][2]).replace(" ", "")
    op += f'{dt[i][0]},{dt[i][1]},"{dt[i][2]}",{dt[i][3]},{dt[i][4]},{dt[i][5]}\n'
    fw.writelines(op)
  fw.close()
  
##########
def read_npz_col():
  npz = np.load(pref['map_a'])
  ncol = set([i.split('/')[0] for i in npz.files])
  
  cols = []
  current = ""
  for s in ncol:
    col = []
    for c in s:
      if c.isalpha() and current and not current[-1].isalpha():
          col.append(current)
          current = c
      else:
          current += c
    if current:
        col.append(current)
        current = ""
    cols.append(col)
    col = []
  print (f'Columns read from npz files:\n{cols}\n')
  return cols
        
##########
def data_label_stat(dt, dtype):
  if dtype == 'a':
    labels = dt['code2']
  else:
    labels = dt['l_all']
  N = len(labels)

  n_segments = 10
  segment_size = N // n_segments

  counts = labels.value_counts()
  label_seq = [i for i in counts.index.tolist() if '-1' not in i]
  counts = counts.reindex(label_seq, fill_value=0)
  counts = (counts / N * 100).round(2)
  
  output = pd.DataFrame({'conf': label_seq, 'all': counts.values}).set_index('conf')
  
  labels = labels.to_numpy()
  for i in range(n_segments):
    start = i * segment_size
    end = (i + 1) * segment_size if i < n_segments - 1 else N
    #segment = [i for i in labels[start:end] if '-1' not in i]
    segment = labels[start:end]
    counts = pd.Series(segment).value_counts(normalize=True).reindex(label_seq, fill_value=0) * 100
    
    output[f'{(i+1)*10}%'] = counts.round(2)

  output = pd.DataFrame(output).fillna(0)
  print (output.head())
  output.reset_index().to_csv(f'dt_{dtype}_label_all.csv',index=0)

##########
def data_label(dt, npz, cols, dtype):
  output = pd.DataFrame()
  lab_list = [] 
  cd1_list, cd2_list = [],[]
  for col in cols:
    ncol = ''.join(col)
    data2D = len(col)
    if dtype == 'p':
      centers = npz["CP/center"]
      lab_grid = np.array(npz["CP/label"])
      if pref['CP_str']:
        str_grid = npz[f"CP/str"]
    else:
      centers = npz[f"{ncol}/center"]
      lab_grid = np.array(npz[f"{ncol}/label"])
      cd1_grid = np.array(npz[f"{ncol}/code1"])
      cd2_grid = np.array(npz[f"{ncol}/code2"])
    
    if data2D == 1:
      crds = dt[[col[0]]].to_numpy(dtype=float)
      idx = coord_to_idx(crds, centers, data2D)
      ix = idx[:, 0]
      lab = lab_grid[ix]
      cd1 = cd1_grid[ix]
      cd2 = cd2_grid[ix]
      
    elif data2D == 2:
      crds = dt[[col[0], col[1]]].to_numpy(dtype=float)
      idx = coord_to_idx(crds, centers, data2D)
      ix = idx[:, 0]
      iy = idx[:, 1]
      if dtype == 'p':
        lab = lab_grid[ix, iy]
        lab = relabel_puc(lab)
      else:
        lab = lab_grid[iy, ix]
        cd1 = cd1_grid[iy, ix]
        cd2 = cd2_grid[iy, ix]
      
    else:
      crds = dt[[col[0], col[1], col[2]]].to_numpy(dtype=float)
      idx = coord_to_idx(crds, centers, data2D)
      
      ix = idx[:, 0]
      iy = idx[:, 1]
      iz = idx[:, 2]
      lab = lab_grid[iz, iy, ix]
      cd1 = cd1_grid[iz, iy, ix]
      cd2 = cd2_grid[iz, iy, ix]
    lab_list.append(lab.astype(str))
    if dtype in ['a','d']:
      cd1_list.append(cd1.astype(str))
      cd2_list.append(cd2.astype(str))
    output[f"l_{ncol}"] = lab
    if dtype == 'p' and pref['CP_str']:
      lab = str_grid[ix, iy]
      output[f"CP{col[0][3]}"] = lab
    
  lab_array = np.vstack(lab_list).T  # shape=(N, ncol)
  if dtype in ['a','d']:
    cd1_array = np.vstack(cd1_list).T
    cd2_array = np.vstack(cd2_list).T
    output['code1'] = np.array([''.join(row) for row in cd1_array])
    output['code2'] = np.array([''.join(row) for row in cd2_array])
  output['l_all'] = np.array(['L' + ''.join(row) for row in lab_array])
  output.to_csv(f'dt_{dtype}_label.csv',index=0)
  data_label_stat(output, dtype)
  
  return output

##########
def detect_colp(cols):
  cols = [i for i in cols if i[:3] in ['cpp', 'cpt']]
  ids = sorted(set(int(c[3:]) for c in cols))
  groups = []
  for i in sorted(set(int(c[3:]) for c in cols)):
    if f'cpp{i}' in cols and f'cpt{i}' in cols:
      groups.append([f'cpp{i}', f'cpt{i}'])
  print (f"Detected puckering: {groups}")
  return groups
      
def detect_cold(cols):
  if pref['cold']:
    ids = pref['cold']
  else:
    cols = [i for i in cols if i[:4] in ['dist']]
    ids = sorted(cols)
    print (f"Detected distance: {ids}")
  return ids
      
def data_puk(dt, output):
  npz = np.load(pref['map_p'],allow_pickle=True)
  
  centers = npz[f"CP/center"]
  lab_grid = npz[f"CP/label"]
  if pref['CP_str']:
     str_grid = npz[f"CP/str"]

  for col in pref['colp']:
    crds = dt[[col[0], col[1]]].to_numpy(dtype=float)
    idx = coord_to_idx(crds, centers, data2D=2)
    
    ix = idx[:, 0]
    iy = idx[:, 1]
    lab = lab_grid[ix, iy]
    output[f"l_puc{col[0][3]}"] = lab
    if pref['CP_str']:
      lab = str_grid[ix, iy]
      output[f"CP{col[0][3]}"] = lab
  return output

##########
def relabel_puc(arr):
    lab = np.zeros_like(arr)
    lab[arr == 1] = 1
    lab[(arr >= 2) & (arr <= 13)] = 2
    lab[(arr >= 14) & (arr <= 25)] = 3
    lab[(arr >= 26) & (arr <= 37)] = 4
    lab[arr == 38] = 5
    return lab

##########
def compute_dwell(labels,col,dtype):
  current_state = labels[0]
  previous_state = '-1'
  start = 0
  dt = []
  
  start_in = 0
  current_state_in = labels[0]
  dt_in = []
  
  log_data = ''
  n_frames = len(labels)
  for i in range(1, n_frames):
    s = labels[i]
    if s != current_state:
      dwell = (i - start)
      dt.append([previous_state,current_state,s,start,dwell])
      log_data += f"{previous_state},{current_state},{s}"
      log_data += f",{start},{dwell},{col}\n"
      previous_state = current_state
      current_state = s
      start = i
    if s != current_state_in and s != -1:
      dwell_in = (i - start_in)
      dt_in.append([0,current_state_in,s,start_in,dwell_in])
      current_state_in = s
      start_in = i
  dwell = (i - start)    
  dt.append([previous_state,current_state,s,start,dwell])
  dwell_in = (i - start_in)
  dt_in.append([0,current_state_in,s,start_in,dwell_in])
  log_data += f"{previous_state},{current_state},{s}"
  log_data += f",{start},{dwell},{col}\n"
  fw = open(f'dt_{dtype}_dwell.csv','a')
  fw.writelines(log_data)
  fw.close()
        
  dwell_time_ex = defaultdict(list)
  dwell_time_in = defaultdict(list)
  transition_time = defaultdict(list)
  transition = defaultdict(int)
  
  for d in dt:
    dwell_time_ex[d[1]].append(d[4])
    if d[1] == -1: 
      if d[0] != d[2]:
        if d[4] != 0 and d[0] != d[2]:
          transition_time[f"{d[0]}_{d[2]}"].append(d[4])
          transition[(d[0],d[2])] += 1   
    elif d[2] != -1 and d[1] != d[2]:
      transition_time[f"{d[1]}_{d[2]}"].append(1)
      transition[(d[1],d[2])] += 1
       
  for d in dt_in:
    dwell_time_in[d[1]].append(d[4]) 
  
  output = {'dwell_in': dwell_time_in, 'dwell_ex': dwell_time_ex, 'trans_time': transition_time, 'trans':transition}          
  return output

##########
def compute_state_stats(dwell_dict, total_time, col):
    state_stats = {}
    
    unique_states = sorted([s for s in dwell_dict.keys()])
    total_visits = sum(len(dwell_dict[s]) for s in unique_states)

    output = []
    output_s = ''
    
    for s in unique_states:
      times = np.array(dwell_dict[s])
      n_visits = len(times)
      total_dwell = times.sum()
      fraction = round(total_dwell / total_time,3) if total_time>0 else 0.0            
      visit_fraction = round(n_visits / total_visits,3) if total_visits>0 else 0.0
      mean_dwell = times.mean().round(1) if n_visits>0 else 0.0
      median_dwell = np.median(times).round(1) if n_visits>0 else 0.0
      std_dwell = times.std(ddof=1).round(1) if n_visits>1 else 0.0
      max_dwell = times.max()
      output_s += f"{col},{s},{total_dwell},{fraction},{n_visits},{mean_dwell},{median_dwell},{max_dwell},{std_dwell},{visit_fraction}\n" 
      output.append([col, s, total_dwell, fraction, n_visits, mean_dwell, median_dwell, max_dwell, std_dwell, visit_fraction])
    return output, output_s

##########
def analyze_state_timeseries(dt,dtype):
  stats_in = []
  stats_ex = []
  trans_ti = []
  columns_fw = 'col,state,total_dwell,fraction,n_visits,mean_dwell,median_dwell,max_dwell,std_dwell,visit_fraction'
  stats_in_fw = open(f'dt_{dtype}_stats_in.csv','w') 
  stats_ex_fw = open(f'dt_{dtype}_stats_ex.csv','w') 
  trans_ti_fw = open(f'dt_{dtype}_trans.csv','w')
  stats_in_fw.writelines(columns_fw + '\n')
  stats_ex_fw.writelines(columns_fw + '\n')
  trans_ti_fw.writelines(columns_fw + '\n')
  
  trans_mat = {}
  ncols = [ i for i in dt.columns if i != 'l_all']
  for ncol in dt.columns:
    labels = np.asarray(dt[ncol])
    n_frames = len(labels)
    total_time = n_frames
    unique_states = sorted([s for s in np.unique(labels) if s != -1])
    sidx = {s: i for i, s in enumerate(unique_states)}

    # 1. Compute dwell times
    dwell_data = compute_dwell(labels, ncol, dtype)
    
    # 2. Compute state stats
    d, s = compute_state_stats(dwell_data['dwell_in'],total_time, ncol)
    stats_in.extend(d)
    stats_in_fw.writelines(s)
    
    d, s = compute_state_stats(dwell_data['dwell_ex'],total_time, ncol)
    stats_ex.extend(d)
    stats_ex_fw.writelines(s)
    
    d, s = compute_state_stats(dwell_data['trans_time'],total_time, ncol)
    trans_ti.extend(d)
    trans_ti_fw.writelines(s)
    
    # 3. Transition rates and matrix
    mat = compute_trans(dwell_data['trans'], unique_states, sidx)
    trans_mat[ncol] = mat
      
  stats_in_fw.close()
  stats_ex_fw.close()
  trans_ti_fw.close()
  
  cols=['col','state','total_dwell','fraction','n_visits','mean_dwell','median_dwell','max_dwell','std_dwell','visit_fraction']
  stats_in = pd.DataFrame(stats_in, columns=cols)
  stats_ex = pd.DataFrame(stats_ex, columns=cols) 
  np.savez(f"dt_{dtype}_trans.npz", **trans_mat)
  return trans_mat

##########
def compute_trans(dt, uni, sidx):
  n_state = len(uni)
  transition_matrix = np.zeros((n_state, n_state))
  for (i,j), count in dt.items():
    if i in sidx and j in sidx:
      ii = sidx[i]
      jj = sidx[j]
      transition_matrix[ii,jj] += count
  for i in range(n_state):
      row_sum = transition_matrix[i].sum()
      if row_sum > 0:
          transition_matrix[i] /= row_sum
  return transition_matrix
  
##########
def plot_transition_heatmap(C, labels=None, normalize=None, log=False, cmap="magma",
                            figsize=(8,7), title="Transition counts", save=None):

    C = np.array(C, dtype=float)
    N = C.shape[0]
    assert C.shape[0] == C.shape[1], "C must be square (N x N)."

    M = C.copy()

    # normalization
    if normalize == "row":
        row_sum = M.sum(axis=1, keepdims=True)
        M = np.divide(M, row_sum, out=np.zeros_like(M), where=row_sum!=0)
        title = "Transition probability (row-normalized)"
    elif normalize == "col":
        col_sum = M.sum(axis=0, keepdims=True)
        M = np.divide(M, col_sum, out=np.zeros_like(M), where=col_sum!=0)
        title = "Transition probability (col-normalized)"
    elif normalize == "all":
        total = M.sum()
        M = M / total if total != 0 else M
        title = "Transition fraction (global-normalized)"
    else:
        title = title

    if log:
        M = np.log10(1 + M)
        title += " (log10(1+x))"

    if labels is None:
        labels = [f"B{i}" for i in range(N)]

    plt.figure(figsize=figsize)
    ax = sns.heatmap(M, cmap=cmap, square=True, xticklabels=labels, yticklabels=labels,
                     cbar_kws={"label": "value"})
    ax.set_xlabel("To basin")
    ax.set_ylabel("From basin")
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(f"trans_{save}.png", dpi=300)

##########
def diff_abs(x, col, t, k, dtype):
  dx = np.abs(x[k:] - x[:-k])
  if dtype in ['a', 'p', 's']:
    dx = np.where(dx > 180, 360 - dx, dx)
    d = [30,45,60,90,120]
  elif dtype == 'd':
    d = [2.5,5,7.5,10,12.5]

  return [
      col, t,
      dx.mean().round(2),
      np.median(dx).round(2),
      dx.max().round(2),
      dx.std(ddof=1).round(2),
      (np.mean(dx > d[0])*100).round(1),
      (np.mean(dx > d[1])*100).round(1),
      (np.mean(dx > d[2])*100).round(1),
      (np.mean(dx > d[3])*100).round(1),
      (np.mean(dx > d[4])*100).round(1)]

########## 
def motion_intervals(phi_deg, thresholds, period=True):
    stride = pref['stride']
    phi = np.asarray(phi_deg)
    N = len(phi)

    thresholds = np.asarray(sorted(thresholds))
    n_thr = len(thresholds)

    starts = np.arange(0, N - 1, stride)
    waits = [[] for _ in range(n_thr)]

    for i in starts:
        ref = phi[i]
        d = np.abs(phi[i+1:] - ref)

        if period:
            d = (d + 180.0) % 360.0 - 180.0
            d = np.abs(d)

        for k, thr in enumerate(thresholds):
            idx = np.flatnonzero(d >= thr)
            if idx.size:
                waits[k].append(idx[0] + 1)
    return waits


############################################################
############################################################
def rut_density_map(dt, cols, dtype):
  op_map = {}
  
  for col in cols:
    ncol = ''.join(col)
    data2D = len(col)
    
    if pref['density']:
      dt_FE, dt_cent = free_energy_map(dt, col, data2D, dtype)
      op_map[ncol] = {'F': dt_FE, 'center':dt_cent}
  npz = {}
  for map_name, data in op_map.items():
    for subkey, value in data.items():
      npz_key = f"{map_name}/{subkey}"
      if isinstance(value, list):
          npz[npz_key] = np.array(value, dtype=object)
      else:
          npz[npz_key] = value
  np.savez(f"mp_{dtype}_freeE.npz", **npz)
  return npz

######
def rut_basin_center(npz, cols, fn_bas, dtype):
  basin_center = []
  for col in cols:
    data2D = len(col)
    ncol = ''.join(col)
    dt_FE = npz[f'{ncol}/F']
    dt_cent = npz[f'{ncol}/center']
    basin_center.extend(find_local_minima(dt_FE, dt_cent, col, data2D, dtype))
  write_basincenter(basin_center, fn_bas)
  print (f"Basin center:")
  for i in basin_center:
    print (i)
  basin_center = pd.DataFrame(basin_center,columns=['col','E','center','code1','code2','barrier_min'])
  return basin_center
  
######
def get_safe_code(lbl, codes):
   lbl_arr = np.array(lbl)
   res = np.zeros(lbl_arr.shape, dtype=codes.dtype)
   mask = (lbl_arr != -1)
   res[mask] = codes[lbl_arr[mask]]
   return res

def rut_map_label(npz, cols, loc_cent, dtype):
  op_lab = {}
  for col in cols:
    #print ('\n',col)
    data2D = len(col)
    ncol = ''.join(col)
    
    basin_ct = loc_cent[loc_cent['col'] == ncol]
    basin_ct = basin_ct.reset_index(drop=1) 
    code1_ls = basin_ct['code1'].values
    code2_ls = basin_ct['code2'].values
    
    centers = npz[f"{ncol}/center"]   # [x_centers, y_centers]
    F = npz[f"{ncol}/F"]               # shape (ny, nx)
    label = map_label(basin_ct, F, centers, data2D, ncol, dtype)
    
    code1 = get_safe_code(label, code1_ls)
    code2 = get_safe_code(label, code2_ls)
    op_lab[ncol] = {'label': label, 'code1':code1, 'code2':code2, 'center':centers}
    
  npz = {}
  for map_name, data in op_lab.items():
    for subkey, value in data.items():
      npz_key = f"{map_name}/{subkey}"
      npz[npz_key] = value
  np.savez(f"mp_{dtype}_label.npz", **npz)
  return npz
  
def rut_map_label_dist(npz, cols):
  op_lab = {}
  for col in cols:
    data2D = 1
    ncol = ''.join(col)
  
    centers = npz[f"{ncol}/center"]   # [x_centers, y_centers]
    F = npz[f"{ncol}/F"]               # shape (ny, nx)
    
    D_list = [7.5,12.5,20.0]
 
    label_data = []
    if isinstance(centers, list):
      x_centers = centers[0]
    else:
      x_centers = centers.flatten() 
          
    label_data = []
    for xi, x in enumerate(x_centers):
      if x <= D_list[0]:
        label_data.append(1)
      elif x <= D_list[1]:
        label_data.append(2)
      elif x <= D_list[2]:
        label_data.append(3)
      else:
        label_data.append(4)
          
    op_lab[ncol] = {'label': label_data, 'center':centers}
    
    if pref['plot']:
      Z = np.array(label_data)
      Z = Z[np.newaxis, :] 
      plt.figure(figsize=(6, 5))
      im = plt.imshow(
          Z,
          origin='lower',
          aspect='auto',
          interpolation='nearest'
      )
      plt.colorbar(im, label='label')
      plt.xlabel('x index')
      plt.ylabel('y index')
      plt.title('Basin label map')
      plt.savefig(f"label_{ncol}.png",format='png')
    
  npz = {}
  for map_name, data in op_lab.items():
    for subkey, value in data.items():
      npz_key = f"{map_name}/{subkey}"
      npz[npz_key] = value
  np.savez(f"mp_d_label.npz", **npz)
  return npz
  
######
def rut_motion_intervals(dt, dtype):
  output = []
  if dtype == 'a':
    interval = pref['interval_a']
    fn = 'dt_a_interval.csv'
    cols = [j for i in pref['cola'] for j in i]
  elif dtype == 'd':
    interval = pref['interval_d']
    fn = 'dt_d_interval.csv'
    cols = [i for i in dt.columns if i[:4] == 'dist']
  elif dtype == 'p':
    interval = pref['interval_p']
    fn = 'dt_p_interval.csv'
    cols = [i for i in dt.columns if i[:3] in ['cpp','cpt']]
  elif dtype == 's':
    interval = pref['interval_a']
    fn = 'dt_s_interval.csv'
    cols = [i for i in dt.columns if i[-3:] == 'eta']
    
  for col in cols:
    
    rots = motion_intervals(dt[col], interval)
    for ival,val in enumerate(interval):
      rot = np.array(rots[ival])
      nrot = len(rot)
      if nrot:
        mean_r = rot.mean().round(1)
        medi_r = np.median(rot).round(1)
        std_r = rot.std(ddof=1).round(1) if nrot>1 else 0.0
        max_r = rot.max()
        min_r = rot.min()
        output.append([col, val, nrot, mean_r, medi_r, min_r, max_r, std_r])
      else:
        output.append([col, val, 0, 0, 0, 0, 0, 0])
  output = pd.DataFrame(output, columns=['col', 'interval', 'num', 'mean', 'median', 'min', 'max', 'std'])
  output.to_csv(fn,index=0)

def rut_abs_movement(dt, dtype):
  if dtype == 'a':
    interval = pref['interval_a']
    fn = 'dt_a_motion.csv'
    cols = [i for i in dt.columns if i[:3] in ['phi','psi','oma','dih']]
    columns = ['col','F','mean','median','max','std','P30','P45','P60','P90','P120']
  elif dtype == 'd':
    interval = pref['interval_d']
    fn = 'dt_d_motion.csv'
    cols = [i for i in dt.columns if i[:4] == 'dist']
    columns = ['col','F','mean','median','max','std','P2','P5','P7','P10','P12']
  elif dtype == 'p':
    interval = pref['interval_p']
    fn = 'dt_p_motion.csv'
    cols = [i for i in dt.columns if i[:3] in ['cpp','cpt']]
    columns = ['col','F','mean','median','max','std','P30','P45','P60','P90','P120']
  elif dtype == 's':
    interval = pref['interval_s']
    fn = 'dt_s_motion.csv'
    cols = [i for i in dt.columns if i[-3:]  == 'eta']
    columns = ['col','F','mean','median','max','std','P30','P45','P60','P90','P120']
  output = []
  
  for col in cols:
    arr = dt[col].to_numpy()
    output.append(diff_abs(arr, col, 'D1', 1, dtype))
    output.append(diff_abs(arr, col, 'D2', 2, dtype))
    output.append(diff_abs(arr, col, 'D5', 5, dtype))
    output.append(diff_abs(arr, col, 'D10', 10, dtype))
    output.append(diff_abs(arr, col, 'D50', 50, dtype))
    output.append(diff_abs(arr, col, 'D100', 100, dtype))
    output.append(diff_abs(arr, col, 'D500', 500, dtype))
    
  output = pd.DataFrame(output, columns=columns)
  output.to_csv(fn,index=0)
  return output
  
def detect_cola(dt):
  if pref['cola']:
    output = pref['cola']
  elif os.path.isfile("mp_a_freeE.csv"):
    output = read_npz_col()
    print (f"Torsions read from map_a_freeE.csv:\n{output}")
  else:
    read_cols = [i for i in dt.columns if i[:3] in ['phi', 'psi', 'oma']]
    ids = sorted(set(int(cc[3:]) for cc in read_cols))
    output = []
    for i in sorted(set(int(cc[3:]) for cc in read_cols)):
      if f'phi{i}' in read_cols and f'psi{i}' in read_cols:
        output.append([f'phi{i}', f'psi{i}'])
        if f'oma{i}' in read_cols:
          output.append([f'oma{i}'])  
    print (f"Torsions read from {pref['dt']}:\n{output}")
  return output
  
def rut_data_org(dt, dtype):  
  fn_map = f"mp_{dtype}_freeE.npz"
  fn_bas = f"dt_{dtype}_basin.csv"
  fn_map_label = f"mp_{dtype}_label.npz"
  fn_label = f'dt_{dtype}_label.csv'
  fn_trans = f'dt_{dtype}_trans.npz'
  cols = pref[f"col{dtype}"]
  fn_motion = f'dt_{dtype}_motion.csv'
  fn_interval = f'dt_{dtype}_interval.csv'   
  
  if fn_map_label == "mp_p_label.npz":
    fn_map_label = pref['map_p']

  if dtype != 'p':
    if os.path.isfile(fn_map):
      print (f"Reading {fn_map}...")
      maps = np.load(fn_map)
    else:  
      if pref['density']:
        print (f"Calculating density map...")
        maps = rut_density_map(dt, cols, dtype)
      else:  ## not finished yet
        maps = calc_relE(dt)
        #  dt = calc_grid(dt)
        
    if os.path.isfile(fn_bas):    
      print (f"Reading {fn_bas}...")
      basin_center_data = pd.read_csv(fn_bas)
    else:
      print (f"Calculating basin_center {dtype}...")
      basin_center_data = rut_basin_center(maps, cols, fn_bas, dtype)
  
  if os.path.isfile(fn_map_label):   
    print (f"Reading {fn_map_label}...")
    map_label_data = np.load(fn_map_label, allow_pickle=True)
  else:
    print (f"Labeling Maps {dtype}...")
    map_label_data = rut_map_label(maps, cols, basin_center_data, dtype)
  
  if os.path.isfile(fn_label):
    print (f"Reading {fn_label}...")
    data_output = pd.read_csv(fn_label)
  else:
    print (f"Labeling data {dtype}...")
    data_output = data_label(dt, map_label_data, cols, dtype)
  
  if not os.path.isfile(fn_trans):
    print (f"Calculating transition matrix {dtype}...")
    trans_matrix = analyze_state_timeseries(data_output, dtype)
    
  if pref['motion']:
    if not os.path.isfile(fn_motion):
      print (f"Calculating motions {dtype}...")
      rut_abs_movement(raw_data, dtype)
    
    if not os.path.isfile(fn_interval):
      print (f"Calculating motion interval {dtype}...")
      rut_motion_intervals(raw_data,dtype)

def rut_dist_org(dt):  
  fn_map = "mp_d_freeE.npz"
  fn_bas = "dt_d_basin.csv"
  fn_map_label = "mp_d_label.npz"
  fn_label = 'dt_d_label.csv'
  fn_trans = 'dt_d_trans.npz'
  cols = pref["cold"]
  fn_motion = 'dt_d_motion.csv'
  fn_interval = 'dt_d_interval.csv'    
  dtype = 'd'
  
  if os.path.isfile(fn_map):
    print (f"Reading {fn_map}...")
    maps = np.load(fn_map)
  else:  
    if pref['density']:
      maps = rut_density_map(dt, cols, dtype)
      
  fw = open(fn_bas,'w')
  for col in cols:
    for d in ['5.0','10.0','16.0','22.0']:
      fw.writelines(f"{col},0.50,\"[[{d}]]\"\n")
  fw.close()
      
  if os.path.isfile(fn_map_label):   
    print (f"Reading {fn_map_label}...")
    map_label_data = np.load(fn_map_label, allow_pickle=True)
  else:
    print (f"Labeling Maps d...")
    map_label_data = rut_map_label_dist(maps, cols)
  
  if os.path.isfile(fn_label):
    print (f"Reading {fn_label}...")
    data_output = pd.read_csv(fn_label)
  else:
    print ("Labeling data d...")
    data_output = data_label(dt, map_label_data, cols, dtype)
  
  if not os.path.isfile(fn_trans):
    print ("Calculating transition matrix d...")
    trans_matrix = analyze_state_timeseries(data_output, dtype)
      
  if pref['motion']:
    if not os.path.isfile(fn_motion):
      print (f"Calculating motions {dtype}...")
      rut_abs_movement(raw_data, dtype)
    
    if not os.path.isfile(fn_interval):
      print (f"Calculating motion interval {dtype}...")
      rut_motion_intervals(raw_data,dtype)
    
##########
pref = preprocess()

raw_data = pd.read_csv(pref['dt'])
if pref['run_ang']:
  pref['cola'] = detect_cola(raw_data)
  rut_data_org(raw_data, 'a')

if pref['run_dis']:
  pref['cold'] = detect_cold(raw_data.columns)
  if pref['run_dis'] == 2:
    rut_dist_org(raw_data)
  else:
    rut_data_org(raw_data, 'd')

if pref['run_puc']:
  pref['colp'] = detect_colp(raw_data.columns)
  rut_data_org(raw_data, 'p')
  
if pref['run_sp']:
  pref['cols'] = [['arm6_eta','arm6_theta']]
  rut_data_org(raw_data, 's')
