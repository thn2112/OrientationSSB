import os
import pickle
import time
import argparse

import numpy as np
import torch
from scipy import interpolate
from scipy import integrate

import analyze_func as af

parser = argparse.ArgumentParser()
parser.add_argument('--n_ori', '-no', help='number of orientations',type=int, default=8)
parser.add_argument('--n_phs', '-np', help='number of orientations',type=int, default=8)
parser.add_argument('--seed', '-s', help='seed',type=int, default=0)
parser.add_argument('--saverates', '-r', help='save rates or not',type=bool, default=False)
parser.add_argument('--static', '-st', help='static or dynamic input',type=bool, default=False)
args = vars(parser.parse_args())
n_ori = int(args['n_ori'])
n_phs = int(args['n_phs'])
seed = int(args['seed'])
saverates = args['saverates']
static = args['static']

# Define parameters for connectivity
params = np.load("./../notebooks/l4_dev_params.npy")

device = torch.device("cpu")

# Define where to save results
res_dir = './../results/'
if not os.path.exists(res_dir):
    os.makedirs(res_dir)

res_dir = res_dir + 'L4_sel/'
if not os.path.exists(res_dir):
    os.makedirs(res_dir)

if static:
    res_dir = res_dir + 'static_'

res_file = res_dir + 'ff_from_dev_seed={:d}.pkl'.format(seed)

res_dict = {}

# read L4 ff inps from dev model
N = 30
sig2 = 0.00095

ff_inp = np.load(f'./../notebooks/ff_inp_seed={seed}.npy')
ff_inp = ff_inp.reshape(2,N**2,8,-1)
ff_inp_itp = interpolate.CubicSpline(np.arange(0,ff_inp.shape[-1]+1) * 1/(3*ff_inp.shape[-1]),
                           np.concatenate((ff_inp,ff_inp[:,:,:,0:1]),axis=-1),
                           axis=-1,bc_type='periodic')

f0,f1,pp = af.calc_dc_ac_comp(ff_inp)
def ff_inp_fn(t,o_idx):
    return 2*f1[:,:,o_idx]*np.cos(2*np.pi*3*t-pp[:,:,o_idx])

# static option: n_phs evenly spaced snapshots within one grating period, taken from the
# stored phase snapshots of ff_inp (e.g. 32 stored -> every 4th for n_phs=8)
n_snap = ff_inp.shape[-1]
assert n_snap % n_phs == 0, 'n_phs must divide the number of stored phase snapshots'
snap_step = n_snap // n_phs
def ff_inp_static(o_idx,p_idx):
    return ff_inp[:,:,o_idx,p_idx*snap_step]

smooth_ff_inps = np.zeros((N**2,8,8))

for o_idx in range(8):
    for p_idx in range(8):
        smooth_ff_inps[:,o_idx,p_idx] = ff_inp_fn(p_idx/8/3,o_idx)[0]
        
omap,mr = af.calc_OPM_MR(np.fmax(0,smooth_ff_inps)**2)

xs,ys = np.meshgrid(np.arange(N)/N,np.arange(N)/N)
dxs = np.abs(xs[:,:,None,None] - xs[None,None,:,:])
dxs[dxs > 0.5] = 1 - dxs[dxs > 0.5]
dys = np.abs(ys[:,:,None,None] - ys[None,None,:,:])
dys[dys > 0.5] = 1 - dys[dys > 0.5]
dss = np.sqrt(dxs**2 + dys**2).reshape(N**2,N**2)

# define simulation functions
def integrate_sheet(xea0,xen0,xeg0,xia0,xin0,xig0,inp,Jee,Jei,Jie,Jii,kern_n,kern_b,N,ne,ni,threshe,threshi,
                    t0,dt,Nt,tsamp,ta=0.01,tn=0.300,tg=0.01,frac_n=0.7,b_frac_e=1.0,b_frac_i=1.0):
    '''
    Integrate 2D sheet with AMPA, NMDA, and GABA receptor dynamics.
    xe0, xi0: initial excitatory and inhibitory activity
    inp: input function, takes time t and returns input at that time
    Jee, Jei, Jie, Jii: connectivity strengths per connection type
    kern: connectivity kernel for the sheet
    ne, ni: rate activation exponents for excitatory and inhibitory neurons
    threshe, threshi: activation thresholds for excitatory and inhibitory neurons
    t0: initial time
    dt: time step for integration
    Nt: number of time steps to integrate
    ta, tn, tg: time constants for AMPA, NMDA, and GABA receptor dynamics
    frac_n: fraction of NMDA vs NMDA+AMPA receptors in the excitatory population
    '''

    xea = xea0.copy()
    xen = xen0.copy()
    xeg = xeg0.copy()
    xia = xia0.copy()
    xin = xin0.copy()
    xig = xig0.copy()

    Wee = Jee*(kern_n.reshape(N**2,N**2) + b_frac_e*kern_b.reshape(N**2,N**2))
    Wei = Jei*(kern_n.reshape(N**2,N**2) + b_frac_i*kern_b.reshape(N**2,N**2))
    Wie = Jie*(kern_n.reshape(N**2,N**2) + b_frac_e*kern_b.reshape(N**2,N**2))
    Wii = Jii*(kern_n.reshape(N**2,N**2) + b_frac_i*kern_b.reshape(N**2,N**2))

    def dyn_func(t,x,ncell):
        xea = x[0*ncell:1*ncell]
        xen = x[1*ncell:2*ncell]
        xeg = x[2*ncell:3*ncell]
        xia = x[3*ncell:4*ncell]
        xin = x[4*ncell:5*ncell]
        xig = x[5*ncell:6*ncell]

        ff_inp = inp(t)

        ye = np.fmin(1e5,np.fmax(0,xea+xen+xeg-threshe)**ne)
        yi = np.fmin(1e5,np.fmax(0,xia+xin+xig-threshi)**ni)

        net_ee = Wee@ye + ff_inp[0]
        net_ei = Wei@yi
        net_ie = Wie@ye + ff_inp[1]
        net_ii = Wii@yi

        dx = np.zeros_like(x)
        dx[0*ncell:1*ncell] = ((1-frac_n)*net_ee - xea)/ta
        dx[1*ncell:2*ncell] = (frac_n*net_ee - xen)/tn
        dx[2*ncell:3*ncell] = (net_ei - xeg)/tg
        dx[3*ncell:4*ncell] = ((1-frac_n)*net_ie - xia)/ta
        dx[4*ncell:5*ncell] = (frac_n*net_ie - xin)/tn
        dx[5*ncell:6*ncell] = (net_ii - xig)/tg

        return dx.flatten()

    x0 = np.concatenate((xea,xen,xeg,xia,xin,xig),axis=0).flatten()

    start_time = time.process_time()
    max_time = 60
    def time_event(t,x,ncell):
        int_time = (start_time + max_time) - time.process_time()
        if int_time < 0: int_time = 0
        return int_time
    time_event.terminal = True

    sol = integrate.solve_ivp(dyn_func,(0,dt*Nt),y0=x0,t_eval=tsamp*dt,args=(N**2,),method='RK23')#,events=time_event)
    if sol.status != 0:
        x = np.nan*np.ones((6*N**2,len(tsamp)))
    else:
        x = sol.y
    x = x.reshape((-1,len(tsamp)))

    xea = x[0*N**2:1*N**2,:]
    xen = x[1*N**2:2*N**2,:]
    xeg = x[2*N**2:3*N**2,:]
    xia = x[3*N**2:4*N**2,:]
    xin = x[4*N**2:5*N**2,:]
    xig = x[5*N**2:6*N**2,:]

    ye = np.fmin(1e5,np.fmax(0,xea+xen+xeg-threshe)**ne)
    yi = np.fmin(1e5,np.fmax(0,xia+xin+xig-threshi)**ni)
    return np.concatenate((xea+xen+xeg,xia+xin+xig)),np.concatenate((ye,yi))

def get_sheet_rf_resps(N):
    thresh = 0
    oris = np.linspace(0,np.pi,n_ori,endpoint=False)
        
    ff_mult = params[7].item()

    inps = np.zeros((2,N**2,n_ori,n_phs))
    resps = np.zeros((2,N**2,n_ori,n_phs))
    for ori_idx,ori in enumerate(oris):
        def ff_inp(t):
            return ff_mult * ff_inp_fn(t,ori_idx)
        for phs_idx in range(n_phs):
            if static:
                inp_snap = ff_mult * ff_inp_static(ori_idx,phs_idx)
            else:
                inp_snap = ff_inp(phs_idx/n_phs / 3)
            inps[:,:,ori_idx,phs_idx] = inp_snap.reshape(2,N**2)
            resps[:,:,ori_idx,phs_idx] = (np.fmax(0,inp_snap-thresh)**2).reshape(2,N**2)

    return inps,resps

def get_sheet_resps(params,N):
    '''
    params[0] = log10[|Jee]]
    params[1] = log10[|Jei]]
    params[2] = log10[|Jie]]
    params[3] = log10[|Jii]]
    params[4] = Jb_e / Jn_e
    params[5] = Jb_i / Jn_i
    params[6] = s_b
    params[7] = ff_mult
    
    returns: resps, array of shape (theta.shape[0],2,N**2,nori=8,nphs=8)
    '''    
    Jee,Jei,Jie,Jii = 10**params[:4]
    Jei *= -1
    Jii *= -1

    thresh = 0
    nwrm = 6 * n_phs
    dt = 1 / (n_phs * 3)
    oris = np.linspace(0,np.pi,n_ori,endpoint=False)

    s_b = np.sqrt(sig2)*params[6]

    kern_n = np.eye(N**2)

    kern_b = np.exp(-(dss/s_b)**2)
    norm = kern_b.sum(axis=1).mean(axis=0)
    kern_b /= norm

    ff_mult = params[7].item()

    tsamp = nwrm-1 + np.arange(0,n_phs)
    inps = np.zeros((2,N**2,n_ori,n_phs))
    resps = np.zeros((2,N**2,n_ori,n_phs))
    for ori_idx,ori in enumerate(oris):
        if static:
            # constant input per phase snapshot; integrate to steady state and sample at the end
            for phs_idx in range(n_phs):
                static_inp = ff_mult * ff_inp_static(ori_idx,phs_idx)
                def ff_inp(t):
                    return static_inp
                inp,resp = integrate_sheet(np.zeros(N**2),np.zeros(N**2),np.zeros(N**2),
                                        np.zeros(N**2),np.zeros(N**2),np.zeros(N**2),
                                        ff_inp,Jee,Jei,Jie,Jii,kern_n,kern_b,N,2,2,
                                        thresh,thresh,0,dt,nwrm,tsamp[0:1],
                                        b_frac_e=params[4],b_frac_i=params[5])
                inps[:,:,ori_idx,phs_idx] = inp.reshape(2,N**2)
                resps[:,:,ori_idx,phs_idx] = resp.reshape(2,N**2)
        else:
            def ff_inp(t):
                return ff_mult * ff_inp_fn(t,ori_idx)
            inp,resp = integrate_sheet(np.zeros(N**2),np.zeros(N**2),np.zeros(N**2),
                                    np.zeros(N**2),np.zeros(N**2),np.zeros(N**2),
                                    ff_inp,Jee,Jei,Jie,Jii,kern_n,kern_b,N,2,2,
                                    thresh,thresh,0,dt,nwrm+n_phs,tsamp,
                                    b_frac_e=params[4],b_frac_i=params[5])
            inps[:,:,ori_idx,:] = inp.reshape(2,N**2,n_phs)
            resps[:,:,ori_idx,:] = resp.reshape(2,N**2,n_phs)

    return inps,resps

# Integrate to get firing rates
start = time.process_time()

L4_ff_inps,L4_rf_rates = get_sheet_rf_resps(N)
L4_net_inps,L4_rates = get_sheet_resps(params,N)

def compute_rec_input(params,rates):
    Jee,Jei,Jie,Jii = 10**params[:4]
    Jei *= -1
    Jii *= -1

    s_b = np.sqrt(sig2)*params[6]

    kern_n = np.eye(N**2)

    kern_b = np.exp(-(dss/s_b)**2)
    norm = kern_b.sum(axis=1).mean(axis=0)
    kern_b /= norm
    
    b_frac_e = params[4]
    b_frac_i = params[5]
    
    ye = rates[0]
    yi = rates[1]
    
    broad_e = np.einsum('ij,jkl->ikl',kern_b,(b_frac_e*Jee*ye + b_frac_i*Jei*yi))
    broad_i = np.einsum('ij,jkl->ikl',kern_b,(b_frac_e*Jie*ye + b_frac_i*Jii*yi))
    
    narrow_e = np.einsum('ij,jkl->ikl',kern_n,(Jee*ye + Jei*yi))
    narrow_i = np.einsum('ij,jkl->ikl',kern_n,(Jie*ye + Jii*yi))
    
    return np.stack((broad_e,broad_i)), np.stack((narrow_e,narrow_i)), np.stack((broad_e+narrow_e,broad_i+narrow_i))

L4_broad_inps, L4_narrow_inps, L4_rec_inps = compute_rec_input(params,L4_rates)

print('Simulating rate dynamics took',time.process_time() - start,'s\n')

if saverates:
    res_dict['L4_rf_rates'] = L4_rf_rates
    res_dict['L4_rates'] = L4_rates
    # res_dict['L4_ff_inps'] = L4_ff_inps
    # res_dict['L4_net_inps'] = L4_net_inps

# Calculate CV of inputs and responses
inp_r0 = np.mean(L4_rf_rates,(-2,-1))
inp_opm,inp_mr = af.calc_OPM_MR(L4_rf_rates)
inp_ppms = [af.calc_OPM(L4_rf_rates[:,:,i,:].reshape(2,N,N,n_phs)) for i in range(n_ori)]
# inp_os = np.abs(inp_opm)
# inp_po = np.angle(inp_opm)*180/(2*np.pi)
inp_r1 = np.abs(inp_opm)*inp_r0

L4_rate_r0 = np.mean(L4_rates,(-2,-1))
L4_rate_opm,L4_rate_mr = af.calc_OPM_MR(L4_rates)
L4_rate_ppms = [af.calc_OPM(L4_rates[:,:,i,:].reshape(2,N,N,n_phs)) for i in range(n_ori)]
# L4_rate_os = np.abs(L4_rate_opm)
# L4_rate_po = np.angle(L4_rate_opm)*180/(2*np.pi)
L4_rate_r1 = np.abs(L4_rate_opm)*L4_rate_r0

def max_ori_one_hot(A,N,nori,nphs):
    max_ori = A.reshape(N,N,-1).argmax(-1)//nphs
    one_hot = np.zeros((N,N,nori))
    for i in range(N):
        for j in range(N):
            one_hot[i,j,max_ori[i,j]] = 1
    return one_hot

ff_opm_one_hot = af.calc_OPM(max_ori_one_hot(L4_ff_inps[0],N,n_ori,n_phs))
ff_opm = af.calc_OPM(L4_ff_inps[0].mean(-1)).reshape(N,N)
ff_ppms = np.array([af.calc_OPM(L4_ff_inps[0,:,i,:].reshape(N,N,n_phs)) for i in range(n_ori)])
rec_opm_one_hot = af.calc_OPM(max_ori_one_hot(L4_rec_inps[0],N,n_ori,n_phs))
rec_opm = af.calc_OPM((L4_rec_inps[0]).mean(-1)).reshape(N,N)
rec_ppms = np.array([af.calc_OPM(L4_rec_inps[0,:,i,:].reshape(N,N,n_phs)) for i in range(n_ori)])
broad_opm_one_hot = af.calc_OPM(max_ori_one_hot(L4_broad_inps[0],N,n_ori,n_phs))
broad_opm = af.calc_OPM((L4_broad_inps[0]).mean(-1)).reshape(N,N)
broad_ppms = np.array([af.calc_OPM(L4_broad_inps[0,:,i,:].reshape(N,N,n_phs)) for i in range(n_ori)])
narrow_opm_one_hot = af.calc_OPM(max_ori_one_hot(L4_narrow_inps[0],N,n_ori,n_phs))
narrow_opm = af.calc_OPM((L4_narrow_inps[0]).mean(-1)).reshape(N,N)
narrow_ppms = np.array([af.calc_OPM(L4_narrow_inps[0,:,i,:].reshape(N,N,n_phs)) for i in range(n_ori)])
net_opm_one_hot = af.calc_OPM(max_ori_one_hot(L4_net_inps[0],N,n_ori,n_phs))
net_opm = af.calc_OPM(L4_net_inps[0].mean(-1)).reshape(N,N)
net_ppms = np.array([af.calc_OPM(L4_net_inps[0,:,i,:].reshape(N,N,n_phs)) for i in range(n_ori)])

ff_f0,ff_f1,_ = af.calc_dc_ac_comp(L4_ff_inps[0])
rec_f0,rec_f1,_ = af.calc_dc_ac_comp(L4_rec_inps[0])
net_f0,net_f1,_ = af.calc_dc_ac_comp(L4_net_inps[0])

# res_dict['L4_inp_opm'] = L4_inp_opm
res_dict['L4_inp_ppms'] = inp_ppms
res_dict['inp_r0'] = inp_r0
res_dict['inp_r1'] = inp_r1
res_dict['inp_opm'] = inp_opm
res_dict['inp_mr'] = inp_mr

res_dict['L4_rate_r0'] = L4_rate_r0
res_dict['L4_rate_r1'] = L4_rate_r1
res_dict['L4_rate_opm'] = L4_rate_opm
res_dict['L4_rate_mr'] = L4_rate_mr
res_dict['L4_rate_ppms'] = L4_rate_ppms

res_dict['ff_opm'] = ff_opm
res_dict['ff_opm_one_hot'] = ff_opm_one_hot
res_dict['ff_ppms'] = ff_ppms
res_dict['rec_opm'] = rec_opm
res_dict['rec_opm_one_hot'] = rec_opm_one_hot
res_dict['rec_ppms'] = rec_ppms
res_dict['broad_opm'] = broad_opm
res_dict['broad_opm_one_hot'] = broad_opm_one_hot
res_dict['broad_ppms'] = broad_ppms
res_dict['narrow_opm'] = narrow_opm
res_dict['narrow_opm_one_hot'] = narrow_opm_one_hot
res_dict['narrow_ppms'] = narrow_ppms
res_dict['net_opm'] = net_opm
res_dict['net_opm_one_hot'] = net_opm_one_hot
res_dict['net_ppms'] = net_ppms

res_dict['ff_f0'] = ff_f0
res_dict['ff_f1'] = ff_f1
res_dict['rec_f0'] = rec_f0
res_dict['rec_f1'] = rec_f1
res_dict['net_f0'] = net_f0
res_dict['net_f1'] = net_f1

with open(res_file, 'wb') as handle:
    pickle.dump(res_dict,handle)
