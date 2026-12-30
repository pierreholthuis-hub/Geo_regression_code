import numpy as np
import geopandas as gpd
import pandas as pd
import scipy as sp
import time
import sys
import matplotlib.pyplot as plt

def clean_vars(X):
    """
    Goal function: Get variables of pop_vec ready to use for the utilityfunction
    Variables:
    - X: the initial variables
    - n_cat: the output variables, giving the correct variables per agent category
    """

    n_hhitot, n_hhjtot, n_itot, n_jtot = X[:,0], X[:,1], X[:,2], X[:,3]  # number of households and persons for site i and j
    n_cat = X[:, 4:]                                                     # pop_data_array catergories: age, houshold type,
                                                                         #      migration type, houseproperty type, income, welfare, business, woz

    # devide first two vars by number of households
    for x in range(0, 4, 2):
        y = x + 1
        n_cat[:, x] /= n_hhitot 
        n_cat[:, y] /= n_hhjtot

    # devide third to eleventh vars by number of persons
    for x in range(4, 22, 2):
        y = x + 1
        n_cat[:, x] /= n_itot
        n_cat[:, y] /= n_jtot
        
    return n_cat

def f_extended(X, theta, cons, links):
    """
    Goal function: Calculate log-probabilities and Utility differences of all moves
    Variables:
    - dU_ij
    - mask_wk_ind
    - c
    - log_p_event
    - theta
    - cons
    """                                   
    beta_a, beta_b = theta[:2]                          # system parameters
    c = theta[2:]                                     # parameters for variables in n_cat

    D_a, D_b = cons

    U_i = np.zeros(len(X[:,0]))
    U_j = np.zeros(len(X[:,0]))
    p_event = np.zeros(len(X[:,0]))
    log_p_event = np.zeros(len(X[:,0]))
    log_p_no_event = np.zeros(len(X[:,0]))

    # first half a == 0 (with kids), second half a == 1 (without kids)
    mask_a = np.arange(0, len(X[:,0]) // 2, 1)
    mask_b = np.arange(len(X[:,0]) // 2, len(X[:,0]), 1)

    # for each population category, first site i then site j
    U_i[mask_a] = np.sum(c[:18] * X[mask_a, 0:36:2], axis = 1)
    U_j[mask_a] = np.sum(c[:18] * X[mask_a, 1:36:2], axis = 1)

    U_i[mask_b] = np.sum(c[18:36] * X[mask_b, 0:36:2], axis = 1)
    U_j[mask_b] = np.sum(c[18:36] * X[mask_b, 1:36:2], axis = 1)

    # verwerk afstand van move --> geef 1d array met r_moves op volgorde van X[:,0]
    r_term = np.sqrt((X[:, 36] - X[:, 38]) ** 2 + (X[:, 37] - X[:, 39]) ** 2) / 500
    dU_ij = U_j - U_i

    # calculate probabilities
    p_event[mask_a] = D_a * sp.special.expit(beta_a * dU_ij[mask_a] - 2 * np.log(r_term[mask_a]))
    p_event[mask_b] = D_b * sp.special.expit(beta_b * dU_ij[mask_b] - 2 * np.log(r_term[mask_b]))
    p_no_event = 1 - p_event

    # use log_expit for numerical stability
    log_p_event[mask_a] = np.log(D_a) + sp.special.log_expit(beta_a * dU_ij[mask_a] - 2 * np.log(r_term[mask_a]))
    log_p_event[mask_b] = np.log(D_b) + sp.special.log_expit(beta_b * dU_ij[mask_b] - 2 * np.log(r_term[mask_b]))
    log_p_no_event[mask_a] = np.logaddexp((-beta_a * dU_ij[mask_a] + 2 * np.log(r_term[mask_a])), np.log1p(-D_a)) + sp.special.log_expit(beta_a * dU_ij[mask_a] - 2 * np.log(r_term[mask_a]))
    log_p_no_event[mask_b] = np.logaddexp((-beta_b * dU_ij[mask_b] + 2 * np.log(r_term[mask_b])), np.log1p(-D_b)) + sp.special.log_expit(beta_b * dU_ij[mask_b] - 2 * np.log(r_term[mask_b]))

    return log_p_event, log_p_no_event, p_event, p_no_event, dU_ij

def bias(X, theta, cons):
    """
    Goal function: calculate log-probabilities given certain bias parameters
    Variables:
    - c

    """
    a, i, j = X[:,0], X[:,1], X[:,2]
    D_a, D_b = cons

    mask_wk_ind = np.arange(0, len(X[:,0]) // 2, 1)
    mask_zk_ind = np.arange(len(X[:,0]) // 2, len(X[:,0]), 1)

    p_event = np.zeros(len(X[:,0]))
    log_p_event = np.zeros(len(X[:,0]))
    log_p_no_event = np.zeros(len(X[:,0]))

    p_event[mask_wk_ind] = D_a * sp.special.expit(theta[mask_wk_ind])
    p_event[mask_zk_ind] = D_b * sp.special.expit(theta[mask_zk_ind])
    p_noevent = 1 - p_event

    log_p_event[mask_wk_ind] = np.log(D_a) + sp.special.log_expit(theta[mask_wk_ind])
    log_p_event[mask_zk_ind] = np.log(D_b) + sp.special.log_expit(theta[mask_zk_ind])

    log_p_no_event[mask_wk_ind] = np.logaddexp((-theta[mask_wk_ind]), np.log1p(-D_a)) + sp.special.log_expit(theta[mask_wk_ind])
    log_p_no_event[mask_zk_ind] = np.logaddexp((-theta[mask_zk_ind]), np.log1p(-D_b)) + sp.special.log_expit(theta[mask_zk_ind])

    return log_p_event, log_p_no_event, p_event, p_noevent

def log_likelyhood(params, vars, data, cons):
    """
    Goal function: Calculate log-likelyhood using f_extended()
    Variables:
    - sum, 
    - params, 
    - vars, 
    - data, 
    """
    sum = 0
    
    # data holds number of zeros (no hopping event) and ones (hopping event) from observables: 0 -> log(1-P_ij), 1-> log(P_ij)
    log_p_event, log_p_no_event, _, _, _ = f_extended(vars, params, cons)
    sum += np.sum(data[:, 0] * log_p_no_event)
    sum += np.sum(data[:, 1] * log_p_event)

    return -sum

def der_loglikelyhood(params, vars, data, cons):
    """
    Goal function: Calculate derivative log-likelyhood using f_extended()
    Variables:
    - sumterm,
    - der, 
    - params, 
    - vars, 
    - data, 
    """

    _, _, p_event, _, dU_ij = f_extended(vars, params, cons)

    beta_a, beta_b = params[:2]
    D_a, D_b = cons

    N_params = len(params)
    der = np.zeros(N_params)
    
    mask_a = np.arange(0, len(data[:,0]) // 2, 1)
    mask_b = np.arange(len(data[:,0]) // 2, len(data[:,0]), 1)

    r_term = np.sqrt((vars[:, 36] - vars[:, 38]) ** 2 + (vars[:, 37] - vars[:, 39]) ** 2) / 500

    expit_term_a = - beta_a * dU_ij[mask_a] - np.log(1 - D_a) + 2 * np.log(r_term[mask_a])
    expit_term_b = - beta_b * dU_ij[mask_b] - np.log(1 - D_b) + 2 * np.log(r_term[mask_b])

    der[0] = - np.sum(dU_ij[mask_a] * (np.sum(data[mask_a, :], axis=1) * p_event[mask_a] - data[mask_a, 1]) * sp.special.expit(expit_term_a))   # second der. (der of beta_a)
    der[1] = - np.sum(dU_ij[mask_b] * (np.sum(data[mask_b, :], axis=1) * p_event[mask_b] - data[mask_b, 1]) * sp.special.expit(expit_term_b))   # second der. (der of beta_b)

    # half of the paramaters are for a, the other half for b
    for i in range(2, N_params // 2 + 1):
        # derivatives of parameters of a
        x = i - 2
        der[i] = - np.sum(beta_a * (vars[mask_a, 2 * x] - vars[mask_a, 2 * x + 1]) * (np.sum(data[mask_a, :], axis=1) * p_event[mask_a] - data[mask_a, 1]) * sp.special.expit(expit_term_a))  # second der. (der of theta aparams)
        
        # derivatives of parameters of b
        idx = i - 1 + N_params // 2
        der[idx] = - np.sum(beta_b * (vars[mask_b, 2 * x] - vars[mask_b, 2 * x + 1]) * (np.sum(data[mask_b, :], axis=1) * p_event[mask_b] - data[mask_b, 1]) * sp.special.expit(expit_term_b))  # second der. (der of theta b params)
    
    return der


def log_likelyhood_bias(params, vars, data, cons):
    """
    Goal function: Calculate log-likelyhood using bias()
    Variables:
    - sum, 
    - params, 
    - vars, 
    - data, 
    """
    sum = 0
    
    # data holds number of zeros (no hopping event) and ones (hopping event) from observables: 0 -> log(1-P_ij), 1-> log(P_ij)
    log_p_event, log_p_no_event, _, _ = bias(vars, params, cons)

    sum += np.sum(data[:, 0] * log_p_no_event)
    sum += np.sum(data[:, 1] * log_p_event)

    return -sum

def der_loglikelyhood_bias(params, vars, data, cons):
    """
    Goal function: Calculate derivative log-likelyhood using bias()
    Variables:
    - sumterm, 
    - der, 
    - params, 
    - vars, 
    - data, 
    """
    _, _, p_event, _ = bias(vars, params, cons)

    D_a, D_b = cons

    mask_a = np.arange(0, len(params) // 2, 1)
    mask_b = np.arange(len(params) // 2, len(params), 1)

    # add term to params for a & b
    params[mask_a] += np.log(1 - D_a)
    params[mask_b] += np.log(1 - D_b)

    # derivate of Loss to params alpha_ij
    der = (np.sum(data, axis=1) * p_event - data[:, 1]) * sp.special.expit(-params)                      

    return der

def get_vars_data(props, hops, pop_data, coords):
    """
    Goal function: Organize data to be usable for logistic regression
    - props, 
    - hops, 
    - pop_data, 
    - vars, 
    - data, 
    - links, 
    - x_list, 
    """
    K = 2                                                       # number of agenttypes
    N_sites = len(props[:, 0, 0])                               # number of sites
    N_links = N_sites * (N_sites - 1)
    vars = np.zeros((N_sites * (N_sites - 1), 44, 2))           # array of variables for utiltiy function
    data = np.zeros((N_sites * (N_sites - 1), 2, 2))            # array of number of observed 0s and 1s per link per agent
    x_list = np.concatenate(([0, 1], np.arange(4, 22, 1)))      # indices to look up data in pop_data_array
    
    # we fit for both agenttypes seperately
    
    # index link
    idij = 0
    idji = int(N_links / 2)
    links = np.zeros((N_links, 3, 2))
    # only upper triangle
    for i in range(N_sites):
        for j in range(i+1, N_sites):
            for a in range(K):
                # get number of possible events and events
                prop_ij = props[i, j, a]
                events_ij = hops[i, j, a]

                # calculate number of zeros (no event) and ones (event)
                data[idij, 0, a] = prop_ij - events_ij
                data[idij, 1, a] = events_ij

                prop_ji = props[j, i, a]
                events_ji = hops[j, i, a]

                data[idji, 0, a] = prop_ji - events_ji
                data[idji, 1, a] = events_ji

            # get population variables for utility function, A: households without kids, B: households with kids
            vars_ij = np.array([[pop_data[i, x], pop_data[j, x]] for x in x_list] + [coords[i, :], coords[j,:]]).reshape(-1)
            
            vars[idij, :, 0] = vars_ij  
            vars[idij, :, 1] = vars_ij
            
            links[idij, :, 0] = np.array([0, i, j])
            links[idij, :, 1] = np.array([1, i, j])  
            
            # np.array([a, i, j, pop_vec[i, 1], 
            #             pop_vec[i, 2], pop_vec[j, 1], pop_vec[j, 2], np.sum(pop_vec[i,:]), np.sum(pop_vec[j,:])])

            vars_ji = np.array([[pop_data[j, x], pop_data[i, x]] for x in x_list] + [coords[j, :], coords[i,:]]).reshape(-1)
            
            vars[idji, :, 0] = vars_ji
            vars[idji, :, 1] = vars_ji
            
            links[idji, :, 0] = np.array([0, j, i])
            links[idji, :, 1] = np.array([1, j, i])  

            # np.array([a, j, i, pop_vec[j, 1], 
            #             pop_vec[j, 2], pop_vec[i, 1], pop_vec[i, 2], np.sum(pop_vec[j,:]), np.sum(pop_vec[i,:])])

            # update index
            idij += 1
            idji += 1

    return vars, data, links

def sgd(vars, data, C, lr, epochs, batch_size, nr_trials, betas = [0.9, 0.999], eps = 1e-8):
    N_param, N_links = len(vars[0,:]) - 2, len(data[:,0])
    N_pos, N_moves = data[:,0], data[:,1]
    B1, B2 = betas
    loss_history = np.zeros((nr_trials, epochs))
    best_loss = float('inf')
    best_theta = None
    N_batches = int(N_links / batch_size)

    for trial in range(1, nr_trials + 1):

        mt = np.zeros(((epochs + 1) * N_batches, N_param))
        vt = np.zeros(((epochs + 1) * N_batches, N_param))
        
        # pick fair startingpoint
        theta = np.random.rand(N_param)
        init_loss = log_likelyhood(theta, vars, data, C)
        while init_loss > 4e7:
            theta = np.random.rand(N_param)
            init_loss = log_likelyhood(theta, vars, data, C)

        for epoch in range(1, epochs + 1):
            # shuffle data
            ind_shuffle = np.random.permutation(N_links)
            data_shuffled = data[ind_shuffle, :]
            vars_shuffled = vars[ind_shuffle, :]

            # ---- TRAINING --------------------------------------------------------
            # calculate gradient for each minibatch
            for i in range(0, N_links, batch_size):
                data_batch = data_shuffled[i:i+batch_size]
                vars_batch = vars_shuffled[i:i+batch_size]

                grads = der_loglikelyhood(theta, vars_batch, data_batch, C)
                idx = (epoch - 1) * N_batches + int(i / batch_size) + 1
                # print(len(mt[0,:]))
                # print(len(mt[:,0]))
                # print(idx)
                # print(len(grads))
                # calculate ADAM lr
                mt[idx, :] = B1 * mt[idx - 1, :] + (1 - B1) * grads
                vt[idx, :] = B2 * vt[idx - 1, :] + (1 - B2) * grads ** 2
                theta -= lr * mt[idx, :] / (np.sqrt(vt[idx]) + eps)

            # ----- EVALUATION -------------------------------------------------------------------
            loss = log_likelyhood(theta, vars_shuffled, data_shuffled, C)
            loss_history[trial - 1, epoch - 1] = loss

            # keep best state
            if loss < best_loss:
                best_loss = loss
                best_theta = theta

            # show progress
            if epoch % 100 == 0:
                print(f"Trial {trial}, Epoch {epoch}, Loss = {loss}")
            
            # adaptive learning rate
            # cond_1 = loss_history[trial - 1, epoch - 52: epoch - 2] < 1.005 * loss
            # cond_2 = loss_history[trial - 1, epoch - 52: epoch - 2] > 0.995 * loss
            # if epoch % 2500 == 0:
            #     lr_trial *= 0.0005

    return best_theta, best_loss, loss_history


if __name__ == '__main__':
    # get data
    N_moves = np.loadtxt('results/res_moves_array.csv', delimiter=',')
    prop_array = np.loadtxt('results/new_nr_pos_moves_array_2.csv', delimiter=',')
    nr_moves_r = np.loadtxt('results/moves_per_distance.csv', delimiter=',')
    gem_coords = np.loadtxt('results/coordinates_sites.csv', delimiter=',')
    pop_vec = np.loadtxt('results/population_vector.csv', delimiter=',')
    pop_data_array = np.loadtxt('results/population_data.csv', delimiter=',')

    N_moves = N_moves.reshape(len(N_moves[:,0]), int(0.5 * len(N_moves[0,:])), 2)
    prop_array = prop_array.reshape(len(prop_array[:,0]), int(0.5 * len(prop_array[0,:])), 2)

    # get values of variables and corresponding data in the same form
    vars, data, links = get_vars_data(prop_array, N_moves, pop_data_array, gem_coords)
      
    # only take into account observables where hopping events happened
    vars = vars[np.logical_and(data[:, 1, 0] > 0, data[:, 1, 1] > 0)]
    links = links[np.logical_and(data[:, 1, 0] > 0, data[:, 1, 1] > 0)]
    data = data[np.logical_and(data[:, 1, 0] > 0, data[:, 1, 1] > 0)]

    # make sure the number of possible events > number of hopping events
    data[data < 0] = 0

    a = np.concat((vars[:,:,0], vars[:,:,1]), axis=0)
    b = np.concat((data[:,:,0], data[:,:,1]), axis=0)
    l = np.concat((links[:,:,0], links[:,:,1]), axis=0)

    # get variables ready for utilityfunction
    a = clean_vars(a)                

    # ------ FIT ---------------------------------------------------------------------------
    K = 2
    N_sites = len(N_moves[0,:,:])
    N_params_dU = 37
    eps = 1e-12             # add for numerical stability


    # ---- Fix constants (D) -----------------------------------------------
    prop_array[:,:,0] += np.diag(np.ones(len(prop_array[:,0,0])))
    prop_array[:,:,1] += np.diag(np.ones(len(prop_array[:,0,0])))   

    pert = 1e-1
    D_a = np.max(N_moves[:,:,0]/prop_array[:,:,0]) + pert
    D_b = np.max(N_moves[:,:,1]/prop_array[:,:,1]) + pert
    C = [D_a, D_b]

    prop_array[:,:,0] -= np.diag(np.ones(len(prop_array[:,0,0])))
    prop_array[:,:,1] -= np.diag(np.ones(len(prop_array[:,0,0])))


    # ----- STOCHASTIG GRADIENT DESCENT --------------------------------------------------------------

    N_trials = 2
    
    batch_sizes = [128, 256, 512, 1024]
    lrs = [6e-4, 5e-4, 3e-4, 2e-4, 1e-4, 5e-5, 4e-5, 3e-5, 2e-5, 1e-5, 5e-6, 4e-6, 3e-6, 2e-6, 1e-6]
    losses = np.zeros((len(batch_sizes), len(lrs)))
    for i, bs in enumerate(batch_sizes):
        for j, lr in enumerate(lrs):
            best_theta, best_loss, loss_history = sgd(a, b, C, lr, 10000, bs, N_trials)
            losses[i, j] = best_loss

            
    # print(best_loss)
    # for i in range(N_trials):
    #     plt.semilogy(np.arange(len(loss_history[i,:])), loss_history[i,:], label=f'{i}')
    # plt.legend()
    # plt.show()

    # ----- CHECK RESULT dU --------------------------------------------------------------------------------

    # _, _, p_event, _, dU = f_extended(a, best_theta, C)

    # r_moves_a = np.sqrt((a[:len(dU)//2, 36] - a[:len(dU)//2, 38]) ** 2 + (a[:len(dU)//2, 37] - a[:len(dU)//2, 39]) ** 2) / 500
    # r_moves_b = np.sqrt((a[len(dU)//2:, 36] - a[len(dU)//2:, 38]) ** 2 + (a[len(dU)//2:, 37] - a[len(dU)//2:, 39]) ** 2) / 500
    #w_moves_b = D_b * sp.special.expit(best_theta[1] * dU[len(dU)//2:] - 2 * np.log(r_moves_b))

    # plt.plot(p_event[len(dU)//2:], b[:, 1][len(dU)//2:] / (D_b * b[:,0][len(dU)//2:]), '.', alpha=0.5, label='b')
    # plt.plot(p_event[:len(dU)//2], b[:, 1][:len(dU)//2] / (D_a * b[:,0][:len(dU)//2]), '.', alpha=0.5, label='a')
    # plt.legend()
    # plt.show()

    np.savetxt('results/optimal_hyperparams_losses.csv', losses, delimiter=',')

    # ---- BASINHOPPING f(dU) ---------------------------------------------------------------------
    # bounds_c = ((eps, None), (eps, None))
    # alpha_init = 2 * np.random.rand(N_params_dU) - 1
    # new_init_guess = np.concatenate(([1, 1], alpha_init))

    # for i in range(N_params_dU):
    #     bounds_c += ((None, None),)

    # minimizer_kwargs_c = {
    #     'method': 'L-BFGS-B',
    #     'bounds': bounds_c, 
    #     'args': (a, b, C),
    #     'jac': der_loglikelyhood,
    #     'options': {
    #         'maxfun': 10000000,
    #         'ftol': 10.0 * sys.float_info.epsilon
    #         } 
    # }

    # best_state = None
    # best_loss = float('inf')
    # nr_trials = 6
    # # basinhopping cannot guarantee global minimum is found, we have to try mulitple times
    # for i in range(nr_trials):
    #     # get initial guess
    #     alpha_init = 2 * np.random.rand(N_params_dU) - 1
    #     new_init_guess = np.concatenate(([1, 1], alpha_init))

    #     # find global minimum using basinhopping
    #     result_dU = sp.optimize.basinhopping(
    #         func = log_likelyhood,
    #         x0 = new_init_guess, 
    #         niter = 200,
    #         minimizer_kwargs = minimizer_kwargs_c
    #         )
    #     # results fit
    #     state = result_dU
    #     loss = result_dU.fun

    #     # evaluate fit
    #     if loss < best_loss:
    #         best_loss = loss
    #         best_state = state

    # opt_param_dU = best_state.x
    # hess_dU = best_state.lowest_optimization_result.hess_inv.todense()
    # loss = best_loss
    # print(best_state)
    # print(loss)

    # --------- BASINHOPPING (alpha_ij) ----------------------------------------------------------------\

    # nr_rel_links = len(a[:,0])
    # init_alpha = np.random.rand(nr_rel_links)
    # bounds = ((None, None),)

    # for i in range(nr_rel_links - 1):
    #     bounds += ((None, None),)

    # minimizer_kwargs = {
    #     'method': 'L-BFGS-B',
    #     'bounds': bounds, 
    #     'args': (a, b, C),
    #     'jac': der_loglikelyhood_bias,
    #     'options': {
    #                 'maxfun': 10000000,
    #                 'ftol': 10.0 * sys.float_info.epsilon
    #                 } 
    # }

    # best_state = None
    # best_loss = float('inf')
    # nr_trials = 5
    # # basinhopping cannot guarantee global minimum is found, we have to try mulitple times
    # for i in range(nr_trials):

    #     result_bias = sp.optimize.basinhopping(
    #             func = log_likelyhood_bias,
    #             x0 = init_alpha,
    #             niter = 200,
    #             minimizer_kwargs = minimizer_kwargs
    #         )

    #     loss = result_bias.fun

    #     if loss < best_loss:
    #         best_loss = loss
    #         best_state = result_bias

    # opt_param_bias = best_state.x
    # opt_param_bias_invhess = best_state.lowest_optimization_result.hess_inv.todense()
    
    # _, _, _, _, dU_ijs = f_extended(a, opt_param_dU, C)

    # n_rel_data = len(a[:,0])
    # BdU_ijs = np.zeros(n_rel_data)
    # BdU_ijs[0 : n_rel_data // 2] = opt_param_dU[0] * dU_ijs[0 : n_rel_data // 2]
    # BdU_ijs[n_rel_data // 2: n_rel_data] = opt_param_dU[1] * dU_ijs[n_rel_data // 2: n_rel_data]


    # ----- SAVE RELEVANT DATA ----------------------------------------------------------------------------

    # np.savetxt('results/optimal_params_dU_withr.csv', opt_param_dU, delimiter=',')
    # np.savetxt('results/bias_params.csv', opt_param_bias, delimiter=',')
    # np.savetxt('results/B_dUijs_withr.csv', BdU_ijs, delimiter=',')
    # np.savetxt('results/hess_dU_withr.csv', hess_dU, delimiter=',')
    # np.savetxt('results/hess_bias.csv', opt_param_bias_invhess, delimiter=',')
    # np.savetxt('results/links_with_moves.csv', l, delimiter=',')