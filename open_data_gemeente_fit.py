import numpy as np
import geopandas as gpd
import pandas as pd
import scipy as sp
import time
import sys

def get_population_vec_dicts_sets(geo_data, pop_data):
    """
    Goal function: Read data from geometry and population datasets, 
    retract relevant information.
    Variables:
    - geo_vec: geopandas, holds geometry, name and population of all the sites
    - pop_vec: array, holds the number of agents per site
    - order_geo_vec: dictionary, holds the name and the indices of each site in geo_vec
    - order_pop_vec: dictionary, holds the name and the indices of each site in pop_vec
    - pop_data_array: array, holds the population data needed for the utilityfunction
    - pop_names: set, holds all the names of the population dataset
    - geo_names: set, holds all the names of the geometry dataset

    """

    # create geometric vector using only sites that are land
    geo_vec = geo_data[geo_data['water'] == "NEE"]
    N_gem = len(geo_vec['gemeentenaam'])

    # get all the names from the population data
    pop_names = set(pop_data['regio'])

    # names of gemeenten that are in the wijkbuurtkaart and in statevector
    geo_names = set()
    for gem in geo_data['gemeentenaam'].to_numpy():
        if gem not in geo_names and gem in pop_names:
            geo_names.add(gem)

    # create dictionairy labeling all names of gemeentes with indices of state vector
    order_geo_vec = {}
    order = [(name, geo_vec[geo_vec['gemeentenaam'] == name].index[0]) for name in geo_names]
    order_geo_vec.update(order)

    # create vector, order dictionary and data array for easy lookups to name
    pop_vec = np.zeros((N_gem, 3))
    order_pop_names = {}
    pop_data_array = np.zeros((len(pop_names), 22)) 

    # fill dictionary and data array
    indices_geo_vec = []
    for i, gem in enumerate(pop_names):

        # get total population of gemeente, look into series --> convert to array --> pick only element in array
        gem_data = pop_data[pop_data['regio'] == gem]

        if gem_data['p_bewndw'].item() != '.': 
            pop_data_array[i, 0] = int(gem_data['a_hh'].item())
            pop_data_array[i, 1] = int(gem_data['a_inw'].item())
            pop_data_array[i, 2] = round(int(gem_data['a_woning'].item()) * int(gem_data['p_bewndw'].item()) / 100)
            pop_data_array[i, 3] = round(int(gem_data['a_woning'].item()) * int(gem_data['p_leegsw'].item()) / 100)
            pop_data_array[i, 4] = int(gem_data['a_hh_z_k'].item() + gem_data['a_1p_hh'].item())
            pop_data_array[i, 5] = int(gem_data['a_hh_m_k'].item())
            pop_data_array[i, 6] = int(gem_data['a_00_14'].item())
            pop_data_array[i, 7] = int(gem_data['a_15_24'].item())
            pop_data_array[i, 8] = int(gem_data['a_25_44'].item())
            pop_data_array[i, 9] = int(gem_data['a_45_64'].item())
            pop_data_array[i, 10] = int(gem_data['a_65_oo'].item())
            pop_data_array[i, 11] = int(gem_data['a_w_all'].item())
            pop_data_array[i, 12] = int(gem_data['a_nw_all'].item())
            pop_data_array[i, 13] = int(gem_data['a_soz_wb'].item())
            pop_data_array[i, 14] = int(gem_data['a_soz_ao'].item())
            pop_data_array[i, 15] = float(gem_data['p_koopw'].item())
            pop_data_array[i, 16] = float(gem_data['p_huurw'].item())
            pop_data_array[i, 17] = float(gem_data['p_hh_li'].item())
            pop_data_array[i, 18] = float(gem_data['p_hh_hi'].item())
            pop_data_array[i, 19] = int(gem_data['a_bed_gi'].item())
            pop_data_array[i, 20] = int(gem_data['a_bed_ru'].item())
            pop_data_array[i, 21] = np.log(int(gem_data['g_woz'].item().replace('.', '1')))
            
        # add gemeente and it's indices in state vec to order dictionary
        order_pop_names.setdefault(gem, i)
        indices_geo_vec.append(order_geo_vec[gem])

    # create vector with populations per site
    for gem in geo_names:
        # get rownumber of gemeente in state_vec
        i = order_geo_vec[gem]

        # get data from population data array, make sure geo_vec and pop_vec have the same order
        N_i = pop_data_array[order_pop_names[gem],:]

        # fill vector
        pop_vec[i, 0] = N_i[3]    
        pop_vec[i, 1] = N_i[4]
        pop_vec[i, 2] = N_i[5]

    # fill geo vector with population vector
    geo_vec['population: Total'] = pd.Series(np.sum(pop_vec[:, 1:], axis=1), index=indices_geo_vec)
    geo_vec['population: empty households'] = pd.Series(pop_vec[:,0], index=indices_geo_vec)
    geo_vec['population: households with kids'] = pd.Series(pop_vec[:,1], index=indices_geo_vec)
    geo_vec['population: households without kids'] = pd.Series(pop_vec[:,2], index=indices_geo_vec)

    return pop_vec, pop_names, order_pop_names, geo_vec, geo_names, order_geo_vec, pop_data_array

def get_hopping_data_between_gemeente(names):
    """
    Goal function: Read residential moves datasets
    Variables:
    - names: set, holds all the names of sites with available residential movement datasets
    - hop_data_2017: dataframe, holds all the available data of residential movements from 2017
    - mask: boolean array, ensures only data is read with number of moves > 0
    """
    # read hoppings from and to lelystad from 2017
    hop_data = pd.read_csv('data/Verhuizingen - tussen gemeenten deel 1 - Lelystad.csv', delimiter=';')
    hop_data_2017 = hop_data[hop_data['Verslagjaar'] == 2017]

    # masking to throw out links without moves
    mask = np.ma.mask_or(hop_data['Percentage_Naar'] > 0, hop_data['Percentage_Vanuit'] > 0)
    hop_data_2017 = hop_data[mask]
    for name in names:
        new_hop_data = pd.read_csv(f'data/Verhuizingen - tussen gemeenten, deel 1 - {name}.csv', delimiter=';')
        
        new_hop_data_2017 = new_hop_data[new_hop_data['Verslagjaar'] == 2017]
        
        hop_data_2017 = pd.concat([hop_data_2017, new_hop_data_2017])

    names.add('Lelystad')
    return hop_data_2017, names

def get_hoppings_array(hop_data, names, pop_vec, geo_names, order_geo_sites, geo_vec):
    """
    Goal function: Transform residential movement data to array usable for fitting, get coordinates of all the sites, 
    calculate distance travelled by residential movements.
    Variables:
    - N_moves: array, holds the number of 
    - site_coords: array, holds x- & y-coordinates of sites
    - r_moves: list, holds r = sqrt((x_i - x_j)^2 + (y_i - y_j)^2) for all links ij
    - type_household_jumps_ij: dataframe, holds the number of moves of type household agents away from site i
    - N_aij_list: list, holds number of moves from agenttype a for all links
    - N_bij_list: list, holds number of moves from agenttype b for all links 
    """
    N_sites = len(pop_vec[:,0])
    N_moves = np.zeros((N_sites, N_sites, 2))
    site_coords = geo_vec.centroid.get_coordinates().to_numpy()
    r_moves = []
    for site in sorted(names):
        if site in geo_names:
            i = order_geo_sites[site]
            i_links_data = hop_data[hop_data['keuzenaam'] == site]

            # pick relevant jumps
            rel_jumps = i_links_data[i_links_data['Thema'] == 'Type huishouden']
            j_list = []

            # count jumps i to j
            rel_jumps_ij = rel_jumps['TotaalSubsubcategorie_Naar']
            N_aij_list = []
            N_bij_list = []

            # count jumps from j to i
            rel_jumps_ji = rel_jumps['TotaalSubsubcategorie_Vanuit']
            N_aji_list = []
            N_bji_list = []

            # loop over all sites
            for site_des in sorted(set(rel_jumps["Gemeentes"])):
                if site_des in geo_names:
                    j = order_geo_sites[site_des]
                    j_list.append(j)
                    ij_jumps = rel_jumps_ij[rel_jumps["Gemeentes"] == site_des].to_numpy()
                    ji_jumps = rel_jumps_ji[rel_jumps["Gemeentes"] == site_des].to_numpy()

                    # protection for invalid data
                    if len(ij_jumps) < 4:
                        N_aij_list.append(0)
                        N_bij_list.append(0)

                    else:
                        # calculate for jumps from i to j for each agent type
                        N_aij_list.append(ij_jumps[2])
                        N_bij_list.append(ij_jumps[0] + ij_jumps[1] + ij_jumps[3])

                        # save distance of each jump -> count jumps per distance
                        for _ in range(int(np.sum(ij_jumps[:4]))):
                            r_moves.append(np.sqrt(np.sum((site_coords[i, :] - site_coords[j, :]) ** 2)))

                    # protection for invalid data
                    if len(ji_jumps) < 4:
                        N_aji_list.append(0)
                        N_bji_list.append(0)

                    else:
                        # calculate for jumps from i to j for each agent type
                        N_aji_list.append(ji_jumps[2])
                        N_bji_list.append(ji_jumps[0] + ji_jumps[1] + ji_jumps[3])

                        # save distance of each jump -> count jumps per distance
                        for _ in range(int(np.sum(ji_jumps[:4]))):
                            r_moves.append(np.sqrt(np.sum((site_coords[i, :] - site_coords[j, :]) ** 2)))

            for idj, j in enumerate(j_list):

                # this assumes i -> j is the same in the data for i and j
                N_moves[i, j, 0] = N_aij_list[idj]
                N_moves[i, j, 1] = N_bij_list[idj]
                N_moves[j, i, 0] = N_aji_list[idj]
                N_moves[j, i, 1] = N_bji_list[idj]

    return N_moves, r_moves, site_coords

def get_vacancyrate_agenttypes(data, types, known_rates):
    """
    Goal function: Estimate vacancy rate of sites
    Variables:
    - types: list of lists, 
    - pop_data types: array,
    - pop_rate_types: dictionary,
    - rate_interest_types
    """
    data_types = types[0]
    rate_types = types[1]
    interest_types = types[2]

    # get populations per data type
    pop_data_types = np.zeros((len(data[data_types[0]]), len(data_types)))
    for i, name in enumerate(data_types):
        pop = data[name].to_numpy() * 1
        pop[np.isnan(pop)] = 0
        #print(pop)
        pop_data_types[:,i] = pop

    # get indices of types
    i_geh = data_types.index('a_gehuwd')
    i_ong = data_types.index('a_ongeh')
    i_mk = data_types.index('a_hh_m_k')
    i_zk = data_types.index('a_hh_z_k')
    i_1p = data_types.index('a_1p_hh')

    # calculate fraction used for calculation
    frac_geh = pop_data_types[:, i_geh] / (pop_data_types[:, i_geh] + pop_data_types[:, i_ong])
    frac_ong = 1 - frac_geh
    frac_geh[np.isnan(frac_geh)] = 0
    frac_ong[np.isnan(frac_ong)] = 0
    
    # calculate population per ratetype --> ik neem aan dat de fractie gehuwed/ongehuwed hetzelfde is voor huishoudens met en zonder kinderen
    # --> deze aanname is overduidelijk fout
    pop_rate_types = {  'Eenpersoons': pop_data_types[:, i_1p],
                        'gehuwed met kinderen': pop_data_types[:, i_mk] * frac_geh,
                        'gehuwed zonder kinderen': pop_data_types[:, i_zk] * frac_geh,
                        'ongehuwed met kinderen': pop_data_types[:, i_mk] * frac_ong,
                        'ongehuwed zonder kinderen': pop_data_types[:, i_zk] * frac_ong,
                        'Institutioneel': 0}     # don't known how to calculate the population here yet

    rate_interest_types = np.zeros((len(data[data_types[0]]), len(interest_types)))
    pop_tot = np.sum(pop_data_types, axis = 1)
    pop_tot[pop_tot == 0] = 1 # prevent devide by zero --> doesn't cause harm as pop_rate_types is also zero here


    for i, name in enumerate(rate_types):
        if name == 'Institutioneel':
            idx = interest_types.index(name)
            rate_interest_types[:, idx] += 0

        elif name == 'gehuwed met kinderen' or name == 'ongehuwed met kinderen':
            idx = interest_types.index('met kinderen')
            rate_interest_types[:, idx] += np.round(known_rates[name] * pop_rate_types[name]) 

        elif name == 'gehuwed zonder kinderen' or name == 'ongehuwed zonder kinderen' or name == 'Eenpersoons':
            idx = interest_types.index('zonder kinderen')
            rate_interest_types[:, idx] += np.round(known_rates[name] * pop_rate_types[name]) 

    #rate_interest_types[np.isnan(rate_interest_types)] = 0
    return rate_interest_types

def calc_propensity_array(pop_vec, hops):       # I now use hops ipv vac_rates
    """
    Goal function: Calculate number of possible moves per link per agent type
    Variables:
    - H_prop: array, 
    - pop_vec: array, 
    - vac_rates: array, 
    """
    N_sites = len(pop_vec[:,0])
    H_prop = np.zeros((N_sites, N_sites, 2))

    # for i in range(N_sites):
    #     H_prop[i, :, 0] = pop_vec[i, 1] * (pop_vec[:, 0] + np.sum(vac_rates, axis=1)) 
    #     H_prop[i, :, 1] = pop_vec[i, 2] * (pop_vec[:, 0] + np.sum(vac_rates, axis=1))

    for i in range(N_sites):
        H_prop[:,i,0] = pop_vec[i,0] + np.sum(hops[i, :, :]) 
        H_prop[:,i,1] = pop_vec[i,0] + np.sum(hops[i, :, :]) 

    H_prop[:,:,0] -= np.diag(H_prop[:,:,0].diagonal())
    H_prop[:,:,1] -= np.diag(H_prop[:,:,1].diagonal())

    return H_prop


# def f(X, theta):
#     a, i, j, n_ia, n_ib, n_ja, n_jb, n_itot, n_jtot = X[:,0], X[:,1], X[:,2], X[:,3], X[:,4], X[:,5], X[:,6], X[:,7], X[:,8] 
#     D, beta = theta[:2]
#     c = theta[2:]

#     rho_ia = n_ia / n_itot
#     rho_ib = n_ib / n_itot
#     rho_ja = n_ja / n_jtot
#     rho_jb = n_jb / n_jtot

#     U_i = np.zeros(len(a))
#     U_j = np.zeros(len(a))

#     mask_wk = a == 0
#     mask_zk = a == 1

#     U_i[mask_wk] = c[0] * rho_ia[mask_wk] + c[1] * rho_ib[mask_wk]
#     U_j[mask_wk] = c[0] * rho_ja[mask_wk] + c[1] * rho_jb[mask_wk]

#     U_i[mask_zk] = c[2] * rho_ia[mask_zk] + c[3] * rho_ib[mask_zk]
#     U_j[mask_zk] = c[2] * rho_ja[mask_zk] + c[3] * rho_jb[mask_zk]

#     dU_ij = U_j - U_i

#     log_p_event = np.log(D) + sp.special.log_expit(beta * dU_ij)
#     log_p_no_event = np.logaddexp((-beta * dU_ij), np.log1p(-D)) + sp.special.log_expit(beta * dU_ij)
#     return log_p_event, log_p_no_event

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

def f_extended(X, theta, cons):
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
    beta_a, beta_b = theta[:2]                      # system parameters
    c = theta[2:]                                   # parameters for variables in n_cat
    D_a, D_b = cons

    U_i = np.zeros(len(X[:,0]))
    U_j = np.zeros(len(X[:,0]))
    p_event = np.zeros(len(X[:,0]))
    log_p_event = np.zeros(len(X[:,0]))
    log_p_no_event = np.zeros(len(X[:,0]))

    # first half a == 0 (with kids), second half a == 1 (without kids)
    mask_wk_ind = np.arange(0, len(X[:,0]) // 2, 1)
    mask_zk_ind = np.arange(len(X[:,0]) // 2, len(X[:,0]), 1)

    # for each population category, first site i then site j
    U_i[mask_wk_ind] = np.sum(c[:18] * X[mask_wk_ind, 0:36:2], axis = 1)
    U_j[mask_wk_ind] = np.sum(c[:18] * X[mask_wk_ind, 1:36:2], axis = 1)

    U_i[mask_zk_ind] = np.sum(c[18:36] * X[mask_zk_ind, 0:36:2], axis = 1)
    U_j[mask_zk_ind] = np.sum(c[18:36] * X[mask_zk_ind, 1:36:2], axis = 1)

    # verwerk afstand van move --> geef 1d array met r_moves op volgorde van X[:,0]
    dU_ij = U_j - U_i + c[36] * (np.log(np.sqrt((X[:, 36] - X[:, 38]) ** 2 + (X[:, 37] - X[:, 39]) ** 2)))

    p_event[mask_wk_ind] = D_a * sp.special.expit(beta_a * dU_ij[mask_wk_ind])
    p_event[mask_zk_ind] = D_b * sp.special.expit(beta_b * dU_ij[mask_zk_ind])
    p_no_event = 1 - p_event

    # use log_expit for numerical stability
    log_p_event[mask_wk_ind] = np.log(D_a) + sp.special.log_expit(beta_a * dU_ij[mask_wk_ind])
    log_p_event[mask_zk_ind] = np.log(D_b) + sp.special.log_expit(beta_b * dU_ij[mask_zk_ind])
    log_p_no_event[mask_wk_ind] = np.logaddexp((-beta_a * dU_ij[mask_wk_ind]), np.log1p(-D_a)) + sp.special.log_expit(beta_a * dU_ij[mask_wk_ind])
    log_p_no_event[mask_zk_ind] = np.logaddexp((-beta_b * dU_ij[mask_zk_ind]), np.log1p(-D_b)) + sp.special.log_expit(beta_b * dU_ij[mask_zk_ind])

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

    expit_term_a = - beta_a * dU_ij[mask_a] - np.log(1 - D_a)
    expit_term_b = - beta_b * dU_ij[mask_b] - np.log(1 - D_b)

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

    # calculate derivative of log(r) parameter
    der_rparam_a = - np.sum(beta_a * np.log(np.sqrt((vars[mask_a, 36] - vars[mask_a, 38]) ** 2 + (vars[mask_a, 37] - vars[mask_a, 39]) ** 2)) * 
                                  (np.sum(data[mask_a, :], axis=1) * p_event[mask_a] - data[mask_a, 1]) * sp.special.expit(expit_term_a))

    der_rparam_b = - np.sum(beta_b * np.log(np.sqrt((vars[mask_b, 36] - vars[mask_b, 38]) ** 2 + (vars[mask_b, 37] - vars[mask_b, 39]) ** 2)) * 
                                      (np.sum(data[mask_b, :], axis=1) * p_event[mask_b] - data[mask_b, 1])  * sp.special.expit(expit_term_b))

    der[N_params - 1] = der_rparam_a + der_rparam_b
    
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


if __name__ == '__main__':
    # names of gemeentes in hopping data set, except for Lelystad
    names = {'Aa en Hunze', 'Almere', 'Altena', 'Amersfoort', 'Apeldoorn', 'Arnhem', 'Assen', 'Bernheze', 'Best', 'Bodegraven-Reeuwijk', 'Boekel', 
            'Borger-Odoorn', 'Boxmeer', 'Boxtel', 'Breda', 'Capelle ad IJssel', 'Coevorden', 'Cuijk', 'Culemborg', 'De Wolden', 
            'Den Haag', 'Den Helder', 'Deventer', 'Ede', 'Eindhoven', 'Emmen', 'Etten-Leur', 'Geldrop-Mierlo', 'Gouda', 'Grave', 'Groningen', 
            'Haaren', 'Haarlemmermeer', 'Hardenberg', 'Helmond', 'Het Hogeland', 'Heusden', 'Hoogeveen', 'Houten', 'Krimpenerwaard', 'Landerd', 'Leeuwarden', 
            'Leiden', 'Leidschendam-Voorburg', 'Maassluis', 'Maastricht', 'Meijerijstad', 'Meppel', 'Midden-Drenthe', 'Midden-Groningen', 'Mill en St. Hubert', 
            'Nijmegen', 'Nissewaard', 'Noordenveld', 'Nuenen', 'Gerwen en Nederwetten', 'Oosterhout', 'Oirschot', 'Oss', 'Rotterdam', 's-Hertogenbosch', 'Schagen', 'Schiedam', 
            'Son en Breugel', 'St. Anthonis', 'St. Michielsgestel', 'Tilburg', 'Tynaarlo', 'Uden', 'Utrecht', 'Veldhoven', 'Velsen', 'Venlo', 'Vught', 'Waalre', 'Waalwijk', 
            'Waddinxveen', 'Westerkwartier', 'Westerveld', 'Zaanstad', 'Zoetermeer', 'Zuidplas'}

    # read csv files
    geo_data = gpd.read_file('data/WijkBuurtkaart_2017_v3.gpkg', layer= 'gemeenten_2017')
    pop_data = pd.read_excel('data/kwb-2017.xls', decimal=',')

    # specify scale
    pop_data = pop_data[pop_data['recs'] == 'Gemeente']

    # get vectors, dicts and sets
    pop_vec, pop_names, order_pop_names, geo_vec, geo_names, order_geo_vec, pop_data_array = get_population_vec_dicts_sets(geo_data, pop_data)

    # get hopping data of movements of agents between sites
    hop_data, names = get_hopping_data_between_gemeente(names)

    # get moves between agent types in array
    N_moves, nr_moves_r, gem_coords = get_hoppings_array(hop_data, names, pop_vec, geo_names, order_geo_vec, geo_vec)

    # calculate vacancy rates
    known_rates = {
        'Eenpersoons': 0.13,
        'Institutioneel': 0.38,
        'gehuwed met kinderen': 0.07,
        'ongehuwed met kinderen': 0.09,
        'gehuwed zonder kinderen': 0.05,
        'ongehuwed zonder kinderen': 0.19,
        }
    
    types = [['a_hh_m_k', 'a_hh_z_k', 'a_1p_hh', 'a_gehuwd', 'a_ongeh'],
            ['Eenpersoons', 'Institutioneel', 'gehuwed met kinderen', 'ongehuwed met kinderen', 
            'gehuwed zonder kinderen', 'ongehuwed zonder kinderen'],
            ['met kinderen', 'zonder kinderen', 'Institutioneel']]
    
    rates_vac = get_vacancyrate_agenttypes(pop_data, types, known_rates)

    # calc propensity array
    prop_array = calc_propensity_array(pop_vec, N_moves)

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

    # https://docs.scipy.org/doc//scipy-1.9.3/reference/generated/scipy.optimize.fmin_l_bfgs_b.html#scipy.optimize.fmin_l_bfgs_b
    # opt_param_dU, _, info = sp.optimize.fmin_l_bfgs_b(
    #     func=log_likelyhood, 
    #     x0=new_init_guess,
    #     approx_grad=True,  #fprime=der_loglikelyhood, 
    #     args=(a, b),
    #     bounds = bounds,
    #     maxiter = 10000000, 
    #     maxfun = 10000000,
    #     pgtol = 1e-2, 
    #     factr = 10.0
    #     # options={'maxiter': 1000000 #, 'maxfun': 1000000
    #     #          }
    #     )

    # t1 = time.perf_counter()
    # result_dU = sp.optimize.basinhopping(
    #     func = log_likelyhood,
    #     x0 = new_init_guess, 
    #     niter = 200,
    #     minimizer_kwargs = minimizer_kwargs
    #     )
    # print("One evaluation sp.optimize.basinhopping():", time.perf_counter() - t1, "seconds")

    prop_array[:,:,0] += np.diag(np.ones(len(prop_array[:,0,0])))
    prop_array[:,:,1] += np.diag(np.ones(len(prop_array[:,0,0])))   

    pert = 1e-1
    D_a = np.max(N_moves[:,:,0]/prop_array[:,:,0]) + pert
    D_b = np.max(N_moves[:,:,1]/prop_array[:,:,1]) + pert
    C = [D_a, D_b]

    prop_array[:,:,0] -= np.diag(np.ones(len(prop_array[:,0,0])))
    prop_array[:,:,1] -= np.diag(np.ones(len(prop_array[:,0,0])))

    bounds_c = ((eps, None), (eps, None))
    alpha_init = 2 * np.random.rand(N_params_dU) - 1
    new_init_guess = np.concatenate(([1, 1], alpha_init))

    for i in range(N_params_dU):
        bounds_c += ((None, None),)

    minimizer_kwargs_c = {
        'method': 'L-BFGS-B',
        'bounds': bounds_c, 
        'args': (a, b, C),
        'jac': der_loglikelyhood,
        'options': {
            'maxfun': 10000000,
            'ftol': 10.0 * sys.float_info.epsilon
            } 
    }

    best_state = None
    best_loss = float('inf')
    nr_trials = 6
    # basinhopping cannot guarantee global minimum is found, we have to try mulitple times
    for i in range(nr_trials):
        # get initial guess
        alpha_init = 2 * np.random.rand(N_params_dU) - 1
        new_init_guess = np.concatenate(([1, 1], alpha_init))

        # find global minimum using basinhopping
        result_dU = sp.optimize.basinhopping(
            func = log_likelyhood,
            x0 = new_init_guess, 
            niter = 200,
            minimizer_kwargs = minimizer_kwargs_c
            )
        # results fit
        state = result_dU
        loss = result_dU.fun

        # evaluate fit
        if loss < best_loss:
            best_loss = loss
            best_state = state

    opt_param_dU = best_state.x
    hess_dU = best_state.lowest_optimization_result.hess_inv.todense()
    loss = best_loss
    print(best_state)
    print(loss)

    # result_dU = sp.optimize.minimize(
    #         fun = log_likelyhood,
    #         x0 = new_init_guess, 
    #         args = (a, b, C),
    #         method='L-BFGS-B',
    #         jac= der_loglikelyhood,
    #         bounds = bounds_c,
    #         options =  {
    #             'maxfun': 10000000,
    #             'maxiter': 10000000,
    #             'ftol': 10.0 * sys.float_info.epsilon
    #             }

    # )

    print(len(a[:,0]))
    nr_rel_links = len(a[:,0])
    init_alpha = np.random.rand(nr_rel_links)
    bounds = ((None, None),)


    for i in range(nr_rel_links - 1):
        bounds += ((None, None),)

    minimizer_kwargs = {
        'method': 'L-BFGS-B',
        'bounds': bounds, 
        'args': (a, b, C),
        'jac': der_loglikelyhood_bias,
        'options': {
                    'maxfun': 10000000,
                    'ftol': 10.0 * sys.float_info.epsilon
                    } 
    }

    # result_bias = sp.optimize.minimize(
    #     method='L-BFGS-B',
    #     fun=log_likelyhood_bias, 
    #     x0=init_alpha, 
    #     jac=der_loglikelyhood_bias,
    #     args=(a, b, C),
    #     bounds = bounds, 
    #     options={
    #         'maxfun': 10000000
    #         } 
    #     )

    # t0 = time.perf_counter()
    # value = log_likelyhood(new_init_guess, a, b)
    # print("One evaluation log_likelyhood():", time.perf_counter() - t0, "seconds")
    # print("Objective value:", value)
    best_state = None
    best_loss = float('inf')
    nr_trials = 5
    # basinhopping cannot guarantee global minimum is found, we have to try mulitple times
    for i in range(nr_trials):

        result_bias = sp.optimize.basinhopping(
                func = log_likelyhood_bias,
                x0 = init_alpha,
                niter = 200,
                minimizer_kwargs = minimizer_kwargs
            )

        loss = result_bias.fun

        if loss < best_loss:
            best_loss = loss
            best_state = result_bias

    opt_param_bias = best_state.x
    opt_param_bias_invhess = best_state.lowest_optimization_result.hess_inv.todense()
    
    _, _, _, _, dU_ijs = f_extended(a, opt_param_dU, C)

    n_rel_data = len(a[:,0])
    BdU_ijs = np.zeros(n_rel_data)
    BdU_ijs[0 : n_rel_data // 2] = opt_param_dU[0] * dU_ijs[0 : n_rel_data // 2]
    BdU_ijs[n_rel_data // 2: n_rel_data] = opt_param_dU[1] * dU_ijs[n_rel_data // 2: n_rel_data]


    # ----- SAVE RELEVANT DATA ----------------------------------------------------------------------------

    np.savetxt('results/optimal_params_dU_withr.csv', opt_param_dU, delimiter=',')
    np.savetxt('results/bias_params.csv', opt_param_bias, delimiter=',')
    np.savetxt('results/B_dUijs_withr.csv', BdU_ijs, delimiter=',')
    np.savetxt('results/hess_dU_withr.csv', hess_dU, delimiter=',')
    np.savetxt('results/hess_bias.csv', opt_param_bias_invhess, delimiter=',')

    # np.savetxt('results/res_moves_array.csv', 
    #            N_moves.reshape(len(N_moves[:,0,0]), len(N_moves[0,:,0]) * len(N_moves[0,0,:])), delimiter=',')
    # np.savetxt('results/nr_pos_moves_array.csv', 
    #            prop_array.reshape(len(prop_array[:,0,0]), len(prop_array[0,:,0]) * len(prop_array[0,0,:])), delimiter=',')
    # np.savetxt('results/moves_per_distance.csv', nr_moves_r, delimiter=',')
    # np.savetxt('results/coordinates_sites.csv', gem_coords, delimiter=',')
    # np.savetxt('results/order_links.csv', l, delimiter=',')

    # np.savetxt('results/new_optimal_params_dU_2.csv', opt_param_dU, delimiter=',')
    # np.savetxt('results/new_bias_params_2.csv', result_bias.x, delimiter=',')
    # np.savetxt('results/new_B_dUijs_2.csv', opt_param_dU[1] * dU_ijs, delimiter=',')

    np.savetxt('results/res_moves_array.csv', 
               N_moves.reshape(len(N_moves[:,0,0]), len(N_moves[0,:,0]) * len(N_moves[0,0,:])), delimiter=',')
    np.savetxt('results/new_nr_pos_moves_array_2.csv', 
                prop_array.reshape(len(prop_array[:,0,0]), len(prop_array[0,:,0]) * len(prop_array[0,0,:])), delimiter=',')
    np.savetxt('results/moves_per_distance.csv', nr_moves_r, delimiter=',')
    np.savetxt('results/coordinates_sites.csv', gem_coords, delimiter=',')
    np.savetxt('results/order_links.csv', l, delimiter=',')