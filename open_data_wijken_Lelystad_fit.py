import numpy as np
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import scipy as sp
import contextily as cx

def get_population_vec_dicts_sets(geo_data, pop_data, hop_data, names):
    # specify regions data
    geo_vec = geo_data[geo_data['water'] == "NEE"]
    # create geometric vector using only sites that are land
    N_wijk = len(names)

    # get all the names from the population data
    pop_names = set(pop_data['regio'])
    
    pop_wijk_names = {'Villapark Hollandse Hout': 'Buitengebied',
                      'Bedrijvenpark Larserpoort': 'Buitengebied', 
                      'Overijsselse Hout, Gelderse Hout': 'Buitengebied',
                      'Hollandse Hout': 'Buitengebied',
                      'Uilenweg': 'Buitengebied',
                      'Eendenweg': 'Buitengebied',
                      'Pijlstaartweg': 'Buitengebied',
                      'Vogelweg': 'Buitengebied',
                      'Oostvaardersplassen': 'Buitengebied',
                      'Industrieterrein Flevopoort': 'Buitengebied',
                      'Flevobos': 'Buitengebied',
                      'Runderweg': 'Buitengebied',
                      'Zeeasterweg': 'Buitengebied',
                      'Zuigerplaspark': 'Buitengebied',
                      'Industrieterrein Oostervaart': 'Buitengebied',
                      'BD Bedrijven Lelystad Noord': 'Buitengebied',
                      'Vlotgrasweg': 'Buitengebied',
                      'Visvijverbos': 'Buitengebied',
                      'Kofschip': 'Zuiderzeewijk',
                      'Zuiderzeewijk': 'Zuiderzeewijk',
                      'Centrumzone Wijk1': 'Atolwijk',
                      'Stadscentrum Noord': 'Atolwijk',
                      'Atolwijk': 'Atolwijk',
                      'Warande Noord': 'Warande',
                      'Warande West': 'Warande',
                      'Warande Oost': 'Warande',
                      'Warande Midden': 'Buitengebied',
                      'Warande Zuid': 'Buitengebied',
                      'Schepenwijk West': 'Kustwijk',
                      'Schepenwijk Noord': 'Kustwijk',
                      'Houtribhoogte': 'Kustwijk',
                      'Markermeer': 'Kustwijk',
                      'Lelystad-Haven': 'Kustwijk',
                      'Industrieterrein Noordersluis': 'Kustwijk', # misschien deze naar buitengebied verplaatsen
                      'Stadscentrum, Het Ravelijn': 'Stadshart',
                      'Schepenwijk Oost': 'Bolder',
                      'Schepenwijk Zuid': 'Havendiep',
                      'Landstrekenwijk': 'Havendiep',
                      'Stadscentrum Zuid': 'Havendiep',
                      'Villapark Hollandse Hout': 'Buitengebied',
                      'Waterwijk': 'Waterwijk-Landerijen',
                      'Landerijen': 'Waterwijk-Landerijen', 
                      'Boswijk': 'Boswijk',
                      } 

    # names of gemeenten that are in the wijkbuurtkaart and in statevector
    geo_names = set()
    for gem in geo_data['wijknaam'].to_numpy():
        if gem not in geo_names and gem in pop_names:
            geo_names.add(gem)

    # create dictionairy labeling all names of gemeentes with indices of state vector
    order_geo_vec = {}
    order = [(name, geo_vec[geo_vec['wijknaam'] == name].index[0]) for name in geo_names]
    order_geo_vec.update(order)

    # create order dictionary and data array for easy lookups to name
    order_pop_names = {}
    indices_geo_vec = []
    pop_data_array = np.zeros((len(pop_names), 5)) 

    # fill dictionary and data array
    for i, wijk in enumerate(pop_names):
        # get total population of gemeente, look into series --> convert to array --> pick only element in array
        wijk_data = pop_data[pop_data['regio'] == wijk]
        
        if wijk_data['p_bewndw'].item() != '.': 
            pop_data_array[i, 0] = int(wijk_data['a_hh'].item())
            pop_data_array[i, 1] = round(int(wijk_data['a_woning'].item()) * int(wijk_data['p_bewndw'].item()) / 100)
            pop_data_array[i, 2] = round(int(wijk_data['a_woning'].item()) * int(wijk_data['p_leegsw'].item()) / 100)
            pop_data_array[i, 3] = int(wijk_data['a_hh_z_k'].item() + wijk_data['a_1p_hh'].item())
            pop_data_array[i, 4] = int(wijk_data['a_hh_m_k'].item())
   
        # add gemeente and it's indices in state vec to order dictionary
        order_pop_names.setdefault(wijk, i)
        indices_geo_vec.append(order_geo_vec[wijk])

    # create vector with populations per site and order dictionary with order of sites
    pop_vec = np.zeros((N_wijk, 3))
    pop_geo_vec = np.zeros((len(pop_names), 3)) # geo_vec.index[-1] make sure pop_geo_vec and geo_vec have the same indices
    order_pop_vec = {}
    order = [(name, i) for i, name in enumerate(names)]
    order_pop_vec.update(order)

    # fill vector
    for wijk in pop_names:
        hop_wijk = pop_wijk_names[wijk]

        # get rownumber of gemeente in state_vec
        i = order_pop_vec[hop_wijk]

        # get data from population data array, make sure geo_vec and pop_vec have the same order
        N_i = pop_data_array[order_pop_names[wijk], :]
        # fill vector
        if np.isnan(N_i).any():
            continue

        elif N_i[1 + 1] < 0:
            pop_vec[i, 0] += 0
            print(wijk)

        else:    
            pop_vec[i, 0] += N_i[2] 
            
        pop_vec[i, 1] += N_i[4]
        pop_vec[i, 2] += N_i[2] + N_i[3]


    # fill geo vector with population vector
    geo_vec['population: Total'] = pd.Series(pop_data_array[:,0], index=indices_geo_vec)
    geo_vec['population: empty households'] = pd.Series(pop_data_array[:,1], index=indices_geo_vec)
    geo_vec['population: households with kids'] = pd.Series(pop_data_array[:,2], index=indices_geo_vec)
    geo_vec['population: households without kids'] = pd.Series(pop_data_array[:,3], index=indices_geo_vec)

    return pop_vec, pop_names, order_pop_names, geo_vec, geo_names, order_geo_vec, pop_data_array

def get_hoppings_array(hop_data, names, pop_vec, geo_names, order_geo_sites):
    N_sites = len(pop_vec[:,0])
    N_moves = np.zeros((N_sites, N_sites, 2))

    for gem in names:
        if gem in geo_names:
            i = order_geo_sites[gem]
            i_links_data = hop_data[hop_data['keuzenaam'] == gem]
            type_household_jumps = i_links_data[i_links_data['Thema'] == 'Type huishouden']
            type_household_jumps_ij = type_household_jumps['TotaalSubsubcategorie_Naar']
            j_list = []
            N_aij_list = []
            N_bij_list = []
            for gems in set(type_household_jumps["Gemeentes"]):
                if gems in geo_names:
                    j_list.append(order_geo_sites[gems])
                    j_jumps = type_household_jumps_ij[type_household_jumps["Gemeentes"] == gems].to_numpy()

                    if len(j_jumps) < 4:
                        N_aij_list.append(0)
                        N_bij_list.append(0)

                    else:
                        N_aij_list.append(j_jumps[2])
                        N_bij_list.append(j_jumps[0] + j_jumps[1] + j_jumps[3])

            for idj, j in enumerate(j_list):

                N_moves[i, j, 0] = N_aij_list[idj]
                N_moves[i, j, 1] = N_bij_list[idj]

    return N_moves

def get_vacancyrate_agenttypes(data, types, known_rates):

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
    pop_rate_types = {'Eenpersoons': pop_data_types[:, i_1p],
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

def calc_propensity_array(pop_vec, vac_rates):
    N_sites = len(pop_vec[:,0])
    H_prop = np.zeros((N_sites, N_sites, 2))

    # we moeten ook rekening houden met bijpassende woningtypes, niet alle woningen zijn geschikt per agenttype
    for i in range(N_sites):
        H_prop[i, :, 0] = pop_vec[i, 1] * (pop_vec[:, 0] + vac_rates[i, 0])
        H_prop[i, :, 1] = pop_vec[i, 2] * (pop_vec[:, 0] + vac_rates[i, 1])

    H_prop[:,:,0] -= np.diag(H_prop[:,:,0].diagonal())
    H_prop[:,:,1] -= np.diag(H_prop[:,:,1].diagonal())

    return H_prop


def f(X, theta):
    n_ia, n_ib, n_ja, n_jb, n_itot, n_jtot = X
    beta, rho_opt, c = theta
    #rho_opt = 0.306

    rho_ia = n_ia / n_itot
    rho_ib = n_ib / n_itot
    rho_ja = n_ja / n_jtot
    rho_jb = n_jb / n_jtot
    
    U_i = - abs(rho_ia - rho_opt) ** 2 + c * rho_ib
    U_j = - abs(rho_ja  - rho_opt) ** 2 + c * rho_jb

    dU_ij = U_j - U_i

    return beta * dU_ij

def log_likelyhood(params, vars, data):
    sum = 0
    number_obs = len(data[:,0])
    for i in range(number_obs):
        # data holds number of zeros (no hopping event) and ones (hopping event) from observables
        sum += data[i, 0] * sp.special.log_expit(1 - f(vars[i, :], params))
        sum += data[i, 1] * sp.special.log_expit(f(vars[i, :], params))

    return - sum

def get_vars_data(props, hops, pop_vec):

    K = 2                                               # number of agenttypes
    N_sites = len(props[:, 0, 0])                       # number of sites
    vars = np.zeros((N_sites * (N_sites - 1), 6, 2))   # array of variables for utiltiy function
    data = np.zeros((N_sites * (N_sites - 1), 2, 2))   # array of number of observed 0s and 1s per link per agent

    # we fit for both agenttypes seperately
    for a in range(2):
        # index link
        idij = 0
        # only upper triangle
        for i in range(N_sites):
            for j in range(i + 1, N_sites):
                # get number of possible events and events
                prop_ij = props[i, j, a]
                events_ij = hops[i, j, a]

                # calculate number of zeros (no event) and ones (event)
                data[idij, 0, a] = prop_ij - events_ij
                data[idij, 1, a] = events_ij

                # get population variables for utility function, A: households without kids, B: households with kids
                vars[idij, :, a] = np.array([pop_vec[i, 2], 
                            pop_vec[i, 1], pop_vec[j, 2], pop_vec[j, 1], np.sum(pop_vec[i,:]), np.sum(pop_vec[j,:])])

                # take transpose and do the same for link ji
                idji = 2 * idij + 1

                prop_ji = props[j, i, a]
                events_ji = hops[j, i, a]

                data[idji, 0, a] = prop_ji - events_ji
                data[idji, 1, a] = events_ji


                vars[idji, :, a] = np.array([pop_vec[j, 2], 
                            pop_vec[j, 1], pop_vec[i, 2], pop_vec[i, 1], np.sum(pop_vec[i,:]), np.sum(pop_vec[j,:])])

                # updata index
                idij += 1

    return vars, data

if __name__ == '__main__':
    # names of wijken in Lelystad
    names = {'Atolwijk', 'Bolder', 'Boswijk', 'Buitengebied', 'Havendiep', 'Kustwijk', 
             'Lelystad-Haven', 'Stadshart', 'Warande', 'Waterwijk-Landerijen', 'Zuiderzeewijk'}

    geo_data = gpd.read_file('WijkBuurtkaart_2017_v3.gpkg', layer='cbs_wijken_2017')
    pop_data = pd.read_excel('kwb-2017.xls') 
    hop_data = pd.read_csv('Verhuizingen - tussen wijken, deel 1 - Lelystad.csv', delimiter=';')

    pop_data = pop_data[pop_data['gm_naam'] == 'Lelystad']
    pop_data = pop_data[pop_data['recs'] == 'Wijk']
    geo_data = geo_data[geo_data['gemeentenaam'] == 'Lelystad']

    print(geo_data['wijknaam'].to_numpy())
    print(type(pop_data))
    pop_vec, pop_names, order_pop_names, geo_vec, geo_names, order_geo_vec, pop_data_array = get_population_vec_dicts_sets(geo_data, pop_data, hop_data, names)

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
    
    vac_rates = get_vacancyrate_agenttypes(pop_data, types, known_rates)



    # ---- PLOTTING --------------------------------------------------------------------------------------

    # borders_wijk_df = geo_vec.boundary
    # centre_wijk_df = geo_vec.centroid
    # ax = borders_wijk_df.plot(color='black', linestyle = 'dashed', linewidth=0.5, figsize=(10, 10))
    # coords = centre_wijk_df.get_coordinates().to_numpy()
    # wijknamen = geo_vec['wijknaam'].to_numpy()
    # for i in range(len(coords[:,0])):
    #     ax.text(coords[i, 0], coords[i, 1], wijknamen[i], fontsize = 5)
    # centre_wijk_df.plot(ax=ax, marker = 'o', color='r', markersize=3)
    # cx.add_basemap(ax, crs=borders_wijk_df.crs)
    # plt.show()

    # cmap = plt.get_cmap('berlin')
    # cmap.set_under(color = 'grey')
    # population_types = ['Total', 'empty households', 'households with kids', 'households without kids']

    # for pop in population_types:

    #     axs = geo_vec.plot(column=f'population: {pop}', cmap=cmap, figsize=(6, 6), vmin=1)
    #     fig = axs.get_figure()
    #     sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=1, vmax=geo_vec[f'population: {pop}'].max()))
    #     cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
    #     fig.colorbar(sm, cax=cax)
    #     axs.set_title(f'Map of {pop} type population Netherlands')
    #     plt.show()