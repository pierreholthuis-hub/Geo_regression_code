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
    hop_data = pd.read_csv('data/Verhuizingen - tussen gemeenten, deel 1 - Lelystad.csv', delimiter=';')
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
    N_moves = np.zeros((N_sites, N_sites, 2)) - 1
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
                        N_aij_list.append(-1)
                        N_bij_list.append(-1)

                    else:
                        # calculate for jumps from i to j for each agent type
                        N_aij_list.append(ij_jumps[2])
                        N_bij_list.append(ij_jumps[0] + ij_jumps[1] + ij_jumps[3])

                        # save distance of each jump -> count jumps per distance
                        for _ in range(int(np.sum(ij_jumps[:4]))):
                            r_moves.append(np.sqrt(np.sum((site_coords[i, :] - site_coords[j, :]) ** 2)))

                    # protection for invalid data
                    if len(ji_jumps) < 4:
                        N_aji_list.append(-1)
                        N_bji_list.append(-1)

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
        for j in range(N_sites):
            n_j0 = pop_vec[j,0] + np.sum(hops[j, :, :][hops[j,:,:] > 0]) - np.sum(hops[j,i,:][hops[j,i,:] > 0])
            n_ia = pop_vec[i, 1] - np.sum(hops[i, :, 0][hops[j,:,0] > 0]) + max(0, hops[i,j,0])
            n_ib = pop_vec[i, 2] - np.sum(hops[i, :, 1][hops[j,:,1] > 0]) + max(0, hops[i,j,1])
            H_prop[i,j,0] = n_ia * n_j0
            H_prop[i,j,1] = n_ib * n_j0

    H_prop[:,:,0] -= np.diag(H_prop[:,:,0].diagonal())
    H_prop[:,:,1] -= np.diag(H_prop[:,:,1].diagonal())

    return H_prop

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

if __name__ == '__main__':
    # names of gemeentes in hopping data set, except for Lelystad
    names = {'Aa en Hunze', 'Almere', 'Altena', 'Amersfoort', 'Apeldoorn', 'Arnhem', 'Assen', 'Bernheze', 'Best', 'Bodegraven-Reeuwijk', 'Boekel', 
            'Borger-Odoorn', 'Boxmeer', 'Boxtel', 'Breda', 'Capelle aan den IJssel', 'Coevorden', 'Cuijk', 'Culemborg', 'De Wolden', 'Den Helder', 
            'Deventer', 'Ede', 'Eindhoven', 'Emmen', 'Etten-Leur', 'Geldrop-Mierlo', 'Gouda', 'Grave', 'Groningen', 
            'Haaren', 'Haarlemmermeer', 'Hardenberg', 'Helmond', 'Het Hogeland', 'Heusden', 'Hoogeveen', 'Houten', 'Krimpenerwaard', 'Landerd', 'Leeuwarden', 
            'Leiden', 'Leidschendam-Voorburg', 'Maassluis', 'Maastricht', 'Meijerijstad', 'Meppel', 'Midden-Drenthe', 'Midden-Groningen', 'Mill en St. Hubert', 
            'Nijmegen', 'Nissewaard', 'Noordenveld', 'Nuenen, Gerwen en Nederwetten', 'Oosterhout', 'Oirschot', 'Oss', 'Rotterdam', "'s-Hertogenbosch", "'s-Gravenhage",
            'Schagen', 'Schiedam', 'Son en Breugel', 'St. Anthonis', 'St. Michielsgestel', 'Tilburg', 'Tynaarlo', 'Uden', 'Utrecht', 'Veldhoven', 'Velsen', 'Venlo', 
            'Vught', 'Waalre', 'Waalwijk', 'Waddinxveen', 'Westerkwartier', 'Westerveld', 'Zaanstad', 'Zoetermeer', 'Zuidplas'}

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
    
    # rates_vac = get_vacancyrate_agenttypes(pop_data, types, known_rates)

    # calc propensity array
    prop_array = calc_propensity_array(pop_vec, N_moves)

    # ----- STORE DATA FOR USE ------------------------------------------------------------------------------
    np.savetxt('results/res_moves_array.csv', 
               N_moves.reshape(len(N_moves[:,0,0]), len(N_moves[0,:,0]) * len(N_moves[0,0,:])), delimiter=',')
    np.savetxt('results/new_nr_pos_moves_array_2.csv', 
                prop_array.reshape(len(prop_array[:,0,0]), len(prop_array[0,:,0]) * len(prop_array[0,0,:])), delimiter=',')
    np.savetxt('results/moves_per_distance.csv', nr_moves_r, delimiter=',')
    np.savetxt('results/coordinates_sites.csv', gem_coords, delimiter=',')
    np.savetxt('results/population_vector.csv', pop_vec, delimiter=',')
    np.savetxt('results/population_data.csv', pop_data_array, delimiter=',')