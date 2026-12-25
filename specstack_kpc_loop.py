import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import curve_fit
import time

def Gauss(x,peak,vlsr,delv):
    sig = delv / (2*(2*np.log(2))**0.5)
    G = peak * np.exp(-(x-vlsr)**2/(2*sig**2))
    return G

def spec_extract(source, idx_x, idx_y, num_chan=75):
    if source=='ngc0253':
        file = fits.open('PHANGS-CO21/'+source+'_7m+tp_co21_150pc.fits')
        mom1 = fits.open('PHANGS-CO21/'+source+'_7m+tp_co21_150pc_strict_mom1.fits')[0].data[idx_y,idx_x]
    else:
        file = fits.open('PHANGS-CO21/'+source+'_12m+7m+tp_co21_150pc.fits')
        mom1 = fits.open('PHANGS-CO21/'+source+'_12m+7m+tp_co21_150pc_strict_mom1.fits')[0].data[idx_y,idx_x]
    
    cube = file[0].data
    header = file[0].header
    v_ref = header['CRVAL3']/1000
    v_del = header['CDELT3']/1000
    RefPix = header['CRPIX3']
    N_vel = header['NAXIS3']
    
    v_list = np.arange(v_ref-v_del*(RefPix-1), v_ref+v_del*(-RefPix+N_vel+0.5), v_del)
    mom1_idx = (np.abs(v_list - mom1)).argmin()
    spec = cube[mom1_idx-num_chan:mom1_idx+num_chan,idx_y,idx_x]
    #print(mom1, mom1_idx, v_list[mom1_idx], spec.shape)

    return spec, v_list

gal_list = ['ngc0253', 'ngc0628', 'ngc3351', 'ngc3521', 'ngc3627', 'ngc4254', 'ngc4321', 'ngc4536', 'ngc4569', 'ngc4689', 'ngc4941', 'ngc5248']

for n, gal in enumerate(gal_list):
    
    start_time = time.time()

    if gal == 'ngc0253':
        kpc_cube = fits.open('PHANGS-CO21/'+gal+'_7m+tp_co21_1kpc.fits')[0].data
        ref_map = fits.open('PHANGS-CO21/'+gal+'_7m+tp_co21_150pc_strict_mom1.fits')
        ew_1kpc = fits.open('PHANGS-CO21/'+gal+'_7m+tp_co21_1kpc_strict_ew.fits')[0].data
        ew_150pc = fits.open('PHANGS-CO21/'+gal+'_7m+tp_co21_150pc_strict_ew.fits')[0].data
        mom0_1kpc = fits.open('PHANGS-CO21/'+gal+'_7m+tp_co21_1kpc_broad_mom0.fits')[0].data
        mom0_150pc = fits.open('PHANGS-CO21/'+gal+'_7m+tp_co21_150pc_broad_mom0.fits')[0].data
    else:
        kpc_cube = fits.open('PHANGS-CO21/'+gal+'_12m+7m+tp_co21_1kpc.fits')[0].data
        ref_map = fits.open('PHANGS-CO21/'+gal+'_12m+7m+tp_co21_150pc_strict_mom1.fits')
        ew_1kpc = fits.open('PHANGS-CO21/'+gal+'_12m+7m+tp_co21_1kpc_strict_ew.fits')[0].data
        ew_150pc = fits.open('PHANGS-CO21/'+gal+'_12m+7m+tp_co21_150pc_strict_ew.fits')[0].data
        mom0_1kpc = fits.open('PHANGS-CO21/'+gal+'_12m+7m+tp_co21_1kpc_broad_mom0.fits')[0].data
        mom0_150pc = fits.open('PHANGS-CO21/'+gal+'_12m+7m+tp_co21_150pc_broad_mom0.fits')[0].data

    sampletable = fits.open('phangs_sample_table_v1p6.fits')[1].data
    dist = sampletable[sampletable['name']==gal]['dist'][0]
    print('Distance:', dist, 'Mpc')
    arcsec2pc = dist * 1e6 / 206265
    print(f'1 arcsec = {arcsec2pc} pc')

    # Calculate Number of pixels equivalent to 1kpc
    pix_arcsec = ref_map[0].header['CDELT2'] * 3600
    Npix_square = int(round(1000 / (arcsec2pc * pix_arcsec)))
    print(f'Pixel Size is {pix_arcsec} arcsec, so 1 kpc = {Npix_square} pixels \n')

    output = np.full((3,9,9), np.nan) #kpc, 150pc, stack-fit
    coords_cpix = np.full((2,9,9), np.nan)
    for k in range(-4,5):
        for j in range(-4,5):
            # Define the central square 1kpc^2 region
            cpix_x = int(round(ref_map[0].header['CRPIX1'])) + k * round(Npix_square/2) 
            cpix_y = int(round(ref_map[0].header['CRPIX2'])) + j * round(Npix_square/2)
            pix_start_x = int(cpix_x - round(Npix_square/2))
            pix_start_y = int(cpix_y - round(Npix_square/2))
            #print(cpix_x, cpix_y, pix_start_x, pix_start_y)

            cpix_x_deg = ref_map[0].header['CRVAL1'] + ref_map[0].header['CDELT1'] * k * round(Npix_square/2)
            cpix_y_deg = ref_map[0].header['CRVAL2'] + ref_map[0].header['CDELT2'] * j * round(Npix_square/2)
            coords_cpix[0,j,k] = cpix_x_deg
            coords_cpix[1,j,k] = cpix_y_deg

            # Create central 1kpc^2 square mask
            mask = np.zeros(ref_map[0].data.shape, dtype=int)
            mask[pix_start_y:pix_start_y + Npix_square, pix_start_x:pix_start_x + Npix_square] = 1
            #print(mask.sum(), 'should be equal to', Npix_square**2)

            # Shifted & stacked spectrum over central 1kpc square
            indices = np.stack((np.nonzero(mask)[0],np.nonzero(mask)[1]),axis=1) # first y then x
            N_pix = indices.shape[0]
            output[0,j,k] = np.nansum(ew_1kpc * mom0_1kpc * mask) / np.nansum(mom0_1kpc * mask)   #np.nansum(ew_1kpc * mask)/N_pix
            output[1,j,k] = np.nansum(ew_150pc * mom0_150pc * mask) / np.nansum(mom0_150pc * mask)   #np.nansum(ew_150pc * mask)/N_pix
            # print(f'Averaged line width measured on 1kpc data = {np.nansum(ew_1kpc * mask)/N_pix} km/s')
            # print(f'Averaged line width measured on 150pc data = {np.nansum(ew_150pc * mask)/N_pix} km/s \n')

            num_chan = 40 if gal=='ngc0628' else 75 
            v_extract = np.arange(-num_chan,num_chan)

            spec_stacked = np.zeros((num_chan*2,))

            for i in range(N_pix):
                spec, v_list = spec_extract(gal, indices[i,1], indices[i,0], num_chan=num_chan)
                #print(i, spec.shape)
                if spec.shape != spec_stacked.shape:
                    continue
                else:
                    spec_stacked += spec

            spec_avg = spec_stacked/N_pix

            # Fitting the stacked sprectrum
            ic = [np.nanmax(spec_avg), 0., 30.]
            popt, pcov = curve_fit(Gauss, v_extract, spec_avg, p0 = ic)  
            errors = np.sqrt(np.diagonal(pcov))
            # print('Peak =', np.max(spec_avg), popt[0])
            # print('Vpeak =', popt[1], 'km/s')
            # print('Line width =', popt[2], 'km/s')
            # print('Errors:', errors, '\n')
            output[2,j,k] = popt[2]

            # Plots
            plt.rc("axes", linewidth=1.5)
            plt.rc("font", size=14)
 
            v_li = np.arange(-80,80,0.01)
            plt.subplot(2,1,1)
            title = plt.title(f'{gal} (x, y) = ({k}, {j})') 
            plt.step(v_extract,spec_avg,c='#8E8E8E',lw=2,where='mid')
            plt.plot(v_li, Gauss(v_li,popt[0],popt[1],popt[2]), c='r', lw=1)

            plt.annotate(text=f'150-pc $\Delta v$ fit: {round(popt[2], 1)} km/s', fontsize=11, xy=(0.03,0.8), xycoords='axes fraction')
            #plt.annotate(text=f'kpc data $\Delta v$: {round(output[0,j,k], 1)}', fontsize=11, xy=(0.03,0.65), xycoords='axes fraction')
            # plt.annotate(text=f'Fitted $\Delta v$: {round(popt[2], 1)} km/s', fontsize=12, xy=(0.03,0.9), xycoords='axes fraction')
            # plt.annotate(text=f'kpc data $\Delta v$: {round(output[0,j,k], 1)} km/s', fontsize=12, xy=(0.03,0.8), xycoords='axes fraction')

            # plt.xlabel(r'Velocity (km s$^{-1}$)', fontsize=16)
            plt.ylabel('Intensity (K)', fontsize=16)

            # Directly stacked spectrum over central 1kpc square
            spec_stacked_direct = np.zeros((kpc_cube.shape[0],))

            for i in range(N_pix):
                #print(i, indices[i])
                spec = kpc_cube[:, indices[i,0], indices[i,1]]
                spec_stacked_direct += spec

            spec_avg_direct = spec_stacked_direct/N_pix

            plt.subplot(2,1,2)
            plt.step(v_list, spec_avg_direct,c='#8E8E8E',lw=2,where='mid')  #np.arange(0,kpc_cube.shape[0])
            plt.annotate(text=f'kpc data $\Delta v$: {round(output[0,j,k], 1)} km/s', fontsize=11, xy=(0.03,0.8), xycoords='axes fraction')
            plt.xlabel(r'Velocity (km s$^{-1}$)', fontsize=16)
            plt.ylabel('Intensity (K)', fontsize=16)

            plt.savefig('PHANGS-CO21/plots/spec-stack/'+gal+'/subplots/'+gal+'_specstack_fit_'+str(k)+'_'+str(j)+'_I-weighted.pdf', bbox_extra_artists=(title,), bbox_inches='tight', pad_inches=0.05)
            #plt.show()

            plt.clf()

    np.save('PHANGS-CO21/plots/spec-stack/'+gal+'_specstack_kpc_dv_I-weighted.npy', output)
    # np.save('PHANGS-CO21/plots/spec-stack/'+gal+'_coords_cpix.npy', coords_cpix)

    print(f'{gal} done; took {(time.time() - start_time)/60} minutes. \n')