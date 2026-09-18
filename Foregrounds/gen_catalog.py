"""
Generates a gwg-compatible catalog in HDF5 format from galaxy simulation catalogs.

This script reads data from a simulation catalog, processes it to compute gravitational wave
parameters, and saves the resulting source catalog in a format suitable for use with the `gwg`
package. The output is an HDF5 file containing the source parameters.

Usage:
    python gen_catalog.py --code <simulation_code>

Example:
    python gen_catalog.py --code COSMIC
"""
import numpy as np
import pandas as pd

import yaml
import os

from astropy.coordinates import SkyCoord, Galactic, BarycentricTrueEcliptic, CartesianRepresentation
from astropy import units

import argparse
from helpers import Constants, explore_csv, load_and_prepare_config

config = load_and_prepare_config('config.yaml')

seed = None
if config['seed'] is not None:
    seed = config['seed']
rng = np.random.default_rng(seed=seed)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--code', type=str, required=True, help='Name of the code to use.')
    parser.add_argument('--datapath', type=str, required=True,
                        help='catalog subpath under data/input/waveforms/output (e.g. '
                             'monte_carlo_comparisons/initial_condition_variations/qmin_01/). '
                             'REQUIRED: there is no config.yaml default, so a stale path can '
                             'never be silently reused.')
    args = parser.parse_args()
    code = args.code
    config['datapath'] = args.datapath
    df = explore_csv(code, config)
    if df is None:
        raise SystemExit(f"ERROR: no input catalog for {code} under {config['datapath']} "
                         f"(expected {code}_Galaxy_AllDWDs.csv); aborting this code.")

    PP = df.PSetTodayHours.values.copy()
    PP = PP * Constants.hr   # s
    ff = 2/PP  # Hz

    m1 = df.mass1.values.copy()
    m2 = df.mass2.values.copy()

    m1 = m1 * Constants.Msun
    m2 = m2 * Constants.Msun

    eta = m1*m2/(m1+m2)**2
    M = m1 + m2
    Mchirp = M*eta**(3./5)

    tc = 5.*Mchirp/256 * (np.pi*Mchirp*ff)**(-8./3)   # s
    fdot = 3./8 * (ff/tc)   # Hz^2

    RRel = df.RRelkpc.values.copy()  # kpc
    RRel = RRel * Constants.pc*1e+3   # s

    # G = c = 1. LDC/FastGB amplitude convention expected by gbgpu.run_wave
    # (see gbgpu.utils.get_amplitude): A = 2 Mc^(5/3) (pi f_GW)^(2/3) / d.
    A = 2 * Mchirp**(5./3) * (np.pi*ff)**(2./3) / RRel

    size = A.size
    incl = np.arccos(-1 + 2*rng.random(size=size))
    pol = 2*np.pi*rng.random(size=size)
    phase = 2*np.pi*rng.random(size=size)

    # Sky position from the catalog's Sun-relative vector (XRel, YRel, ZRel), kpc.
    # The Galaxy-model frame (DrawPositionsGeneralRZ.py) is right-handed with x pointing
    # from the Galactic center TOWARD the Sun and z along the spin axis, so the Sun sits at
    # x = +R_sun. Astropy's Galactic Cartesian frame (u, v, w) has u pointing from the Sun
    # TOWARD the Galactic center, w toward the NGP: the two frames differ by a rotation of
    # pi about z, i.e. u = -XRel, v = -YRel, w = ZRel. This reproduces the catalog's own
    # Gall (+pi) / Galb columns and RRelkpc exactly. Feeding (Xkpc, Ykpc, Zkpc) to the
    # Galactocentric frame instead placed the observer on the far side of the Galaxy.
    XRel = df.XRelkpc.values.copy()  # kpc
    YRel = df.YRelkpc.values.copy()  # kpc
    ZRel = df.ZRelkpc.values.copy()  # kpc

    coords = SkyCoord(
        CartesianRepresentation(-XRel * units.kpc, -YRel * units.kpc, ZRel * units.kpc),
        frame=Galactic
    )
    ecl = coords.transform_to(BarycentricTrueEcliptic)
    Long = ecl.lon.radian
    Lat = ecl.lat.radian

    dtp = [
        ('Name', '<U24'), 
        ('Amplitude', '<f8'), 
        ('EclipticLatitude', '<f8'), 
        ('EclipticLongitude', '<f8'), 
        ('Frequency', '<f8'), 
        ('FrequencyDerivative', '<f8'), 
        ('Inclination', '<f8'), 
        ('InitialPhase', '<f8'), 
        ('Polarization', '<f8')
    ]

    cat = np.recarray(size, dtype=dtp) # Get the empty recarray first

    cat['Name'] = df.UID.values.copy()
    cat['Amplitude'] = A
    cat['EclipticLatitude'] = Lat
    cat['EclipticLongitude'] = Long
    cat['Frequency'] = ff
    cat['FrequencyDerivative'] = fdot
    cat['Inclination'] = incl
    cat['InitialPhase'] = phase
    cat['Polarization'] = pol

    save_dir = os.path.join(config['inputpath'], config['datapath'])
    os.makedirs(save_dir, exist_ok=True)

    catname = f'{code}_input_cat.h5'
    filepath = os.path.join(save_dir, catname)

    df = pd.DataFrame(cat)
    df.to_hdf(filepath, key='cat', mode='w')     

